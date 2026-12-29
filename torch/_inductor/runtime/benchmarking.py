import bisect
import contextlib
import functools
import inspect
import logging
import threading
import time
from collections.abc import Callable, Iterator
from functools import cached_property, wraps
from itertools import chain
from statistics import fmean, median
from typing import Any, Concatenate, Self
from typing_extensions import ParamSpec, TypeVar

import torch
import torch._inductor.config as inductor_config
import torch.utils._pytree as pytree
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
from torch.utils._debug_mode import DebugMode
from torch.utils._triton import has_triton, triton_compile_iq_collect_enabled


log = logging.getLogger(__name__)
logger = torch._logging.getArtifactLogger(__name__, "benchmarking")
_CALLABLE_PROFILE_EVENT_NAME = "_CALLABLE"


MILLISECONDS_PER_SECOND = 1000

P = ParamSpec("P")
T = TypeVar("T")


def _get_default_gpu_device_type() -> str:
    from torch._inductor.utils import get_gpu_type

    return get_gpu_type()


def _normalize_gpu_device_type(device_type: str | torch.device | None) -> str:
    if device_type is None:
        return _get_default_gpu_device_type()
    if isinstance(device_type, torch.device):
        return device_type.type
    return torch.device(device_type).type


_GpuBenchmarkLockContext = Callable[[], contextlib.AbstractContextManager[None]]
_gpu_benchmark_lock_context: _GpuBenchmarkLockContext | None = None


def set_gpu_benchmark_lock_context(
    context_factory: _GpuBenchmarkLockContext | None,
) -> _GpuBenchmarkLockContext | None:
    """Override the process-local GPU benchmark lock context.

    This lets benchmark harnesses provide the context used by Inductor GPU
    benchmark calls. Some benchmark helpers delegate to other benchmark
    methods, so harness contexts should support nested entry from the same
    thread. Returning the previous context lets callers restore it in tests.
    """
    global _gpu_benchmark_lock_context
    previous = _gpu_benchmark_lock_context
    _gpu_benchmark_lock_context = context_factory
    return previous


@contextlib.contextmanager
def maybe_gpu_benchmark_lock() -> Iterator[None]:
    """Optionally enter the registered GPU benchmark lock context."""
    context_factory = _gpu_benchmark_lock_context
    if context_factory is None:
        yield
        return
    with context_factory():
        yield


def gpu_benchmark_lock(fn: Callable[P, T]) -> Callable[P, T]:
    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        with maybe_gpu_benchmark_lock():
            return fn(*args, **kwargs)

    return wrapper


# Device-type → benchmarking function registry.
# Keys must match torch.device.type (e.g., "cpu", "cuda", "mps", "xpu", ...).
# Values are callables with signature:
#   fn(self: Benchmarker, _callable: Callable[..., Any], *, warmup: int, rep: int, **kwargs) -> Any
_BENCHMARK_DISPATCH: dict[str, Callable[..., Any]] = {}


def register_benchmarker(
    device_type: str,
    fn: Callable[..., Any],
    *,
    override: bool = False,
) -> None:
    """
    Register a device-type specific benchmarker.

    Args:
        device_type: torch.device.type string (e.g., "cuda", "cpu", "mps", "xpu").
        fn: callable(self, _callable, *, warmup, rep, **kwargs) -> Any
        override: allow overriding an existing registration.
    """
    if not isinstance(device_type, str) or not device_type:
        raise ValueError(
            "device_type must be a non-empty string matching torch.device.type"
        )
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not override and device_type in _BENCHMARK_DISPATCH:
        raise ValueError(
            f"Benchmarker for device_type '{device_type}' already registered"
        )
    _BENCHMARK_DISPATCH[device_type] = fn


def _with_setup(
    setup: Callable[[], Any], _callable: Callable[[], Any]
) -> Callable[[], Any]:
    """`_callable` preceded by `setup`, for benchmarkers that time them together."""

    def setup_and_call() -> Any:
        setup()
        return _callable()

    return setup_and_call


def may_distort_benchmarking_result(fn: Callable[..., Any]) -> Callable[..., Any]:
    from torch._inductor import config

    if config.test_configs.distort_benchmarking_result == "":
        return fn

    def distort(
        ms: list[float] | tuple[float, ...] | float,
    ) -> list[float] | tuple[float, ...] | float:
        if isinstance(ms, (list, tuple)):
            return type(ms)(distort(val) for val in ms)  # type: ignore[misc]

        distort_method = config.test_configs.distort_benchmarking_result
        if not isinstance(ms, float):
            raise AssertionError(f"Expected float, got {type(ms)}")
        if distort_method == "inverse":
            return 1.0 / ms if ms else 0.0
        elif distort_method == "random":
            import random

            return random.random()
        else:
            raise RuntimeError(f"Unrecognized distort method {distort_method}")

    @functools.wraps(fn)
    def wrapper(
        *args: list[Any], **kwargs: dict[str, Any]
    ) -> list[float] | tuple[float, ...] | float:
        ms = fn(*args, **kwargs)

        return distort(ms)

    return wrapper


def may_ban_benchmarking() -> None:
    if torch._inductor.config.deterministic_mode_enabled():
        raise RuntimeError("""In the deterministic mode of Inductor, we will avoid those
        benchmarkings that would cause non-deterministic results. Only benchmarkings in the vetted
        scenarios are allowed. Examples include autotuning for triton configs of pointwise kernels.

        When you see this exception, you can do one of the following two things:
        1. if the benchmarking you are doing does not introduce any non-determinism, you can just
        add is_vetted_benchmarking=True to your benchmark_gpu call. That would solve the issue.

        2. if the benchmarking you are doing indeed introduces non-determinism, you'll need to disable
        such feature in deterministic mode or find an alternative implementation that is deterministic.
        """)


@functools.cache
def _triton_benchmarking_context() -> Callable[
    [], contextlib.AbstractContextManager[Any]
]:
    # fbtriton's compile_iq collector skips launches inside this context, so it only collects
    # the autotune winner. Only looked up when collection is enabled. The result is cached, so
    # TRITON_COMPILE_IQ_COLLECT is read once per process.
    if triton_compile_iq_collect_enabled():
        try:
            from triton.magnon.collector import benchmarking

            return benchmarking
        except ImportError as e:
            log.warning(
                "TRITON_COMPILE_IQ_COLLECT is enabled but triton.magnon.collector.benchmarking "
                "is unavailable (%s); compile_iq will also collect autotune candidates.",
                e,
            )
    return contextlib.nullcontext


def time_and_count(
    fn: Callable[Concatenate[Any, P], T],
) -> Callable[Concatenate[Any, P], T]:
    """
    Wraps `fn` to increment the appropriate dynamo counters and to run it inside the
    compile_iq benchmarking context (see `_triton_benchmarking_context`), so fbtriton's
    collector skips the candidate launches it makes. It is expected that `fn` is a method
    of `Benchmarker` or one of its subclasses; typing limitations prevent us from
    declaring this directly.

    NOTE: A new benchmarking entry point that is not wrapped with this decorator (or
    does not enter `_triton_benchmarking_context()()` itself, as
    `torch._inductor.utils.do_bench_using_profiling` does) leaks its candidate launches
    into compile_iq collection.

    NOTE: If you're tempted to add a dynamo_timed call here, this function can be
    called enough that the dynamo_timed overhead is not negligible.
    """

    @wraps(fn)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        fn_qual_name = f"{self.__class__.__name__}.{fn.__name__}"
        counters["inductor"][f"benchmarking.{fn_qual_name}"] += 1
        with _triton_benchmarking_context()():
            return fn(self, *args, **kwargs)

    return wrapper


class Benchmarker:
    """
    A device-agnostic benchmarking utility for measuring the runtime of
    inductor generated callables.
    """

    def __init__(self: Self) -> None:
        # Depth is nonzero only while timing a captured graph's replay, so
        # benchmark_gpu does not graph-capture the replay. Benchmarks nested in
        # the warmup (e.g. a callable autotuning on first launch) still take the
        # graph path. Thread-local because parallel tuning threads share the
        # benchmarker.
        self._cudagraph_benchmark_state = threading.local()

    @property
    def _in_cudagraph_benchmark(self: Self) -> bool:
        return getattr(self._cudagraph_benchmark_state, "depth", 0) > 0

    def infer_device(self, *fn_args: Any, **fn_kwargs: Any) -> torch.device:
        inferred_device: torch.device | None = None
        for arg_or_kwarg in chain(fn_args, fn_kwargs.values()):
            # Some callables take nested structures as arguments so use the
            # flattened form to find any tensors
            for arg_or_kwarg_leaf in pytree.tree_leaves(arg_or_kwarg):
                if not isinstance(arg_or_kwarg_leaf, torch.Tensor):
                    continue
                if inferred_device is None:
                    inferred_device = arg_or_kwarg_leaf.device
                elif arg_or_kwarg_leaf.device != inferred_device:
                    raise ValueError(
                        "Can't safely infer the device type of `fn` with multiple device types in `fn_args` and `fn_kwargs`!"
                    )

        if inferred_device is None:
            raise ValueError(
                "Can't safely infer the device type of `fn` with no device types"
                " in `fn_args` or `fn_kwargs`. Use a direct benchmarking method instead e.g. "
                "`Benchmarker.benchmark_cpu` or `Benchmarker.benchmark_gpu`."
            )

        return inferred_device

    @time_and_count
    def benchmark(
        self: Self,
        fn: Callable[..., Any],
        fn_args: tuple[Any, ...] | None = None,
        fn_kwargs: dict[str, Any] | None = None,
        device: str | torch.device | None = None,
        setup: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> float:
        """Benchmark `fn(*fn_args, *fn_kwargs)` and return the runtime, in milliseconds (the
        actual runtime calculation is dictated by the benchmarking implementation, but may be
        one of [mean, median, minimum, etc.]). Functions as a convenience wrapper around
        device-specific implementations, like `benchmark_cpu` and `benchmark_gpu`. Raises
        `ValueError(...)` if we can't safely infer the device type of `fn`; for example,
        if multiple device types are found in `fn_args` and `fn_kwargs`, or if no device
        types are found. To bypass device inference, provide the device to the `device`
        parameter.

        WARNING: if `fn` mutates `fn_args` or `fn_kwargs`, benchmarking may fail unexpectedly.
        For example, if `fn` clears a mutable object, subsequent invocations of `fn` during
        benchmarking will fail. In such cases, `fn` should handle cloning its arguments internally.
        If device inference is required, `Benchmarker.infer_device` can be used prior to calling
        this method without any arguments for `fn_args` and `fn_kwargs`.

        Arguments:
        - fn: The function to benchmark.
        - fn_args: The function's arguments.
        - fn_kwargs: The function's kwargs.

        Keyword Arguments:
        - device: Which device to use for benchmarking. If not provided the device will be attempted
        to be inferred from `fn_args` and `fn_kwargs`.
        - setup: Optionally, a callable to run before each call of `fn`, outside the timed
        region, e.g. to restore the inputs that `fn` mutates.
        - **kwargs: The benchmarking implementation's kwargs.

        Returns:
        - The runtime of `fn(*fn_args, **fn_kwargs)`, in milliseconds.
        """
        inferred_device: torch.device | None = None
        if device is not None:
            inferred_device = (
                torch.device(device) if isinstance(device, str) else device
            )
        else:
            if fn_args is None and fn_kwargs is None:
                raise ValueError(
                    "`fn_args` and `fn_kwargs` cannot both be None if `device` is not provided."
                )

            fn_args = fn_args or tuple()
            fn_kwargs = fn_kwargs or {}
            inferred_device = self.infer_device(*fn_args, **fn_kwargs)

        if not isinstance(inferred_device, torch.device):
            raise AssertionError(f"Expected torch.device, got {type(inferred_device)}")

        fn_args = fn_args or tuple()
        fn_kwargs = fn_kwargs or {}

        # No need to wrap if the callable takes no arguments
        if len(fn_args) == 0 and len(fn_kwargs) == 0:
            # Keep a true zero-arg callable type to satisfy type checkers.
            def _callable() -> Any:
                return fn()
        else:
            _args = fn_args
            _kwargs = fn_kwargs

            def _callable() -> Any:
                return fn(*_args, **_kwargs)

        warmup = kwargs.pop("warmup", inductor_config.inductor_default_autotune_warmup)
        rep = kwargs.pop("rep", inductor_config.inductor_default_autotune_rep)

        # Surfacing all kernels during autotuning is super noisy; filtering these out.
        with DebugMode._benchmarking_inductor():
            # First, try a registered device-specific benchmarker
            benchmark_fn: Callable[..., Any] | None = _BENCHMARK_DISPATCH.get(
                inferred_device.type
            )
            if setup is not None:
                if benchmark_fn in (None, *_SETUP_AWARE_BENCHMARKERS):
                    kwargs["setup"] = setup
                else:
                    # Other registered benchmarkers may not support setup.
                    _callable = _with_setup(setup, _callable)
            if benchmark_fn is not None:
                return benchmark_fn(self, _callable, warmup=warmup, rep=rep, **kwargs)

            # Backward-compatible default:
            # - CPU  -> CPU benchmark path
            # - else -> GPU benchmark path (legacy behavior retained for non-CPU)
            if inferred_device == torch.device("cpu"):
                return self.benchmark_cpu(_callable, warmup=warmup, rep=rep, **kwargs)
            return self.benchmark_gpu(_callable, warmup=warmup, rep=rep, **kwargs)

    @time_and_count
    def benchmark_cpu(
        self: Self,
        _callable: Callable[[], Any],
        warmup: int = 20,
        rep: int = 100,
        setup: Callable[[], Any] | None = None,
    ) -> float:
        """Benchmark the CPU callable, `_callable`, and return the median runtime,
        in milliseconds.

        Arguments:
        - _callable: The CPU callable to benchmark.

        Keyword Arguments:
        - warmup: Optionally, the duration, in milliseconds, to run `_callable`
        before benchmarking starts.
        - rep: Optionally, the duration, in milliseconds, to run `_callable`
        during benchmarking.
        - setup: Optionally, a callable to run before each run of `_callable`,
        outside the timed region.

        Returns:
        - The median runtime of `_callable`, in milliseconds.
        """

        def run_for(ms: int) -> list[float]:
            timings = []
            run_start_t = time.perf_counter()
            while True:
                if setup is not None:
                    setup()
                start_t = time.perf_counter()
                _callable()
                end_t = time.perf_counter()
                timings.append((end_t - start_t) * MILLISECONDS_PER_SECOND)
                if ((end_t - run_start_t) * MILLISECONDS_PER_SECOND) > ms:
                    break
            return timings

        run_for(warmup)
        return median(run_for(rep))

    @time_and_count
    def benchmark_gpu(self: Self, *args: Any, **kwargs: Any) -> float:
        raise NotImplementedError

    @time_and_count
    @gpu_benchmark_lock
    def benchmark_gpu_with_cuda_graph(
        self: Self,
        _callable: Callable[[], Any],
        grad_to_none: list[torch.Tensor] | None = None,
        cudagraph_unroll: int | None = None,
        **kwargs: Any,
    ) -> float:
        """Benchmark a GPU callable using CUDA graph capture and replay.

        This captures the callable into a CUDA graph and benchmarks the graph replay,
        which eliminates kernel launch overhead for fair comparison between different
        implementations.
        """

        def clear_grads() -> None:
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None

        if cudagraph_unroll is None:
            # Preserve the historical config behavior: invalid global values
            # fall back to one replay. Per-call overrides are a stricter API
            # and reject invalid values below.
            n_iters = max(1, inductor_config.autotune_cudagraph_benchmarking_iters)
        else:
            n_iters = cudagraph_unroll
            if n_iters < 1:
                raise ValueError("cudagraph_unroll must be at least 1")

        # Warmup
        torch.cuda.synchronize()
        _callable()
        torch.cuda.synchronize()

        # Side-stream warmup then capture
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            clear_grads()
            _callable()
        stream.synchronize()

        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            cuda_graph, stream=stream, capture_error_mode="thread_local"
        ):
            for _ in range(n_iters):
                clear_grads()
                _callable()

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        # grad clearing is captured in the graph, don't pass it through.
        previous_depth = getattr(self._cudagraph_benchmark_state, "depth", 0)
        self._cudagraph_benchmark_state.depth = previous_depth + 1
        try:
            result = self.benchmark_gpu(cuda_graph.replay, **kwargs)
        finally:
            self._cudagraph_benchmark_state.depth = previous_depth
        if isinstance(result, list):
            return [t / n_iters for t in result]  # type: ignore[return-value]
        return result / n_iters


# Make built-in defaults explicit via the registry
def _default_cpu_bench(self, f, *, warmup, rep, **kw):
    return self.benchmark_cpu(f, warmup=warmup, rep=rep, **kw)


def _default_cuda_bench(self, f, *, warmup, rep, **kw):
    kw.setdefault("device_type", "cuda")
    return self.benchmark_gpu(f, warmup=warmup, rep=rep, **kw)


def _default_xpu_bench(self, f, *, warmup, rep, **kw):
    kw.setdefault("device_type", "xpu")
    return self.benchmark_gpu(f, warmup=warmup, rep=rep, **kw)


register_benchmarker("cpu", _default_cpu_bench, override=True)
register_benchmarker("cuda", _default_cuda_bench, override=True)
register_benchmarker("xpu", _default_xpu_bench, override=True)
# The registered benchmarkers that pass `setup` on to benchmark_cpu/benchmark_gpu.
_SETUP_AWARE_BENCHMARKERS = (
    _default_cpu_bench,
    _default_cuda_bench,
    _default_xpu_bench,
)


# Copies and memsets count like kernels, the same as in InductorBenchmarker's timings.
_DEVICE_OP_ACTIVITY_TYPES = ("kernel", "gpu_memcpy", "gpu_memset")


def _device_ops_in_spans(
    spans: list[tuple[Any, int, int]], ops: list[tuple[Any, int, int]]
) -> list[tuple[int, int]]:
    """For each (stream, start, end) device span in `spans`, the number of device
    operations in `ops`, given the same way, that run inside it on its stream, and
    the time at least one of them runs. All times are in nanoseconds."""
    ops_by_stream: dict[Any, list[tuple[int, int]]] = {}
    for stream, start, end in sorted(ops, key=lambda op: op[1]):
        ops_by_stream.setdefault(stream, []).append((start, end))
    result: list[tuple[int, int]] = []
    for stream, span_start, span_end in spans:
        stream_ops = ops_by_stream.get(stream, [])
        first = bisect.bisect_left(stream_ops, span_start, key=lambda op: op[0])
        last = bisect.bisect_right(stream_ops, span_end, key=lambda op: op[0])
        count = busy = 0
        busy_until = span_start
        for start, end in stream_ops[first:last]:
            if end <= span_end:
                count += 1
                busy += max(0, end - max(start, busy_until))
                busy_until = max(busy_until, end)
        result.append((count, busy))
    return result


def _get_callable_device_kernel_times_us(
    kineto_events: Any, runs: int, profiler_device_type: Any
) -> list[float]:
    """Device time, in microseconds, of the device operations launched inside each
    of the `runs` _CALLABLE ranges, in time order."""
    from torch.autograd import DeviceType

    windows = sorted(
        (ev.start_ns(), ev.end_ns())
        for ev in kineto_events
        if ev.name() == _CALLABLE_PROFILE_EVENT_NAME
        and ev.device_type() == DeviceType.CPU
    )
    if len(windows) != runs:
        raise RuntimeError(
            f"Expected {runs} {_CALLABLE_PROFILE_EVENT_NAME} profiling events. "
            f"Found {len(windows)} events."
        )

    # Ops and the runtime calls they make number their correlation IDs separately,
    # so each kind maps to the index of the _CALLABLE range whose time window
    # holds the event, on any thread (autograd runs backward ops on worker
    # threads). A device operation links to the op that launched it, or else to
    # its runtime call.
    window_starts = [start for start, _ in windows]
    op_runs: dict[int, int] = {}
    runtime_runs: dict[int, int] = {}
    for ev in kineto_events:
        if ev.device_type() != DeviceType.CPU:
            continue
        run_index = bisect.bisect_right(window_starts, ev.start_ns()) - 1
        if run_index < 0 or ev.end_ns() > windows[run_index][1]:
            continue
        if ev.activity_type() in ("cpu_op", "user_annotation"):
            op_runs.setdefault(ev.correlation_id(), run_index)
        else:
            runtime_runs.setdefault(ev.correlation_id(), run_index)

    device_times_us = [0.0] * runs
    for ev in kineto_events:
        if (
            ev.device_type() != profiler_device_type
            or ev.activity_type() == "gpu_user_annotation"
            or ev.name() == "Context Sync"
        ):
            continue
        linked = ev.linked_correlation_id()
        if linked:
            run_index = op_runs.get(linked)
        else:
            run_index = runtime_runs.get(ev.correlation_id())
        if run_index is not None:
            device_times_us[run_index] += (ev.end_ns() - ev.start_ns()) / 1000.0

    return device_times_us


class TritonBenchmarker(Benchmarker):
    @cached_property
    def triton_do_bench(self: Self) -> Callable[..., Any]:
        """Lazily import Triton's `do_bench`."""
        try:
            from triton.testing import do_bench
        except ImportError as e:
            raise NotImplementedError("requires Triton") from e
        return do_bench

    @may_distort_benchmarking_result
    @time_and_count
    @gpu_benchmark_lock
    # pyrefly: ignore [bad-override]
    def benchmark_gpu(
        self: Self,
        _callable: Callable[[], Any],
        is_vetted_benchmarking: bool = False,
        setup: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> float:
        """Benchmark the GPU callable, `_callable`, and return the runtime, in milliseconds.

        Arguments:
        - _callable: The GPU callable to benchmark.

        Keyword Arguments:
        - setup: Optionally, a callable to run before each run of `_callable`. Triton's
        `do_bench` has no hook for it, so it is timed with `_callable`.
        - quantiles: Optionally, a tuple of floats denoting the requested quantiles.
        - return_mode: Optionally, the requested return mode. Currently, Triton's
        `do_bench` supports min, max, mean, and median return modes.
        - **kwargs: Additional kwargs passed to Triton's `do_bench`.

        Returns:
        - The runtime of `callable`, in milliseconds. If `kwargs["quantiles"]` is specified,
        this is the first requested quantile. Else, if `kwargs["return_mode"]` is specified,
        this is the requested return mode. Otherwise, this is the median.
        An explicit `quantiles=None` is treated the same as omitting `quantiles`.
        """
        if not is_vetted_benchmarking:
            may_ban_benchmarking()

        if setup is not None:
            _callable = _with_setup(setup, _callable)
        do_bench_params = inspect.signature(self.triton_do_bench).parameters
        for kwarg in list(kwargs.keys()):
            if kwarg not in do_bench_params:
                del kwargs[kwarg]
        # An explicit quantiles=None is the same as omitting quantiles:
        # Triton's do_bench would otherwise fall back to its own
        # return_mode default ("mean"), while this wrapper's documented
        # default is the median, and quantiles=None with
        # return_mode="all" would return only the first sample.
        if kwargs.get("quantiles") is None:
            kwargs.pop("quantiles", None)
        try:
            if "quantiles" in kwargs:
                result = self.triton_do_bench(_callable, **kwargs)
                # Triton returns a scalar float for a single quantile and a
                # list otherwise, so only index into a list result.
                return result[0] if isinstance(result, list) else result
            elif "return_mode" in kwargs:
                return self.triton_do_bench(_callable, **kwargs)
            return self.triton_do_bench(_callable, **kwargs, return_mode="median")
        except Exception as e:
            # ErrorInvalidConfiguration
            # Return inf to skip this config during autotuning
            error_str = str(e).lower()
            if "invalid configuration" in error_str:
                logger.warning(
                    "Skipping benchmark due to invalid configuration error: %s",
                    error_str,
                )
                return float("inf")
            raise


# Infinity Cache (MALL) bytes by gfx target, used when HSA cannot be queried or
# reports no cache beyond L2.
# RDNA sizes are for the largest SKU of each target. Unlisted targets get 0 (L2 only).
_ROCM_MALL_SIZE_FALLBACK = {
    "gfx906": 0,  # MI50/MI60
    "gfx908": 0,  # MI100
    "gfx90a": 0,  # MI200
    "gfx942": 256 * 1024 * 1024,  # MI300X
    "gfx950": 256 * 1024 * 1024,  # MI350X
    "gfx1250": 192 * 1024 * 1024,  # GL2, the MALL equivalent
    "gfx1030": 128 * 1024 * 1024,  # RX 6800/6900
    "gfx1031": 96 * 1024 * 1024,  # RX 6700
    "gfx1032": 32 * 1024 * 1024,  # RX 6600
    "gfx1100": 96 * 1024 * 1024,  # RX 7900
    "gfx1101": 64 * 1024 * 1024,  # RX 7800/7700
    "gfx1102": 32 * 1024 * 1024,  # RX 7600
    "gfx1151": 32 * 1024 * 1024,  # Ryzen AI Max (Strix Halo)
    "gfx1200": 32 * 1024 * 1024,  # RX 9060
    "gfx1201": 64 * 1024 * 1024,  # RX 9070, Radeon AI PRO R9700
}


def _hsa_cache_beyond_l2(uuid: bytes) -> int | None:
    """Bytes of the outermost cache beyond L2 that HSA reports for the GPU agent
    whose UUID is `uuid`. 0 if HSA reports an L2 but no L3/L4. None if HSA is not
    loaded or fails, reports no L2 (no cache topology), or no agent or more than
    one agent has this UUID.

    torch's ROCm device properties do not include the Infinity Cache, but HSA's
    HSA_AGENT_INFO_CACHE_SIZE lists every cache level (L1, L2, L3, L4).
    TODO: read it from the device properties once torch exposes the last-level
    cache size there.
    """
    import ctypes
    import os

    hsa_agent_info_device, hsa_agent_info_cache_size = 17, 18
    hsa_amd_agent_info_uuid, hsa_device_type_gpu = 0xA011, 1
    if len(uuid) != 16 or uuid == b"0" * 16:
        return None
    try:
        # Use the HSA runtime HIP already loaded; never load a second copy.
        hsa = ctypes.CDLL("libhsa-runtime64.so.1", mode=os.RTLD_NOLOAD)
    except (OSError, AttributeError):  # not loaded, or no RTLD_NOLOAD
        return None
    if hsa.hsa_init() != 0:
        return None
    found: list[int] = []

    # hsa_agent_t is a struct holding one uint64, passed by value like a uint64.
    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
    def visit(agent: int, _: Any) -> int:
        handle = ctypes.c_uint64(agent)
        dev_type = ctypes.c_uint32()
        name = ctypes.create_string_buffer(21)
        if (
            hsa.hsa_agent_get_info(
                handle, hsa_agent_info_device, ctypes.byref(dev_type)
            )
            or dev_type.value != hsa_device_type_gpu
            or hsa.hsa_agent_get_info(handle, hsa_amd_agent_info_uuid, name)
            or name.raw[:20] != b"GPU-" + uuid
        ):
            return 0
        sizes = (ctypes.c_uint32 * 4)()
        if hsa.hsa_agent_get_info(handle, hsa_agent_info_cache_size, sizes) == 0:
            # No L2 means the cache topology was not reported; use the fallback.
            found.append((sizes[3] or sizes[2]) if sizes[1] else -1)
        return 0

    try:
        status = hsa.hsa_iterate_agents(visit, None)
    finally:
        hsa.hsa_shut_down()
    if status != 0 or len(found) != 1 or found[0] < 0:
        return None
    return found[0]


def _is_rocm_device(device_type: str | torch.device | None) -> bool:
    return bool(torch.version.hip) and _normalize_gpu_device_type(device_type) == "cuda"


@functools.cache
def _rocm_mall_size(device: int) -> int:
    """Infinity Cache (MALL) bytes of ROCm device `device`: queried from HSA, else
    (including when HSA reports none) looked up by gfx target, else 0."""
    props = torch.cuda.get_device_properties(device)
    try:
        # torch's stub types uuid as str, but on ROCm it is a _CUuuid with .bytes
        size = _hsa_cache_beyond_l2(bytes(getattr(props.uuid, "bytes", b"")))
    except Exception:
        log.debug("HSA cache-size query failed", exc_info=True)
        size = None
    if size:
        return size
    arch = get_interface_for_device("cuda").get_compute_capability(device)
    return _ROCM_MALL_SIZE_FALLBACK.get(str(arch).removesuffix("-strict"), 0)


@functools.cache
def _rocm_read_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _read(in_ptr, out_ptr, n, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
        pid = tl.program_id(0)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            acc += tl.load(in_ptr + offs, mask=offs < n, other=0.0)
        tl.store(out_ptr + pid, tl.sum(acc))

    return _read


def _rocm_read_flush(buffer: torch.Tensor, passes: int) -> Callable[[], None]:
    """Return a flush that reads all of `buffer` `passes` times with plain loads.

    ATen's vectorized loads are nontemporal on gfx942 (MI300), so they do not
    allocate in the Infinity Cache and a buffer.sum() flush evicts nothing there.
    Triton's default loads do allocate.
    """
    kernel = _rocm_read_kernel()
    props = torch.cuda.get_device_properties(buffer.device)
    grid = (props.multi_processor_count * 8,)
    partials = torch.empty(grid, dtype=torch.float32, device=buffer.device)
    n = buffer.numel()

    def flush() -> None:
        for _ in range(passes):
            kernel[grid](buffer, partials, n, BLOCK=2048, num_warps=8)

    return flush


class InductorBenchmarker(TritonBenchmarker):  # noqa: docstring_linter
    @cached_property
    def L2_cache_size(self: Self) -> int:
        """Get the L2 cache size, in bytes, of the current device."""
        return self.get_device_cache_size()

    def get_device_cache_size(
        self: Self, device_type: str | torch.device | None = None
    ) -> int:
        """Get the L2/global cache size, in bytes, of the current device."""
        if "L2_cache_size" in self.__dict__:
            return self.__dict__["L2_cache_size"]

        device_type = _normalize_gpu_device_type(device_type)
        device_interface = get_interface_for_device(device_type)
        device = device_interface.current_device()
        props = device_interface.get_device_properties(device)
        for attr in ("L2_cache_size", "last_level_cache_size"):
            cache_size = getattr(props, attr, None)
            if cache_size:
                return cache_size
        return 256 * 1024 * 1024

    def get_flush_size(
        self: Self, device_type: str | torch.device | None = None
    ) -> int:
        """Bytes to flush between timed runs so each starts with cold caches.

        On ROCm, L2_cache_size is the per-XCD L2 (4 MB on MI300X/MI350X) and the
        Infinity Cache (MALL) behind it is not in torch's device properties, so add
        it. Flushing only the L2 leaves operands warm in the MALL, which misranks
        autotune choices.
        """
        cache_size = self.get_device_cache_size(device_type)
        if not _is_rocm_device(device_type):
            return cache_size
        return cache_size + _rocm_mall_size(torch.cuda.current_device())

    def get_cache_flush(
        self: Self,
        memory_warmup_iters: int,
        *,
        device_type: str | torch.device | None = None,
    ) -> tuple[Callable[[], Any], int]:
        """Get a callable that flushes the device caches before a timed run, and
        `memory_warmup_iters` adjusted to the cost of that flush. Allocates the flush
        buffer, which the callable owns, and on ROCm with Triton compiles and runs
        the read flush once."""
        device_type = _normalize_gpu_device_type(device_type)
        read_flush = _is_rocm_device(device_type) and has_triton()
        # Only the read flush covers the Infinity Cache; zero_() flushes just the L2.
        buffer_size_bytes = (
            self.get_flush_size(device_type)
            if read_flush
            else self.get_device_cache_size(device_type)
        )
        # On XPU, zeroing a last-level-cache-sized buffer can finish before the
        # host has launched `_callable`, leaking launch latency into the event
        # timing. A larger flush buffer keeps the device busy longer.
        # See https://github.com/pytorch/pytorch/issues/189144
        if device_type == "xpu":
            buffer_size_bytes = max(buffer_size_bytes, 64 * 1024 * 1024)
        # see https://github.com/triton-lang/triton/pull/840 for why `dtype=torch.int`
        # (CUDA). On ROCm, flush by reading the buffer instead: zero_() leaves it
        # dirty in the L2 / Infinity Cache and the timed call then pays the
        # write-back. Read it with a Triton kernel, since ATen's loads skip the
        # Infinity Cache on MI300 (see _rocm_read_flush). Read it twice: one pass
        # does not evict operands the callable has just reused from the Infinity
        # Cache. Without Triton, fall back to zero_().
        buffer = torch.empty(
            buffer_size_bytes // 4,
            dtype=torch.float32 if read_flush else torch.int,
            device=device_type,
        )
        buffer.zero_()
        flush: Callable[[], Any]
        if read_flush:
            passes = 2
            try:
                flush = _rocm_read_flush(buffer, passes)
                # compile and launch once, so a Triton failure falls back here
                flush()
            except Exception:
                log.warning(
                    "Triton read flush failed; falling back to zero_()", exc_info=True
                )
                flush = buffer.zero_
            else:
                # each flush is two buffer passes; run about as many passes in the
                # warmup as the zero_() flush did
                memory_warmup_iters = -(-memory_warmup_iters // passes)
        else:
            flush = buffer.zero_
        return flush, memory_warmup_iters

    def _pre_start_sleep_ms(
        self: Self, device_type: str | torch.device | None, estimated_ms: float
    ) -> float:
        """See config.benchmark_pre_start_sleep_us; CUDA only (untested on ROCm)."""
        sleep_us = inductor_config.benchmark_pre_start_sleep_us
        if (
            sleep_us <= 0
            or not (inductor_config.max_autotune or inductor_config.max_autotune_gemm)
            or _normalize_gpu_device_type(device_type) != "cuda"
            or _is_rocm_device(device_type)
        ):
            return 0.0
        return max(sleep_us / 1000.0, estimated_ms)

    def _pre_start_sleep(self: Self, sleep_ms: float) -> None:
        if sleep_ms > 0:
            # The device's peak clock keeps the sleep from running short; fbcode's
            # max_clock_rate is fixed at the A100 peak.
            khz = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).clock_rate
            torch.cuda._sleep(int(sleep_ms * khz))

    def get_event_pairs(
        self: Self, iters: int, device_type: str | torch.device | None = None
    ) -> list[tuple[Any, Any]]:
        """Get `iters` pairs of device events."""
        device_interface = get_interface_for_device(
            _normalize_gpu_device_type(device_type)
        )
        return [
            (
                device_interface.Event(enable_timing=True),
                device_interface.Event(enable_timing=True),
            )
            for _ in range(iters)
        ]

    def get_event_pairs_min_timing(
        self: Self, event_pairs: list[tuple[Any, Any]]
    ) -> float:
        """Get the minimum timing, in milliseconds, for a group of event pairs."""
        timings = [start.elapsed_time(end) for start, end in event_pairs]
        if not (torch._utils.IS_WINDOWS and torch.version.hip):
            return min(timings)
        # HIP event timers on Windows can report non-positive elapsed times;
        # drop them so a bogus sample cannot win an autotune ranking.
        return min((t for t in timings if t > 0), default=float("inf"))

    @may_distort_benchmarking_result
    @time_and_count
    @gpu_benchmark_lock
    def benchmark_gpu(  # type: ignore[override]
        self: Self,
        _callable: Callable[[], Any],
        estimation_iters: int = 5,
        memory_warmup_iters: int = 100,
        benchmark_iters: int = 100,
        max_benchmark_duration: int = 25,
        return_mode: str = "min",
        grad_to_none: list[torch.Tensor] | None = None,
        is_vetted_benchmarking: bool = False,
        device_type: str | torch.device | None = None,
        setup: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> float | list[float]:
        """Benchmark a GPU callable using a custom benchmarking implementation.

        Arguments:
        - _callable: The callable to benchmark.

        Keyword Arguments:
        - estimation_iters: Optionally, the number of iterations to run `_callable`
        during runtime estimation.
        - memory_warmup_iters: Optionally, the number of iterations to flush the L2
        cache before starting benchmarking. On ROCm with Triton each flush reads
        the buffer twice, so half as many (rounded up) flushes run.
        - benchmark_iters: Optionally, the number of iterations to run `_callable`
        during the benchmarking.
        - max_benchmark_duration: Optionally, the maximum duration of the benchmarking,
        in milliseconds. An estimated duration is calculated based on the values
        of `memory_warmup_iters` and `benchmark_iters`, along with the estimated
        runtime of `_callable` and various other factors, and we then shrink
        `benchmark_iters` to fit in the allotted maximum duration.
        - return_mode: Return mode for benchmark results. Options are "min" (default),
        "all" (returns all measurements).
        - grad_to_none: Optionally, a list of tensors whose gradients should be cleared
        before each benchmark iteration.
        - is_vetted_benchmarking: in deterministic mode, we only allow
        benchmarking in vetted cases.
        - setup: Optionally, a callable to run before each run of `_callable`,
        before the cache flush and outside the timed region. With CUDA graph
        benchmarking it is captured and timed with `_callable`.
        - **kwargs: Additional kwargs that may be passed to the fallback.

        Returns:
        - If return_mode="min": The minimum runtime of `_callable`, in milliseconds.
        - If return_mode="all": List of all runtime measurements, in milliseconds.
        """

        if not is_vetted_benchmarking:
            may_ban_benchmarking()

        device_type = _normalize_gpu_device_type(device_type)
        device_interface = get_interface_for_device(device_type)

        if (
            device_type == "cuda"
            and inductor_config.autotune_cudagraph_benchmarking
            and inductor_config.max_autotune
            and not self._in_cudagraph_benchmark
        ):
            try:
                return self.benchmark_gpu_with_cuda_graph(
                    _with_setup(setup, _callable) if setup else _callable,
                    estimation_iters=estimation_iters,
                    memory_warmup_iters=memory_warmup_iters,
                    benchmark_iters=benchmark_iters,
                    max_benchmark_duration=max_benchmark_duration,
                    return_mode=return_mode,
                    grad_to_none=grad_to_none,
                    device_type=device_type,
                )
            except RuntimeError:
                logger.warning(
                    "CUDA graph capture failed during benchmarking, "
                    "falling back to eager benchmarking",
                    exc_info=True,
                )

        # we don't want any outside errors propagating into benchmarking
        device_interface.synchronize()

        # warmup `_callable` (and catches any failures in the process)
        if setup is not None:
            setup()
        _callable()
        device_interface.synchronize()

        flush, memory_warmup_iters = self.get_cache_flush(
            memory_warmup_iters, device_type=device_type
        )

        # estimate the runtime of `_callable`
        estimation_sleep_ms = self._pre_start_sleep_ms(device_type, 0.0)
        event_pairs = self.get_event_pairs(estimation_iters, device_type=device_type)
        for start_event, end_event in event_pairs:
            # Clear gradients before timing (matches triton.testing.do_bench)
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            if setup is not None:
                setup()
            flush()
            self._pre_start_sleep(estimation_sleep_ms)
            start_event.record()
            _callable()
            end_event.record()
        device_interface.synchronize()
        estimated_timing = self.get_event_pairs_min_timing(event_pairs)

        # adjust `benchmark_iters` to fit in the maximum benchmarking duration
        benchmark_sleep_ms = self._pre_start_sleep_ms(device_type, estimated_timing)
        if 0 < estimated_timing + benchmark_sleep_ms < float("inf"):
            benchmark_iters = max(
                min(
                    benchmark_iters,
                    int(
                        max_benchmark_duration
                        // (estimated_timing + benchmark_sleep_ms)
                    ),
                ),
                1,
            )
        # stretched runs drop the estimation samples, so keep at least as many
        if benchmark_sleep_ms > estimation_sleep_ms:
            benchmark_iters = max(benchmark_iters, estimation_iters)

        # do the memory warmup
        for _ in range(memory_warmup_iters):
            flush()

        # benchmark `_callable`
        event_pairs = self.get_event_pairs(benchmark_iters, device_type=device_type)
        for start_event, end_event in event_pairs:
            # Clear gradients before timing (matches triton.testing.do_bench)
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            if setup is not None:
                setup()
            flush()
            self._pre_start_sleep(benchmark_sleep_ms)
            start_event.record()
            _callable()
            end_event.record()
        device_interface.synchronize()

        # explicitly delete the flush and its buffer, sometimes helps memory
        # footprint metrics in OSS Inductor performance benchmarks
        del flush

        # Return based on the requested mode
        if return_mode == "all":
            # Get all timings from event pairs
            all_timings = [
                start_event.elapsed_time(end_event)
                for start_event, end_event in event_pairs
            ]
            return all_timings
        elif return_mode == "min":
            benchmarked_timing = self.get_event_pairs_min_timing(event_pairs)
            # Estimation samples ran without the stretched sleep, so they can't compete.
            if benchmark_sleep_ms > estimation_sleep_ms:
                return benchmarked_timing
            # return the minimum of `estimated_timing` and `benchmarked_timing`,
            # we just want the minimum timing overall so we might as well check both
            return min(estimated_timing, benchmarked_timing)
        else:
            raise ValueError(
                f"Unsupported return_mode: {return_mode}. Use 'min' or 'all'."
            )


class TorchProfilerBenchmarker(InductorBenchmarker):  # noqa: docstring_linter
    """Benchmarker that uses torch.profiler for GPU kernel benchmarking."""

    @may_distort_benchmarking_result
    @time_and_count
    @gpu_benchmark_lock
    def benchmark_gpu(  # type: ignore[override]
        self: Self,
        _callable: Callable[[], Any],
        *,
        estimation_iters: int = 5,
        memory_warmup_iters: int = 10,
        benchmark_iters: int = 100,
        max_benchmark_duration: int = 25,
        return_mode: str = "median",
        grad_to_none: list[torch.Tensor] | None = None,
        is_vetted_benchmarking: bool = False,
        device_type: str | torch.device | None = None,
        setup: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> float | list[float]:
        """Benchmark a GPU callable using torch.profiler.

        Arguments:
        - _callable: The callable to benchmark.

        Keyword Arguments:
        - estimation_iters: Optionally, the number of profiled iterations used to
        estimate the runtime of `_callable` for dynamic adjustment of
        `benchmark_iters`, and to find whether a call of it runs several device
        operations on one stream. These iterations also serve as warmup for the
        callable.
        - memory_warmup_iters: Optionally, the number of cache flushes to run after
        estimation to bring the cache into a steady state before the profiled
        benchmark phase. On ROCm with Triton each flush reads the buffer twice,
        so half as many (rounded up) flushes run.
        - benchmark_iters: Optionally, the maximum number of iterations of
        `_callable` in the profiled benchmark phase.
        - max_benchmark_duration: Optionally, the budget, in milliseconds, for the
        device time of `_callable` summed over the profiled benchmark phase;
        `benchmark_iters` is reduced to fit it.
        - return_mode: Return mode for benchmark results. Options are "median"
        (default), "mean", "min", "max", or "all" (returns the per-iteration
        device times).
        - grad_to_none: Optionally, a list of tensors whose gradients should be cleared
        before each benchmark iteration.
        - is_vetted_benchmarking: in deterministic mode, we only allow
        benchmarking in vetted cases.
        - setup: Optionally, a callable to run before each run of `_callable`,
        before the cache flush and outside the profiled range.
        - **kwargs: Ignored, including the `warmup` and `rep` that
        `Benchmarker.benchmark` passes.

        Returns:
        - The device time of `_callable`, in milliseconds: on each stream, the busy
        time of the device operations that run inside the device-side span of its
        profiled range (a span without device operations counts its full duration),
        summed over streams and reduced according to return_mode. Device work that
        runs outside the spans, such as backward kernels from autograd's worker
        threads, is not counted. If no span has device time (for example, when every
        device operation comes from another thread), a run's time is instead the
        summed duration of the device operations launched inside its range from any
        thread. Iterations without device time are left out; return_mode="all"
        returns the list of the other iterations' times.
        """
        reducers: dict[str, Callable[[list[float]], float | list[float]]] = {
            "median": median,
            "mean": fmean,
            "min": min,
            "max": max,
            "all": list,
        }
        if return_mode not in reducers:
            raise ValueError(
                f"Unsupported return_mode: {return_mode}. "
                "Use 'median', 'mean', 'min', 'max', or 'all'."
            )
        if not is_vetted_benchmarking:
            may_ban_benchmarking()

        device_type = _normalize_gpu_device_type(device_type)
        device_interface = get_interface_for_device(device_type)

        # we don't want any outside errors propagating into benchmarking
        device_interface.synchronize()

        # warmup `_callable` (and catches any failures in the process)
        if setup is not None:
            setup()
        _callable()
        device_interface.synchronize()

        flush, warmup_iters = self.get_cache_flush(
            memory_warmup_iters, device_type=device_type
        )

        # Use both CPU and device activities, otherwise record_function
        # will not record the region.
        device_type_upper = device_type.upper()
        profile_activity = getattr(torch.profiler.ProfilerActivity, device_type_upper)
        from torch.autograd import DeviceType as _DeviceType

        profiler_device_type = getattr(_DeviceType, device_type_upper)

        def profile_runs(
            flush: Callable[[], Any], runs: int, isolate: bool
        ) -> tuple[list[float], int]:
            """Device time of each of `runs` profiled runs of `_callable`, in
            microseconds, and the most device operations in one device _CALLABLE
            range. A run takes, per range, the time at least one of its device
            operations runs, which leaves out idle time between their launches, or
            the range's own duration when it holds none."""
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, profile_activity],
                record_shapes=False,
            ) as prof:
                for _ in range(runs):
                    if grad_to_none is not None:
                        for x in grad_to_none:
                            x.grad = None
                    if setup is not None:
                        setup()
                    flush()
                    if isolate:
                        # Start on an idle device: otherwise the callable's kernels
                        # queue up behind the flush, and while per-dispatch
                        # timestamps are collected, a kernel with another queued
                        # behind it runs longer (about 1-3 us on gfx942).
                        device_interface.synchronize()

                    with torch.profiler.record_function(_CALLABLE_PROFILE_EVENT_NAME):
                        _callable()
                    # For the same reason, nothing may be queued behind the
                    # callable's last kernel, which matters most for tiny kernels.
                    device_interface.synchronize()

            # Extract _CALLABLE GPU time directly from raw kineto events.
            # This avoids prof.key_averages() which triggers expensive lazy
            # processing: _parse_kineto_results (wrapping every raw event in
            # a Python FunctionEvent), _build_tree, and grouping/aggregation.
            # A callable on several streams has a span per stream, all keyed by the
            # correlation ID of its CPU _CALLABLE range, and their times add up.
            events = prof.profiler.kineto_results.events()
            keys: list[int] = []
            spans: list[tuple[Any, int, int]] = []
            ops: list[tuple[Any, int, int]] = []
            for ev in events:
                if ev.device_type() != profiler_device_type:
                    continue
                stream = (ev.device_index(), ev.device_resource_id())
                if ev.name() == _CALLABLE_PROFILE_EVENT_NAME:
                    keys.append(ev.linked_correlation_id() or ev.correlation_id())
                    spans.append((stream, ev.start_ns(), ev.end_ns()))
                elif ev.activity_type() in _DEVICE_OP_ACTIVITY_TYPES:
                    ops.append((stream, ev.start_ns(), ev.end_ns()))
            ops_in_spans = _device_ops_in_spans(spans, ops)
            times_us: dict[int, float] = {}
            for key, (_, start, end), (count, busy) in zip(keys, spans, ops_in_spans):
                duration_ns = busy if count else end - start
                times_us[key] = times_us.get(key, 0.0) + duration_ns / 1000.0

            if not any(t > 0 for t in times_us.values()):
                kernel_times_us = _get_callable_device_kernel_times_us(
                    events, runs, profiler_device_type
                )
                return kernel_times_us, 0
            most_ops = max((count for count, _ in ops_in_spans), default=0)
            return list(times_us.values()), most_ops

        # Estimation phase, profiled like the benchmark phase; it also serves as
        # warmup. The fastest run sizes the benchmark phase.
        estimated_us, most_ops = profile_runs(flush, estimation_iters, isolate=False)
        estimated_ms = min((t for t in estimated_us if t > 0), default=0.0) / 1000.0
        if estimated_ms > 0:
            benchmark_iters = max(
                min(benchmark_iters, int(max_benchmark_duration / estimated_ms)), 1
            )

        # Light memory warmup: flush the cache into a steady state before
        # the profiled run. No callable; estimation already warmed it.
        for _ in range(warmup_iters):
            flush()

        times_us, _ = profile_runs(flush, benchmark_iters, isolate=most_ops > 1)

        # TODO: Revisit incorporating launch overhead effects.
        times_ms = [t / 1000.0 for t in times_us if t > 0]
        if not times_ms:
            raise AssertionError(
                f"TorchProfilerBenchmarker: '_CALLABLE' {device_type_upper} event not found in "
                "raw kineto results, and no correlated device events were found."
            )

        # explicitly delete the flush and its buffer, sometimes helps memory
        # footprint metrics in OSS Inductor performance benchmarks
        del flush

        return reducers[return_mode](times_ms)


def _make_default_benchmarker() -> Benchmarker:
    if inductor_config.use_torch_profiler_benchmarker:
        return TorchProfilerBenchmarker()
    if inductor_config.use_experimental_benchmarker:
        return InductorBenchmarker()
    return TritonBenchmarker()


benchmarker = _make_default_benchmarker()
