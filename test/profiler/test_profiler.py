# Owner(s): ["oncall: profiler"]
# ruff: noqa: F841

import collections
import copy
import gc
import gzip
import json
import mmap
import os
import pickle
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import warnings
from decimal import Decimal
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch


# Suppress libkineto USDT profiler_start/profiler_stop logs in this verbose
# profiler test file. USDT is the highest libkineto log type, so use one level
# above it.
os.environ.setdefault("KINETO_LOG_LEVEL", "6")

import torch
import torch.nn as nn
import torch.optim
import torch.utils.data
from torch._C._profiler import _ExperimentalConfig, _ExtraFields_PyCall
from torch._inductor.utils import is_big_gpu
from torch._utils import try_import
from torch.autograd.profiler import KinetoStepTracker, profile as _profile
from torch.autograd.profiler_legacy import profile as _profile_legacy
from torch.profiler import (
    _utils,
    CuspyConfig,
    DeviceType,
    kineto_available,
    PerformanceMetricsConfig,
    profile,
    ProfilerAction,
    ProfilerActivity,
    ProfilerActivityConfig,
    record_function,
    supported_activities,
)
from torch.profiler.profiler import _get_profiler_extensions
from torch.testing._internal.common_cuda import TEST_MULTIGPU
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_ARM64,
    IS_JETSON,
    IS_LINUX,
    IS_WINDOWS,
    IS_X86,
    parametrize,
    run_tests,
    serialTest,
    set_warn_always_context,
    skipIfCppFakeTensor,
    skipIfRocm,
    skipIfTorchDynamo,
    TemporaryFileName,
    TEST_WITH_CROSSREF,
    TEST_WITH_ROCM,
    TEST_WITH_SLOW,
    TEST_XPU,
    TestCase,
    xfailIfNoAcceleratorTriton,
)


if TYPE_CHECKING:
    from torch.autograd.profiler_util import FunctionEvent


def get_profiler_activities(device_type):
    activities = [ProfilerActivity.CPU]
    if device_type not in ("cpu", "meta"):
        device_activity = getattr(ProfilerActivity, device_type.upper(), None)
        if device_activity and device_activity in supported_activities():
            activities.append(device_activity)
    return activities


# The Python tracer records every live thread, and an idle tqdm monitor thread
# shows up with tid -1. Turn it off; that is safe in unit tests.
try:
    import tqdm

    tqdm.tqdm.monitor_interval = 0
except ImportError:
    pass

try:
    import psutil

    HAS_PSUTIL = True
except ModuleNotFoundError:
    HAS_PSUTIL = False
    psutil = None


@unittest.skipIf(not HAS_PSUTIL, "Requires psutil to run")
@unittest.skipIf(IS_WINDOWS, "Test is flaky on Windows")
class TestProfilerCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def payload(self, device="cpu", tensor_size=10):
        x = torch.randn(tensor_size, tensor_size).to(device)
        y = torch.randn(tensor_size, tensor_size).to(device)
        z = torch.mm(x, y)
        z = z + y

    def _check_stats(self, profiler_stats):
        self.assertGreater(profiler_stats.profiling_window_duration_sec, 0)
        self.assertGreater(profiler_stats.number_of_events, 0)
        self.assertGreater(profiler_stats.profiler_prepare_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_enable_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_disable_call_duration_us, 0)
        self.assertGreater(profiler_stats.parse_kineto_call_duration_us, 0)
        self.assertGreater(
            profiler_stats.function_events_build_tree_call_duration_us, 0
        )

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/78457")
    def test_mem_leak(self):
        """Checks that there's no memory leak when using profiler with CUDA"""
        t = torch.rand(1, 1).cuda()
        p = psutil.Process()
        last_rss = collections.deque(maxlen=5)
        for _ in range(10):
            with _profile(use_device="cuda"):
                for _ in range(1024):
                    t = torch.mm(t, t)

            gc.collect()
            torch.cuda.empty_cache()
            last_rss.append(p.memory_info().rss)

        # with CUDA events leaking the increase in memory was ~7 MB between
        # profiler invocations above
        is_increasing = all(
            last_rss[idx] > last_rss[idx - 1] for idx in range(1, len(last_rss))
        )
        max_diff = -1
        for idx in range(1, len(last_rss)):
            max_diff = max(max_diff, last_rss[idx] - last_rss[idx - 1])
        self.assertTrue(
            not (is_increasing and max_diff > 100 * 1024),
            msg=lambda msg: f"{msg}\nmemory usage is increasing, {str(last_rss)}",
        )

    def test_custom_module_input_op_ids(self):
        class MyFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x

            @staticmethod
            def backward(ctx, gO):
                (x,) = ctx.saved_tensors
                return x

        def custom_layer(input_ten):
            return MyFunc.apply(input_ten)

        # Only testing that emit_nvtx runs when
        # record_shapes option is enabled.
        with torch.autograd.profiler.emit_nvtx(record_shapes=True) as prof:
            x = torch.randn(10, 10, requires_grad=True)
            y = torch.randn(10, 10, requires_grad=True)
            z = x + y
            s = custom_layer(z)
            q = s.sum()
            q.backward()

    def test_cudagraph_profiling_workaround(self):
        import subprocess

        # repro taken from #75504
        # Launch in a separate process to catch hanging/illegal memory errors
        # and to make sure CUPTI isn't already initialized.
        p = subprocess.check_call(
            [
                sys.executable,
                "-c",
                """
import os
import torch
from torch.profiler import DeviceType, ProfilerActivity, profile

def add_one(in_: torch.Tensor):
    return in_ + 1

sample_arg = torch.zeros(10, device="cuda").requires_grad_(True)

# add this before cuda graphs are created
torch.profiler._utils._init_for_cuda_graphs()

add_one_graphed = torch.cuda.graphs.make_graphed_callables(add_one, sample_args=(sample_arg,))
zeros = torch.zeros(10, device="cuda")
out = add_one_graphed(zeros)
if out[0] != 1:
    raise AssertionError(f"Expected out[0] == 1, got {out[0]}")

with profile(activities=[ProfilerActivity.CPU]):
    add_one_graphed(zeros)

with profile(activities=[ProfilerActivity.CUDA]) as prof:
    add_one_graphed(zeros)
    torch.cuda.synchronize()
if not any(e.device_type == DeviceType.CUDA for e in prof.events()):
    raise AssertionError("Expected device events from the graphed callable")
""",
            ],
            text=True,
            timeout=60,
        )

        # ^ this will throw an exception if the script fails.

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @unittest.skipIf(not TEST_MULTIGPU, "Multiple GPUs needed")
    def test_kineto_multigpu(self):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for gpu_id in [0, 1]:
                x = torch.randn(10, 10).cuda(gpu_id)
                y = torch.randn(10, 10).cuda(gpu_id)
                z = x.matmul(y)
                torch.cuda.synchronize(gpu_id)

        is_rocm = torch.version.hip is not None
        # on ROCm, Gemm shader is hipblaslt Shader, so we use UserArgs_MT to match.
        gemm_string = "userargs_mt" if is_rocm else "gemm"
        device_string = "hip" if is_rocm else "cuda"

        device_indices = set()
        found_cuda = False
        for evt in prof.events():
            if gemm_string in evt.name.lower() and evt.device_type == DeviceType.CUDA:
                device_indices.add(evt.device_index)
            if device_string in evt.name.lower() and evt.device_type == DeviceType.CPU:
                found_cuda = True

        if is_rocm:
            # Note: On ROCm, device_indices (Node IDs) may start from values other than 0 (e.g. {2, 3})
            # because systems can contain additional (non-GPU) devices detected by the kernel,
            # resulting in offset indexing. Therefore, we validate the count of unique devices,
            # not their specific indices.
            self.assertEqual(len(device_indices), 2)
        else:
            # CUDA correctly reports logical device indices
            self.assertEqual(device_indices, {0, 1})

        self.assertTrue(found_cuda)
        self._check_stats(prof._stats())

    @unittest.skipIf(
        IS_JETSON, "Jetson has a guard against OOM since host and gpu memory are shared"
    )
    def test_oom_tracing(self):
        def run_profiler(tensor_creation_fn):
            with _profile(profile_memory=True, record_shapes=True) as prof:
                with self.assertRaisesRegex(RuntimeError, ".*[tT]ried to allocate.*"):
                    x = tensor_creation_fn()
                return prof

        def create_cuda_tensor_oom():
            device = torch.device("cuda:0")
            return torch.empty(
                1024, 1024, 1024, 1024, dtype=torch.float32, device=device
            )

        def check_trace(fname):
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)
                self.assertTrue("traceEvents" in trace)
                events = trace["traceEvents"]
                found_out_of_memory_events = False
                for evt in events:
                    self.assertTrue("name" in evt)
                    if evt["name"] == "[OutOfMemory]":
                        found_out_of_memory_events = True
                        self.assertTrue("args" in evt)
                        self.assertTrue("Device Type" in evt["args"])
                        self.assertTrue("Device Id" in evt["args"])
                        self.assertTrue("Bytes" in evt["args"])

                        # Memory should be an instantaneous event.
                        self.assertTrue("dur" not in evt["args"])
                        self.assertTrue("cat" not in evt["args"])
                self.assertTrue(found_out_of_memory_events)

        with TemporaryFileName(mode="w+") as fname:
            prof = run_profiler(create_cuda_tensor_oom)
            check_trace(fname)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_profiler_cuda_sync_events(self):
        device = torch.device("cuda:0")
        t1, t2 = torch.ones(1, device=device), torch.ones(1, device=device)

        def workload() -> None:
            torch.add(t1, t2)
            torch.cuda.synchronize()
            torch.add(t1, t2)

        def trace_and_check(exp_config: _ExperimentalConfig | None) -> None:
            with _profile(
                use_kineto=True,
                use_device="cuda",
                experimental_config=exp_config,
            ) as prof:
                workload()

            with TemporaryFileName(mode="w+") as fname:
                # fname = "/tmp/kineto_out.json"
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    j = json.load(f)
                    cat_or_name = "cat" if torch.version.cuda else "name"
                    cats = {e.get(cat_or_name, None) for e in j["traceEvents"]}
            event_name = "cuda_sync" if torch.version.cuda else "hipDeviceSynchronize"
            self.assertTrue(
                event_name in cats,
                lambda msg: f"{msg}\nExpected to find {event_name} event found = {cats}",
            )

        print("Testing enable_cuda_sync_events in _ExperimentalConfig")
        trace_and_check(exp_config=_ExperimentalConfig(enable_cuda_sync_events=True))

        print("Testing _profiler._set_cuda_sync_enabled_val()")
        try:
            torch._C._profiler._set_cuda_sync_enabled_val(True)
            trace_and_check(exp_config=None)
        finally:
            torch._C._profiler._set_cuda_sync_enabled_val(False)

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @unittest.skipIf(
        not torch.version.cuda or int(torch.version.cuda.split(".")[0]) < 13,
        "CUDA 13+ is required",
    )
    @patch.dict(os.environ, {"TEARDOWN_CUPTI": "0"})
    def test_profiler_cuda_stream_wait_event_correlation(self):
        producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        tensors = [torch.ones(1, device="cuda") for _ in range(2)]
        cuda_events = [torch.cuda.Event() for _ in tensors]
        torch.cuda.synchronize()

        for capture in range(2):
            with _profile(
                use_kineto=True,
                use_device="cuda",
                experimental_config=_ExperimentalConfig(enable_cuda_sync_events=True),
            ) as prof:
                for tensor, event in zip(tensors, cuda_events):
                    with torch.cuda.stream(producer):
                        torch.cuda._sleep(1000000)
                        tensor.add_(1)
                        event.record()
                    with torch.cuda.stream(consumer):
                        consumer.wait_event(event)
                        tensor.mul_(2)
                torch.cuda.synchronize()

            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    trace = json.load(f)
                    trace_events = trace["traceEvents"]

            trace_events.sort(key=lambda e: e.get("ts", 0))
            records = [
                e
                for e in trace_events
                if e.get("cat") == "cuda_runtime"
                and e["name"].startswith("cudaEventRecord")
            ]
            waits = [
                e
                for e in trace_events
                if e.get("cat") == "cuda_sync" and e["name"] == "Stream Wait Event"
            ]
            kernels = [e for e in trace_events if e.get("cat") == "kernel"]
            self.assertEqual(len(records), len(cuda_events), msg=f"capture {capture}")
            self.assertEqual(len(waits), len(cuda_events))
            self.assertTrue(kernels)
            producer_stream = kernels[0]["args"]["stream"]
            for record, wait in zip(records, waits):
                corr_id = wait["args"]["wait_on_cuda_event_record_corr_id"]
                self.assertGreater(corr_id, 0)
                self.assertEqual(corr_id, record["args"]["correlation"])
                self.assertEqual(wait["args"]["wait_on_stream"], producer_stream)

            timestamps_enabled = (
                int(trace["cupti_version"]) >= 130400
                and int(trace["cuda_driver_version"]) >= 13040
            )
            self.assertEqual(
                sum(e.get("cat") == "cuda_event" for e in trace_events),
                len(cuda_events) if timestamps_enabled else 0,
            )

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @skipIfRocm
    def test_cupti_teardown_keeps_gpu_events_in_next_trace(self):
        # Runs in a subprocess so that no pending teardown outlives the test.
        loc = os.path.dirname(os.path.abspath(__file__))
        proc = subprocess.run(
            [sys.executable, f"{loc}/cupti_teardown_consecutive_traces.py"],
            capture_output=True,
            text=True,
            env={**os.environ, "TEARDOWN_CUPTI": "1"},
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        counts = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(len(counts["single"]), 4)
        self.assertEqual(len(counts["scheduled"]), 3)

        for kind, values in counts.items():
            for i, count in enumerate(values):
                self.assertGreater(count, 0, msg=f"{kind} trace {i}")

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_disable_external_correlation(self):
        cuda_external_id_events = {"cuda_runtime", "gpu_memcpy", "kernel"}
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]

        def check_correlations(event, disable_external_correlation):
            if "cat" in event and event["cat"] in cuda_external_id_events:
                if disable_external_correlation:
                    self.assertTrue("External id" not in event["args"])
                else:
                    excluded_events = (
                        {"hipDeviceSynchronize"}
                        if TEST_WITH_ROCM
                        else {"cudaDeviceSynchronize"}
                    )
                    if event["name"] not in excluded_events:
                        self.assertTrue("External id" in event["args"])
                        self.assertTrue(event["args"]["External id"] > 0)

        def validate_json(prof, disable_external_correlation):
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
                    seen_event_types = set()
                    for event in events:
                        check_correlations(event, disable_external_correlation)
                        if "cat" in event:
                            seen_event_types.add(event["cat"])
                    self.assertTrue(cuda_external_id_events.issubset(seen_event_types))

        # Run with External Id for CUDA events on and off
        for disable_external_correlation in [False, True]:
            with profile(
                activities=activities,
                experimental_config=torch._C._profiler._ExperimentalConfig(
                    disable_external_correlation=disable_external_correlation
                ),
            ) as prof:
                self.payload(device="cuda", tensor_size=256)
            validate_json(prof, disable_external_correlation)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_mixed_syntax(self):
        """Enum and dict entries can coexist for different activity groups."""
        activities = [ProfilerActivity.CPU, {ProfilerActivity.CUDA: ["GPU_MEMCPY"]}]
        with profile(activities=activities) as p:
            with record_function("test_annotation"):
                x = torch.randn(10, 10).to("cuda")
                y = torch.mm(x, x)
        self.assertGreater(len(p.events()), 0)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_toggle_cpu_without_cpu_is_noop(self):
        # Turning CPU back on in a session without CPU collection used to crash.
        with torch.autograd.profiler.profile(
            use_cpu=False, use_device="cuda", use_kineto=True
        ) as p:
            p.toggle_collection_dynamic(False, [ProfilerActivity.CPU])
            p.toggle_collection_dynamic(True, [ProfilerActivity.CPU])
            torch.ones(1, device="cuda").add_(1)
        self.assertFalse(any(e.name.startswith("aten::") for e in p.function_events))

    @unittest.skipIf(TEST_WITH_ROCM, "not supported on ROCm")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_dict_syntax(self, device):
        """Dict syntax collects only the requested activity types."""
        device_type = device.split(":")[0]
        device_activity = getattr(ProfilerActivity, device_type.upper(), None)
        self.assertIsNotNone(device_activity)
        with profile(
            activities=[{device_activity: ["GPU_MEMCPY", "CUDA_RUNTIME"]}],
        ) as p:
            x = torch.randn(10, 10).to(device)
            y = torch.mm(x, x)
        events = p.events()
        self.assertGreater(len(events), 0)
        print(events)
        has_memcpy = any("Memcpy" in e.name for e in events)
        self.assertTrue(has_memcpy, "Expected GPU_MEMCPY events")
        has_runtime = any("cuda" in e.name for e in events)
        self.assertTrue(has_runtime, "Expected CUDA_RUNTIME events")
        has_overhead = any("Lazy Function Loading" in e.name for e in events)
        self.assertFalse(has_overhead)


instantiate_device_type_tests(TestProfilerCUDA, globals(), only_for=("cuda",))


class TestProfilerAtExitCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
    def test_profiler_left_running_at_exit_cuda(self):
        # With GPU tracing still on at exit, BLAS libraries' static destructors
        # make traced runtime calls after the main thread's thread_locals are
        # destroyed. MALLOC_PERTURB_ poisons freed memory so a use of freed
        # per-thread tracer state faults instead of passing silently.
        script = """
import torch
from torch.profiler import profile, ProfilerActivity
p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
p.start()
x = torch.randn(64, 64, device="cuda")
(x @ x).sum().item()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ, "MALLOC_PERTURB_": "165"},
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


@unittest.skipIf(not torch.profiler.itt.is_available(), "ITT is required")
class TestProfilerITT(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_custom_module_input_op_ids(self):
        class MyFunc(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x

            @staticmethod
            def backward(ctx, gO):
                (x,) = ctx.saved_tensors
                return x

        def custom_layer(input_ten):
            return MyFunc.apply(input_ten)

        # Only testing that emit_itt runs when
        # record_shapes option is enabled.
        with torch.autograd.profiler.emit_itt(record_shapes=True) as prof:
            x = torch.randn(10, 10, requires_grad=True)
            y = torch.randn(10, 10, requires_grad=True)
            z = x + y
            s = custom_layer(z)
            q = s.sum()
            q.backward()


@instantiate_parametrized_tests
class TestProfiler(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(
        TEST_WITH_CROSSREF, "crossref intercepts calls and changes the callsite."
    )
    def test_source(self):
        """Checks source attribution for eager operators, modules, and autograd."""

        class DummyModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(
                    3, 2, kernel_size=1, stride=2, padding=3, bias=False
                )

            def forward(self, x):
                return self.conv(x)

        mod = DummyModule()

        def call_module(x):
            return mod(x)

        with _profile(
            with_stack=True,
            use_kineto=kineto_available(),
            experimental_config=_ExperimentalConfig(verbose=True),
        ) as p:
            x = torch.randn(10, 10, requires_grad=True)
            y = torch.randn(10, 10, requires_grad=True)
            z = x + y
            z.sum().backward()
            a = torch.randn(2, 3, 2, 2, requires_grad=True)
            b = call_module(a)
            c = b.sum()
            c.backward()

        for e in p.function_events:
            if "aten::add" in e.name or "AddBackward" in e.name:
                self.assertTrue(any("test_profiler" in entry for entry in e.stack))
                self.assertTrue(any("test_source" in entry for entry in e.stack))

        if kineto_available():
            with TemporaryFileName(mode="w+") as fname:
                p.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]

                def extract(pattern: str):
                    matches = [e for e in events if re.search(pattern, e["name"])]
                    self.assertEqual(
                        len(matches), 1, repr([e["name"] for e in matches])
                    )
                    return matches[0]

                module_event = extract(r"DummyModule_0")
                wrapper_event = extract(r"call_module")
                self.assertEqual(
                    module_event["args"]["Python parent id"],
                    wrapper_event["args"]["Python id"],
                )

    @parametrize(
        "name,thread_spec",
        {
            "basic": ((False, False),),
            "multiple_preexisting": ((False, False),) * 2,
            "open_in_scope": ((True, False),),
            "close_in_scope": ((False, True),),
            "complex": (
                # Large number of background threads
                (False, False),
                (False, False),
                (False, False),
                (False, False),
                # some of which finish during profiling
                (False, True),
                (False, True),
                # And the profiled section is also multithreaded
                (True, False),
                (True, True),
            ),
        }.items(),
        name_fn=lambda name, thread_spec: name,
    )
    @serialTest()
    @parametrize("work_in_main_thread", [True, False])
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_source_multithreaded(self, name, thread_spec, work_in_main_thread):
        """Test various threading configurations.

        `thread_spec` is a Tuple[Tuple[bool, bool], ...] where each pair is a
        thread. The first bool indicates if the thread should be started under
        the profiler context and the second is if it should be joined under the
        profiler context.
        """

        timeout = 15
        num_threads = len(thread_spec) + 1  # Main thread
        start_barrier = threading.Barrier(num_threads, timeout=timeout)
        end_barrier = threading.Barrier(num_threads, timeout=timeout)

        class Task(threading.Thread):
            def __init__(self) -> None:
                self._end_gate = threading.Event()
                super().__init__(daemon=True)
                self.start()
                self.finished = False

            def run(self):
                self._run(self._end_gate)

            def release(self):
                self._end_gate.set()

            @staticmethod
            def _run(end_gate=None):
                def known_preexisting_function():
                    start_barrier.wait()

                # Fixed point that we can use to test capture of functions
                # which are already running when profiling is enabled.
                known_preexisting_function()

                model = torch.nn.Sequential(
                    torch.nn.Linear(10, 10),
                    torch.nn.ReLU(),
                )

                def invoked_during_run():
                    pass

                invoked_during_run()

                _ = model(torch.rand(4, 10))
                end_barrier.wait()

                if end_gate is not None:
                    end_gate.wait(timeout=timeout)

        threads = {}

        def add_threads(context: bool):
            for idx, (start_under_profiler, _) in enumerate(thread_spec):
                if start_under_profiler == context:
                    if idx in threads:
                        raise AssertionError(f"Thread index {idx} already exists")
                    threads[idx] = Task()

        def join_threads(context: bool):
            for idx, (_, end_under_profiler) in enumerate(thread_spec):
                if end_under_profiler == context:
                    threads[idx].release()

            for idx, (_, end_under_profiler) in enumerate(thread_spec):
                t = threads[idx]
                if end_under_profiler == context:
                    t.join(timeout=timeout)

        try:
            add_threads(False)
            with torch.profiler.profile(with_stack=True) as prof:
                # Threads added while the profiler are running will not be observed
                # since there is no way to hook into Python's thread start call to
                # register the observer. These are here purely to verify safety.
                add_threads(True)

                if work_in_main_thread:
                    Task._run()
                else:
                    start_barrier.wait()
                    end_barrier.wait()

                join_threads(True)
            join_threads(False)

        finally:
            # It is very important that we clean up everything because the
            # Python tracer will detect ALL active threads. (Even orphans from
            # prior failed tests.) If we don't clean up properly we can
            # contaminate subsequent tests.
            start_barrier.abort()
            end_barrier.abort()
            for t in threads.values():
                t.release()

            for t in threads.values():
                t.join(timeout=timeout)

            for t in threads.values():
                self.assertFalse(t.is_alive())

        roots = prof.profiler.kineto_results.experimental_event_tree()

        # Idle threads the test didn't start keep tid -1, so keep only roots from
        # this file; the no_tid check below still covers the test's own threads.
        def from_this_file(root):
            return any(
                isinstance(node.extra_fields, _ExtraFields_PyCall)
                and os.path.basename(node.extra_fields.callsite.file_name)
                == os.path.basename(__file__)
                for node in _utils.traverse_dfs([root])
            )

        roots = [root for root in roots if from_this_file(root)]
        nodes = [
            node
            for node in _utils.traverse_dfs(roots)
            if isinstance(node.extra_fields, _ExtraFields_PyCall)
        ]
        tid_counts = collections.Counter([node.start_tid for node in nodes])

        prior_threads = sum(
            not start_under_profiler for start_under_profiler, _ in thread_spec
        )
        expected_threads = prior_threads + 1
        self.assertEqual(
            len(tid_counts),
            expected_threads,
            lambda msg: f"{msg}\n{expected_threads}, {tid_counts}",
        )
        self.assertEqual(len(nodes), sum(tid_counts.values()))

        # Profiler uses uint64_t max as a placeholder until TID can be determined.
        no_tid = 2**64 - 1
        self.assertFalse(no_tid in tid_counts)

        worker_threads = prior_threads + (1 if work_in_main_thread else 0)

        observed_preexisting = [
            node.start_tid
            for node in nodes
            if "known_preexisting_function" in node.name
        ]
        self.assertEqual(len(observed_preexisting), worker_threads)
        self.assertEqual(len(observed_preexisting), len(set(observed_preexisting)))

        observed_during_run = [
            node.start_tid for node in nodes if "invoked_during_run" in node.name
        ]
        self.assertEqual(len(observed_during_run), worker_threads)
        self.assertEqual(len(observed_during_run), len(set(observed_during_run)))

    def payload(self, device="cpu", tensor_size=10):
        x = torch.randn(tensor_size, tensor_size).to(device)
        y = torch.randn(tensor_size, tensor_size).to(device)
        z = torch.mm(x, y)
        z = z + y

    def _check_stats(self, profiler_stats):
        self.assertGreater(profiler_stats.profiling_window_duration_sec, 0)
        self.assertGreater(profiler_stats.number_of_events, 0)
        self.assertGreater(profiler_stats.profiler_prepare_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_enable_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_disable_call_duration_us, 0)
        self.assertGreater(profiler_stats.parse_kineto_call_duration_us, 0)
        self.assertGreater(
            profiler_stats.function_events_build_tree_call_duration_us, 0
        )

    def test_high_level_trace(self):
        """Checks that python side high level events are recorded."""

        class RepeatedDataset(torch.utils.data.Dataset):
            def __init__(self, N, D_in, D_out):
                self.N = N
                self.x = torch.randn(N, D_in)
                self.y = torch.randn(N, D_out)

            def __len__(self):
                return self.N

            def __getitem__(self, idx):
                return self.x, self.y

        class TwoLayerNet(torch.nn.Module):
            def __init__(self, D_in, H, D_out):
                super().__init__()
                self.linear1 = torch.nn.Linear(D_in, H)
                self.linear2 = torch.nn.Linear(H, D_out)

            def forward(self, x):
                h_relu = self.linear1(x).clamp(min=0)
                y_pred = self.linear2(h_relu)
                return y_pred

        class CustomSGD(torch.optim.SGD):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

        def train():
            for data in dataloader:
                x, y = data[0], data[1]
                y_pred = model(x)
                loss = criterion(y_pred, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        N, D_in, H, D_out = 8, 10, 5, 2
        model = TwoLayerNet(D_in, H, D_out)
        criterion = torch.nn.MSELoss(reduction="sum")
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        ds = RepeatedDataset(N, D_in, D_out)
        dataloader = torch.utils.data.DataLoader(ds, batch_size=1)

        try:
            train()
        except Exception:
            self.assertTrue(False, "Expected no exception without profiling.")

        # Create multiple instances, expect each func is hooked only one time.
        # Nested wrappers(repeated patching) will make following test fail.
        optimizer_duplicate = torch.optim.SGD(model.parameters(), lr=1e-4)
        dataloader_duplicate = torch.utils.data.DataLoader(ds, batch_size=1)

        def judge(expected_event_count, prof):
            actual_event_count = {}
            for e in prof.function_events:
                if "#" in e.name:
                    key = e.name
                    if key in expected_event_count:
                        actual_event_count[key] = (
                            actual_event_count.setdefault(key, 0) + 1
                        )
            for key, count in expected_event_count.items():
                self.assertTrue(
                    (key in actual_event_count) and (count == actual_event_count[key])
                )

        with _profile(use_kineto=kineto_available()) as prof:
            train()
        expected_event_count = {
            # "+1" because the final iteration will enter __next__ but skip the loop body.
            "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__": (N + 1),
            "Optimizer.step#SGD.step": N,
            "Optimizer.zero_grad#SGD.zero_grad": N,
        }
        judge(expected_event_count, prof)

        # Test on pickle/unpickle. Expect to work in multi-processing.
        optimizer = pickle.loads(pickle.dumps(optimizer))
        with _profile(use_kineto=kineto_available()) as prof:
            train()
        judge(expected_event_count, prof)

        # Test on customized optimizer.
        optimizer = CustomSGD(model.parameters(), lr=1e-4)
        with _profile(use_kineto=kineto_available()) as prof:
            train()
        expected_event_count = {
            "enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__": (N + 1),
            "Optimizer.step#CustomSGD.step": N,
            "Optimizer.zero_grad#CustomSGD.zero_grad": N,
        }
        judge(expected_event_count, prof)

    def test_override_time_units(self):
        US_IN_SECOND = 1000.0 * 1000.0
        US_IN_MS = 1000.0

        model = torch.nn.Sequential(
            nn.Conv2d(16, 33, 18),
            nn.ReLU(),
            nn.Linear(243, 243),
            nn.ReLU(),
        )
        inputs = torch.randn(40, 16, 18, 260)
        with _profile() as prof:
            model(inputs)

        profiler_output = prof.key_averages().table(time_unit="s")
        self.assertRegex(profiler_output, r".*(\.[0-9]{3}s).*")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}ms).*")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}us).*")
        for event in prof.key_averages():
            cpu_time_str_s = f"{event.cpu_time / US_IN_SECOND:.3f}s"
            cpu_time_total_str_s = f"{event.cpu_time_total / US_IN_SECOND:.3f}s"
            self.assertTrue(cpu_time_str_s in profiler_output)
            self.assertTrue(cpu_time_total_str_s in profiler_output)

        profiler_output = prof.key_averages().table(time_unit="ms")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}s).*")
        self.assertRegex(profiler_output, r".*(\.[0-9]{3}ms).*")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}us).*")
        for event in prof.key_averages():
            cpu_time_str_ms = f"{event.cpu_time / US_IN_MS:.3f}ms"
            cpu_time_total_str_ms = f"{event.cpu_time_total / US_IN_MS:.3f}ms"
            self.assertTrue(cpu_time_str_ms in profiler_output)
            self.assertTrue(cpu_time_total_str_ms in profiler_output)

        profiler_output = prof.key_averages().table(time_unit="us")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}s).*")
        self.assertNotRegex(profiler_output, r".*(\.[0-9]{3}ms).*")
        self.assertRegex(profiler_output, r".*(\.[0-9]{3}us).*")
        for event in prof.key_averages():
            cpu_time_str_us = f"{event.cpu_time:.3f}us"
            cpu_time_total_str_us = f"{event.cpu_time_total:.3f}us"
            self.assertTrue(cpu_time_str_us in profiler_output)
            self.assertTrue(cpu_time_total_str_us in profiler_output)

    def test_export_stacks(self):
        with _profile(
            with_stack=True,
            use_kineto=kineto_available(),
            experimental_config=_ExperimentalConfig(verbose=True),
        ) as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)
            z = z + y

        with TemporaryFileName(mode="w+") as fname:
            p.export_stacks(fname)
            with open(fname) as f:
                lines = f.readlines()
            if len(lines) <= 0:
                raise AssertionError("Empty stacks file")
            for line in lines:
                is_int = False
                try:
                    if int(line.split(" ")[-1]) <= 0:
                        raise AssertionError("Invalid stacks record")
                    is_int = True
                except ValueError:
                    pass
                if not is_int:
                    raise AssertionError("Invalid stacks record")

    def test_export_chrome_trace_escapes_names(self):
        from torch.autograd.profiler_util import EventList, FunctionEvent

        tricky_name = 'aten::mm C:\\src\\"foo".cpp'
        evt = FunctionEvent(
            id=0,
            name=tricky_name,
            trace_name=tricky_name,
            thread=0,
            start_us=0,
            end_us=10,
        )
        event_list = EventList([evt])

        with TemporaryFileName(mode="w+") as fname:
            event_list.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)
        self.assertEqual(trace[0]["name"], tricky_name)

    def test_experimental_config_pickle(self):
        # Test with default values
        config = _ExperimentalConfig()
        pickled = pickle.dumps(config)
        unpickled = pickle.loads(pickled)
        self.assertIsInstance(unpickled, _ExperimentalConfig)

        # Alternate the flags in pickled order so that a flag read from a
        # neighboring slot gets the wrong value.
        config = _ExperimentalConfig(
            verbose=True,
            performance_events=["event1", "event2"],
            enable_cuda_sync_events=False,
            disable_external_correlation=True,
            profile_all_threads=False,
            capture_overload_names=True,
            record_python_gc_info=False,
            expose_kineto_event_metadata=True,
            custom_profiler_config="custom_config",
            adjust_timestamps=False,
            trace_only=True,
        )
        pickled = pickle.dumps(config)
        unpickled = pickle.loads(pickled)
        self.assertIsInstance(unpickled, _ExperimentalConfig)
        self.assertEqual(unpickled.__getstate__(), config.__getstate__())

        # Test deepcopy (which uses pickle internally)
        copied = copy.deepcopy(config)
        self.assertIsInstance(copied, _ExperimentalConfig)
        self.assertEqual(copied.__getstate__(), config.__getstate__())

    def test_experimental_config_rejects_old_pickle_state(self):
        # Pickles from before PyTorch 2.16 use a different layout, with more,
        # fewer, or the same number of values as the current state.
        state = _ExperimentalConfig().__getstate__()
        old_states = [
            state + (False,),
            state[:-1],
            (False, [], False, False, False, False, False, False, False, "", False),
        ]
        for old_state in old_states:
            # Unpickling calls __setstate__ on an object made by __new__. pybind
            # ignores __setstate__ on an already initialized object, so this
            # test can't use _ExperimentalConfig().
            config = _ExperimentalConfig.__new__(_ExperimentalConfig)
            with self.subTest(old_state=old_state):
                with self.assertRaisesRegex(RuntimeError, "older PyTorch versions"):
                    config.__setstate__(old_state)

    @parametrize("with_modules", [True, False])
    @parametrize("autograd_profiler", [False, True])
    def test_with_modules_deprecated(self, autograd_profiler, with_modules):
        # with_modules only collects data for TorchScript models and is on its
        # way out: passing it with any value must warn with FutureWarning once, at
        # the caller's line, and not error or warn again when profiling starts.
        activities = [ProfilerActivity.CPU]
        with self.assertWarnsRegex(FutureWarning, "with_modules is deprecated") as cm:
            if autograd_profiler:
                prof = _profile(with_modules=with_modules)
            else:
                prof = profile(activities=activities, with_modules=with_modules)
        self.assertEqual(cm.filename, __file__)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", "with_modules", FutureWarning)
            with prof:
                torch.ones(1)

    def test_with_modules_deprecated_when_disabled(self):
        # Callers that disable the profiler still break once with_modules is
        # removed, so they must be warned too.
        with self.assertWarnsRegex(FutureWarning, "with_modules is deprecated"):
            _profile(enabled=False, with_modules=False)

    @parametrize("autograd_profiler", [False, True])
    def test_with_modules_omitted_does_not_warn(self, autograd_profiler):
        # Both profilers warn on any with_modules value other than None, so
        # both defaults must stay None. torch.profiler.profile also builds an
        # autograd profiler when it starts; passing with_modules to that
        # constructor would warn every user, even those who never pass it.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", "with_modules", FutureWarning)
            if autograd_profiler:
                prof = _profile()
            else:
                prof = profile(activities=[ProfilerActivity.CPU])
            with prof:
                torch.ones(1)

    @parametrize("api", ("load_nvprof", "parse_nvprof_trace"))
    def test_nvprof_import_deprecated(self, api):
        with patch("torch.autograd.profiler._parse_nvprof_trace", return_value=[]):
            with self.assertWarnsRegex(
                FutureWarning, rf"{api}.*deprecated.*PyTorch 2\.17"
            ):
                events = getattr(torch.autograd.profiler, api)("trace.prof")
        self.assertEqual(events, [])

    def test_enforce_unique_deprecated(self):
        with self.assertWarnsRegex(
            FutureWarning, r"EnforceUnique.*deprecated.*PyTorch 2\.17"
        ):
            torch.autograd.profiler.EnforceUnique()

    def test_profiler_metadata(self):
        t1, t2 = torch.ones(1), torch.ones(1)
        with profile() as prof:
            torch.add(t1, t2)
            prof.add_metadata("test_key1", "test_value1")
            prof.add_metadata_json("test_key2", "[1,2,3]")

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)
                if "test_key1" not in trace:
                    raise AssertionError("Expected 'test_key1' in trace")
                if trace["test_key1"] != "test_value1":
                    raise AssertionError(
                        f"Expected trace['test_key1'] == 'test_value1', got {trace['test_key1']}"
                    )
                if "test_key2" not in trace:
                    raise AssertionError("Expected 'test_key2' in trace")
                if trace["test_key2"] != [1, 2, 3]:
                    raise AssertionError(
                        f"Expected trace['test_key2'] == [1, 2, 3], got {trace['test_key2']}"
                    )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @unittest.skipIf(
        not (IS_LINUX or IS_WINDOWS),
        "Process names are only supported on Linux and Windows",
    )
    def test_profiler_process_metadata(self):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(1)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)

        pid = os.getpid()
        metadata = {
            event["name"]: event["args"]
            for event in trace["traceEvents"]
            if event.get("ph") == "M" and event.get("pid") == pid
        }
        self.assertEqual(
            metadata.get("process_name"), {"name": os.path.basename(sys.executable)}
        )
        self.assertEqual(metadata.get("process_labels"), {"labels": "CPU"})
        self.assertEqual(metadata.get("process_sort_index"), {"sort_index": pid})

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_profiler_trace_sanitizes_python_function_names(self):
        def template():
            return None

        bad_code = template.__code__.replace(
            co_filename='profiler_bad"file.py',
            co_name='bad"name',
        )
        bad_fn = types.FunctionType(bad_code, {})

        with profile(activities=[ProfilerActivity.CPU], with_stack=True) as prof:
            bad_fn()

        del bad_fn, bad_code
        gc.collect()

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)

        python_function_names = [
            event.get("name", "")
            for event in trace["traceEvents"]
            if event.get("cat") == "python_function"
        ]
        self.assertGreater(len(python_function_names), 0)
        self.assertTrue(
            any(
                "profiler_bad'file.py" in name and "bad'name" in name
                for name in python_function_names
            )
        )

    def test_profiler_op_event_args(self):
        torch._C._profiler._set_record_concrete_inputs_enabled_val(True)
        with _profile(record_shapes=True) as prof:
            a = torch.ones((64, 32), dtype=torch.float32)
            c = torch.cat([a, a]).sin()
        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)
                op_events = [
                    e for e in j["traceEvents"] if e.get("cat", "") == "cpu_op"
                ]
                for e in op_events:
                    args = e["args"]
                    if e["name"] == "aten::ones":
                        self.assertEqual(
                            args["Input type"],
                            ["ScalarList", "Scalar", "", "", "Scalar"],
                        )
                        self.assertEqual(
                            args["Concrete Inputs"], ["[64, 32]", "6", "", "", "False"]
                        )

                    if e["name"] == "aten::cat":
                        self.assertEqual(args["Input Dims"], [[[64, 32], [64, 32]], []])
                        self.assertEqual(args["Input type"], ["TensorList", "Scalar"])

                    # check that each op has record function id
                    self.assertGreaterEqual(
                        args.get("Record function id", -1),
                        0,
                        lambda msg: f"{msg}\nFailed finding record funciont for op = {e}",
                    )

    def test_profiler_strides(self):
        torch._C._profiler._set_record_concrete_inputs_enabled_val(True)
        base_tensor = torch.randn(1024, dtype=torch.float32)
        a = base_tensor.as_strided((16, 16), (17, 1), 0)
        b = base_tensor.as_strided((16, 16), (25, 2), 272)
        with _profile(record_shapes=True) as prof:
            c = torch.add(a, b)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)
                op_events = [
                    e for e in j["traceEvents"] if e.get("cat", "") == "cpu_op"
                ]
                for e in op_events:
                    args = e["args"]
                    if e["name"] == "aten::add":
                        self.assertEqual(args["Input Strides"], [[17, 1], [25, 2], []])

    def test_profiler_strides_without_concrete_inputs(self):
        torch._C._profiler._set_record_concrete_inputs_enabled_val(False)
        try:
            base_tensor = torch.randn(1024, dtype=torch.float32)
            a = base_tensor.as_strided((16, 16), (17, 1), 0)
            b = base_tensor.as_strided((16, 16), (25, 2), 272)
            with _profile(record_shapes=True) as prof:
                c = torch.add(a, b)

            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    j = json.load(f)
                    op_events = [
                        e for e in j["traceEvents"] if e.get("cat", "") == "cpu_op"
                    ]
                    for e in op_events:
                        args = e["args"]
                        if e["name"] == "aten::add":
                            self.assertIn("Input Strides", args)
                            self.assertEqual(
                                args["Input Strides"], [[17, 1], [25, 2], []]
                            )
        finally:
            torch._C._profiler._set_record_concrete_inputs_enabled_val(True)

    def test_profiler_fwd_bwd_link(self):
        with _profile(use_kineto=True) as prof:
            t1, t2 = (
                torch.ones(1, requires_grad=True),
                torch.ones(1, requires_grad=True),
            )
            z = torch.add(t1, t2)
            y = torch.ones(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            loss.backward()
        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)
                events = j["traceEvents"]
                ts_to_name = {}
                flow_s_to_ts = {}
                flow_f_to_ts = {}
                for e in events:
                    if e["ph"] == "X":
                        ts_to_name[e["ts"]] = e["name"]
                    if (
                        "cat" in e
                        and "name" in e
                        and e["cat"] == "fwdbwd"
                        and e["name"] == "fwdbwd"
                    ):
                        if e["ph"] == "s":
                            flow_s_to_ts[e["id"]] = e["ts"]
                        elif e["ph"] == "f":
                            flow_f_to_ts[e["id"]] = e["ts"]

                self.assertEqual(len(flow_s_to_ts), 2)
                self.assertEqual(len(flow_f_to_ts), 2)
                self.assertIn(1, flow_s_to_ts)
                self.assertIn(1, flow_f_to_ts)
                self.assertIn(2, flow_s_to_ts)
                self.assertIn(2, flow_f_to_ts)
                s_ts_1 = flow_s_to_ts[1]
                f_ts_1 = flow_f_to_ts[1]
                s_ts_2 = flow_s_to_ts[2]
                f_ts_2 = flow_f_to_ts[2]
                self.assertTrue(
                    all(ts in ts_to_name for ts in [s_ts_1, f_ts_1, s_ts_2, f_ts_2])
                )
                self.assertTrue(
                    ts_to_name[s_ts_1] == "aten::binary_cross_entropy_with_logits"
                )
                self.assertTrue(ts_to_name[s_ts_2] == "aten::add")

    def test_profiler_left_running_at_exit(self):
        # A profiler that is never stopped (e.g. an exception between start() and
        # stop()) used to segfault during static destruction: ~ProfilerStateBase
        # soft-asserted through libkineto after libkineto's singleton was gone.
        script = """
import torch
from torch.profiler import profile, ProfilerActivity
p = profile(activities=[ProfilerActivity.CPU])
p.start()
torch.ones(10) * 2
"""
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(IS_WINDOWS, "uses libc exit() through ctypes")
    @parametrize("stop", [False, True])
    def test_global_profiler_left_running_at_exit(self, stop):
        # A worker thread keeps dispatching ops while static destructors run.
        # Without the std::atexit close, its callbacks reach destroyed Kineto
        # and profiler state.
        loc = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, f"{loc}/global_profiler_exit.py"]
        if stop:
            cmd.append("--stop")
        # run_test.py retries failures with C++ stack traces on, and those make this
        # script crash at exit even without a profiler.
        env = {
            **os.environ,
            "TORCH_CPP_LOG_LEVEL": "WARNING",
            "TORCH_SHOW_CPP_STACKTRACES": "0",
        }
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "True", "worker finished before exit")
        warning = "Process is exiting without stopping the profiler"
        self.assertEqual(proc.stderr.count(warning), int(not stop), proc.stderr)

    def test_profiler_disable_fwd_bwd_link(self):
        try:
            torch._C._profiler._set_fwd_bwd_enabled_val(False)

            with _profile(use_kineto=True) as prof:
                t1, t2 = (
                    torch.ones(1, requires_grad=True),
                    torch.ones(1, requires_grad=True),
                )
                z = torch.add(t1, t2)
                y = torch.ones(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
                loss.backward()

            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    j = json.load(f)
                    events = j["traceEvents"]

                    for e in events:
                        self.assertNotEqual(e.get("cat", None), "fwdbwd")
        finally:
            torch._C._profiler._set_fwd_bwd_enabled_val(True)

    def test_profiler_type(self):
        profiler_type = torch._C._autograd._profiler_type
        ActiveProfilerType = torch._C._profiler.ActiveProfilerType
        self.assertEqual(profiler_type(), ActiveProfilerType.NONE)

        # Autograd profiler
        with _profile_legacy():
            self.assertEqual(profiler_type(), ActiveProfilerType.LEGACY)

        # Kineto profiler
        with profile():
            self.assertEqual(profiler_type(), ActiveProfilerType.KINETO)

    def test_toggle_stack_collection(self):
        toggle = torch._C._autograd._toggle_python_collection_dynamic
        with self.assertRaisesRegex(RuntimeError, "active Kineto profiler"):
            toggle(False)
        with _profile_legacy():
            with self.assertRaisesRegex(RuntimeError, "active Kineto profiler"):
                toggle(False)

        def before_stop():
            torch.ones(8, 8).sin()

        def after_stop():
            torch.ones(8, 8).cos()

        with (
            profile(activities=[ProfilerActivity.CPU], with_stack=True) as p,
            patch("torch.profiler.profiler._WARNINGS_SHOWN", set()),
        ):
            with self.assertWarnsRegex(UserWarning, "private, experimental"):
                with self.assertRaisesRegex(RuntimeError, "not supported"):
                    p._toggle_stack_collection(True)
            before_stop()
            rf = record_function("open_across_stop")
            rf.__enter__()
            p._toggle_stack_collection(False)
            after_stop()
            # Stopping again does nothing.
            p._toggle_stack_collection(False)
        rf.__exit__(None, None, None)

        with TemporaryFileName(mode="w+") as fname:
            p.export_chrome_trace(fname)
            with open(fname) as f:
                events = json.load(f)["traceEvents"]
        python_events = [e for e in events if e.get("cat") == "python_function"]
        self.assertTrue(any("before_stop" in e["name"] for e in python_events))
        self.assertFalse(any("after_stop" in e["name"] for e in python_events))
        # CPU ops are still recorded, and frames open at the stop end before them.
        cos = next(e for e in events if e.get("name") == "aten::cos")
        self.assertLessEqual(max(e["ts"] + e["dur"] for e in python_events), cos["ts"])
        # An op still running at the end of the session keeps the session end.
        (op,) = [e for e in p.events() if e.name == "open_across_stop"]
        self.assertGreaterEqual(
            op.time_range.end,
            max(e.time_range.end for e in p.events() if e.name != op.name),
        )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_stop_collection_ends_trace(self):
        # Both _finalize() and a later stop() process the trace.
        for finish in ("_finalize", "stop"):
            ready = []
            p = profile(
                activities=[ProfilerActivity.CPU],
                with_stack=True,
                on_trace_ready=ready.append,
            )
            p.start()
            with record_function("open_at_stop"):
                torch.ones(1).add_(1)
                p._stop_collection()
            time.sleep(0.5)
            torch.ones(1).mul_(2)
            p.step()  # Steps leave the trace unprocessed.
            self.assertEqual(ready, [], finish)
            getattr(p, finish)()
            p._finalize()  # Nothing left to process.
            self.assertEqual(ready, [p], finish)
            with TemporaryFileName(mode="w+") as fname:
                p.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f, parse_float=Decimal)["traceEvents"]
            names = {e["name"] for e in events}
            span = next(e for e in events if e["name"].startswith("PyTorch Profiler"))
            add = next(e for e in events if e["name"] == "aten::add_")
            open_at_stop = next(e for e in events if e["name"] == "open_at_stop")
            window_end = next(e for e in events if e["name"] == "Record Window End")
            # Decimal preserves nanosecond precision for large trace timestamps.
            span_end = span["ts"] + span["dur"]
            # The trace ends at the stop, not when it is processed after the sleep.
            self.assertNotIn("aten::mul_", names, finish)
            self.assertGreaterEqual(span_end, add["ts"] + add["dur"], finish)
            self.assertLessEqual(span_end, window_end["ts"], finish)
            # An op still running at the stop ends inside the window too.
            open_end = open_at_stop["ts"] + open_at_stop["dur"]
            self.assertLessEqual(open_end, window_end["ts"], finish)
            self.assertLess(window_end["ts"] - span["ts"], 500_000, finish)

    def test_profiler_correlation_id(self):
        """
        We expect the correlation_id of CPU operator events to be unique across
        multiple invocations of the profiler, so we will reuse id_uniqueness_set.
        Only cpu_op events are checked: with CUDA available, profile() also
        collects CUDA activities, and CUPTI's device-enumeration calls at startup
        (cudaGetDeviceCount, etc.) are recorded as cuda_runtime events whose
        correlation ids come from a separate counter (also starting at 1) and
        would otherwise collide with the operator ids.
        """
        id_uniqueness_set = set()
        model = torch.nn.Sequential(
            nn.Conv2d(16, 33, 18),
            nn.ReLU(),
            nn.Linear(243, 243),
            nn.ReLU(),
        )
        inputs = torch.randn(40, 16, 18, 260)
        uint32_max = 2**32 - 1
        for _ in range(5):
            with profile() as prof:
                model(inputs)
            for event in prof.profiler.kineto_results.events():
                corr_id = event.correlation_id()
                is_cpu = event.device_type() == DeviceType.CPU
                if corr_id and is_cpu and event.activity_type() == "cpu_op":
                    self.assertTrue(corr_id not in id_uniqueness_set)
                    id_uniqueness_set.add(corr_id)
                    self.assertTrue(corr_id < uint32_max)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_nested_tensor_with_shapes(self):
        a = torch.randn(4, 4)
        b = torch.randn(4, 4)
        c = torch.randn(4, 4)
        inp = torch.nested.nested_tensor([a, b])
        with torch.profiler.profile(record_shapes=True) as prof:
            torch.nn.functional.linear(inp, c, None)
        for e in prof.events():
            if e.name in ("aten::mm", "aten::addmm"):
                # intentionally vague tests to protect against possible future changes
                # of mm to addmm or other impl, or changing internal order of args
                self.assertTrue(len(e.input_shapes) > 0)
                self.assertTrue(len(e.input_shapes[0]) > 0)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_flops_nested(self):
        nested_tensor = torch.nested.nested_tensor(
            [torch.randn((2, 5)), torch.randn((3, 5))], layout=torch.jagged
        )
        with _profile(
            record_shapes=True, with_flops=True, use_kineto=kineto_available()
        ) as prof:
            nested_tensor = nested_tensor + nested_tensor
        prof.key_averages(group_by_input_shape=True).table()

    def test_custom_autograd_function_input_shapes(self):
        class CustomRecordShapes(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, scale, y):
                return x + y * scale

            @staticmethod
            def backward(ctx, grad):
                return grad, None, grad

        x = torch.ones(2, 3, requires_grad=True)
        y = torch.ones(4, requires_grad=True)
        with profile(record_shapes=True) as prof:
            CustomRecordShapes.apply(x, 2.0, y[:3])

        events = [
            event for event in prof.events() if event.name == "CustomRecordShapes"
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].input_shapes, [[2, 3], [], [3]])

    def test_input_with_poisoned_storage(self):
        # Metadata-only placeholders (e.g. released cudagraph-tree outputs)
        # throw on data pointer access. Recording such an input must not leave
        # the op without its inputs and shift every later op's inputs.
        placeholder = torch.empty(4, 4)
        torch._C._set_storage_data_ptr_access_error_msg(
            placeholder.untyped_storage()._cdata, "placeholder has no data"
        )
        x = torch.ones(3, 5)
        with profile(record_shapes=True) as prof:
            placeholder.view(16)
            torch.add(x, x)

        (view,) = [e for e in prof.events() if e.name == "aten::view"]
        (add,) = [e for e in prof.events() if e.name == "aten::add"]
        self.assertEqual(view.input_shapes[0], [4, 4])
        self.assertEqual(add.input_shapes[:2], [[3, 5], [3, 5]])

    def test_concrete_inputs_profiling(self):
        x = torch.rand(2, 6)
        with profile(record_shapes=True) as p:
            y = x.as_strided([4, 3], [1, 4])

        found = False
        for e in p.events():
            if e.name in ("aten::as_strided"):
                found = True
                self.assertTrue(len(e.input_shapes) > 0)
                self.assertTrue(len(e.concrete_inputs) > 0)
                self.assertEqual([2, 6], e.input_shapes[0])
                self.assertEqual([4, 3], e.concrete_inputs[1])
                self.assertEqual([1, 4], e.concrete_inputs[2])

        self.assertTrue(found, "Expected to find aten::as_strided but did not")

    def test_concrete_inputs_scalar_lists(self):
        x = torch.rand(2, 6, requires_grad=True)
        with profile(record_shapes=True) as p:
            torch.nn.functional.interpolate(x.view(1, 2, 6), scale_factor=[2.0])
            x.sum(dim=[])
            torch.nn.functional.layer_norm(x, [6]).sum().backward()

        concrete = collections.defaultdict(list)
        for e in p.events():
            concrete[e.name].append(e.concrete_inputs)
        self.assertIn([None, None, [2.0]], concrete["aten::upsample_nearest1d"])
        self.assertIn([None, [], False, None], concrete["aten::sum"])
        self.assertIn(
            [None, None, [6], None, None, None, None, [True, False, False]],
            concrete["aten::native_layer_norm_backward"],
        )

    def test_record_shapes_without_profile_memory(self):
        x = torch.ones(4)
        with profile(record_shapes=True) as p:
            x.mul(2)
        self.assertTrue(any(e.name == "aten::mul" for e in p.events()))

        # Tensors that were op inputs during profiling can still be swapped.
        torch.utils.swap_tensors(x, torch.zeros(4))

    def test_concrete_inputs_profiling_toggling(self):
        try:
            for before, after in [(True, False), (False, True)]:
                x = torch.rand(2, 6)
                torch._C._profiler._set_record_concrete_inputs_enabled_val(before)
                with profile(record_shapes=True) as p:
                    y = x.as_strided([4, 3], [1, 4])
                    torch._C._profiler._set_record_concrete_inputs_enabled_val(after)

                found = False
                for e in p.events():
                    if e.name in ("aten::as_strided"):
                        found = True
                        self.assertTrue(len(e.input_shapes))

                self.assertTrue(found, "Expected to find aten::as_strided but did not")
        finally:
            torch._C._profiler._set_record_concrete_inputs_enabled_val(True)

    def test_record_function_fast(self):
        x, y = (torch.rand((4, 4)) for _ in range(2))
        with profile(record_shapes=True) as p:
            for _ in range(4):
                # Test first with no optional args
                with torch._C._profiler._RecordFunctionFast("add_test_fast_rf1"):
                    x.add(y)

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf1"]), 4
        )
        for e in p.events():
            if e.name == "add_test_fast_rf1":
                self.assertTrue(e.input_shapes == [])
                self.assertTrue(e.kwinputs == {})
        with profile(record_shapes=True) as p:
            # add optional args
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_fast_rf2", [x, y], {"stream": 0, "grid": "lambda x : x + 1"}
            )
            for _ in range(4):
                with cm:
                    x.add(y)

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf2"]), 4
        )

        for e in p.events():
            if e.name == "add_test_fast_rf2":
                self.assertTrue(e.input_shapes == [[4, 4], [4, 4]])
                self.assertTrue(e.kwinputs == {"stream": 0, "grid": "lambda x : x + 1"})

        with profile(record_shapes=True) as p:
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_fast_rf3", input_values=["hi"], keyword_values={"hi": "hello"}
            )
            for _ in range(4):
                try:
                    with cm:
                        x.add(y)
                        raise ValueError
                        x.relu()
                except ValueError:
                    pass

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf3"]), 4
        )
        self.assertFalse(any((e.name and "relu" in e.name) for e in p.events()))

        for e in p.events():
            if e.name == "add_test_fast_rf3":
                self.assertTrue(e.input_shapes == [[]])

        with profile() as p:
            for _ in range(4):
                with torch._C._profiler._RecordFunctionFast(
                    "add_test_fast_rf4", [x, y]
                ):
                    x.add(y)
                    with torch._C._profiler._RecordFunctionFast("add_test_fast_rf5"):
                        x.relu()

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf4"]), 4
        )

        for e in p.events():
            if e.name == "add_test_fast_rf4":
                self.assertTrue(e.input_shapes == [])

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf5"]), 4
        )

        with profile(record_shapes=True) as p:
            # test optional args with tuple
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_fast_rf6",
                (
                    x,
                    y,
                ),
            )
            for _ in range(4):
                with cm:
                    x.add(y)

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "add_test_fast_rf6"]), 4
        )

        for e in p.events():
            if e.name == "add_test_fast_rf6":
                self.assertTrue(e.input_shapes == [[4, 4], [4, 4]])

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_profiler_op_event_kwargs(self):
        x, y = (torch.rand((4, 4)) for _ in range(2))
        with profile(record_shapes=True) as p:
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_kwinputs",
                [x, y],
                {
                    "stream": 0,
                    "grid": "lambda x : x + 1",
                    "debug": 'debug"',
                    "boolean": True,
                },
            )
            for _ in range(4):
                with cm:
                    x.add(y)
        with TemporaryFileName(mode="w+") as fname:
            p.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)
                op_events = [
                    e
                    for e in j["traceEvents"]
                    if e.get("name", "") == "add_test_kwinputs"
                ]
                self.assertTrue(len(op_events) > 0)
                for e in op_events:
                    args = e["args"]
                    self.assertTrue("stream" in args)
                    self.assertTrue("grid" in args)
                    self.assertTrue("boolean" in args)
                    self.assertTrue(args["stream"] == 0)
                    self.assertTrue(args["grid"] == "lambda x : x + 1")
                    self.assertTrue(args["debug"] == "None")
                    self.assertTrue(args["boolean"])
                    self.assertTrue(e["cat"] == "cpu_op")

        with profile(record_shapes=True) as p1:
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_kwinputs",
                [x, y],
                {"stream": "test", "grid": [1, 2], "scope": "user_scope"},
            )
            for _ in range(4):
                with cm:
                    x.add(y)
        with TemporaryFileName(mode="w+") as fname1:
            p1.export_chrome_trace(fname1)
            with open(fname1) as f1:
                j = json.load(f1)
                op_events = [
                    e
                    for e in j["traceEvents"]
                    if e.get("name", "") == "add_test_kwinputs"
                ]
                self.assertTrue(len(op_events) > 0)
                for e in op_events:
                    args = e["args"]
                    self.assertTrue("stream" not in args)
                    self.assertTrue("grid" not in args)
                    self.assertTrue(e["cat"] == "user_annotation")

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_profiler_op_event_kwargs_list_of_strings(self):
        x, y = (torch.rand((4, 4)) for _ in range(2))
        with profile(record_shapes=True) as p:
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_kwinputs_string_list",
                [x, y],
                {
                    "string_list": ["hello", "world", "test"],
                    "int_param": 42,
                    "string_param": "single_string",
                },
            )
            for _ in range(4):
                with cm:
                    x.add(y)
        with TemporaryFileName(mode="w+") as fname:
            p.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)
                op_events = [
                    e
                    for e in j["traceEvents"]
                    if e.get("name", "") == "add_test_kwinputs_string_list"
                ]
                self.assertTrue(len(op_events) > 0)
                for e in op_events:
                    args = e["args"]
                    self.assertTrue("string_list" in args)
                    self.assertTrue("int_param" in args)
                    self.assertTrue("string_param" in args)
                    self.assertEqual(args["string_list"], ["hello", "world", "test"])
                    self.assertEqual(args["int_param"], 42)
                    self.assertEqual(args["string_param"], "single_string")
                    self.assertTrue(e["cat"] == "cpu_op")

        # Test mixed types that should be filtered out
        with profile(record_shapes=True) as p1:
            cm = torch._C._profiler._RecordFunctionFast(
                "add_test_kwinputs_string_list_filtered",
                [x, y],
                {
                    "valid_string_list": ["valid1", "valid2"],
                    "mixed_list": ["string", 123],  # Should be filtered out
                    "non_string_list": [1, 2, 3],  # Should be filtered out
                    "valid_int": 100,
                },
            )
            for _ in range(4):
                with cm:
                    x.add(y)
        with TemporaryFileName(mode="w+") as fname1:
            p1.export_chrome_trace(fname1)
            with open(fname1) as f1:
                j = json.load(f1)
                op_events = [
                    e
                    for e in j["traceEvents"]
                    if e.get("name", "") == "add_test_kwinputs_string_list_filtered"
                ]
                self.assertTrue(len(op_events) > 0)
                for e in op_events:
                    args = e["args"]
                    # Only valid types should be present
                    self.assertTrue("valid_string_list" in args)
                    self.assertTrue("valid_int" in args)
                    # Invalid lists should be filtered out
                    self.assertTrue("mixed_list" not in args)
                    self.assertTrue("non_string_list" not in args)
                    # Check values
                    self.assertEqual(args["valid_string_list"], ["valid1", "valid2"])
                    self.assertEqual(args["valid_int"], 100)
                    self.assertTrue(e["cat"] == "cpu_op")

    def test_is_profiler_enabled(self):
        self.assertFalse(torch.autograd.profiler._is_profiler_enabled)

        with profile() as p:
            self.assertTrue(torch.autograd.profiler._is_profiler_enabled)

        self.assertFalse(torch.autograd.profiler._is_profiler_enabled)

        with torch.autograd.profiler.profile() as p:
            self.assertTrue(torch.autograd.profiler._is_profiler_enabled)

        self.assertFalse(torch.autograd.profiler._is_profiler_enabled)

    def test_guarded_record_function_fast(self):
        x, y = (torch.rand((4, 4)) for _ in range(2))

        with profile() as p:
            cm = torch._C._profiler._RecordFunctionFast("guarded_rff")
            for _ in range(4):
                if torch.autograd.profiler._is_profiler_enabled:
                    with cm:
                        x.add(y)
                else:
                    x.add(y)

        self.assertGreaterEqual(
            len([e for e in p.events() if e.name == "guarded_rff"]), 4
        )

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skip("This test is known to pollute other tests on a fresh build")
    def test_profiler_time_scale(self):
        MARGIN_ERROR = 0.5
        SEC_TO_US = 1000 * 1000
        # IMPORTANT: For reasons that are not yet understood, having a long idle
        # profiling window will make later CUPTI activity records (in other tests)
        # arrive with invalid timestamps, causing them to be dropped as out-of-range.
        # Empirically, WAIT_TIME should be kept <= 6.
        WAIT_TIME = 5
        with profile() as p:
            with torch.profiler.record_function("test_span"):
                for _ in range(WAIT_TIME):
                    torch.rand(4, 4)
                    time.sleep(1)
        events = p.events()

        # make sure function events are scaled appropriately
        self.assertTrue(events[0].name == "test_span")
        test_span = events[0]
        self.assertGreaterEqual(
            test_span.cpu_time / SEC_TO_US,
            WAIT_TIME - MARGIN_ERROR,
            "event out of range",
        )
        self.assertLessEqual(
            test_span.cpu_time / SEC_TO_US,
            WAIT_TIME + MARGIN_ERROR,
            "event out of range",
        )

        # make sure tracing is scaled appropriately
        with TemporaryFileName(mode="w+") as fname:
            p.export_chrome_trace(fname)
            with open(fname) as f:
                report = json.load(f)
            events = report["traceEvents"]
            for event in events:
                if event["name"] == "test_span":
                    self.assertGreaterEqual(
                        event["dur"] / SEC_TO_US,
                        WAIT_TIME - MARGIN_ERROR,
                        "profiling out of range",
                    )
                    self.assertLessEqual(
                        event["dur"] / SEC_TO_US,
                        WAIT_TIME + MARGIN_ERROR,
                        "profiling out of range",
                    )

    def _schedule_helper(self, warmup, active, repeat, acc_events=True):
        with profile(
            schedule=torch.profiler.schedule(
                skip_first=0,
                wait=0,
                warmup=warmup,
                active=active,
                repeat=repeat,
            ),
            acc_events=acc_events,
        ) as prof:
            for _ in range(100):
                torch.add(1, 2)
                prof.step()
        # print(prof.key_averages())
        for ev in prof.key_averages():
            if ev.key == "aten::add":
                return ev.count
        return 0

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_schedule_function_count(self):
        self.assertEqual(self._schedule_helper(warmup=0, active=1, repeat=1), 1)
        self.assertEqual(self._schedule_helper(warmup=0, active=5, repeat=0), 100)
        self.assertEqual(self._schedule_helper(warmup=0, active=5, repeat=10), 50)
        self.assertEqual(self._schedule_helper(warmup=1, active=5, repeat=0), 83)
        self.assertEqual(self._schedule_helper(warmup=10, active=10, repeat=4), 40)
        self.assertEqual(self._schedule_helper(warmup=50, active=1, repeat=0), 1)
        self.assertEqual(
            self._schedule_helper(warmup=0, active=5, repeat=0, acc_events=False), 0
        )
        self.assertEqual(
            self._schedule_helper(warmup=10, active=10, repeat=4, acc_events=False), 10
        )

    def _run_trace_finalization_wait_counter(self, trace_ready_error=None):
        clock_us = [0]
        counter_start_us = [0]
        durations_us = []
        exit_exception_types = []
        events = []
        wait_counter = MagicMock()
        guard = wait_counter.guard.return_value

        def counter_enter():
            counter_start_us[0] = clock_us[0]
            events.append("counter_enter")

        def counter_exit(exception_type, exception, traceback):
            durations_us.append(clock_us[0] - counter_start_us[0])
            exit_exception_types.append(exception_type)
            events.append("counter_exit")

        guard.__enter__.side_effect = counter_enter
        guard.__exit__.side_effect = counter_exit

        def on_trace_ready(profiler):
            events.append("trace_ready")
            clock_us[0] += 7
            if trace_ready_error is not None:
                raise trace_ready_error

        profiler = profile(
            activities=[ProfilerActivity.CPU],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=1, repeat=1),
            on_trace_ready=on_trace_ready,
        )
        original_stop_trace = profiler.stop_trace

        def stop_trace():
            original_stop_trace()
            events.append("stop_trace")
            clock_us[0] += 3

        def run_profile():
            with profiler:
                for _ in range(3):
                    profiler.step()

        with (
            patch.object(profiler, "stop_trace", side_effect=stop_trace),
            patch(
                "torch.profiler.profiler._WaitCounter", return_value=wait_counter
            ) as wait_counter_type,
        ):
            if trace_ready_error is None:
                run_profile()
            else:
                with self.assertRaisesRegex(
                    type(trace_ready_error), str(trace_ready_error)
                ):
                    run_profile()

        wait_counter_type.assert_called_once_with(
            "pytorch.wait_counter.profiler.trace_finalization"
        )
        wait_counter.guard.assert_called_once_with()
        guard.__enter__.assert_called_once_with()
        guard.__exit__.assert_called_once()
        return events, durations_us, exit_exception_types

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_trace_finalization_wait_counter_accounts_wall_time(self):
        events, durations_us, exit_exception_types = (
            self._run_trace_finalization_wait_counter()
        )

        self.assertEqual(
            events, ["counter_enter", "stop_trace", "trace_ready", "counter_exit"]
        )
        self.assertEqual(durations_us, [10])
        self.assertEqual(exit_exception_types, [None])

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_trace_finalization_wait_counter_accounts_wall_time_on_error(self):
        events, durations_us, exit_exception_types = (
            self._run_trace_finalization_wait_counter(
                RuntimeError("trace export failed")
            )
        )

        self.assertEqual(
            events, ["counter_enter", "stop_trace", "trace_ready", "counter_exit"]
        )
        self.assertEqual(durations_us, [10])
        self.assertEqual(exit_exception_types, [RuntimeError])

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_lazy_build_tree(self):
        with profile() as p:
            self.payload()

        stats = p._stats()
        # Test that the tree is not built
        self.assertEqual(stats.function_events_build_tree_call_duration_us, 0)
        self.assertEqual(stats.number_of_events, 0)

        # Test that the tree is built on demand
        p.events()
        self.assertGreater(stats.function_events_build_tree_call_duration_us, 0)
        self.assertGreater(stats.number_of_events, 0)

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_skip_first_wait(self):
        # Other tests test when skip_first_wait is false (default) so just test the true case
        test_schedule = torch.profiler.schedule(
            skip_first=3, wait=5, warmup=1, active=2, repeat=2, skip_first_wait=1
        )
        test_schedule_expected_outputs = [
            # repeat No. 1 begin
            # skip first 3
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            # warmup 1
            ProfilerAction.WARMUP,
            # active 1 begin
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
            # active 1 end
            # repeat No. 1 end
            # ---
            # repeat No. 2 begin
            # wait 5
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            # warmup 1
            ProfilerAction.WARMUP,
            # active 2 begin
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
            # active 2 end
            # repeat No. 2 end
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
        ]
        for step in range(len(test_schedule_expected_outputs)):
            self.assertEqual(test_schedule(step), test_schedule_expected_outputs[step])

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_python_gc_event(self):
        activities = [ProfilerActivity.CPU]

        def payload():
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            with record_function("pre_gc"):
                torch.mm(x, y)
            gc.collect()
            with record_function("post_gc"):
                torch.mm(x, y)

        def validate_json(prof, gc_collection_on):
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
                    # Find required events
                    if gc_collection_on:
                        pre_gc = next(
                            (e for e in events if e["name"] == "pre_gc"), None
                        )
                        post_gc = next(
                            (e for e in events if e["name"] == "post_gc"), None
                        )
                        python_gc_events = [
                            e for e in events if e["name"] == "Python GC"
                        ]
                        # Assert all required events are present
                        self.assertIsNotNone(pre_gc, "pre_gc event is missing")
                        self.assertIsNotNone(post_gc, "post_gc event is missing")
                        self.assertTrue(
                            len(python_gc_events) > 0, "No Python GC events found"
                        )
                        # Calculate boundaries
                        pre_gc_end = pre_gc["ts"] + pre_gc.get("dur", 0)
                        post_gc_start = post_gc["ts"]
                        # Assert at least one Python GC event is correctly placed.
                        # Other automatic GC events can happen while the profiler is
                        # active, especially during first-run initialization.
                        python_gc_events_between = [
                            e
                            for e in python_gc_events
                            if e["ts"] > pre_gc_end
                            and e["ts"] + e.get("dur", 0) < post_gc_start
                        ]
                        self.assertTrue(
                            len(python_gc_events_between) > 0,
                            "No Python GC events found between pre_gc and post_gc",
                        )
                    else:
                        python_gc_events = [
                            e for e in events if e["name"] == "Python GC"
                        ]
                        self.assertTrue(
                            len(python_gc_events) == 0,
                            "Python GC event found when flag off",
                        )

        for gc_flag in [True, False]:
            with profile(
                activities=activities,
                experimental_config=torch._C._profiler._ExperimentalConfig(
                    record_python_gc_info=gc_flag
                ),
                with_stack=True,
            ) as prof:
                payload()
            validate_json(prof, gc_flag)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_parse_kineto_results_timeout_none(self):
        """Test that _parse_kineto_results works normally without timeout."""
        with _profile(use_kineto=True) as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)

        # Access function_events to trigger parsing
        events = p.function_events
        self.assertGreater(len(events), 0)
        self.assertTrue(any("aten::mm" in e.name for e in events))

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_parse_kineto_results_timeout_large(self):
        """Test that _parse_kineto_results with a large timeout processes all events."""
        with _profile(use_kineto=True) as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)

        # Call _parse_kineto_results directly with a large timeout
        events_with_timeout = p._parse_kineto_results(p.kineto_results, timeout_s=60.0)
        events_without_timeout = p._parse_kineto_results(
            p.kineto_results, timeout_s=None
        )

        # Both should return the same number of events
        self.assertEqual(len(events_with_timeout), len(events_without_timeout))

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_parse_kineto_results_timeout_zero(self):
        """Test that _parse_kineto_results with zero timeout returns partial results and logs."""
        with _profile(use_kineto=True) as p:
            # Generate some events
            for _ in range(10):
                x = torch.randn(10, 10)
                y = torch.randn(10, 10)
                z = torch.mm(x, y)

        # Get baseline count without timeout
        events_no_timeout = p._parse_kineto_results(p.kineto_results, timeout_s=None)
        baseline_count = len(events_no_timeout)

        # With a zero timeout, we should get fewer events (or possibly zero)
        # and a warning should be logged
        import logging

        with self.assertLogs("torch.autograd.profiler", level=logging.WARNING) as cm:
            events_with_timeout = p._parse_kineto_results(
                p.kineto_results, timeout_s=0.0
            )

        # Check that we got a warning about timeout
        self.assertTrue(
            any("timed out" in msg and "partial results" in msg for msg in cm.output)
        )

        # With zero timeout, we should have fewer events than baseline
        self.assertLess(len(events_with_timeout), baseline_count)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_parse_kineto_results_timeout_fails(self):
        """Test that _parse_kineto_results fails with a negative timeout."""
        with _profile(use_kineto=True) as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)

        with self.assertRaisesRegex(ValueError, "timeout_s must be non-negative"):
            events = p._parse_kineto_results(p.kineto_results, timeout_s=-60.0)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_public_api_post_processing_timeout_none(self):
        """Test that torch.profiler.profile works normally without timeout."""
        with profile() as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)

        events = p.events()
        self.assertGreater(len(events), 0)
        self.assertTrue(any("aten::mm" in e.name for e in events))

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_public_api_post_processing_timeout_large(self):
        """Test that torch.profiler.profile with a large timeout processes all events."""
        with profile(post_processing_timeout_s=60.0) as p:
            x = torch.randn(10, 10)
            y = torch.randn(10, 10)
            z = torch.mm(x, y)

        events = p.events()
        self.assertGreater(len(events), 0)
        self.assertTrue(any("aten::mm" in e.name for e in events))

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_public_api_post_processing_timeout_zero(self):
        """Test that torch.profiler.profile with zero timeout returns partial results."""
        import logging

        with profile(post_processing_timeout_s=0.0) as p:
            for _ in range(10):
                x = torch.randn(10, 10)
                y = torch.randn(10, 10)
                z = torch.mm(x, y)

        with self.assertLogs("torch.autograd.profiler", level=logging.WARNING) as cm:
            events = p.events()

        self.assertTrue(
            any("timed out" in msg and "partial results" in msg for msg in cm.output)
        )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_public_api_post_processing_timeout_fails(self):
        """Test that torch.profiler.profile with a negative timeout fails correctly."""
        with self.assertRaisesRegex(
            ValueError, "post_processing_timeout_s must be non-negative"
        ):
            with profile(post_processing_timeout_s=-1.0) as p:
                x = torch.randn(10, 10)
                y = torch.randn(10, 10)
                z = torch.mm(x, y)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_duplicate_raises(self):
        """Same activity appearing more than once raises ValueError."""
        with self.assertRaises(ValueError):
            with profile(
                activities=[
                    ProfilerActivity.CPU,
                    {ProfilerActivity.CPU: ["CPU_OP"]},
                ],
            ) as p:
                pass

    def test_profiler_activity_config(self):
        performance_metrics = PerformanceMetricsConfig(
            metric_names=["metric_a", "metric_b"],
            sampling_interval_ms=0.5,
            lookback_window_ms=2000,
        )
        config = ProfilerActivityConfig(
            activity_types=["CUDA_RUNTIME"],
            profiler_configs=[performance_metrics],
        )
        p = profile(activities=[{ProfilerActivity.CUDA: config}])
        self.assertEqual(p.activity_configs, {ProfilerActivity.CUDA: config})

        self.assertEqual(
            _get_profiler_extensions(config.profiler_configs),
            {
                "PERFORMANCE_METRICS": "metric_a,metric_b",
                "PERFORMANCE_METRICS_SAMPLING_INTERVAL_MS": "0.5",
                "PERFORMANCE_METRICS_LOOKBACK_WINDOW_MS": "2000",
            },
        )
        self.assertEqual(
            _get_profiler_extensions(
                [PerformanceMetricsConfig(metric_names=[]), CuspyConfig()]
            ),
            {"PERFORMANCE_METRICS": ""},
        )
        cuda = MagicMock()
        cuda.current_device.return_value = 3
        with (
            patch("torch.get_device_module", return_value=cuda),
            patch("torch.profiler.profiler.prof.profile") as kineto_profile,
        ):
            p.prepare_trace()
        self.assertEqual(
            kineto_profile.call_args.kwargs["_profiler_extensions"][
                "PERFORMANCE_METRICS_DEVICE_ID"
            ],
            "3",
        )

    def _profile_with_metrics(self, activity, *other_activities):
        return profile(
            activities=[
                {
                    activity: ProfilerActivityConfig(
                        profiler_configs=[
                            PerformanceMetricsConfig(metric_names=["metric_a"])
                        ]
                    )
                },
                *other_activities,
            ]
        )

    def _prepare_with_metrics(self, p, device_module, side_effect=None):
        """Prepare ``p`` with Kineto and the device modules mocked; return the
        get_device_module mock, the profiler extensions and the warnings."""
        with (
            patch(
                "torch.get_device_module",
                return_value=device_module,
                side_effect=side_effect,
            ) as get_device_module,
            patch("torch.profiler.profiler._WARNINGS_SHOWN", set()),
            patch("torch.profiler.profiler.prof.profile") as kineto_profile,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            p.prepare_trace()
        extensions = kineto_profile.call_args.kwargs["_profiler_extensions"]
        return get_device_module, extensions, [str(w.message) for w in caught]

    @parametrize(
        "activity,device_type",
        [
            (ProfilerActivity.CUDA, "cuda"),
            (ProfilerActivity.XPU, "xpu"),
            (ProfilerActivity.MTIA, "mtia"),
            (ProfilerActivity.HPU, "hpu"),
            # PrivateUse1's name is read when the test runs.
            (ProfilerActivity.PrivateUse1, None),
        ],
        name_fn=lambda activity, device_type: device_type or "privateuse1",
    )
    def test_performance_metrics_device_of_traced_backend(self, activity, device_type):
        """The metrics device is the current device of the traced backend; a
        backend without an in-tree sampler gets the config, and a warning."""
        device_type = device_type or torch._C._get_privateuse1_backend_name()
        p = self._profile_with_metrics(activity)
        device_module = MagicMock()
        device_module.current_device.return_value = 2
        get_device_module, extensions, caught = self._prepare_with_metrics(
            p, device_module
        )
        get_device_module.assert_called_once_with(device_type)
        self.assertEqual(
            extensions,
            {"PERFORMANCE_METRICS": "metric_a", "PERFORMANCE_METRICS_DEVICE_ID": "2"},
        )
        unsampled = [m for m in caught if "time-based sampling" in m]
        self.assertEqual(len(unsampled), 0 if device_type == "cuda" else 1)

    @parametrize(
        "unavailable",
        ["no_device", "no_module", "no_current_device"],
        name_fn=lambda unavailable: unavailable,
    )
    def test_performance_metrics_device_unavailable(self, unavailable):
        """A backend without a usable device samples nothing, and a warning
        says so instead of profiling failing."""
        p = self._profile_with_metrics(ProfilerActivity.CUDA)
        if unavailable == "no_current_device":
            device_module = MagicMock(spec=["is_available"])
        else:
            device_module = MagicMock()
            device_module.is_available.return_value = False
        get_device_module, extensions, caught = self._prepare_with_metrics(
            p,
            device_module,
            side_effect=RuntimeError if unavailable == "no_module" else None,
        )
        get_device_module.assert_called_once_with("cuda")
        self.assertEqual(extensions, {"PERFORMANCE_METRICS": "metric_a"})
        self.assertTrue(any("cuda is not available" in m for m in caught))

    def test_performance_metrics_device_module_without_is_available(self):
        """An out-of-tree device module need not have is_available."""
        p = self._profile_with_metrics(ProfilerActivity.PrivateUse1)
        device_module = MagicMock(spec=["current_device"])
        device_module.current_device.return_value = 1
        _, extensions, _ = self._prepare_with_metrics(p, device_module)
        self.assertEqual(extensions["PERFORMANCE_METRICS_DEVICE_ID"], "1")

    @parametrize(
        "metrics_activity,traced_activity,traced,available",
        [
            (ProfilerActivity.XPU, ProfilerActivity.CUDA, "cuda", True),
            (ProfilerActivity.MTIA, ProfilerActivity.XPU, "xpu", True),
            (ProfilerActivity.XPU, ProfilerActivity.CUDA, "cuda", False),
        ],
        name_fn=lambda metrics_activity, traced_activity, traced, available: (
            f"{traced}_traced" + ("" if available else "_unavailable")
        ),
    )
    def test_performance_metrics_sampled_on_traced_backend(
        self, metrics_activity, traced_activity, traced, available
    ):
        """Kineto traces only the first device backend, so metrics are sampled on
        it; a config in another backend's group gets a warning."""
        p = self._profile_with_metrics(metrics_activity, traced_activity)
        device_module = MagicMock()
        device_module.is_available.return_value = available
        device_module.current_device.return_value = 1
        get_device_module, extensions, caught = self._prepare_with_metrics(
            p, device_module
        )
        get_device_module.assert_called_once_with(traced)
        self.assertEqual(
            extensions.get("PERFORMANCE_METRICS_DEVICE_ID"), "1" if available else None
        )
        untraced = [m for m in caught if f"only {traced} is traced" in m]
        self.assertEqual(len(untraced), 1)

    @parametrize(
        "other_activities,expected",
        [
            ((ProfilerActivity.CUDA,), {"PERFORMANCE_METRICS_DEVICE_ID": "3"}),
            ((), {}),
        ],
        name_fn=lambda other_activities, expected: (
            "with_device" if other_activities else "cpu_only"
        ),
    )
    def test_performance_metrics_device_for_cpu_group(self, other_activities, expected):
        """A CPU group takes the device activity profiled next to it; with none,
        nothing is sampled and a warning says so."""
        p = self._profile_with_metrics(ProfilerActivity.CPU, *other_activities)
        device_module = MagicMock()
        device_module.current_device.return_value = 3
        get_device_module, extensions, caught = self._prepare_with_metrics(
            p, device_module
        )
        self.assertEqual(extensions, {"PERFORMANCE_METRICS": "metric_a", **expected})
        cpu_only = [m for m in caught if "only CPU activity is profiled" in m]
        if other_activities:
            get_device_module.assert_called_once_with("cuda")
            self.assertEqual(cpu_only, [])
        else:
            get_device_module.assert_not_called()
            self.assertEqual(len(cpu_only), 1)

    def test_performance_metrics_config_in_several_groups_warns(self):
        """Configs in several groups are merged as before, with a warning."""
        activities = [
            {
                ProfilerActivity.CPU: ProfilerActivityConfig(
                    profiler_configs=[
                        PerformanceMetricsConfig(
                            metric_names=["metric_a"], sampling_interval_ms=2.0
                        )
                    ]
                ),
                ProfilerActivity.CUDA: ProfilerActivityConfig(
                    profiler_configs=[
                        PerformanceMetricsConfig(metric_names=["metric_b"])
                    ]
                ),
            }
        ]
        with (
            patch("torch.profiler.profiler._WARNINGS_SHOWN", set()),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            p = profile(activities=activities)
        self.assertTrue(any("more than one activity" in str(w.message) for w in caught))
        device_module = MagicMock()
        device_module.current_device.return_value = 0
        _, extensions, _ = self._prepare_with_metrics(p, device_module)
        self.assertEqual(
            extensions,
            {
                "PERFORMANCE_METRICS": "metric_b",
                "PERFORMANCE_METRICS_SAMPLING_INTERVAL_MS": "2.0",
                "PERFORMANCE_METRICS_DEVICE_ID": "0",
            },
        )

    def test_cuspy_reads_performance_metrics_from_cuda_group_only(self):
        """Cuspy does not pass the config to Kineto, so it may sit in a trace of
        several device backends, but only the CUDA group's config is read."""
        p = profile(
            activities=[
                {
                    ProfilerActivity.CPU: ProfilerActivityConfig(
                        profiler_configs=[
                            PerformanceMetricsConfig(metric_names=["metric_a"])
                        ]
                    )
                },
                {
                    ProfilerActivity.CUDA: ProfilerActivityConfig(
                        profiler_configs=[CuspyConfig()]
                    )
                },
                ProfilerActivity.XPU,
            ]
        )
        observer_module = types.ModuleType("torch.profiler._cuspy.observers.profiler")
        observer = MagicMock(return_value=object())
        observer_module.ProfilerObserver = observer
        with (
            patch("torch.profiler.profiler.prof.profile"),
            patch.dict(
                sys.modules,
                {"torch.profiler._cuspy.observers.profiler": observer_module},
            ),
            patch("torch.profiler.profiler.prof._set_active_cuspy_profiler_observer"),
            patch("torch.profiler.profiler._WARNINGS_SHOWN", set()),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            p.prepare_trace()
        self.assertTrue(
            any("move it to the CUDA group" in str(w.message) for w in caught)
        )
        self.assertEqual(observer.call_args.kwargs["pm_metrics"], [])

    def test_cuspy_config_routes_performance_metrics(self):
        performance_metrics = PerformanceMetricsConfig(
            metric_names=["metric_a", "metric_b"],
            sampling_interval_ms=0.5,
            lookback_window_ms=2000,
        )
        cuspy_config = CuspyConfig(
            enable_cuda_sync_events=True,
            enable_environment_counters=True,
            enable_graph_dependencies=False,
        )
        p = profile(
            activities=[
                ProfilerActivity.CPU,
                {
                    ProfilerActivity.CUDA: ProfilerActivityConfig(
                        profiler_configs=[performance_metrics, cuspy_config]
                    )
                },
            ],
            experimental_config=_ExperimentalConfig(
                custom_profiler_config=json.dumps(
                    {
                        "enable_cuda_sync_events": False,
                        "enable_environment_counters": True,
                        "enable_graph_dependencies": True,
                    }
                )
            ),
        )
        observer = MagicMock(return_value=object())
        observer_module = types.ModuleType("torch.profiler._cuspy.observers.profiler")
        observer_module.ProfilerObserver = observer

        with (
            patch("torch.profiler.profiler.prof.profile") as kineto_profile,
            patch.dict(
                sys.modules,
                {"torch.profiler._cuspy.observers.profiler": observer_module},
            ),
            patch("torch.profiler.profiler.prof._set_active_cuspy_profiler_observer"),
        ):
            p.prepare_trace()

        self.assertEqual(kineto_profile.call_args.kwargs["_profiler_extensions"], {})
        self.assertEqual(
            observer.call_args.kwargs["pm_metrics"], ["metric_a", "metric_b"]
        )
        self.assertTrue(observer.call_args.kwargs["enable_cuda_sync"])
        self.assertTrue(observer.call_args.kwargs["enable_environment_counters"])
        self.assertFalse(observer.call_args.kwargs["enable_graph_dependencies"])
        self.assertEqual(observer.call_args.kwargs["pm_sampling_interval_ms"], 0.5)
        self.assertEqual(observer.call_args.kwargs["pm_lookback_window_ms"], 2000)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_invalid_type_name(self):
        """Invalid activity type name raises RuntimeError."""
        with self.assertRaises(RuntimeError):
            with profile(
                activities=[{ProfilerActivity.CPU: ["NONEXISTENT_TYPE"]}],
            ) as p:
                x = torch.randn(10, 10)
                y = torch.mm(x, x)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @parametrize("name", ["XPU_RUNTIME", "XPU_DRIVER"])
    def test_activity_filter_xpu_host_type_in_cpu_group_deprecated(self, name):
        """A CPU dict still accepts the host-side XPU types, with a warning."""
        with (
            set_warn_always_context(True),
            self.assertWarnsRegex(UserWarning, "ProfilerActivity.CPU is deprecated"),
        ):
            with profile(activities=[{ProfilerActivity.CPU: [name]}]):
                torch.randn(2)

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(IS_WINDOWS, "can't use os.fork() on Windows")
    # The child deadlocks once the parent has run an XPU profiling session,
    # which earlier tests in this file do on XPU builds.
    @unittest.skipIf(
        TEST_XPU,
        "os.fork() deadlocks after Kineto XPU init! Refer https://github.com/intel/torch-xpu-ops/issues/5287",
    )
    def test_forked_process(self):
        def validate_forked_json(profiler):
            nonlocal cpu_op_found, parent_tid, child_pid
            with TemporaryFileName(mode="w+") as fname:
                profiler.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
                    for event in events:
                        if "cat" in event and event["cat"] == "cpu_op":
                            self.assertEqual(event["pid"], child_pid)
                            self.assertNotEqual(event["tid"], parent_tid)
                            cpu_op_found = True

        cpu_op_found = False
        parent_tid = threading.current_thread().ident
        with profile(activities=[ProfilerActivity.CPU]) as p:
            self.payload()
        pid = os.fork()
        if pid == 0:
            child_pid = os.getpid()
            with profile(activities=[ProfilerActivity.CPU]) as p:
                self.payload()
            validate_forked_json(p)
            self.assertTrue(cpu_op_found)
            os._exit(0)
        else:
            os.waitpid(pid, 0)

    def test_cpu_only_profiler_ignores_stale_is_kineto_stopped(self):
        """A CPU-only profiler should not enter DEVICE_STOPPED even if
        _is_kineto_stopped returns True (e.g. stale flag from a previous
        device profiler)."""
        p = profile(
            activities=[ProfilerActivity.CPU],
            schedule=torch.profiler.schedule(wait=0, warmup=1, active=2),
        )
        with patch("torch.autograd._is_kineto_stopped", return_value=True):
            p.start()
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)
            p.stop()

    def test_init_for_cuda_graphs_traces_cuda(self):
        from torch.profiler._utils import _init_for_cuda_graphs

        cupti = {ProfilerActivity.CPU, ProfilerActivity.CUDA}
        with (
            patch("torch.profiler.profile") as profile_mock,
            patch("torch.profiler.supported_activities", return_value=cupti),
            patch("torch.version.cuda", "12.8"),
        ):
            _init_for_cuda_graphs()
        profile_mock.assert_called_once_with(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        )

        # ROCm has no CUPTI to initialize.
        with (
            patch("torch.profiler.profile") as profile_mock,
            patch("torch.profiler.supported_activities", return_value=cupti),
            patch("torch.version.cuda", None),
        ):
            _init_for_cuda_graphs()
        profile_mock.assert_not_called()


class SimpleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class MockNode:
    def __init__(self, name, children) -> None:
        self.name = name
        self.children = [MockNode(name, i) for name, i in children.items()]


class TestProfilerDevice(TestCase):
    """Tests that should run on multiple backends (CPU, CUDA, XPU, etc.)."""

    hw_classification = HardwareClassification.ACCELERATOR

    def payload(self, device="cpu", tensor_size=10):
        x = torch.randn(tensor_size, tensor_size).to(device)
        y = torch.randn(tensor_size, tensor_size).to(device)
        z = torch.mm(x, y)
        z = z + y

    def _check_stats(self, profiler_stats):
        self.assertGreater(profiler_stats.profiling_window_duration_sec, 0)
        self.assertGreater(profiler_stats.number_of_events, 0)
        self.assertGreater(profiler_stats.profiler_prepare_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_enable_call_duration_us, 0)
        self.assertGreater(profiler_stats.profiler_disable_call_duration_us, 0)
        self.assertGreater(profiler_stats.parse_kineto_call_duration_us, 0)
        self.assertGreater(
            profiler_stats.function_events_build_tree_call_duration_us, 0
        )

    def _check_all_gpu_present(self, gpu_dict, max_gpu_count):
        for i in range(max_gpu_count):
            self.assertEqual(gpu_dict["GPU " + str(i)], 1)

    def _is_secondary_profiler_event(self, traceEvent):
        # On an XPU build the trace contains, in addition to the
        # "PyTorch Profiler (0)" instance, the XPU profiler instance
        # "__xpu_profiler__ (N)" plus its own "Iteration Start: __xpu_profiler__"
        # marker. These are emitted regardless of which activities are requested
        # and are not bounded by the PyTorch profiler window, so they must be
        # ignored when validating the trace.
        name = traceEvent.get("name", "")
        return name.startswith(
            ("__xpu_profiler__", "Iteration Start: __xpu_profiler__")
        )

    def _validate_basic_json(self, traceEvents, device_available=False):
        MAX_GPU_COUNT = 8

        def _find_event(name):
            for event in traceEvents:
                if event.get("name") == name:
                    return event
            return None

        traceEventProfiler = _find_event("PyTorch Profiler (0)")
        recordStart = _find_event("Iteration Start: PyTorch Profiler")
        recordEnd = _find_event("Record Window End")

        self.assertIsNotNone(
            traceEventProfiler, "missing 'PyTorch Profiler (0)' trace event"
        )
        self.assertIsNotNone(
            recordStart, "missing 'Iteration Start: PyTorch Profiler' trace event"
        )
        self.assertIsNotNone(recordEnd, "missing 'Record Window End' trace event")

        self.assertGreaterEqual(
            traceEventProfiler["ts"],
            recordStart["ts"],
            "Profiler starts before record!",
        )
        self.assertLessEqual(
            traceEventProfiler["ts"] + traceEventProfiler["dur"],
            recordEnd["ts"],
            "Profiler ends after record end!",
        )

        gpu_dict = collections.defaultdict(int)
        for i, traceEvent in enumerate(traceEvents):
            if traceEvent is recordStart or traceEvent is recordEnd:
                continue
            # Skip the secondary device profiler instance, which lives outside the
            # PyTorch profiler window and would otherwise trip the bounds checks.
            if self._is_secondary_profiler_event(traceEvent):
                continue
            if "ts" in traceEvent:
                self.assertGreaterEqual(
                    traceEvent["ts"],
                    traceEventProfiler["ts"],
                    "Trace event is out of bounds",
                )
            if "dur" in traceEvent:
                self.assertLessEqual(
                    traceEvent["ts"] + traceEvent["dur"],
                    recordEnd["ts"],
                    "Trace event ends too late!",
                )
            gpu_value = traceEvent.get("args", {}).get("labels", None)
            if gpu_value and "GPU" in gpu_value:
                gpu_dict[gpu_value] += 1
                kExceedMaxPid = 5000000
                self.assertTrue(
                    traceEvents[i + 1]["args"]["sort_index"]
                    == kExceedMaxPid + int(gpu_value.split()[1])
                )

    def _test_chrome_trace_basic_helper(self, device):
        x, y = (torch.rand(4, 4).to(device) for _ in range(2))
        device_type = device.split(":")[0]
        device_available = device_type != "cpu"

        with profile(with_stack=True) as p:
            torch.add(x, y)
        with TemporaryFileName(mode="w+") as fname:
            p.export_chrome_trace(fname)
            with open(fname) as f:
                report = json.load(f)
                self._validate_basic_json(report["traceEvents"], device_available)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_kineto(self, device):
        device_type = device.split(":")[0]
        with _profile(use_device=device_type, use_kineto=True):
            self.payload(device=device)

        with _profile(use_device=device_type, use_kineto=True) as p:
            self.payload(device=device)

        self.assertTrue("aten::mm" in str(p))

        output = p.key_averages().table(
            sort_by="self_device_time_total"
            if device_type != "cpu"
            else "self_cpu_time_total",
            row_limit=-1,
        )
        found_gemm = False
        found_memcpy = False
        found_mm = False
        for e in p.function_events:
            if "aten::mm" in e.name:
                found_mm = True
            if "gemm" in e.name.lower() or "Cijk" in e.name:
                found_gemm = True
            # Only a device-side copy counts on CUDA and ROCm; the CPU runtime
            # call (cudaMemcpyAsync, hipMemcpyWithStream) is named memcpy too.
            if "memcpy" in e.name.lower() and (
                device_type == "xpu" or e.device_type != DeviceType.CPU
            ):
                found_memcpy = True
        if device_type in ("cuda", "xpu"):
            self.assertTrue(found_gemm)
            self.assertTrue(found_memcpy)
        else:
            self.assertTrue(found_mm)
        self._check_stats(p._stats)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_trace_only_export_matches_default(self, device):
        """trace_only=True must produce the same chrome trace metadata as the default path."""
        device_type = device.split(":")[0]
        activities = get_profiler_activities(device_type)

        def profile_and_export(trace_only):
            with profile(
                activities=activities,
                record_shapes=True,
                experimental_config=_ExperimentalConfig(trace_only=trace_only),
            ) as prof:
                self.payload(device=device)
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    return json.load(f)

        # Warmup: ensures dynamo compilation and device init don't skew comparison
        profile_and_export(trace_only=False)

        default_trace = profile_and_export(trace_only=False)
        trace_only_trace = profile_and_export(trace_only=True)

        def get_cpu_op_metadata(trace_data):
            result = {}
            for ev in trace_data.get("traceEvents", []):
                if ev.get("cat") == "cpu_op":
                    name = ev.get("name", "")
                    args = ev.get("args", {})
                    if name not in result:
                        result[name] = set(args.keys())
                    else:
                        result[name] |= set(args.keys())
            return result

        default_meta = get_cpu_op_metadata(default_trace)
        trace_only_meta = get_cpu_op_metadata(trace_only_trace)

        self.assertEqual(
            sorted(default_meta.keys()),
            sorted(trace_only_meta.keys()),
            "cpu_op event names should match",
        )
        for op in default_meta:
            missing = default_meta[op] - trace_only_meta.get(op, set()) - {"Call stack"}
            self.assertEqual(
                missing,
                set(),
                lambda msg: f"{msg}\n{op}: metadata keys missing in trace_only: {missing}",
            )

        if device_type != "cpu":

            def count_by_cat(trace_data):
                return collections.Counter(
                    ev.get("cat", "") for ev in trace_data.get("traceEvents", [])
                )

            default_counts = count_by_cat(default_trace)
            trace_only_counts = count_by_cat(trace_only_trace)
            for cat in ("kernel", "ac2g"):
                self.assertGreater(
                    default_counts[cat],
                    0,
                    lambda msg: f"{msg}\nexpected {cat} events in default trace",
                )
                self.assertEqual(
                    default_counts[cat],
                    trace_only_counts[cat],
                    lambda msg: f"{msg}\n{cat} event count mismatch",
                )

        # events() must raise in trace_only mode
        with profile(
            activities=[ProfilerActivity.CPU],
            experimental_config=_ExperimentalConfig(trace_only=True),
        ) as prof:
            self.payload()
        with self.assertRaises(RuntimeError):
            prof.events()

        # trace_only + with_stack should warn and disable trace_only
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with profile(
                activities=[ProfilerActivity.CPU],
                with_stack=True,
                experimental_config=_ExperimentalConfig(trace_only=True),
            ) as prof:
                self.payload()
            self.assertTrue(any("trace_only" in str(x.message) for x in w))
            # Should fall back to normal path
            prof.events()

    @parametrize("use_kineto", [False, True])
    def test_profiler_tracing(self, device, use_kineto):
        if device.startswith("xpu") and not use_kineto:
            self.skipTest("Legacy profiling is not supported on XPU")
        if use_kineto and not kineto_available():
            self.skipTest("Kineto is required")
        device_type = device.split(":")[0]

        with _profile(use_device=device_type, use_kineto=use_kineto) as prof:
            t1, t2 = torch.ones(1, device=device), torch.ones(1, device=device)
            torch.add(t1, t2)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            # read the trace and expect valid json
            # if the JSON generated by export_chrome_trace is not valid, this will throw and fail the test.
            with open(fname) as f:
                json.load(f)

        # test empty trace
        with _profile(use_device=device_type, use_kineto=use_kineto) as prof:
            pass
        # saving an empty trace
        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            if use_kineto:
                with open(fname) as f:
                    contents = json.load(f)
                    # Some builds may not have logger observer
                    # so skip if not
                    if "WARNING" in contents:
                        found_empty_warning = False
                        for warning in contents["WARNING"]:
                            if "No Valid Trace Events" in warning:
                                found_empty_warning = True
                        self.assertTrue(found_empty_warning)

    def test_memory_profiler(self, device):
        device_type = device.split(":")[0]

        def run_profiler(tensor_creation_fn):
            with _profile(
                profile_memory=True,
                record_shapes=True,
                use_kineto=kineto_available(),
            ) as prof:
                x = None
                with record_function("test_user_scope_alloc"):
                    x = tensor_creation_fn()
                with record_function("test_user_scope_dealloc"):
                    del x
            return prof.key_averages(group_by_input_shape=True)

        def check_metrics(stats, metric, allocs=None, deallocs=None):
            stat_metrics = {}
            for stat in stats:
                stat_metrics[stat.key] = getattr(stat, metric)
            if allocs is not None:
                for alloc_fn in allocs:
                    self.assertTrue(alloc_fn in stat_metrics)
                    self.assertGreater(
                        stat_metrics[alloc_fn],
                        0,
                        lambda msg: f"{msg}\nalloc_fn = {alloc_fn}",
                    )
            if deallocs is not None:
                for dealloc_fn in deallocs:
                    self.assertTrue(dealloc_fn in stat_metrics)
                    self.assertLess(
                        stat_metrics[dealloc_fn],
                        0,
                        lambda msg: f"{msg}\nalloc_fn = {dealloc_fn}",
                    )

        def create_cpu_tensor():
            return torch.rand(10, 10)

        def create_device_tensor():
            return torch.rand(10, 10).to(device)

        def create_mkldnn_tensor():
            return torch.rand(10, 10, dtype=torch.float32).to_mkldnn()

        stats = run_profiler(create_cpu_tensor)
        check_metrics(
            stats,
            "cpu_memory_usage",
            allocs=[
                "aten::empty",
                "aten::rand",
                "test_user_scope_alloc",
            ],
            deallocs=[
                "test_user_scope_dealloc",
            ],
        )

        if kineto_available():
            with TemporaryFileName(mode="w+") as fname:
                with profile(profile_memory=True) as prof:
                    x = None
                    with record_function("test_user_scope_alloc"):
                        x = create_cpu_tensor()
                    with record_function("test_user_scope_dealloc"):
                        del x
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    trace = json.load(f)
                    if "traceEvents" not in trace:
                        raise AssertionError("Expected 'traceEvents' in trace")
                    events = trace["traceEvents"]
                    found_memory_events = False
                    for evt in events:
                        if "name" not in evt:
                            raise AssertionError("Expected 'name' in event")
                        if evt["name"] == "[memory]":
                            found_memory_events = True
                            if "args" not in evt:
                                raise AssertionError("Expected 'args' in memory event")
                            if "Addr" not in evt["args"]:
                                raise AssertionError("Expected 'Addr' in event args")
                            if "Device Type" not in evt["args"]:
                                raise AssertionError(
                                    "Expected 'Device Type' in event args"
                                )
                            if "Device Id" not in evt["args"]:
                                raise AssertionError(
                                    "Expected 'Device Id' in event args"
                                )
                            if "Bytes" not in evt["args"]:
                                raise AssertionError("Expected 'Bytes' in event args")

                            if "dur" in evt["args"]:
                                raise AssertionError("Unexpected 'dur' in event args")
                            if "cat" in evt["args"]:
                                raise AssertionError("Unexpected 'cat' in event args")
                    if not found_memory_events:
                        raise AssertionError("Expected to find memory events")

        if device_type != "cpu":
            create_device_tensor()
            stats = run_profiler(create_device_tensor)
            check_metrics(
                stats,
                "device_memory_usage",
                allocs=[
                    "test_user_scope_alloc",
                    "aten::to",
                    "aten::empty_strided",
                ],
                deallocs=[
                    "test_user_scope_dealloc",
                ],
            )
            check_metrics(
                stats,
                "cpu_memory_usage",
                allocs=[
                    "aten::rand",
                    "aten::empty",
                ],
            )

        if torch.backends.mkldnn.is_available():
            create_mkldnn_tensor()
            stats = run_profiler(create_mkldnn_tensor)
            check_metrics(
                stats,
                "cpu_memory_usage",
                allocs=[
                    "test_user_scope_alloc",
                    "aten::rand",
                    "aten::empty",
                    "aten::to_mkldnn",
                ],
                deallocs=[
                    "test_user_scope_dealloc",
                ],
            )

        with _profile(profile_memory=True, use_kineto=kineto_available()) as prof:
            x = torch.rand(10, 10)
            del x
            if device_type != "cpu":
                y = torch.rand(10, 10).to(device)
                del y
            gc.collect()
        stats = prof.key_averages(group_by_input_shape=True)
        check_metrics(
            stats,
            "cpu_memory_usage",
            allocs=["aten::rand", "aten::empty"],
            deallocs=["[memory]"],
        )
        if device_type != "cpu":
            check_metrics(stats, "device_memory_usage", deallocs=["[memory]"])

    def test_flops(self, device):
        device_type = device.split(":")[0]
        model = torch.nn.Sequential(
            nn.Conv2d(16, 33, 18),
            nn.ReLU(),
            nn.Linear(243, 243),
            nn.ReLU(),
        )
        inputs = torch.randn(40, 16, 18, 260)
        with _profile(
            record_shapes=True, with_flops=True, use_kineto=kineto_available()
        ) as prof:
            model(inputs)
        profiler_output = prof.key_averages(group_by_input_shape=True).table(
            sort_by="cpu_time_total", row_limit=10
        )
        self.assertRegex(profiler_output, "Total M?FLOPs")
        if not kineto_available() or device_type == "cpu":
            return

        with profile(
            activities=get_profiler_activities(device_type),
            record_shapes=True,
            with_flops=True,
        ) as kineto_profiler:
            model(inputs)
        profiler_output = kineto_profiler.key_averages().table(
            sort_by="self_device_time_total", row_limit=-1
        )
        self.assertRegex(profiler_output, "Total M?FLOPs")

    @patch.dict(os.environ, {"KINETO_USE_DAEMON": "1"})
    @patch.dict(os.environ, {"KINETO_DAEMON_INIT_DELAY_S": "1"})
    def test_kineto_profiler_api(self, device):
        device_type = device.split(":")[0]
        called_num = [0]

        use_device = device_type != "cpu"
        with profile(activities=supported_activities()):
            self.payload(device=device)

        def trace_handler(p):
            output = p.key_averages().table(
                sort_by="self_device_time_total"
                if use_device
                else "self_cpu_time_total",
                row_limit=-1,
            )
            called_num[0] += 1

        initial_step = KinetoStepTracker.current_step()

        with profile(
            activities=supported_activities(),
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=2),
            on_trace_ready=trace_handler,
        ) as p:
            for _ in range(8):
                self.payload(device=device)
                p.step()

        self.assertEqual(called_num[0], 2)
        self.assertEqual(KinetoStepTracker.current_step(), initial_step + 8)

        with profile(activities=supported_activities()) as p:
            self.payload(device=device)
            self.payload(device=device)
        output = p.key_averages().table(
            sort_by="self_device_time_total" if use_device else "self_cpu_time_total",
            row_limit=-1,
        )

        test_schedule = torch.profiler.schedule(
            skip_first=3, wait=2, warmup=1, active=4, repeat=2
        )
        test_schedule_expected_outputs = [
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.WARMUP,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.WARMUP,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
            ProfilerAction.NONE,
        ]
        for step in range(len(test_schedule_expected_outputs)):
            self.assertEqual(test_schedule(step), test_schedule_expected_outputs[step])

    @patch.dict(os.environ, {"KINETO_USE_DAEMON": "1"})
    @patch.dict(os.environ, {"KINETO_DAEMON_INIT_DELAY_S": "1"})
    def test_kineto_profiler_multiple_steppers(self, device):
        device_type = device.split(":")[0]
        niters = 8
        net = SimpleNet()
        opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
        opt.zero_grad()
        inputs = torch.rand(10)

        with profile(activities=supported_activities()):
            self.payload(device=device)

        def optimizer_step():
            """This simulates a step() hook in the optimizer"""
            KinetoStepTracker.increment_step("yet_another_step")

        initial_step = KinetoStepTracker.current_step()

        def run_batch():
            out = net(inputs)
            loss = torch.nn.functional.cross_entropy(out, torch.rand(2))
            loss.backward()
            opt.step()
            optimizer_step()

        try:
            for _ in range(niters):
                run_batch()

            with profile(
                activities=supported_activities(),
                schedule=torch.profiler.schedule(wait=1, warmup=1, active=2),
            ) as p:
                for _ in range(niters):
                    run_batch()
                    p.step()

            self.assertEqual(
                KinetoStepTracker.current_step(), initial_step + 2 * niters
            )
        finally:
            # KinetoStepTracker is global across device-specialized test runs.
            KinetoStepTracker.erase_step_count("yet_another_step")

    @patch.dict(os.environ, {"KINETO_USE_DAEMON": "1"})
    @patch.dict(os.environ, {"KINETO_DAEMON_INIT_DELAY_S": "1"})
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_kineto_profiler_with_environment_variable(self, device):
        device_type = device.split(":")[0]
        script = """
import torch
import torch.nn as nn
from torch.profiler import supported_activities, profile, ProfilerActivity
from torch.autograd.profiler import KinetoStepTracker

class SimpleNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 2)

    def forward(self, x):
        return self.fc2(self.fc1(x))


def payload(device="cpu"):
    x = torch.randn(10, 10).to(device)
    y = torch.randn(10, 10).to(device)
    z = torch.mm(x, y)
    z = z + y

niters = 8
device = "cpu"
for act in supported_activities():
    if act != ProfilerActivity.CPU:
        device = act.name.lower()
        break
net = SimpleNet()
opt = torch.optim.SGD(net.parameters(), lr=0.01)
opt.zero_grad()
inputs = torch.rand(10)

with profile(activities=supported_activities()):
    payload(device=device)

initial_step = KinetoStepTracker.current_step()

def run_batch():
    out = net(inputs)
    loss = torch.nn.functional.cross_entropy(out, torch.rand(2))
    loss.backward()
    opt.step()

for _ in range(niters):
    run_batch()

with profile(
    activities=supported_activities(),
    schedule=torch.profiler.schedule(
        wait=1,
        warmup=1,
        active=2),
) as p:
    for _ in range(niters):
        run_batch()
        p.step()
if KinetoStepTracker.current_step() != initial_step + 2 * niters:
    raise AssertionError(f"Expected step {initial_step + 2 * niters}, got {KinetoStepTracker.current_step()}")
"""
        try:
            subprocess.check_output(
                [sys.executable, "-W", "always", "-c", script],
                cwd=os.path.dirname(os.path.realpath(__file__)),
            )
        except subprocess.CalledProcessError as e:
            if e.returncode != 0:
                self.assertTrue(
                    False,
                    "Kineto is not working properly with the Dynolog environment variable",
                )

    @onlyAccelerator
    def test_event_list(self, device):
        device_type = device.split(":")[0]
        x, y = (torch.rand((4, 4), requires_grad=True, device=device) for _ in range(2))
        with profile(with_stack=True) as p:
            z = (x @ y).relu().sum()
            z.backward()

        event_list = torch.autograd.profiler_util.EventList(p.events())

        with TemporaryFileName(mode="w+") as fname:
            event_list.export_chrome_trace(fname)
            with open(fname) as f:
                json.load(f)

        event_list.table()

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_basic_chrome_trace(self, device):
        device_type = device.split(":")[0]
        self._test_chrome_trace_basic_helper(device)

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_user_annotation(self, device):
        device_type = device.split(":")[0]
        with profile(activities=supported_activities()) as p:
            with torch.profiler.record_function("test_user_annotation"):
                self.payload(device=device)

        for evt in p.key_averages():
            if evt.key == "test_user_annotation":
                self.assertTrue(evt.is_user_annotation)
            else:
                self.assertFalse(evt.is_user_annotation)

    @onlyAccelerator
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_basic_profile(self, device):
        device_type = device.split(":")[0]
        x = torch.randn(4, device=device)
        with torch.profiler.profile(with_stack=True) as p:
            x *= 2
        names = [e.name for e in p.events()]
        for name in names:
            if name.startswith("aten") and name != "aten::mul_":
                self.assertTrue(False, "Found unexpected event: " + name)
        self.assertTrue("aten::mul_" in names)

    @onlyAccelerator
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_dynamic_toggle(self, device):
        device_type = device.split(":")[0]
        gpu_activity = getattr(ProfilerActivity, device_type.upper(), None)
        if gpu_activity not in supported_activities():
            self.skipTest(f"{device_type.upper()} profiling is not supported")
        activities = get_profiler_activities(device_type)
        with profile(activities=activities) as p:
            with torch.profiler.record_function("test_user_annotation"):
                x, y = (torch.rand(4, 4).to(device) for _ in range(2))
                torch.add(x, y)

        self.assertTrue(any("aten" in e.name for e in p.events()))

        self.assertTrue(any(device_type in e.name.lower() for e in p.events()))

        self.assertTrue(any("kernel" in e.name.lower() for e in p.events()))

        with profile(activities=activities) as p1:
            p1.toggle_collection_dynamic(False, [gpu_activity])
            with torch.profiler.record_function("test_user_annotation"):
                x, y = (torch.rand(4, 4).to(device) for _ in range(2))
                torch.add(x, y)

        self.assertTrue(any("aten" in e.name for e in p1.events()))

        self.assertTrue(all(device_type not in e.name for e in p1.events()))

        self.assertTrue(all("kernel" not in e.name.lower() for e in p1.events()))

        with profile(activities=activities) as p2:
            p2.toggle_collection_dynamic(False, activities)
            with torch.profiler.record_function("test_user_annotation"):
                x, y = (torch.rand(4, 4).to(device) for _ in range(2))
                torch.add(x, y)
        self.assertTrue(len(p2.events()) == 0)

    @onlyAccelerator
    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @unittest.skipIf(
        "RelWithAssert" in torch.__config__.show(),
        "failing in debug build, see https://github.com/pytorch/pytorch/pull/150059 for example",
    )
    def test_profile_all_threads(self, device):
        profiling_started = threading.Event()
        profiling_ended = threading.Event()
        n_rep = 5

        def prep_inputs():
            return [torch.randn(1024, 1024, device=device) for _ in range(2)]

        def main_thread_fn(profile_all_threads, returned_events):
            x, y = prep_inputs()
            experimental_config = torch._C._profiler._ExperimentalConfig(
                profile_all_threads=profile_all_threads
            )
            with torch.profiler.profile(
                experimental_config=experimental_config, record_shapes=True
            ) as p:
                profiling_started.set()
                for _ in range(n_rep):
                    _ = x @ y
                profiling_ended.wait()
            returned_events.append(p.events())

        def side_thread_fn():
            x, y = prep_inputs()
            profiling_started.wait()
            for _ in range(n_rep):
                _ = x @ y
            profiling_ended.set()

        def main_with_thread_fn(profile_all_threads):
            x, y = prep_inputs()
            experimental_config = torch._C._profiler._ExperimentalConfig(
                profile_all_threads=profile_all_threads
            )
            with torch.profiler.profile(
                experimental_config=experimental_config, record_shapes=True
            ) as p:
                side_thread = threading.Thread(target=side_thread_fn)
                side_thread.start()
                for _ in range(n_rep):
                    _ = x @ y
                side_thread.join()
            return p.events()

        for profile_all_threads in (True, False):
            returned_events = []
            main_thread = threading.Thread(
                target=main_thread_fn, args=(profile_all_threads, returned_events)
            )
            side_thread = threading.Thread(target=side_thread_fn)
            main_thread.start()
            side_thread.start()
            main_thread.join()
            side_thread.join()

            def verify_events(events):
                mm_events = collections.defaultdict(int)
                for e in events:
                    if e.name == "aten::mm":
                        mm_events[e.thread] += 1
                        self.assertEqual(e.input_shapes, [[1024, 1024], [1024, 1024]])
                self.assertEqual(len(mm_events), 1 + int(profile_all_threads))
                for v in mm_events.values():
                    self.assertEqual(v, n_rep)

            verify_events(returned_events[0])
            events = main_with_thread_fn(profile_all_threads)
            verify_events(events)

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_profiler(self, device):
        """Basic test for torch.profiler.profile API."""
        device_type = device.split(":")[0]
        use_device = device_type != "cpu"
        activities = get_profiler_activities(device_type)
        with profile(activities=activities) as p:
            self.payload(device=device)
        events = p.events()
        self.assertGreater(len(events), 0)
        found_mm = False
        for e in events:
            if "aten::mm" in e.name:
                found_mm = True
        self.assertTrue(found_mm)
        if use_device:
            from torch._C import _get_privateuse1_backend_name

            device_type_enum = getattr(DeviceType, device_type.upper(), None)
            if (
                device_type_enum is None
                and device_type == _get_privateuse1_backend_name()
            ):
                device_type_enum = DeviceType.PrivateUse1
            gpu_events = [e for e in events if e.device_type == device_type_enum]
            self.assertGreater(len(gpu_events), 0, "No GPU events captured by profiler")

    @onlyAccelerator
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_nonmember_type_name(self, device):
        """Activity type name that is not a member of the requested activity group raises RuntimeError."""
        device_type = device.split(":")[0]
        device_activity = getattr(ProfilerActivity, device_type.upper(), None)
        self.assertIsNotNone(device_activity)
        with self.assertRaises(RuntimeError):
            with profile(
                activities=[{device_activity: ["CPU_OP"]}],
            ) as p:
                x = torch.randn(10, 10)
                y = torch.mm(x, x)

    @onlyAccelerator
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_activity_filter_empty_list(self, device):
        """Passing an empty list to activities means not collecting for the specified activity."""
        device_type = device.split(":")[0]
        device_activity = getattr(ProfilerActivity, device_type.upper(), None)
        self.assertIsNotNone(device_activity)
        with profile(
            activities=[{device_activity: []}],
        ) as p:
            x = torch.randn(10, 10).to(device)
            y = torch.mm(x, x)
        self.assertEqual(len(p.events()), 0)

    @onlyAccelerator
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_kineto_kernel_metadata_in_trace(self, device):
        device_type = device.split(":")[0]
        with profile(activities=get_profiler_activities(device_type)) as prof:
            self.payload(device=device)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)
            events = trace["traceEvents"]
            kernel_events = [e for e in events if e.get("cat", "") == "kernel"]
            self.assertGreater(
                len(kernel_events), 0, "Error: No kernel events in trace"
            )
            has_kernel_launch_metadata = False
            for ke in kernel_events:
                args = ke.get("args", {})
                name = ke.get("name", "<unknown>")
                for key in ["device", "stream", "correlation"]:
                    self.assertIn(
                        key, args, lambda msg: f"{msg}\nkernel '{name}' missing '{key}'"
                    )
                has_grid = "grid" in args
                has_block = "block" in args
                self.assertEqual(
                    has_grid,
                    has_block,
                    lambda msg: f"{msg}\nkernel '{name}' should provide grid and block together",
                )
                has_kernel_launch_metadata |= has_grid
            if device_type == "xpu":
                # PTI does not expose launch geometry yet: https://github.com/intel/torch-xpu-ops/issues/5284
                # When this fails, PTI started reporting it and this branch should go.
                self.assertFalse(
                    has_kernel_launch_metadata,
                    "XPU kernels now carry grid/block; drop this carve-out",
                )
            else:
                self.assertTrue(
                    has_kernel_launch_metadata,
                    "Error: No kernel events in trace contained grid/block metadata",
                )

    @onlyAccelerator
    @skipIfRocm(msg="ROCm does not emit OVERHEAD activity records")
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_overhead_activities_own_no_device_time(self, device):
        """
        OVERHEAD events (profiler-internal host cost) must report zero device time
        """
        device_type = device.split(":")[0]
        # Skip warm-up: the first traced launches are the ones that emit overhead records.
        with profile(activities=get_profiler_activities(device_type)) as prof:
            self.payload(device=device)

        events = prof.events()
        total_device_time = sum(
            e.self_device_time_total for e in events if e.device_type != DeviceType.CPU
        )

        overhead_events = [e for e in events if e.activity_type == "overhead"]
        self.assertGreater(
            len(overhead_events), 0, "Expected at least one overhead event"
        )
        for e in overhead_events:
            self.assertEqual(e.self_device_time_total, 0)
            self.assertEqual(e.device_time_total, 0)

        # No single row may own more device time than the whole trace spent on device.
        for e in events:
            self.assertLessEqual(
                e.self_device_time_total,
                total_device_time,
            )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    @onlyAccelerator
    def test_region_device_time(self, device):
        if not supported_activities() - {ProfilerActivity.CPU, ProfilerActivity.HPU}:
            self.skipTest("Device kernel attribution is unavailable")

        # Isolate backend/operator ID allocation from earlier profiler tests.
        script = """
import json
import sys

import torch
from torch.profiler import DeviceType, profile, record_function

device = sys.argv[2]
x = torch.randn(128, 128, device=device)
torch.accelerator.synchronize()
with profile() as prof:
    for _ in range(4):
        with record_function("workload"):
            torch.accelerator.synchronize()
            output = torch.empty_like(x)
            torch.mm(x, x, out=output)
    torch.accelerator.synchronize()

raw = prof.profiler.kineto_results.events()
raw_device_us = sum(
    (e.end_ns() - e.start_ns()) / 1000 for e in raw
    if e.activity_type() in ("kernel", "gpu_memcpy", "gpu_memset")
)
cpu_scopes = [e for e in prof.events() if e.name == "workload" and e.device_type == DeviceType.CPU]
# CPU scopes select the workload; their host durations are never summed.
# Match benchmarks by collecting descendants' attached device durations, not
# the scopes' own synthetic device annotation spans.
children = [child for scope in cpu_scopes for child in scope.cpu_children]
benchmark_device_us = 0
while children:
    event = children.pop()
    benchmark_device_us += sum(k.duration for k in event.kernels)
    children.extend(event.cpu_children)
with open(sys.argv[1], "w") as f:
    json.dump([len(cpu_scopes), raw_device_us, benchmark_device_us], f)
"""
        with TemporaryFileName() as filename:
            # Initializing the GPU here makes ROCm setenv()
            # ROCPROFILER_REGISTER_LIBRARY to the profiler lib it loaded.
            # os.environ never sees it, but subprocesses inherit it, and the
            # child then records no device kernels. Rebuilding from os.environ
            # drops it.
            env = os.environ.copy()
            env.pop("ROCPROFILER_REGISTER_LIBRARY", None)
            result = subprocess.run(
                [sys.executable, "-c", script, filename, device],
                capture_output=True,
                text=True,
                cwd=os.path.dirname(os.path.realpath(__file__)),
                timeout=120,
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with open(filename) as f:
                scope_count, raw_device_us, benchmark_device_us = json.load(f)
        self.assertEqual(scope_count, 4)
        self.assertGreater(raw_device_us, 0, "Expected real device activity")
        self.assertEqual(benchmark_device_us, raw_device_us, atol=1e-6, rtol=0)


instantiate_device_type_tests(TestProfilerDevice, globals(), allow_xpu=True)


@instantiate_parametrized_tests
class TestExperimentalUtils(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def make_tree(self) -> list[MockNode]:
        tree = {
            "root_0": {
                "1": {"2": {}},
                "3": {
                    "4": {},
                    "5": {},
                },
            },
            "root_1": {
                "6": {},
                "7": {},
                "8": {
                    "9": {"10": {}},
                },
            },
        }
        return [MockNode(name, i) for name, i in tree.items()]

    def test_dfs(self) -> None:
        self.assertEqual(
            " ".join(i.name for i in _utils.traverse_dfs(self.make_tree())),
            "root_0 1 2 3 4 5 root_1 6 7 8 9 10",
        )

    def test_bfs(self) -> None:
        self.assertEqual(
            " ".join(i.name for i in _utils.traverse_bfs(self.make_tree())),
            "root_0 root_1 1 3 6 7 8 2 4 5 9 10",
        )

    @unittest.skipIf(
        not IS_LINUX or not (IS_X86 or IS_ARM64), "linux x86/aarch64 only cpp unwinding"
    )
    def test_fuzz_symbolize(self):
        # generate some random addresses in the text section and make sure the
        # symbolizers do not throw exceptions/crash
        def get_text_sections():
            text_sections = []
            seen = set()
            for filename in os.listdir("/proc/self/map_files"):
                library = os.readlink("/proc/self/map_files/" + filename)
                if ".so" not in library or library in seen:
                    continue
                seen.add(library)
                with open(os.path.join("/proc/self/map_files", library), "rb") as f:
                    mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)

                    def unpack(fmt, offset):
                        return struct.unpack(
                            fmt, mm[offset : offset + struct.calcsize(fmt)]
                        )

                    if mm[:4] != b"\x7fELF":
                        continue
                    (section_headers_start,) = unpack("Q", 40)
                    (section_header_size,) = unpack("H", 58)
                    (num_section_headers,) = unpack("H", 60)
                    (shstrndx,) = unpack("H", 62)
                    (shstrtab_offset,) = unpack(
                        "Q", section_headers_start + shstrndx * section_header_size + 24
                    )
                    for i in range(num_section_headers):
                        (section_name_offset,) = unpack(
                            "I", section_headers_start + i * section_header_size
                        )
                        name_start = shstrtab_offset + section_name_offset
                        section_name = mm[name_start : name_start + 6]
                        if section_name != b".text\0":
                            continue
                        (section_offset,) = unpack(
                            "Q", section_headers_start + i * section_header_size + 24
                        )
                        (section_size,) = unpack(
                            "Q", section_headers_start + i * section_header_size + 32
                        )
                        start = int(filename.split("-")[0], 16) + section_offset
                        text_sections.append((start, section_size))
                        break
                    mm.close()
            return text_sections

        r = random.Random()
        r.seed(1)
        text_sections = get_text_sections()
        addrs = []
        for _ in range(200):
            s = r.randrange(0, len(text_sections))
            start, size = text_sections[s]
            addr = r.randrange(start, start + size)
            addrs.append(addr)
        fast = torch._C._profiler.symbolize_addresses(addrs, "fast")
        dladdr = torch._C._profiler.symbolize_addresses(addrs, "dladdr")
        addr2line = torch._C._profiler.symbolize_addresses(addrs, "addr2line")
        self.assertEqual(len(fast), len(addrs))
        self.assertEqual(len(addr2line), len(fast))

    @unittest.skipIf(
        not IS_LINUX or not (IS_X86 or IS_ARM64), "linux x86/aarch64 only cpp unwinding"
    )
    @parametrize("dwarf_version", [2, 3, 4, 5])
    def test_fast_symbolize_dwarf_versions(self, dwarf_version):
        import _ctypes
        import ctypes
        import shutil

        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if cc is None:
            self.skipTest("no C compiler available")
        src = "int square(int x) {\n  int y = x * x;\n  return y + 1;\n}\n"
        with tempfile.TemporaryDirectory() as d:
            c_file = os.path.join(d, "square.c")
            so_file = os.path.join(d, "libsquare.so")
            with open(c_file, "w") as f:
                f.write(src)
            flags = ["-shared", "-fPIC", "-O0", f"-gdwarf-{dwarf_version}"]
            cmd = [cc, *flags, "-o", so_file, c_file]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                self.skipTest(f"{cc} does not support {flags[-1]}: {r.stderr}")
            lib = ctypes.CDLL(so_file)
            try:
                addr = ctypes.cast(lib.square, ctypes.c_void_p).value
                # symbolize treats addresses as return addresses (pc - 1), so
                # step a few bytes into the function body
                frames = torch._C._profiler.symbolize_addresses([addr + 8], "fast")
                filename, lineno, funcname = frames[0]
            finally:
                # unmap before the directory is deleted so later tests that
                # walk /proc/self/maps do not see a deleted file
                _ctypes.dlclose(lib._handle)
            self.assertEqual(funcname, "square")
            self.assertEqual(os.path.basename(filename), "square.c")
            self.assertTrue(1 <= lineno <= 4, f"unexpected line {lineno}")

    def test_profiler_overload_names(self):
        from torch.library import _scoped_library, fallthrough_kernel

        def validate_json(prof):
            print()
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
                    self.assertTrue(
                        any("aten::add.Tensor" in e["name"] for e in events)
                    )
                    self.assertTrue(any("aten::add.out" in e["name"] for e in events))

        with _scoped_library("aten", "IMPL") as my_lib:
            my_lib.impl("add.Tensor", fallthrough_kernel, "CPU")
            experimental_config = torch._C._profiler._ExperimentalConfig(
                capture_overload_names=True
            )
            with profile(
                experimental_config=experimental_config,
                activities=[ProfilerActivity.CPU],
            ) as prof:
                torch.add(1, 5)

            # The following execution trace is expected
            #
            # Dispatch trace:
            # [call] op=[aten::add.Tensor], key=[AutogradCPU]
            #   [redispatch] op=[aten::add.Tensor], key=[Undefined]
            #     [call] op=[aten::empty.memory_format], key=[BackendSelect]
            #       [redispatch] op=[aten::empty.memory_format], key=[CPU]
            #     [call] op=[aten::add.out], key=[CPU]
            #
            # prof.table()
            # ---------------  ---------------  ------------  ------------  ------------  ------------  ------------  ------------
            #            Name    Overload Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
            # ---------------  ---------------  ------------  ------------  ------------  ------------  ------------  ------------
            #       aten::add           Tensor        71.97%     130.887us       100.00%     181.873us     181.873us             1
            #     aten::empty    memory_format         8.52%      15.489us         8.52%      15.489us      15.489us             1
            #       aten::add              out        19.52%      35.497us        19.52%      35.497us      35.497us             1
            # ---------------  ---------------  ------------  ------------  ------------  ------------  ------------  ------------

            # aten::add.out and aten::empty.memory_format are children of aten::add.Tensor
            aten_add_parent: list[FunctionEvent] = [
                event for event in prof.events() if len(event.cpu_children) == 2
            ]
            if len(aten_add_parent) != 1:
                raise AssertionError(
                    f"Expected 1 parent event, got {len(aten_add_parent)}"
                )
            aten_add_parent = aten_add_parent[0]
            if aten_add_parent.overload_name != "Tensor":
                raise AssertionError(
                    f"Expected overload_name 'Tensor', got '{aten_add_parent.overload_name}'"
                )

            aten_add_out_event = [
                c for c in aten_add_parent.cpu_children if c.overload_name == "out"
            ]
            if len(aten_add_out_event) != 1:
                raise AssertionError(
                    f"Expected 1 out event, got {len(aten_add_out_event)}"
                )

            # Without group_by_overload_name, the overload name is ignored in the key averages
            key_averages = prof.key_averages()
            if len(key_averages) != 2:
                raise AssertionError(
                    f"Expected 2 key averages, got {len(key_averages)}"
                )
            if "Overload Name" in key_averages.table():
                raise AssertionError("Overload Name should not be in table")

            key_averages = prof.key_averages(group_by_overload_name=True)
            if len(key_averages) != 3:
                raise AssertionError(
                    f"Expected 3 key averages with group_by_overload_name, got {len(key_averages)}"
                )
            if "Overload Name" not in key_averages.table():
                raise AssertionError("Overload Name should be in table")
            validate_json(prof)

    def test_expose_kineto_event_metadata(self):
        def check_metadata(prof, op_name, metadata_key):
            with TemporaryFileName(mode="w+") as fname:
                prof.export_chrome_trace(fname)
                with open(fname) as f:
                    events = json.load(f)["traceEvents"]
                    found_op = False
                    for e in events:
                        if "name" in e and "args" in e and e["name"] == op_name:
                            if metadata_key not in e["args"]:
                                raise AssertionError(
                                    f"Metadata for '{op_name}' in Chrome trace did not contain '{metadata_key}'."
                                )
                            found_op = True
                    if not found_op:
                        raise AssertionError(
                            f"Could not find op '{op_name}' in Chrome trace."
                        )

        experimental_config = torch._C._profiler._ExperimentalConfig(
            expose_kineto_event_metadata=True
        )
        with profile(
            experimental_config=experimental_config,
            activities=[ProfilerActivity.CPU],
        ) as prof:
            torch.add(1, 5)

        check_metadata(prof, op_name="aten::add", metadata_key="Ev Idx")

    def test_function_event_metadata(self):
        from torch.autograd.profiler_util import FunctionEvent

        extra_meta = {"grid": "[1, 2, 3]"}
        typed_metadata = {"grid": [1, 2, 3], "new metadata": {"nested": True}}
        event = FunctionEvent(
            1,
            "test",
            1,
            0,
            1,
            extra_meta=extra_meta,
            typed_metadata=typed_metadata,
        )

        self.assertEqual(event.metadata, typed_metadata)
        with self.assertWarnsRegex(FutureWarning, "event_metadata.*metadata"):
            event_metadata = event.event_metadata
        self.assertEqual(event_metadata.grid, [1, 2, 3])


class TestExperimentalUtilsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_ROCM or TEST_WITH_SLOW,
        "https://github.com/pytorch/pytorch/issues/158727",
    )
    @xfailIfNoAcceleratorTriton
    def test_profiler_debug_autotuner(self, device):
        """
        This test makes sure that profiling events will be present when the kernel is run using the DebugAutotuner.
        """
        if not is_big_gpu():
            raise unittest.SkipTest("requires large gpu to max-autotune")
        in1 = torch.randn((256, 512), device=device, dtype=torch.float16)
        in2 = torch.randn((512, 768), device=device, dtype=torch.float16)

        def mm():
            return torch.mm(in1, in2)

        pb_mm = torch.compile(
            mm,
            options={
                "benchmark_kernel": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "profile_bandwidth": True,
            },
        )
        comp_mm = torch.compile(
            mm,
            options={
                "benchmark_kernel": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
            },
        )

        with profile() as prof1:
            pb_mm()
        with profile() as prof2:
            comp_mm()

        def names(prof):
            return {
                ev.name
                for ev in prof.events()
                if "mm" in ev.name or "triton" in ev.name
            }

        n1 = names(prof1)
        n2 = names(prof2)
        self.assertEqual(n1, n2)


instantiate_device_type_tests(
    TestExperimentalUtilsDevice, globals(), except_for=("cpu",)
)


class TestPrivateUse1ProfilerState(TestCase):
    """Tests for PrivateUse1 profiler state selection logic."""

    hw_classification = HardwareClassification.GENERIC

    def test_kineto_privateuse1_state_with_use_kineto_true(self):
        """Test that KINETO_PRIVATEUSE1 state is selected when use_kineto=True."""
        from unittest.mock import patch

        from torch._C._profiler import ProfilerState

        with patch(
            "torch.autograd.profiler._get_privateuse1_backend_name",
            return_value="custom_backend",
        ):
            prof = _profile(
                use_cpu=True,
                use_device="custom_backend",
                use_kineto=True,
            )
            self.assertEqual(prof.profiler_kind, ProfilerState.KINETO_PRIVATEUSE1)

    def test_kineto_privateuse1_fallback_state_with_use_kineto_false(self):
        """Test that KINETO_PRIVATEUSE1_FALLBACK is selected when use_kineto=False."""
        from unittest.mock import patch

        from torch._C._profiler import ProfilerState

        with patch(
            "torch.autograd.profiler._get_privateuse1_backend_name",
            return_value="custom_backend",
        ):
            prof = _profile(
                use_cpu=True,
                use_device="custom_backend",
                use_kineto=False,
            )
            self.assertEqual(
                prof.profiler_kind, ProfilerState.KINETO_PRIVATEUSE1_FALLBACK
            )

    def test_privateuse1_fallback_requires_use_cpu(self):
        """Test that KINETO_PRIVATEUSE1_FALLBACK requires use_cpu=True."""
        from unittest.mock import patch

        with patch(
            "torch.autograd.profiler._get_privateuse1_backend_name",
            return_value="custom_backend",
        ):
            # When use_kineto=False and use_cpu=False, should raise AssertionError
            with self.assertRaises(AssertionError):
                _profile(
                    use_cpu=False,
                    use_device="custom_backend",
                    use_kineto=False,
                )


class TestProfilerDeviceStopped(TestCase):
    """Tests for the DEVICE_STOPPED transition: when Kineto signals that
    device collection has stopped (e.g. CUPTI buffer overflow), the profiler
    saves any collected trace, sits in DEVICE_STOPPED for the rest of the
    cycle, and resumes normal scheduling on the next cycle. The Kineto signal
    is mocked so no actual overflow is needed.

    Note that we don't actually depend on any accelerator-specific behavior.
    But the DEVICE_STOPPED logic does behave different if the user has only
    requested CPU-only profiling. Explicitly specifying a GPU device seems
    cleaner than patching the `use_device` attributes in the profiler."""

    hw_classification = HardwareClassification.ACCELERATOR
    PATCH_TARGET = "torch.autograd._is_kineto_stopped"

    def _make_profiler(self, device, **schedule_kwargs):
        return profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=torch.profiler.schedule(**schedule_kwargs),
        )

    def test_enters_device_stopped_from_warmup(self, device):
        p = self._make_profiler(device, wait=0, warmup=2, active=2)
        with patch(self.PATCH_TARGET, return_value=True):
            p.start()
            # step 0 -> 1: WARMUP -> WARMUP per schedule, but _is_kineto_stopped
            # returns True so we override to DEVICE_STOPPED.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            p.stop()

    def test_enters_device_stopped_from_record(self, device):
        p = self._make_profiler(device, wait=0, warmup=1, active=3)
        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            # step 0 -> 1: WARMUP -> RECORD (normal)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        with patch(self.PATCH_TARGET, return_value=True):
            # step 1 -> 2: RECORD -> RECORD per schedule, but _is_kineto_stopped
            # -> True overrides to DEVICE_STOPPED.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            p.stop()

    def test_does_not_enter_device_stopped_from_record_and_save(self, device):
        """When prev_action is RECORD_AND_SAVE, the natural action_map
        transition (e.g. R&S -> WARMUP) already fires stop_trace +
        _trace_ready + prepare_trace, which resets Kineto. We do NOT
        override to DEVICE_STOPPED — doing so would skip the reset and
        waste the next cycle in DEVICE_STOPPED. If Kineto recovers,
        profiling continues normally; if not, the entry guard fires on
        the next step (prev=WARMUP or RECORD)."""
        callback_count = [0]

        def handler(prof):
            callback_count[0] += 1

        p = profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=torch.profiler.schedule(wait=0, warmup=1, active=2, repeat=2),
            on_trace_ready=handler,
        )

        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)

        with patch(self.PATCH_TARGET, return_value=True):
            # step 2 -> 3: prev=R&S, schedule=WARMUP. Despite kineto_stopped,
            # we do NOT override; the natural (R&S, WARMUP) transition fires
            # stop_trace + _trace_ready + prepare_trace.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            self.assertEqual(
                callback_count[0],
                1,
                "(R&S, WARMUP) natural transition must fire on_trace_ready",
            )

        # Simulate Kineto recovering after prepare_trace: cycle 2 records
        # normally rather than being wasted in DEVICE_STOPPED.
        with patch(self.PATCH_TARGET, return_value=False):
            p.step()  # step 3 -> 4: WARMUP -> RECORD
            self.assertEqual(p.current_action, ProfilerAction.RECORD)
            p.step()  # step 4 -> 5: RECORD -> RECORD_AND_SAVE
            self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)
            p.stop()
            # cycle 2 R&S -> stop fires on_trace_ready a second time
            self.assertEqual(callback_count[0], 2)

    def test_device_stopped_persists_through_cycle(self, device):
        """Once in DEVICE_STOPPED, the profiler stays there until the schedule
        moves to WARMUP (new cycle) or NONE (end)."""
        p = self._make_profiler(device, wait=0, warmup=1, active=4, repeat=2)
        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        with patch(self.PATCH_TARGET, return_value=True):
            # step 1 -> 2: RECORD -> DEVICE_STOPPED
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 2 -> 3: schedule says RECORD, stays DEVICE_STOPPED
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 3 -> 4: schedule says RECORD_AND_SAVE, stays DEVICE_STOPPED
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 4 -> 5: schedule rolls over to WARMUP (new cycle), exits
            # DEVICE_STOPPED.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.stop()

    def test_device_stopped_recovers_without_warmup(self, device):
        """With warmup=0 (and wait=0), the schedule never produces WARMUP or
        NONE between cycles. DEVICE_STOPPED must still exit at cycle
        boundaries (RECORD_AND_SAVE -> next), otherwise the profiler would
        be stuck in DEVICE_STOPPED forever."""
        # The normal schedule for wait=0, warmup=0, active=3, repeat=2:
        # step 0..1: RECORD
        # step 2:    RECORD_AND_SAVE
        # step 3..4: RECORD
        # step 5:    RECORD_AND_SAVE
        # step 6+:   NONE
        p = self._make_profiler(device, wait=0, warmup=0, active=3, repeat=2)

        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        with patch(self.PATCH_TARGET, return_value=True):
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 2 -> 3: prev raw schedule output was RECORD_AND_SAVE, so
            # this step is a cycle boundary. Exit DEVICE_STOPPED into
            # current_action (RECORD)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)
            p.stop()

    def test_device_stopped_exits_via_wait_phase(self, device):
        """With wait > 0, the NONE phase between cycles is the natural
        exit path out of DEVICE_STOPPED. After the wait, profiling resumes
        normally through WARMUP and RECORD."""
        # The normal schedule for wait=2, warmup=1, active=2, repeat=2 (cycle length 5):
        # step 0..1: NONE
        # step 2:    WARMUP
        # step 3:    RECORD
        # step 4:    R&S
        # step 5..6: NONE
        # step 7:    WARMUP
        # step 8:    RECORD
        # step 9:    R&S
        # step 10+:  NONE
        p = self._make_profiler(device, wait=2, warmup=1, active=2, repeat=2)

        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        with patch(self.PATCH_TARGET, return_value=True):
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)

        with patch(self.PATCH_TARGET, return_value=False):
            # step 4 -> 5: schedule rolls into cycle 2's wait phase. NONE is
            # in the exit set, so DEVICE_STOPPED exits.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            # step 5 -> 6: still in wait phase
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            # step 6 -> 7: WARMUP (cycle 2 begins)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            # step 7 -> 8: RECORD (cycle 2 active begins)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)
            p.stop()

    def test_device_stopped_persists_through_multistep_warmup(self, device):
        """With warmup >= 2, consecutive WARMUP steps are mid-cycle, not
        cycle boundaries. DEVICE_STOPPED must persist through the entire
        warmup phase rather than oscillating WARMUP -> DEVICE_STOPPED ->
        WARMUP -> DEVICE_STOPPED on every step."""
        # The normal schedule for wait=0, warmup=3, active=2, repeat=1 (cycle length 5):
        # step 0..2: WARMUP
        # step 3:    RECORD
        # step 4:    R&S
        # step 5+:   NONE
        p = self._make_profiler(device, wait=0, warmup=3, active=2, repeat=1)

        with patch(self.PATCH_TARGET, return_value=True):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 1 -> 2: schedule still WARMUP (same warmup phase, NOT a
            # cycle boundary). Must stay in DEVICE_STOPPED.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 2 -> 3: schedule moves to RECORD. Still mid-cycle
            # (prev_schedule_action is WARMUP, not RECORD_AND_SAVE). Stay.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 3 -> 4: schedule moves to R&S. Still mid-cycle. Stay.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            # step 4 -> 5: prev_schedule_action == R&S marks the cycle
            # boundary (here also end-of-profiling since repeat=1). Exit
            # DEVICE_STOPPED into NONE.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            p.stop()

    def test_warmup_to_device_stopped_fires_trace_ready(self, device):
        """When DEVICE_STOPPED is entered from WARMUP (e.g. active=1
        schedule where every R&S step gets converted to DS), the
        (WARMUP, DEVICE_STOPPED) transition must fire on_trace_ready so
        the user's callback is invoked exactly once per cycle. Without
        this, active=1 schedules with persistent kineto_stopped would
        silently drop all callbacks; with double-firing we'd produce
        spurious callbacks."""
        callback_count = [0]

        def handler(prof):
            callback_count[0] += 1

        # Schedule active=1, warmup=1, repeat=3 cycles W, R&S; with kineto_stopped
        # on every step the entry guard converts each cycle's R&S to DS via
        # (W, DS), and DS exits at cycle boundary via (DS, W).
        p = profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=3),
            on_trace_ready=handler,
        )

        with patch(self.PATCH_TARGET, return_value=False):
            p.start()

        with patch(self.PATCH_TARGET, return_value=True):
            # Cycle 1: step 0 -> 1: (W, DS) fires _trace_ready. callback=1.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            self.assertEqual(callback_count[0], 1)
            # step 1 -> 2: (DS, W) fires prepare_trace, no callback. callback=1.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            self.assertEqual(callback_count[0], 1)
            # Cycle 2: step 2 -> 3: (W, DS) fires _trace_ready. callback=2.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            self.assertEqual(callback_count[0], 2)
            p.stop()

    def test_start_after_stop_in_device_stopped(self, device):
        """A user may call start() after a stop() that left current_action
        in DEVICE_STOPPED. The second start() must re-derive state from
        the schedule (not trust the stale DS), so a real (NONE, X)
        transition fires prepare_trace and the second run actually records."""
        callback_count = [0]

        def handler(prof):
            callback_count[0] += 1

        p = profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=torch.profiler.schedule(wait=0, warmup=1, active=1),
            on_trace_ready=handler,
        )

        # Run 1: enter DEVICE_STOPPED, stop while in it.
        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
        with patch(self.PATCH_TARGET, return_value=True):
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
            p.stop()
        # (W, DS) fired _trace_ready during run 1.
        self.assertEqual(callback_count[0], 1)

        # Run 2: must actually profile, not be a silent no-op. step_num is
        # carried over, so schedule(step_num=1) is the active step (R&S).
        # start() re-derives current_action from the schedule, so we get
        # (NONE, R&S) -> prepare_trace + start_trace.
        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)
            p.stop()
        # (R&S, None) fires _trace_ready -> callback_count increments.
        self.assertEqual(
            callback_count[0],
            2,
            "second run must produce a trace, not silently no-op",
        )

    def test_user_schedule_returning_device_stopped_raises_at_init(self, device):
        """ProfilerAction.DEVICE_STOPPED is internal; user-provided
        schedules must not return it. __init__ catches schedules that
        return it at step 0 — without this check, start() would silently
        no-op the (NONE, DS) transition and leave the profiler dead."""
        with self.assertRaisesRegex(ValueError, "DEVICE_STOPPED is set internally"):
            profile(
                activities=get_profiler_activities(device.split(":")[0]),
                schedule=lambda step: ProfilerAction.DEVICE_STOPPED,
            )

    def test_user_schedule_returning_device_stopped_raises_at_step(self, device):
        """If the user schedule returns DEVICE_STOPPED on a later step,
        step() raises ValueError and leaves the profiler state untouched
        so the user can stop() cleanly after catching the error."""

        def bad_schedule(step):
            if step == 0:
                return ProfilerAction.WARMUP
            return ProfilerAction.DEVICE_STOPPED

        p = profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=bad_schedule,
        )
        p.start()
        step_num_before = p.step_num
        current_action_before = p.current_action
        with self.assertRaisesRegex(ValueError, "DEVICE_STOPPED is set internally"):
            p.step()
        # Profiler state must be unchanged so stop() can finalize cleanly.
        self.assertEqual(p.step_num, step_num_before)
        self.assertEqual(p.current_action, current_action_before)
        # step_rec_fn was exited at the top of step() before the raise; it
        # must have been cleared so stop() doesn't double-exit it.
        self.assertIsNone(p.step_rec_fn)
        # stop() runs without re-exiting an already-exited record_function.
        p.stop()

    def test_device_stopped_recovers_across_infinite_cycles(self, device):
        """With repeat=0 (infinite cycles), DEVICE_STOPPED entry and
        recovery must work across multiple cycles, not just one."""
        # Normal schedule for wait=0, warmup=1, active=2, repeat=0 (cycle length 3, infinite):
        # step 0: WARMUP
        # step 1: RECORD
        # step 2: RECORD_AND_SAVE
        # step 3: WARMUP
        # step 4: RECORD
        # step 5: RECORD_AND_SAVE
        # step 6: WARMUP
        # ...
        p = self._make_profiler(device, wait=0, warmup=1, active=2, repeat=0)

        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        # Cycle 1: enter DS at the R&S step.
        with patch(self.PATCH_TARGET, return_value=True):
            p.step()  # step 2: prev=R, schedule=R&S -> DS
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)

        # Cycle 1 -> Cycle 2: exit DS at the R&S boundary.
        with patch(self.PATCH_TARGET, return_value=False):
            p.step()  # step 3: prev=DS, prev_schedule=R&S -> WARMUP
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()  # step 4: WARMUP -> RECORD
            self.assertEqual(p.current_action, ProfilerAction.RECORD)

        # Cycle 2: enter DS again.
        with patch(self.PATCH_TARGET, return_value=True):
            p.step()  # step 5: prev=R, schedule=R&S -> DS
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)

        # Cycle 2 -> Cycle 3: exit again. Confirms recovery is not a
        # one-shot — it works across arbitrary cycles.
        with patch(self.PATCH_TARGET, return_value=False):
            p.step()  # step 6: prev=DS, prev_schedule=R&S -> WARMUP
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.stop()

    def test_skips_device_stopped_when_prev_is_none(self, device):
        p = self._make_profiler(device, wait=2, warmup=1, active=1)
        with patch(self.PATCH_TARGET, return_value=True):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            # prev_action is NONE so the entry guard for DEVICE_STOPPED does not
            # fire.
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            p.stop()

    def test_skips_device_stopped_when_already_stopping(self, device):
        p = self._make_profiler(device, wait=0, warmup=1, active=1, repeat=1)
        with patch(self.PATCH_TARGET, return_value=False):
            p.start()
            self.assertEqual(p.current_action, ProfilerAction.WARMUP)
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)

        with patch(self.PATCH_TARGET, return_value=True):
            # step 1 -> 2: RECORD_AND_SAVE -> NONE. _is_kineto_stopped is True,
            # but the schedule already transitions to NONE, so the entry guard
            # for DEVICE_STOPPED does not fire (current_action != NONE).
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.NONE)
            p.stop()

    @parametrize(
        "prev",
        [ProfilerAction.NONE, ProfilerAction.RECORD_AND_SAVE],
    )
    def test_unreachable_transition_raises(self, device, prev):
        """Transitions into DEVICE_STOPPED that step() / start() / __init__
        all exclude should raise if invoked directly via _transit_action.

        - prev=NONE: step()'s entry guard excludes it, and start() /
          __init__ reject DEVICE_STOPPED from user schedules, so
          current_action is never DEVICE_STOPPED at _transit_action(NONE, ...).
        - prev=RECORD_AND_SAVE: entry guard excludes it because the
          natural (R&S, *) transitions handle cycle-boundary cleanup.
        """
        p = self._make_profiler(device, wait=0, warmup=1, active=1)
        with self.assertRaisesRegex(
            RuntimeError,
            f"Profiler internal error: {prev.name} -> DEVICE_STOPPED should be unreachable",
        ):
            p._transit_action(prev, ProfilerAction.DEVICE_STOPPED)

    def test_device_stopped_with_real_kineto(self, device):
        """Integration test: when _is_kineto_stopped flips True mid-run
        against a live Kineto session, the DEVICE_STOPPED transition must
        actually fire stop_trace + _trace_ready (not just flip the action
        enum) — and produce a non-empty partial trace. After the schedule
        rolls over, the next cycle must run cleanly."""
        event_counts: list[int] = []

        def handler(prof):
            event_counts.append(len(list(prof.events())))

        p = profile(
            activities=get_profiler_activities(device.split(":")[0]),
            schedule=torch.profiler.schedule(wait=0, warmup=1, active=4, repeat=2),
            on_trace_ready=handler,
        )

        p.start()
        self.assertEqual(p.current_action, ProfilerAction.WARMUP)

        # Cycle 1: two RECORD steps with real workload (steps 1 and 2).
        for _ in range(2):
            torch.add(torch.ones(2, 2), torch.ones(2, 2))
            p.step()
        self.assertEqual(p.current_action, ProfilerAction.RECORD)

        # Step 3: under the patch, RECORD -> DEVICE_STOPPED fires stop_trace +
        # _trace_ready against the live Kineto session, so handler() runs with
        # whatever Kineto collected during steps 1-2.
        with patch(self.PATCH_TARGET, return_value=True):
            torch.add(torch.ones(2, 2), torch.ones(2, 2))
            p.step()
            self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)

        self.assertEqual(len(event_counts), 1)
        self.assertGreater(
            event_counts[0], 0, "Partial cycle 1 trace should contain events"
        )

        # Walk through DEVICE_STOPPED until the schedule rolls over to WARMUP.
        # Patch is removed; persistence guard alone keeps us in DEVICE_STOPPED
        # because it only checks prev_action, not _is_kineto_stopped.
        p.step()  # step 4: schedule says RECORD_AND_SAVE, persists DEVICE_STOPPED
        self.assertEqual(p.current_action, ProfilerAction.DEVICE_STOPPED)
        p.step()  # step 5: schedule says WARMUP, exits DEVICE_STOPPED via prepare_trace
        self.assertEqual(p.current_action, ProfilerAction.WARMUP)

        # Cycle 2: full active phase against a freshly prepared Kineto session.
        for _ in range(4):
            torch.add(torch.ones(2, 2), torch.ones(2, 2))
            p.step()
        self.assertEqual(p.current_action, ProfilerAction.RECORD_AND_SAVE)

        # p.stop() transits RECORD_AND_SAVE -> None, firing _trace_ready #2.
        p.stop()

        self.assertEqual(len(event_counts), 2)
        self.assertGreater(event_counts[1], 0, "Cycle 2 trace should contain events")


instantiate_device_type_tests(
    TestProfilerDeviceStopped, globals(), except_for=("cpu",), allow_xpu=True
)


@unittest.skipIf(not kineto_available(), "Kineto is required")
class TestProfilerEventsParity(TestCase):
    """Tests validating parity between events() and export_chrome_trace() JSON."""

    hw_classification = HardwareClassification.GENERIC

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_python_function_events_in_events(self):
        class DummyModule(nn.Module):
            def forward(self, x):
                return x + 1

        mod = DummyModule()
        with profile(
            activities=[ProfilerActivity.CPU],
            with_stack=True,
            experimental_config=_ExperimentalConfig(verbose=True),
        ) as prof:
            mod(torch.randn(4, 4))

        events = prof.events()
        python_events = [e for e in events if e.is_python_function]
        self.assertGreater(len(python_events), 0)
        for e in python_events:
            self.assertIsInstance(e.name, str)
            self.assertGreater(e.time_range.end - e.time_range.start, 0)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)

            json_py = [
                e
                for e in trace["traceEvents"]
                if e.get("cat") == "python_function" and e.get("ph") == "X"
            ]
            self.assertEqual(len(python_events), len(json_py))

            # Verify python_id/parent_id/module_id parity with JSON args
            fe_mod = next((e for e in events if "DummyModule" in e.name), None)
            self.assertIsNotNone(fe_mod)
            self.assertGreater(fe_mod.python_id, 0)
            self.assertGreaterEqual(fe_mod.python_module_id, 0)

            json_mod = next(
                (e for e in json_py if "DummyModule" in e.get("name", "")),
                None,
            )
            self.assertIsNotNone(json_mod)
            args = json_mod["args"]
            self.assertEqual(fe_mod.python_id, args["Python id"])
            self.assertEqual(fe_mod.python_parent_id, args["Python parent id"])
            self.assertEqual(fe_mod.python_module_id, args["Python module id"])

    def test_key_averages_excludes_python_functions_by_default(self):
        """key_averages() must not include Python function events (e.g. threading.py: wait)
        by default; they can be opted in with include_python_functions=True."""
        t = threading.Thread(target=lambda: time.sleep(0.05))
        with profile(activities=[ProfilerActivity.CPU], with_stack=True) as prof:
            t.start()
            t.join()

        avgs = prof.key_averages()
        threading_entries = [e for e in avgs if "threading" in e.key]
        self.assertEqual(
            len(threading_entries),
            0,
            f"key_averages() should not include threading.py events by default, got: {[e.key for e in threading_entries]}",
        )

        avgs_with_py = prof.key_averages(include_python_functions=True)
        threading_entries_with_py = [e for e in avgs_with_py if "threading" in e.key]
        self.assertGreater(
            len(threading_entries_with_py),
            0,
            "key_averages(include_python_functions=True) should include threading.py events",
        )

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_profiler_fwdbwd_flow_events_parity(self):
        """Verify that fwd->bwd flow fields on events() match Chrome trace JSON."""
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            t1 = torch.ones(1, requires_grad=True)
            t2 = torch.ones(1, requires_grad=True)
            z = torch.add(t1, t2)
            y = torch.ones(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            loss.backward()

        fwdbwd_events = [
            e for e in prof.events() if e.flow_type == 1 and e.flow_id != 0
        ]
        self.assertGreater(
            len(fwdbwd_events), 0, "No fwdbwd flow events found via events()"
        )

        events_flow_starts = {e.flow_id for e in fwdbwd_events if e.flow_start}
        events_flow_ends = {e.flow_id for e in fwdbwd_events if not e.flow_start}

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            json_flow_events = [
                e
                for e in j["traceEvents"]
                if e.get("ph") in ("s", "f") and e.get("cat") == "fwdbwd"
            ]
            json_flow_starts = {e["id"] for e in json_flow_events if e["ph"] == "s"}
            json_flow_ends = {e["id"] for e in json_flow_events if e["ph"] == "f"}

            self.assertEqual(
                json_flow_starts,
                events_flow_starts,
                "fwdbwd flow start IDs differ between events() and Chrome trace",
            )
            self.assertEqual(
                json_flow_ends,
                events_flow_ends,
                "fwdbwd flow end IDs differ between events() and Chrome trace",
            )

    @skipIfTorchDynamo("profiler gets ignored if dynamo activated")
    def test_profiler_op_args_events_parity(self):
        """Verify that cpu_op args on events() match Chrome trace JSON args."""
        base_tensor = torch.randn(1024, dtype=torch.float32)
        a = base_tensor.as_strided((16, 16), (17, 1), 0)
        b = base_tensor.as_strided((16, 16), (25, 2), 272)
        t1 = torch.ones((64, 32))
        t2 = torch.ones((64, 32))
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            torch.add(a, b)
            torch.cat([t1, t2])

        fe_add = next((e for e in prof.events() if e.name == "aten::add"), None)
        self.assertIsNotNone(fe_add)
        fe_cat = next((e for e in prof.events() if e.name == "aten::cat"), None)
        self.assertIsNotNone(fe_cat)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            json_add = next(
                (
                    e
                    for e in j["traceEvents"]
                    if e.get("name") == "aten::add" and e.get("cat") == "cpu_op"
                ),
                None,
            )
            self.assertIsNotNone(json_add)
            args = json_add["args"]
            self.assertEqual(fe_add.structured_input_shapes, args["Input Dims"])
            self.assertEqual(fe_add.structured_input_strides, args["Input Strides"])
            self.assertEqual(fe_add.input_dtypes, args["Input type"])

            # Test a case with TensorList inputs -- structured_input_shapes
            # should handle TensorList nesting correctly.
            json_cat = next(
                (
                    e
                    for e in j["traceEvents"]
                    if e.get("name") == "aten::cat" and e.get("cat") == "cpu_op"
                ),
                None,
            )
            self.assertIsNotNone(json_cat)
            args_cat = json_cat["args"]
            self.assertEqual(fe_cat.structured_input_shapes, args_cat["Input Dims"])
            self.assertEqual(fe_cat.structured_input_strides, args_cat["Input Strides"])
            self.assertEqual(fe_cat.input_dtypes, args_cat["Input type"])


@unittest.skipIf(not kineto_available(), "Kineto is required")
class TestProfilerEventsParityDevice(TestCase):
    """Parity tests that need a real accelerator to produce device events."""

    hw_classification = HardwareClassification.ACCELERATOR

    def test_profiler_flow_events_parity(self, device):
        """Verify that async CPU->GPU flow fields on events() match Chrome trace JSON."""
        device_type = device.split(":")[0]
        with profile(activities=get_profiler_activities(device_type)) as prof:
            x = torch.randn(32, 32, device=device)
            torch.mm(x, x)

        # Collect async CPU->GPU flow info from events()
        events_with_flow = [
            e for e in prof.events() if e.flow_id is not None and e.flow_id != 0
        ]
        self.assertGreater(
            len(events_with_flow), 0, "No flow events found via events()"
        )

        for e in events_with_flow:
            self.assertIsInstance(e.flow_id, int)
            self.assertIsInstance(e.flow_type, int)
            self.assertIsInstance(e.flow_start, bool)

        # Verify parity with Chrome trace JSON for async CPU->GPU flow
        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            json_flow_events = [
                e
                for e in j["traceEvents"]
                if e.get("ph") in ("s", "f") and e.get("cat") == "ac2g"
            ]
            json_flow_starts = {e["id"] for e in json_flow_events if e["ph"] == "s"}
            json_flow_ends = {e["id"] for e in json_flow_events if e["ph"] == "f"}

            # kLinkAsyncCpuGpu = 2
            ac2g_events = [e for e in events_with_flow if e.flow_type == 2]
            events_flow_starts = {e.flow_id for e in ac2g_events if e.flow_start}
            events_flow_ends = {e.flow_id for e in ac2g_events if not e.flow_start}

            self.assertEqual(
                json_flow_starts,
                events_flow_starts,
                "Async CPU->GPU flow start IDs differ between events() and Chrome trace",
            )
            self.assertEqual(
                json_flow_ends,
                events_flow_ends,
                "Async CPU->GPU flow end IDs differ between events() and Chrome trace",
            )

    def test_profiler_timestamp_consistency(self, device):
        """Verify that FunctionEvent timestamps can reconstruct Chrome trace ts values."""
        device_type = device.split(":")[0]
        with profile(activities=get_profiler_activities(device_type)) as prof:
            x = torch.randn(32, 32, device=device)
            torch.mm(x, x)

        trace_start_ns = prof.profiler.kineto_results.trace_start_ns()

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            # Chrome trace is relative to a different base time which is not exposed in Python.
            # It's probably not important to do so as we still have the relative differences
            # in duration.
            base_time_ns = j.get("baseTimeNanoseconds", 0)

            # Grab mm timestamp from events() and json
            fe_mm = next((e for e in prof.events() if e.name == "aten::mm"), None)
            json_mm = next(
                (
                    e
                    for e in j["traceEvents"]
                    if e.get("name") == "aten::mm" and e.get("ph") == "X"
                ),
                None,
            )

            # Reconstruct Chrome trace ts from events():
            # absolute_ns = mm_op_start_us * 1000 + trace_start_ns
            # chrome_ts = (absolute_ns - base_time_ns) / 1000 -> realign with json timeframe
            absolute_ns = int(fe_mm.time_range.start * 1000) + trace_start_ns
            recovered_ts = (absolute_ns - base_time_ns) / 1000
            self.assertEqual(
                recovered_ts,
                json_mm["ts"],
                msg="Recovered Chrome trace ts doesn't match JSON for aten::mm",
            )

    def test_profiler_external_id_parity(self, device):
        """Verify that FunctionEvent.external_id matches External id in Chrome trace JSON."""
        from collections import Counter

        device_type = device.split(":")[0]
        with profile(activities=get_profiler_activities(device_type)) as prof:
            with torch.profiler.record_function("test_region"):
                x = torch.randn(32, 32, device=device)
                y = torch.mm(x, x)
                z = y + x
                z.cpu()
                torch.accelerator.synchronize()

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            json_name_ext = Counter(
                (e["name"], e["args"]["External id"])
                for e in j["traceEvents"]
                if e.get("args", {}).get("External id") is not None
            )
            events_name_ext = Counter(
                (ev.name, ev.external_id) for ev in prof.events() if ev.external_id != 0
            )

            self.assertEqual(
                events_name_ext,
                json_name_ext,
                "(name, external_id) pairs differ between events() and Chrome trace JSON",
            )

    def test_profiler_activity_type_parity(self, device):
        """Verify activity_type on events() matches Chrome trace cat field."""
        device_type = device.split(":")[0]
        with profile(activities=get_profiler_activities(device_type)) as prof:
            x = torch.randn(32, 32, device=device)
            torch.mm(x, x)

        events = prof.events()
        for e in events:
            self.assertIsInstance(e.activity_type, str)
            self.assertGreater(len(e.activity_type), 0)

        mm_event = next((e for e in events if e.name == "aten::mm"), None)
        self.assertIsNotNone(mm_event)
        self.assertEqual(mm_event.activity_type, "cpu_op")

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                j = json.load(f)

            json_name_cats = {
                (e["name"], e["cat"])
                for e in j["traceEvents"]
                if e.get("ph") == "X" and "cat" in e
            }
            for e in events:
                self.assertIn(
                    (e.name, e.activity_type),
                    json_name_cats,
                    lambda msg: f"{msg}\nactivity_type mismatch for {e.name}",
                )


instantiate_device_type_tests(
    TestProfilerEventsParityDevice, globals(), except_for=("cpu",), allow_xpu=True
)


@unittest.skipIf(not kineto_available(), "Kineto is required")
class TestProfilerEventsParityCudaOnly(TestCase):
    """Structured-metadata parity tests keyed on CUPTI-specific trace
    categories/fields (cuda_runtime, cbid, cid, ...) that have no
    cross-backend equivalent."""

    hw_classification = HardwareClassification.CUDA

    def test_structured_metadata_matches_chrome_trace(self):
        # Compare metadata fields between events() and Chrome trace JSON to make sure they stay in parity
        # 1. Run a dummy workload with profiling enabled and collect the json/events() outputs
        # 2. Parse each event instance in the json and events() to create a key->value mapping
        #      - The key is a tuple of metadata fields that should be unique for each event
        #      - The value is a dict of metadata fields for that event
        # 3. Ensure that the keys and values match between the json and events() outputs

        from torch.autograd.profiler_util import _EVENT_METADATA_KEYS

        target_cats = ("cuda_runtime", "gpu_memcpy", "kernel")
        allowed_non_structured_trace_keys = {
            "External id",
            "correlation",
            "cbid",
            "cid",
            "device",
            "kind",
            "kernel",
            "ptr",
            "src",
            "dst",
        }
        supported_trace_keys = set(_EVENT_METADATA_KEYS).union(
            allowed_non_structured_trace_keys
        )

        def metadata_dict_from_trace_args(args):
            out = {}
            for kineto_key, (field_name, convert) in _EVENT_METADATA_KEYS.items():
                if kineto_key in args:
                    raw_value = args[kineto_key]
                    out[field_name] = (
                        convert(raw_value) if isinstance(raw_value, str) else raw_value
                    )
            return out

        def metadata_dict_from_function_event(fe):
            if fe.event_metadata is None:
                return {}

            out = {}
            for field_name, _ in _EVENT_METADATA_KEYS.values():
                val = getattr(fe.event_metadata, field_name)
                if val is not None:
                    out[field_name] = val
            return out

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(
                expose_kineto_event_metadata=True
            ),
        ) as prof:
            x = torch.randn(10, 10, device="cuda")
            y = torch.mm(x, x)
            z = x + y
            z.cpu()

        # Build a mapping from key to events() FunctionEvent metadata
        event_records = {}
        for fe in prof.events():
            if fe.external_id == 0 or fe.id == 0 or fe.activity_type not in target_cats:
                continue
            # Using just one of these keys could result in collisions, so try to uniquely identify the event with all of them
            key = (fe.name, fe.activity_type, fe.external_id, fe.id)
            self.assertNotIn(
                key,
                event_records,
                lambda msg: f"{msg}\nDuplicate FunctionEvent record key encountered: {key}",
            )
            event_records[key] = metadata_dict_from_function_event(fe)

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)

        json_records = {}
        # Track unexpected (event_name, cat, key) combos, deduplicated
        unexpected_combos: set[tuple[str, str, str]] = set()

        # Loop through the trace events to perform a comparison
        for te in trace["traceEvents"]:
            cat = te.get("cat", "")
            args = te.get("args", {})
            ext_id = args.get("External id")
            correlation = args.get("correlation")

            if ext_id is None or correlation is None:
                continue
            if cat not in target_cats:
                continue

            # Any metadata keys that show up in JSON should show up in events()
            for k in set(args) - supported_trace_keys:
                unexpected_combos.add((te["name"][:100], cat, k))

            # Build the same key from JSON to try to match with a FunctionEvent
            key = (te["name"], te["cat"], ext_id, correlation)
            self.assertNotIn(
                key,
                json_records,
                lambda msg: f"{msg}\nDuplicate Chrome trace record key encountered: {key}",
            )
            json_records[key] = metadata_dict_from_trace_args(args)

        failure_msg = """\
====================================================================================
IMPORTANT: Are you making a Kineto change and seeing this message?

New metadata keys (see below) were found in the Chrome trace JSON that are not
yet exposed through the profiler's events() API (i.e. EventMetadata in
torch/autograd/profiler_util.py).

To fix this properly, you need to make sure the new Kineto data makes its way
to the events() property. The steps are:

1. Add the new key(s) to _EVENT_METADATA_KEYS in torch/autograd/profiler_util.py
   with the appropriate field name and type converter.
2. Add corresponding field(s) to the EventMetadata dataclass in the same file.
3. If the key should NOT be mapped (e.g. it duplicates an existing FunctionEvent
   attribute), add it to allowed_non_structured_trace_keys in this test instead.

For a model PR to follow, see: https://github.com/pytorch/pytorch/pull/180100
===================================================================================="""
        if unexpected_combos:
            summary = "\n".join(
                f"  {name} ({cat}): {key!r}"
                for name, cat, key in sorted(unexpected_combos)
            )
            raise AssertionError(f"\n{failure_msg}\n\nUnmapped keys:\n{summary}")

        self.assertGreater(len(json_records), 0, "No device-side records were compared")
        self.assertEqual(
            set(event_records),
            set(json_records),
            "Device event identities differ between events() and Chrome trace JSON",
        )

        for key in json_records:
            expected_meta = json_records[key]
            actual_meta = event_records[key]
            self.assertEqual(
                actual_meta,
                expected_meta,
                lambda msg: f"{msg}\n{key}: structured metadata differs between events() and Chrome trace JSON",
            )

    def test_typed_metadata_matches_chrome_trace(self):
        # Match events to Chrome trace records by identity (via name, cat, external/correlation id),
        # then verify every metadata field has the same value in the matching trace record.
        target_cats = ("cuda_runtime", "gpu_memcpy", "kernel")

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            experimental_config=torch._C._profiler._ExperimentalConfig(
                expose_kineto_event_metadata=True
            ),
        ) as prof:
            x = torch.randn(10, 10, device="cuda")
            y = torch.mm(x, x)
            z = x + y
            z.cpu()

        event_records = {}
        for event in prof.events():
            if (
                event.external_id == 0
                or event.id == 0
                or event.activity_type not in target_cats
            ):
                continue
            key = (event.name, event.activity_type, event.external_id, event.id)
            self.assertNotIn(key, event_records)
            event_records[key] = dict(event.metadata or {})

        with TemporaryFileName(mode="w+") as fname:
            prof.export_chrome_trace(fname)
            with open(fname) as f:
                trace = json.load(f)

        json_records = {}
        for trace_event in trace["traceEvents"]:
            category = trace_event.get("cat", "")
            args = trace_event.get("args", {})
            external_id = args.get("External id")
            correlation = args.get("correlation")
            if (
                external_id is None
                or correlation is None
                or category not in target_cats
            ):
                continue
            key = (trace_event["name"], category, external_id, correlation)
            self.assertNotIn(key, json_records)
            json_records[key] = args

        self.assertGreater(len(json_records), 0)
        self.assertEqual(set(event_records), set(json_records))

        for key, trace_metadata in json_records.items():
            typed_metadata = event_records[key]
            self.assertGreater(len(typed_metadata), 0)
            self.assertEqual(set(typed_metadata) - set(trace_metadata), set())
            for field, value in typed_metadata.items():
                self.assertEqual(value, trace_metadata[field])


instantiate_device_type_tests(
    TestProfilerEventsParityCudaOnly, globals(), only_for=("cuda",)
)


@unittest.skipIf(not kineto_available(), "Kineto is required")
@instantiate_parametrized_tests
class TestProfilerTraceCompression(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("use_python_export", [False, True])
    @parametrize(
        "suffix",
        [".json", ".json.gz", ".json.zst", "", ".unknown", ".zst.bak", ".gz.bak"],
    )
    def test_export(self, use_python_export, suffix):
        if suffix.endswith(".zst"):
            zstd = try_import("pyzstd") or try_import("zstandard")
            if zstd is None:
                self.skipTest("requires zstandard or pyzstd")
            opener = zstd.open
        elif suffix.endswith(".gz"):
            opener = gzip.open
        else:
            opener = open

        value = "café 中"
        escape_unicode = use_python_export and not suffix.endswith(".zst")
        metadata = json.dumps(value, ensure_ascii=escape_unicode)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            prof.add_metadata_json("compression_test", metadata)
            torch.ones(8) + 1
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace" + suffix)
            prof.export_chrome_trace(path, use_python_export=use_python_export)
            with opener(path, "rt", encoding="utf-8") as f:
                trace = json.load(f)
            self.assertEqual(trace["compression_test"], value)

    @parametrize("suffix", [".json.gz", ".json.zst"])
    def test_export_keeps_kineto_sibling(self, suffix):
        if suffix.endswith(".zst") and not (
            try_import("pyzstd") or try_import("zstandard")
        ):
            self.skipTest("requires zstandard or pyzstd")
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1
        kineto_export = prof.profiler.export_chrome_trace

        def export_with_sibling(path, *args, **kwargs):
            # Some Kineto builds write extra files next to the JSON.
            kineto_export(path, *args, **kwargs)
            with open(path.removesuffix(".json") + ".extra", "wb") as f:
                f.write(b"extra")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace" + suffix)
            with patch.object(
                prof.profiler, "export_chrome_trace", export_with_sibling
            ):
                prof.export_chrome_trace(path)
            sibling = os.path.join(tmpdir, "trace.extra")
            self.assertTrue(os.path.exists(path))
            self.assertTrue(os.path.exists(sibling))
            with open(sibling, "rb") as f:
                self.assertEqual(f.read(), b"extra")
            # The uncompressed JSON stays in the temporary directory.
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "trace.json")))

    @parametrize("use_python_export", [False, True])
    def test_missing_zstd(self, use_python_export):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace.json.zst")
            with patch.dict(sys.modules, {"zstandard": None, "pyzstd": None}):
                message = "requires zstandard or pyzstd.*pip install zstandard.*pip install pyzstd"
                with self.assertRaisesRegex(ImportError, message):
                    prof.export_chrome_trace(path, use_python_export=use_python_export)
                self.assertFalse(os.path.exists(path))
                # A missing dependency must not consume the native trace.
                gzip_path = os.path.join(tmpdir, "trace.json.gz")
                prof.export_chrome_trace(gzip_path, use_python_export=use_python_export)
                with gzip.open(gzip_path, "rt") as f:
                    self.assertIn("traceEvents", json.load(f))

    @parametrize("use_python_export", [False, True])
    @parametrize("suffix", [".json", ".json.gz"])
    def test_export_to_missing_dir(self, use_python_export, suffix):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = os.path.join(tmpdir, "missing_dir", "trace" + suffix)
            # Only Kineto's native save raises from C++; the rest fail in open().
            native = suffix == ".json" and not use_python_export
            error = RuntimeError if native else FileNotFoundError
            with self.assertRaisesRegex(error, "missing_dir"):
                prof.export_chrome_trace(bad_path, use_python_export=use_python_export)
            # A failed export must not consume the native trace.
            path = os.path.join(tmpdir, "trace" + suffix)
            prof.export_chrome_trace(path, use_python_export=use_python_export)
            opener = gzip.open if suffix.endswith(".gz") else open
            with opener(path, "rt") as f:
                self.assertIn("traceEvents", json.load(f))

    def test_failed_compressed_export_keeps_existing_file(self):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        def failing_export(path, *args, **kwargs):
            raise OSError("export failed")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace.json.gz")
            with open(path, "wb") as f:
                f.write(b"existing trace")
            with patch.object(prof.profiler, "export_chrome_trace", failing_export):
                with self.assertRaisesRegex(OSError, "export failed"):
                    prof.export_chrome_trace(path)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"existing trace")
            # The partially written file is cleaned up.
            self.assertEqual(os.listdir(tmpdir), ["trace.json.gz"])

    @unittest.skipIf(
        not torch._C._autograd._kineto_perfetto_available(),
        "Kineto built without native Perfetto trace support",
    )
    @parametrize("suffix", [".pftrace", ".pftrace.gz"])
    def test_export_perfetto_trace(self, suffix):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace" + suffix)
            prof.export_perfetto_trace(path)
            # Only the requested Perfetto trace should be written (no sibling .json).
            self.assertEqual(os.listdir(tmpdir), ["trace" + suffix])
            opener = gzip.open if suffix.endswith(".gz") else open
            with opener(path, "rb") as f:
                data = f.read()
            self.assertGreater(len(data), 0)
            # Every Perfetto Trace begins with Trace.packet (field 1,
            # length-delimited => wire tag 0x0a) followed by a varint length.
            self.assertEqual(data[0], 0x0A)
            # Consistent with export_chrome_trace(), a second save fails.
            with self.assertRaisesRegex(RuntimeError, "already saved"):
                prof.export_perfetto_trace(os.path.join(tmpdir, "second.pftrace"))

    @unittest.skipIf(
        not torch._C._autograd._kineto_perfetto_available(),
        "Kineto built without native Perfetto trace support",
    )
    @parametrize("suffix", [".pftrace", ".pftrace.gz"])
    def test_export_perfetto_trace_missing_dir(self, suffix):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = os.path.join(tmpdir, "missing_dir", "trace" + suffix)
            error = RuntimeError if suffix == ".pftrace" else FileNotFoundError
            with self.assertRaisesRegex(error, "missing_dir"):
                prof.export_perfetto_trace(bad_path)
            # A failed export must not consume the native trace.
            path = os.path.join(tmpdir, "trace" + suffix)
            prof.export_perfetto_trace(path)
            self.assertEqual(os.listdir(tmpdir), ["trace" + suffix])
            opener = gzip.open if suffix.endswith(".gz") else open
            with opener(path, "rb") as f:
                self.assertGreater(len(f.read()), 0)

    def test_export_perfetto_trace_cuspy_backend(self):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            torch.ones(8) + 1

        prof._use_cuspy = True
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "Zstd compression"):
                prof.export_perfetto_trace(os.path.join(tmpdir, "trace.pftrace.zst"))
            with self.assertRaisesRegex(ValueError, r"\.pftrace"):
                prof.export_perfetto_trace(os.path.join(tmpdir, "trace.perfetto"))

            # Observer unavailable: warns, clears window state, and writes nothing.
            prof._cuspy_profiler_observer = None
            prof._cuspy_window_id = 7
            out_path = os.path.join(tmpdir, "trace.pftrace")
            with (
                patch("torch.profiler.profiler._WARNINGS_SHOWN", set()),
                self.assertWarnsRegex(UserWarning, "skipping perfetto trace export"),
            ):
                prof.export_perfetto_trace(out_path)
            self.assertIsNone(prof._cuspy_window_id)
            self.assertEqual(os.listdir(tmpdir), [])

            # Mock available observer: exports Chrome JSON to a temp file and
            # delegates Perfetto conversion to set_export + join.
            calls = []

            class _FakeCuspyObserver:
                available = True

                def set_export(self, window_id, json_path, pftrace_path):
                    calls.append(("set_export", window_id, json_path, pftrace_path))

                def join(self):
                    calls.append(("join",))

            prof._cuspy_profiler_observer = _FakeCuspyObserver()
            prof._cuspy_window_id = 42
            prof._cuspy_async_export = False
            try:
                prof.export_perfetto_trace(out_path)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][0], "set_export")
                self.assertEqual(calls[0][1], 42)
                self.assertTrue(os.path.exists(calls[0][2]))
                self.assertEqual(calls[0][3], out_path)
                self.assertEqual(calls[1], ("join",))
                self.assertIsNone(prof._cuspy_profiler_observer)
                self.assertIsNone(prof._cuspy_window_id)
            finally:
                if (
                    calls
                    and calls[0][0] == "set_export"
                    and os.path.exists(calls[0][2])
                ):
                    os.remove(calls[0][2])

            # If set_export raises, the temporary Chrome JSON file is cleaned up.
            leaked_paths = []

            class _FailingCuspyObserver:
                available = True

                def set_export(self, window_id, json_path, pftrace_path):
                    leaked_paths.append(json_path)
                    raise RuntimeError("set_export failed")

            with profile(activities=[ProfilerActivity.CPU]) as prof2:
                torch.ones(8) + 1
            prof2._use_cuspy = True
            prof2._cuspy_profiler_observer = _FailingCuspyObserver()
            prof2._cuspy_window_id = 43
            with self.assertRaisesRegex(RuntimeError, "set_export failed"):
                prof2.export_perfetto_trace(out_path)
            self.assertEqual(len(leaked_paths), 1)
            self.assertFalse(os.path.exists(leaked_paths[0]))


@unittest.skipIf(not kineto_available(), "Kineto is required")
class TestPythonChromeTraceExport(TestCase):
    """Verify that the Python streaming exporter produces traces equivalent
    to the C++ Kineto save() path."""

    hw_classification = HardwareClassification.ACCELERATOR

    def _profile_workload(self, device):
        x = torch.randn(64, 64, device=device)
        with profile(activities=get_profiler_activities(device.split(":")[0])) as prof:
            for _ in range(20):
                torch.mm(x, x)
                torch.add(x, x)
            torch.accelerator.synchronize()
        return prof

    def test_python_export_matches_kineto(self, device):
        prof = self._profile_workload(device)

        with tempfile.TemporaryDirectory() as tmpdir:
            kineto_path = os.path.join(tmpdir, "kineto.json")
            prof.profiler.kineto_results.save(kineto_path)

            py_path = os.path.join(tmpdir, "python.json")
            from torch.profiler._chrome_trace_export import (
                export_chrome_trace as _export,
            )

            _export(prof.profiler.kineto_results, py_path)

            with open(kineto_path) as f:
                kineto_trace = json.load(f)
            with open(py_path) as f:
                py_trace = json.load(f)

        kineto_events = kineto_trace["traceEvents"]
        py_events = py_trace["traceEvents"]

        def _activity_events(events):
            return [
                e
                for e in events
                if e.get("ph") == "X" and e.get("cat") not in ("Trace",)
            ]

        kineto_acts = _activity_events(kineto_events)
        py_acts = _activity_events(py_events)
        self.assertEqual(
            len(kineto_acts),
            len(py_acts),
            lambda msg: f"{msg}\nActivity event count mismatch: kineto={len(kineto_acts)}, python={len(py_acts)}",
        )

        from collections import Counter

        kineto_names = Counter((e["cat"], e["name"]) for e in kineto_acts)
        py_names = Counter((e["cat"], e["name"]) for e in py_acts)
        self.assertEqual(
            kineto_names, py_names, "Event (cat, name) distribution differs"
        )

        def _strip_ev_idx(event):
            """Return a copy with the internal 'Ev Idx' arg removed."""
            e = dict(event)
            args = dict(e.get("args", {}))
            args.pop("Ev Idx", None)
            e["args"] = args
            return e

        kineto_sorted = sorted(
            [_strip_ev_idx(e) for e in kineto_acts],
            key=lambda e: (e["cat"], e["name"], e["ts"]),
        )
        py_sorted = sorted(
            [_strip_ev_idx(e) for e in py_acts],
            key=lambda e: (e["cat"], e["name"], e["ts"]),
        )
        # Compare every key of every activity event.
        for ke, pe in zip(kineto_sorted, py_sorted):
            self.assertEqual(
                ke,
                pe,
                lambda msg: f"{msg}\nEvent mismatch for {ke['cat']}::{ke['name']} at ts={ke['ts']}",
            )

        # Flow event parity (ph, id, cat).
        kineto_flow = sorted(
            [
                (e["ph"], e["id"], e.get("cat", ""))
                for e in kineto_events
                if e.get("ph") in ("s", "f")
            ],
        )
        py_flow = sorted(
            [
                (e["ph"], e["id"], e.get("cat", ""))
                for e in py_events
                if e.get("ph") in ("s", "f")
            ],
        )
        self.assertEqual(kineto_flow, py_flow, "Flow events differ")

    def test_python_export_gzip(self, device):
        import gzip as gzip_mod

        prof = self._profile_workload(device)

        with tempfile.TemporaryDirectory() as tmpdir:
            gz_path = os.path.join(tmpdir, "trace.json.gz")
            prof.export_chrome_trace(gz_path, use_python_export=True)

            with gzip_mod.open(gz_path, "rt") as f:
                trace = json.load(f)

        self.assertIn("traceEvents", trace)
        x_events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
        self.assertGreater(len(x_events), 0)

    def test_python_export_plain_json(self, device):
        prof = self._profile_workload(device)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "trace.json")
            prof.export_chrome_trace(json_path, use_python_export=True)

            with open(json_path) as f:
                trace = json.load(f)

        self.assertIn("traceEvents", trace)
        x_events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
        self.assertGreater(len(x_events), 0)


instantiate_device_type_tests(
    TestPythonChromeTraceExport, globals(), except_for=("cpu",), allow_xpu=True
)


@unittest.skipIf(not kineto_available(), "Kineto is required")
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestPythonChromeTraceExportCudaOnly(TestCase):
    """Python streaming exporter checks keyed on CUDA-specific data (CUDA runtime/
    driver versions, CUDA graph annotations) that have no cross-backend equivalent."""

    hw_classification = HardwareClassification.CUDA

    def _profile_workload(self):
        x = torch.randn(64, 64, device="cuda")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                torch.mm(x, x)
                torch.add(x, x)
            torch.cuda.synchronize()
        return prof

    # The envelope is NVIDIA-shaped on both sides, and on ROCm the two sides disagree:
    # kineto's ROCm backend writes hip_driver_version/hip_runtime_version instead of the
    # cuda_* keys, and its device-property set names two fields differently
    # (maxSharedMemoryPerMultiProcessor, regsPerBlock) from the cudaDeviceProp shape the
    # exporter reproduces. The event-stream comparisons above hold on ROCm; only the
    # envelope has no defined ROCm equivalence yet.
    @unittest.skipIf(TEST_WITH_ROCM, "Chrome-trace envelope is not validated on ROCm")
    def test_python_export_envelope_matches_kineto(self):
        """Top-level trace keys, which the profiler result does not expose and the
        exporter therefore recomputes: device properties and the CUDA versions kineto
        writes from logGpuVersions()."""
        prof = self._profile_workload()

        with tempfile.TemporaryDirectory() as tmpdir:
            kineto_path = os.path.join(tmpdir, "kineto.json")
            prof.profiler.kineto_results.save(kineto_path)
            py_path = os.path.join(tmpdir, "python.json")
            prof.export_chrome_trace(py_path, use_python_export=True)

            with open(kineto_path) as f:
                kineto_trace = json.load(f)
            with open(py_path) as f:
                py_trace = json.load(f)

        self.assertEqual(
            py_trace["cuda_runtime_version"], kineto_trace["cuda_runtime_version"]
        )
        # The Python exporter omits the driver version when the optional cuda-bindings
        # package is unavailable or cannot query its CUDA runtime.
        if "cuda_driver_version" in py_trace:
            self.assertEqual(
                py_trace["cuda_driver_version"], kineto_trace["cuda_driver_version"]
            )
        # regsPerBlock is the one field torch's device properties do not carry, so the
        # exporter omits it; everything else must match what kineto wrote.
        for py_device, kineto_device in zip(
            py_trace["deviceProperties"], kineto_trace["deviceProperties"]
        ):
            self.assertEqual(
                py_device,
                {k: v for k, v in kineto_device.items() if k != "regsPerBlock"},
            )

    def test_cuda_graph_annotations_reach_the_trace(self):
        """End to end: annotations recorded at capture are baked into a replay's
        kernel events by export_chrome_trace(cuda_graph_annotations=...)."""
        from torch.cuda._graph_annotations import _reset_kernel_annotations
        from torch.cuda.graph_annotations import (
            get_kernel_annotations,
            is_available,
            mark_kernels,
        )

        if not is_available():
            self.skipTest("CUDA graph annotations are unavailable")

        _reset_kernel_annotations()
        self.addCleanup(_reset_kernel_annotations)
        x = torch.randn(64, 64, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, enable_annotations=True):
            with mark_kernels({"name": "phase_a", "stream": 61}):
                _ = x + 1
        self.assertGreater(len(get_kernel_annotations()), 0)

        # The first profiled iterations can drop kernels while CUPTI warms up.
        for _ in range(3):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                graph.replay()
                torch.cuda.synchronize()
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "trace.json")
                prof.export_chrome_trace(
                    path,
                    cuda_graph_annotations=get_kernel_annotations(),
                    graph_lanes="all",
                )
                with open(path) as f:
                    trace = json.load(f)
            annotated = [
                e
                for e in trace["traceEvents"]
                if e.get("args", {}).get("name") == "phase_a"
            ]
            if annotated:
                break

        self.assertTrue(trace.get("cudaGraphInlineAnnotated"))
        self.assertGreater(len(annotated), 0)
        for event in annotated:
            self.assertEqual(event["tid"], 61)
            self.assertEqual(event["args"]["stream"], 61)
            self.assertIn("original_stream", event["args"])


class _StubActivity:
    """Minimal stand-in for ITraceActivity: the accessors the exporter calls."""

    def __init__(self, cat, name, rid, ts=100, metadata_json="", did=0):
        self._cat, self._name, self._rid = cat, name, rid
        self._ts, self._metadata_json, self._did = ts, metadata_json, did

    def type(self):
        return self._cat

    def name(self):
        return self._name

    def device_id(self):
        return self._did

    def resource_id(self):
        return self._rid

    def timestamp(self):
        return self._ts

    def duration(self):
        return 10

    def correlation_id(self):
        return 0

    def linked_correlation_id(self):
        return 0

    def linked_activity(self):
        return None

    def metadata_json(self):
        return self._metadata_json

    def flow_id(self):
        return 0

    def flow_start(self):
        return False

    def flow_type(self):
        return 2


class _StubResults:
    def __init__(self, activities):
        self._activities = activities

    def trace_activities(self):
        return self._activities


class TestChromeTraceInlineAnnotations(TestCase):
    """Inline CUDA-graph annotations, driven through stub activities so the branches
    are covered without a capture or a live profiler."""

    hw_classification = HardwareClassification.GENERIC

    def _export(self, activities, **kwargs):
        from torch.profiler._chrome_trace_export import export_chrome_trace

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace.json")
            export_chrome_trace(_StubResults(activities), path, **kwargs)
            with open(path) as f:
                return json.load(f)

    @staticmethod
    def _metadata(graph_node_id):
        return f'"stream": 3, "graph node id": {graph_node_id}'

    @staticmethod
    def _kernels(trace):
        return [e for e in trace["traceEvents"] if e.get("cat") == "kernel"]

    def test_annotation_fields_and_lane(self):
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={42: [{"name": "phase_a", "stream": 61}]},
            graph_lanes="all",
        )
        self.assertTrue(trace["cudaGraphInlineAnnotated"])
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["args"]["name"], "phase_a")
        # tid, args.stream and the annotation agree on the lane; the hardware stream
        # the work actually ran on is kept as original_stream.
        self.assertEqual(kernel["tid"], 61)
        self.assertEqual(kernel["args"]["stream"], 61)
        self.assertEqual(kernel["args"]["original_stream"], 3)
        # The lane gets a name of its own.
        names = [
            e
            for e in trace["traceEvents"]
            if e.get("name") == "thread_name" and e["tid"] == 61
        ]
        self.assertEqual(len(names), 1)

    def test_lane_named_by_annotation(self):
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={42: [{"Process Group Description": "DP", "stream": 61}]},
            graph_lanes="all",
        )
        [name_event] = [
            e
            for e in trace["traceEvents"]
            if e.get("name") == "thread_name" and e["tid"] == 61
        ]
        self.assertEqual(name_event["args"]["name"], "DP")

    def test_unannotated_graph_work_moves_to_default_stream(self):
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={99: [{"name": "other"}]},
            graph_lanes="all",
        )
        # Nothing matched, so no inline flag -- but graphed work still collapses onto
        # the default lane instead of scattering over the replay's hardware streams.
        self.assertNotIn("cudaGraphInlineAnnotated", trace)
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["tid"], 7)
        self.assertEqual(kernel["args"]["stream"], 7)
        self.assertEqual(kernel["args"]["original_stream"], 3)

    def test_non_graph_work_untouched(self):
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json='"stream": 3')],
            annotations={42: [{"name": "phase_a"}]},
        )
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["tid"], 3)
        self.assertNotIn("original_stream", kernel["args"])

    def test_orphaned_user_annotation_slices_dropped(self):
        # CUPTI replicates gpu_user_annotation onto every stream a graph replays on.
        # A slice keeps its lane only if work stayed there: lane 3's kernel moved to 61.
        trace = self._export(
            [
                _StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42)),
                _StubActivity("gpu_user_annotation", "ann_moved", rid=3),
                _StubActivity("kernel", "eager", rid=9),
                _StubActivity("gpu_user_annotation", "ann_kept", rid=9),
            ],
            annotations={42: [{"name": "phase_a", "stream": 61}]},
            graph_lanes="all",
        )
        kept = [
            e["name"]
            for e in trace["traceEvents"]
            if e.get("cat") == "gpu_user_annotation"
        ]
        self.assertEqual(kept, ["ann_kept"])

    def test_args_carry_one_stream_key(self):
        # The metadata fragment kineto supplies already has a "stream"; the lane must
        # replace it rather than append a second (duplicate keys are parser-dependent).
        from torch.profiler._chrome_trace_export import export_chrome_trace

        def reject_duplicates(pairs):
            keys = [k for k, _ in pairs]
            self.assertEqual(len(keys), len(set(keys)), f"duplicate keys in {keys}")
            return dict(pairs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "trace.json")
            export_chrome_trace(
                _StubResults(
                    [
                        _StubActivity(
                            "kernel", "k", rid=3, metadata_json=self._metadata(42)
                        )
                    ]
                ),
                path,
                annotations={42: [{"name": "phase_a", "stream": 61}]},
                graph_lanes="all",
            )
            with open(path) as f:
                trace = json.load(f, object_pairs_hook=reject_duplicates)

        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["args"]["stream"], 61)
        self.assertEqual(kernel["args"]["original_stream"], 3)

    def test_empty_annotations_leave_events_alone(self):
        # Nothing to inject, so no lane pass: an empty mapping reads as None rather than
        # collapsing every graphed event onto one lane for no benefit.
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={},
        )
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["tid"], 3)
        self.assertNotIn("original_stream", kernel["args"])

    def test_annotations_alone_move_nothing(self):
        # The default: annotate the events, leave the trace's stream layout alone, even
        # for an annotation that names a lane.
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={42: [{"name": "phase_a", "stream": 61}]},
        )
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["args"]["name"], "phase_a")
        self.assertEqual(kernel["tid"], 3)
        self.assertEqual(kernel["args"]["stream"], 3)
        self.assertNotIn("original_stream", kernel["args"])

    def test_invalid_graph_lanes_rejected(self):
        with self.assertRaisesRegex(ValueError, "graph_lanes"):
            self._export([], annotations={1: [{"name": "x"}]}, graph_lanes="lanes")

    def test_graph_lanes_all_without_annotations_rejected(self):
        # Standalone it would only collapse every graphed event onto default_stream.
        with self.assertRaisesRegex(ValueError, "needs cuda_graph_annotations"):
            self._export([], graph_lanes="all")

    def test_recorded_stream_reported_when_lanes_off(self):
        # graph_lanes="none" must not act on the recorded lane, but must not lose it
        # either: args.stream still names the stream the event actually ran on.
        trace = self._export(
            [_StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42))],
            annotations={42: [{"name": "phase_a", "stream": 61}]},
        )
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["tid"], 3)
        self.assertEqual(kernel["args"]["stream"], 3)
        self.assertEqual(kernel["args"]["annotated_stream"], 61)
        self.assertNotIn("original_stream", kernel["args"])

    def test_without_annotations_nothing_changes(self):
        activities = [
            _StubActivity("kernel", "k", rid=3, metadata_json=self._metadata(42)),
            _StubActivity("gpu_user_annotation", "ann", rid=3),
        ]
        trace = self._export(activities)
        self.assertNotIn("cudaGraphInlineAnnotated", trace)
        [kernel] = self._kernels(trace)
        self.assertEqual(kernel["tid"], 3)
        self.assertNotIn("original_stream", kernel["args"])
        self.assertEqual(
            len(
                [
                    e
                    for e in trace["traceEvents"]
                    if e.get("cat") == "gpu_user_annotation"
                ]
            ),
            1,
        )


@unittest.skipIf(not kineto_available(), "Kineto is required")
@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@instantiate_parametrized_tests
class TestMetadataJsonFormatCUDA(TestCase):
    """Guard the format of ITraceActivity.metadataJson() for kernel events.

    The Python-side chrome trace exporter splices metadataJson() verbatim
    into the output JSON and extracts specific fields (like graph node id)
    via string matching. These tests ensure the format stays stable so that
    downstream consumers don't silently break.
    """

    hw_classification = HardwareClassification.CUDA

    def _get_kernel_metadata(self):
        x = torch.randn(64, 64, device="cuda")
        # The first profiled iteration(s) can drop CUDA kernels while CUPTI
        # warms up, so retry a few times before giving up.
        activities = []
        for _ in range(3):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                torch.mm(x, x)
                torch.cuda.synchronize()
            activities = prof.profiler.kineto_results.trace_activities()
            for act in activities:
                if act.type() == "kernel":
                    return act.metadata_json()

        raw_types = collections.Counter(act.type() for act in activities)
        event_cats = collections.Counter(
            e.activity_type for e in prof.events() if getattr(e, "activity_type", None)
        )
        self.fail(
            f"No kernel activity found. cuda={torch.version.cuda} "
            f"supported={supported_activities()} n={len(activities)} "
            f"trace_activities_types={dict(raw_types)} events_cats={dict(event_cats)}"
        )

    def test_metadata_json_is_valid_json_fragment(self):
        md = self._get_kernel_metadata()
        parsed = json.loads("{" + md + "}")
        self.assertIsInstance(parsed, dict)
        self.assertGreater(len(parsed), 0)

    def test_kernel_metadata_has_expected_fields(self):
        md = self._get_kernel_metadata()
        parsed = json.loads("{" + md + "}")
        common_keys = ["device", "stream", "correlation", "grid", "block"]
        cuda_only_keys = [
            "queued",
            "context",
            "registers per thread",
            "shared memory",
            "blocks per SM",
            "warps per SM",
            "graph node id",
        ]
        expected = common_keys if TEST_WITH_ROCM else common_keys + cuda_only_keys
        for key in expected:
            self.assertIn(
                key,
                parsed,
                lambda msg: f"{msg}\nMissing field '{key}' in kernel metadataJson",
            )

    def test_kernel_metadata_field_types(self):
        md = self._get_kernel_metadata()
        parsed = json.loads("{" + md + "}")
        common_int_keys = ["device", "stream", "correlation"]
        cuda_only_int_keys = [
            "queued",
            "context",
            "registers per thread",
            "shared memory",
            "graph node id",
        ]
        int_keys = (
            common_int_keys if TEST_WITH_ROCM else common_int_keys + cuda_only_int_keys
        )
        for key in int_keys:
            self.assertIsInstance(
                parsed[key],
                int,
                lambda msg: f"{msg}\nExpected int for '{key}', got {type(parsed[key]).__name__}",
            )
        for key in ["grid", "block"]:
            self.assertIsInstance(parsed[key], list)
            self.assertEqual(len(parsed[key]), 3)

    def _profile(self, fn):
        # The first session can miss GPU records while CUPTI initializes (see
        # _get_kernel_metadata), so one warmup session is always discarded.
        for _ in range(2):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                fn()
                torch.cuda.synchronize()
        return prof

    def _profile_gpu_activities(self, fn, types):
        return [
            act
            for act in self._profile(fn).profiler.kineto_results.trace_activities()
            if act.type() in types
        ]

    def _assert_kernel_dims(self, acts):
        kernels = [act for act in acts if act.type() == "kernel"]
        self.assertTrue(kernels, "expected at least one kernel event")
        # ROCm launch API events carry grid/block (global work sizes are
        # converted to workgroups for hipExtModuleLaunchKernel and
        # hipHccModuleLaunchKernel); CUPTI runtime events carry neither.
        launches = {}
        for act in acts:
            if act.type() == "cuda_runtime":
                md = json.loads("{" + act.metadata_json() + "}")
                if "grid" in md:
                    launches[act.correlation_id()] = md
        for act in kernels:
            parsed = json.loads("{" + act.metadata_json() + "}")
            launch = launches.get(act.correlation_id())
            for key in ["grid", "block"]:
                self.assertIn(key, parsed, f"missing '{key}' for kernel '{act.name()}'")
                self.assertEqual(len(parsed[key]), 3)
                self.assertTrue(
                    all(d > 0 for d in parsed[key]),
                    f"non-positive {key} {parsed[key]} for kernel '{act.name()}'",
                )
                if launch is not None:
                    self.assertEqual(
                        parsed[key],
                        launch[key],
                        f"{key} of kernel '{act.name()}' differs from its launch",
                    )

    def test_all_kernel_events_have_dims(self):
        # Every kernel-typed event must carry launch dimensions, matching the
        # launch API call when the runtime records them.
        x = torch.randn(64, 64, device="cuda")
        self._assert_kernel_dims(
            self._profile_gpu_activities(
                lambda: torch.mm(x, x), ("kernel", "cuda_runtime")
            )
        )

    def test_graph_kernel_events_have_dims(self):
        # Graph replays issue no per-kernel launch API records; dims must
        # still be reported for the kernels they dispatch.
        x = torch.randn(64, 64, device="cuda")
        # Warm up so the BLAS handle and workspace are not created during capture.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.mm(x, x)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _ = torch.mm(x, x)
        self._assert_kernel_dims(
            self._profile_gpu_activities(graph.replay, ("kernel", "cuda_runtime"))
        )

    def test_runtime_internal_dispatches_are_not_kernels(self):
        # Same-device clone() goes through cudaMemcpyAsync, which the runtime
        # may implement with an internal copy kernel instead of DMA.  That
        # dispatch must be reported as the memcpy the user asked for, with
        # its size, and must not surface as a kernel.
        x = torch.randn(64, 64, device="cuda")
        nbytes = x.nbytes
        gpu_acts = self._profile_gpu_activities(
            x.clone, ("kernel", "gpu_memcpy", "gpu_memset")
        )
        memcpys = [act for act in gpu_acts if act.type() == "gpu_memcpy"]
        self.assertTrue(memcpys, "expected a gpu_memcpy event for clone()")
        self.assertIn(
            "Memcpy DtoD (Device -> Device)",
            [act.name() for act in memcpys],
            f"copy events: {[(a.name(), a.metadata_json()) for a in memcpys]}",
        )
        sizes = [json.loads("{" + act.metadata_json() + "}") for act in memcpys]
        self.assertIn(
            nbytes,
            [md.get("bytes") for md in sizes],
            f"no {nbytes}-byte copy in {sizes}",
        )
        for act in gpu_acts:
            if act.type() == "kernel":
                self.assertNotIn("__amd_rocclr_", act.name())

    @parametrize("numel", [5, 1024])
    def test_runtime_memsets_are_not_kernels(self, numel):
        # zero_() on a dense tensor calls cudaMemsetAsync, which ROCm
        # implements with fill kernels.  They must be reported as memsets that
        # add up to the requested size, never as kernels.  20 bytes is not a
        # multiple of 16, which some runtimes split into two dispatches.
        # (Memset nodes replayed from a graph are still reported as kernels.)
        x = torch.empty(numel, device="cuda")
        gpu_acts = self._profile_gpu_activities(x.zero_, ("kernel", "gpu_memset"))
        memsets = [act for act in gpu_acts if act.type() == "gpu_memset"]
        self.assertTrue(memsets, f"expected a gpu_memset event, got {gpu_acts}")
        metadata = [json.loads("{" + act.metadata_json() + "}") for act in memsets]
        self.assertEqual(sum(md.get("bytes", 0) for md in metadata), x.nbytes)
        for act in gpu_acts:
            if act.type() == "kernel":
                self.assertNotIn("__amd_rocclr_", act.name())

    def test_runtime_memsets_have_flows(self):
        # The memset API call must start an async CPU->GPU flow that ends on
        # each of its gpu_memset events.
        x = torch.empty(1024, device="cuda")
        with TemporaryFileName(mode="w+") as fname:
            self._profile(x.zero_).export_chrome_trace(fname)
            with open(fname) as f:
                events = json.load(f)["traceEvents"]
        flows = {(e["ph"], e["id"]) for e in events if e.get("cat") == "ac2g"}
        memsets = [e for e in events if e.get("cat") == "gpu_memset"]
        self.assertTrue(memsets, "expected a gpu_memset event")
        for e in memsets:
            correlation = e["args"]["correlation"]
            self.assertIn(("s", correlation), flows)
            self.assertIn(("f", correlation), flows)

    def test_metadata_json_key_value_format(self):
        md = self._get_kernel_metadata()
        # Verify the ": " (colon-space) separator convention that string
        # splicing in the export path relies on for field extraction.
        if not TEST_WITH_ROCM:
            self.assertIn('"graph node id": ', md)
        self.assertIn('"correlation": ', md)
        self.assertIn('"stream": ', md)


if __name__ == "__main__":
    run_tests()
