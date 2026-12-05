# Owner(s): ["module: inductor"]

import contextlib
import copy
import json
import os
import tempfile
import unittest

import torch
from torch._inductor import config
from torch._inductor.profiler import _InductorTraceProcessor, inductor_trace_handler
from torch.profiler import kineto_available, profile, ProfilerActivity
from torch.testing._internal.common_utils import (
    run_tests,
    TestCase,
    xfailIfNoAcceleratorTriton,
)
from torch.testing._internal.inductor_utils import GPU_TYPE


class InductorProfilerTraceTests(TestCase):
    @contextlib.contextmanager
    def _kernel_information_jsons(self, kernel_information_jsons):
        import torch._inductor.debug as inductor_debug

        previous = copy.deepcopy(inductor_debug.get_kernel_information_jsons())
        current = inductor_debug.get_kernel_information_jsons()
        current.clear()
        current.update(kernel_information_jsons)
        try:
            yield
        finally:
            current.clear()
            current.update(previous)

    def test_build_flow_mapping_supports_sparse_flow_ids(self):
        flow_id = 1_000_000_000
        trace = {
            "traceEvents": [
                {
                    "name": "aten::add",
                    "cat": "cpu_op",
                    "ph": "X",
                    "ts": 0,
                    "dur": 5,
                    "tid": 1,
                    "args": {},
                },
                {
                    "name": "ac2g",
                    "cat": "ac2g",
                    "ph": "s",
                    "id": flow_id,
                    "ts": 5,
                    "tid": 1,
                    "args": {},
                },
                {
                    "name": "triton_poi_fused_add_0",
                    "cat": "kernel",
                    "ph": "X",
                    "ts": 10,
                    "dur": 7,
                    "tid": 2,
                    "args": {},
                },
                {
                    "name": "ac2g",
                    "cat": "ac2g",
                    "ph": "f",
                    "id": flow_id,
                    "ts": 17,
                    "tid": 2,
                    "args": {},
                },
            ]
        }

        prof = _InductorTraceProcessor()
        prof._assign_uniq_id_to_event(trace)

        src2dst, dst2src = prof._build_flow_mapping(
            trace,
            [trace["traceEvents"][1], trace["traceEvents"][3]],
        )

        self.assertEqual(src2dst, {0: 2})
        self.assertEqual(dst2src, {2: 0})

    def test_maybe_triton_call_uses_inductor_prefix(self):
        prof = _InductorTraceProcessor()

        self.assertTrue(prof._maybe_triton_call("triton_poi_fused_add_0"))
        self.assertFalse(prof._maybe_triton_call("not_triton_related"))

    def test_cached_graph_provenance_markers(self):
        region = "## Call CompiledFxGraph cached_forward ##"
        stacks = [["model.py:10 in forward"], ["model.py:20 in forward"]]
        kernel_information = {
            region: {
                f"custom_kernel_0:{i + 1}": stack for i, stack in enumerate(stacks)
            }
        }

        def event(name, cat, ts, dur, args=None, tid=1):
            return {
                "name": name,
                "cat": cat,
                "ph": "X",
                "ts": ts,
                "dur": dur,
                "pid": 1,
                "tid": tid,
                "args": args or {},
            }

        events = [event(region, "user_annotation", 0, 100)]
        for i, ts in enumerate((10, 30), 1):
            events.extend(
                [
                    event(f"inductor_provenance:custom_kernel_0:{i}", "cpu_op", ts, 1),
                    event(
                        "cuLaunchKernel",
                        "cuda_driver",
                        ts + 2,
                        2,
                        {"correlation": i, "External id": i},
                    ),
                    # GPU execution may outlive the graph's CPU annotation.
                    event(
                        "custom_kernel",
                        "kernel",
                        100 + ts,
                        3,
                        {"correlation": i, "External id": i},
                        tid=7,
                    ),
                ]
            )

        for scenario in (
            "repeated_calls",
            "missing_marker",
            "wrong_thread",
            "wrong_external_id",
            "duplicate_correlation",
            "nested_graph",
            "dropped_kernel",
        ):
            with self.subTest(scenario=scenario):
                trace_events = copy.deepcopy(events)
                expected = list(stacks)
                if scenario == "missing_marker":
                    del trace_events[4]
                    expected[1] = None
                elif scenario == "wrong_thread":
                    trace_events[5]["tid"] = 2
                    expected[1] = None
                elif scenario == "wrong_external_id":
                    trace_events[6]["args"]["External id"] = 99
                    expected[1] = None
                elif scenario == "duplicate_correlation":
                    trace_events.append(copy.deepcopy(trace_events[5]))
                    expected[1] = None
                elif scenario == "nested_graph":
                    trace_events.append(
                        event(
                            "## Call CompiledFxGraph inner ##", "user_annotation", 29, 10
                        )
                    )
                    expected[1] = None
                elif scenario == "dropped_kernel":
                    del trace_events[3]
                    expected = [stacks[1]]

                with self._kernel_information_jsons(kernel_information):
                    result = _InductorTraceProcessor().add_to_chrome_trace(
                        {"traceEvents": trace_events}
                    )
                self.assertEqual(
                    [
                        item["args"].get("stack")
                        for item in result["traceEvents"]
                        if item["cat"] == "kernel"
                    ],
                    expected,
                )

    def test_cached_graph_scopes_disambiguate_kernel_names(self):
        kernel = "triton_poi_fused_add_0"
        regions = [
            "## Call CompiledFxGraph first ##",
            "## Call CompiledFxGraph second ##",
        ]
        stacks = [["first.py:10"], ["second.py:20"]]
        kernel_information = {
            region: {kernel: stack} for region, stack in zip(regions, stacks)
        }
        events = []
        for i, region in enumerate(regions):
            events.extend(
                [
                    {
                        "name": region,
                        "cat": "user_annotation",
                        "ph": "X",
                        "ts": i * 100,
                        "dur": 50,
                        "pid": 1,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "cuLaunchKernel",
                        "cat": "cuda_driver",
                        "ph": "X",
                        "ts": i * 100 + 10,
                        "dur": 2,
                        "pid": 1,
                        "tid": 1,
                        "args": {"External id": i},
                    },
                    {
                        "name": kernel,
                        "cat": "kernel",
                        "ph": "X",
                        "ts": i * 100 + 20,
                        "dur": 3,
                        "pid": 0,
                        "tid": 7,
                        "args": {"External id": i},
                    },
                ]
            )
        with self._kernel_information_jsons(kernel_information):
            result = _InductorTraceProcessor().add_to_chrome_trace(
                {"traceEvents": events}
            )
        self.assertEqual(
            [
                e["args"].get("stack")
                for e in result["traceEvents"]
                if e["cat"] == "kernel"
            ],
            stacks,
        )

    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_cached_graph_reregisters_stacks_after_trace_export(self):
        from torch._dynamo.utils import counters
        from torch._inductor.debug import get_kernel_information_jsons
        from torch._inductor.utils import fresh_cache

        def fn(x):
            return (x + 1).sin()

        with (
            self._kernel_information_jsons({}),
            fresh_cache(),
            config.patch(
                {
                    "fx_graph_cache": True,
                    "fx_graph_remote_cache": False,
                    "trace.provenance_tracking_to_timeline": True,
                    "cpp_wrapper": False,
                }
            ),
            tempfile.TemporaryDirectory() as trace_dir,
        ):
            torch._dynamo.reset()
            inputs = torch.randn(16)
            with profile(activities=[ProfilerActivity.CPU]):
                torch.compile(fn)(inputs)
            graph_information = {
                key: value
                for key, value in get_kernel_information_jsons().items()
                if key.startswith("## Call CompiledFxGraph ")
            }
            self.assertTrue(graph_information)
            self.assertTrue(
                all(any(stacks.values()) for stacks in graph_information.values())
            )
            get_kernel_information_jsons().clear()
            torch._dynamo.reset()
            hits_before = counters["inductor"]["fxgraph_cache_hit"]
            compiled = torch.compile(fn)
            try:
                for _ in range(2):
                    with profile(
                        activities=[ProfilerActivity.CPU],
                        on_trace_ready=inductor_trace_handler(trace_dir),
                    ) as prof:
                        self.assertEqual(compiled(inputs), fn(inputs))
                        for key, stacks in graph_information.items():
                            self.assertEqual(
                                get_kernel_information_jsons()[key], stacks
                            )
                    self.assertEqual(get_kernel_information_jsons(), {})
                    self.assertTrue(
                        set(graph_information).issubset(e.name for e in prof.events())
                    )
                self.assertGreater(
                    counters["inductor"]["fxgraph_cache_hit"], hits_before
                )
            finally:
                torch._dynamo.reset()

    def test_add_inductor_kernel_stack_to_chrome_trace(self):
        kernel_name = "triton_poi_fused_add_0"
        stack = ["model.py:7 in forward"]
        kernel_information_jsons = {
            str(("Torch-Compiled Region: 0/0", False)): {
                kernel_name: {
                    "stack_traces": stack,
                    "post_grad_nodes": ["add"],
                    "pre_grad_nodes": ["add"],
                }
            }
        }
        with self._kernel_information_jsons(kernel_information_jsons):
            trace = {
                "traceEvents": [
                    {
                        "name": "Torch-Compiled Region: 0/0",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 0,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "aten::add",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 10,
                        "dur": 5,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "ac2g",
                        "cat": "ac2g",
                        "ph": "s",
                        "id": 0,
                        "ts": 15,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": kernel_name,
                        "cat": "cuda_driver",
                        "ph": "X",
                        "ts": 20,
                        "dur": 7,
                        "tid": 2,
                        "args": {},
                    },
                    {
                        "name": "ac2g",
                        "cat": "ac2g",
                        "ph": "f",
                        "id": 0,
                        "ts": 27,
                        "tid": 2,
                        "args": {},
                    },
                ]
            }

            prof = _InductorTraceProcessor()
            updated_trace = prof.add_to_chrome_trace(trace)

            self.assertEqual(updated_trace["traceEvents"][3]["args"]["stack"], stack)

    def test_add_inductor_kernel_stack_to_chrome_trace_by_external_id(self):
        kernel_name = "triton_poi_fused_add_0"
        stack = ["model.py:7 in forward"]
        kernel_information_jsons = {
            str(("Torch-Compiled Region: 0/0", False)): {
                kernel_name + ":1": {
                    "stack_traces": stack,
                    "post_grad_nodes": ["add"],
                    "pre_grad_nodes": ["add"],
                }
            }
        }
        with self._kernel_information_jsons(kernel_information_jsons):
            trace = {
                "traceEvents": [
                    {
                        "name": "Torch-Compiled Region: 0/0",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 0,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": kernel_name,
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 10,
                        "dur": 5,
                        "tid": 1,
                        "args": {"External id": 6},
                    },
                    {
                        "name": kernel_name,
                        "cat": "kernel",
                        "ph": "X",
                        "ts": 20,
                        "dur": 3,
                        "tid": 2,
                        "args": {"External id": 6},
                    },
                ]
            }

            prof = _InductorTraceProcessor()
            updated_trace = prof.add_to_chrome_trace(trace)

            self.assertEqual(updated_trace["traceEvents"][2]["args"]["stack"], stack)

    def test_add_inductor_kernel_stack_to_chrome_trace_by_external_id_without_triton_kernel_name(
        self,
    ):
        kernel_name = "triton_poi_fused_add_0"
        stack = ["model.py:7 in forward"]
        kernel_information_jsons = {
            str(("Torch-Compiled Region: 0/0", False)): {
                kernel_name + ":1": {
                    "stack_traces": stack,
                    "post_grad_nodes": ["add"],
                    "pre_grad_nodes": ["add"],
                }
            }
        }
        with self._kernel_information_jsons(kernel_information_jsons):
            trace = {
                "traceEvents": [
                    {
                        "name": "Torch-Compiled Region: 0/0",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 0,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "hipLaunchKernel",
                        "cat": "cuda_runtime",
                        "ph": "X",
                        "ts": 10,
                        "dur": 5,
                        "tid": 1,
                        "args": {"External id": 6},
                    },
                    {
                        "name": "kernel",
                        "cat": "kernel",
                        "ph": "X",
                        "ts": 20,
                        "dur": 3,
                        "tid": 2,
                        "args": {"External id": 6},
                    },
                ]
            }

            prof = _InductorTraceProcessor()
            updated_trace = prof.add_to_chrome_trace(trace)

            self.assertEqual(updated_trace["traceEvents"][2]["args"]["stack"], stack)

    def test_add_inductor_kernel_stack_to_chrome_trace_skips_missing_stack(self):
        kernel_name = "triton_poi_fused_add_0"
        kernel_information_jsons = {
            str(("Torch-Compiled Region: 0/0", False)): {
                kernel_name: {
                    "post_grad_nodes": ["add"],
                    "pre_grad_nodes": ["add"],
                }
            }
        }
        with self._kernel_information_jsons(kernel_information_jsons):
            trace = {
                "traceEvents": [
                    {
                        "name": "Torch-Compiled Region: 0/0",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 0,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "aten::add",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 10,
                        "dur": 5,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "ac2g",
                        "cat": "ac2g",
                        "ph": "s",
                        "id": 0,
                        "ts": 15,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": kernel_name,
                        "cat": "kernel",
                        "ph": "X",
                        "ts": 20,
                        "dur": 7,
                        "tid": 2,
                        "args": {},
                    },
                    {
                        "name": "ac2g",
                        "cat": "ac2g",
                        "ph": "f",
                        "id": 0,
                        "ts": 27,
                        "tid": 2,
                        "args": {},
                    },
                ]
            }

            prof = _InductorTraceProcessor()
            updated_trace = prof.add_to_chrome_trace(trace)

            self.assertNotIn("stack", updated_trace["traceEvents"][3]["args"])

    def test_add_inductor_kernel_stack_to_chrome_trace_backward_quoted_region(self):
        compile_name = "Torch-Compiled Region: odd', True) name"
        kernel_name = "triton_poi_fused_mul_0"
        stack = ["model.py:9 in backward"]
        kernel_information_jsons = {
            str((compile_name + "_backward_0", True)): {
                kernel_name: {
                    "stack_traces": stack,
                    "post_grad_nodes": ["mul"],
                    "pre_grad_nodes": ["mul"],
                }
            }
        }
        with self._kernel_information_jsons(kernel_information_jsons):
            trace = {
                "traceEvents": [
                    {
                        "name": compile_name,
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 0,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "aten::add",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 10,
                        "dur": 5,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "fwdbwd",
                        "cat": "fwdbwd",
                        "ph": "s",
                        "id": 0,
                        "ts": 16,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "CompiledFunctionBackward",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 200,
                        "dur": 100,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "fwdbwd",
                        "cat": "fwdbwd",
                        "ph": "f",
                        "id": 0,
                        "ts": 201,
                        "tid": 1,
                        "args": {},
                    },
                    {
                        "name": "aten::mul",
                        "cat": "cpu_op",
                        "ph": "X",
                        "ts": 210,
                        "dur": 5,
                        "tid": 1,
                        "args": {"External id": 6},
                    },
                    {
                        "name": kernel_name,
                        "cat": "kernel",
                        "ph": "X",
                        "ts": 220,
                        "dur": 3,
                        "tid": 2,
                        "args": {"External id": 6},
                    },
                ]
            }

            prof = _InductorTraceProcessor()
            updated_trace = prof.add_to_chrome_trace(trace)

            self.assertEqual(updated_trace["traceEvents"][6]["args"]["stack"], stack)

    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(not kineto_available(), "Kineto is required")
    def test_compile_timeline_provenance_survives_reset_scope(self):
        import torch._inductor.debug as inductor_debug

        previous_kernel_information_jsons = copy.deepcopy(
            inductor_debug.get_kernel_information_jsons()
        )
        inductor_debug.get_kernel_information_jsons().clear()

        def fn(x):
            return torch.sin(x + 1).relu()

        try:
            with (
                config.patch(
                    {
                        "force_disable_caches": True,
                        "trace.provenance_tracking_to_timeline": True,
                        "triton.unique_kernel_names": True,
                    }
                ),
                tempfile.TemporaryDirectory() as trace_dir,
            ):
                compiled_fn = torch.compile(fn, backend="inductor")
                x = torch.randn(64, 64, device=GPU_TYPE)
                activity = getattr(ProfilerActivity, GPU_TYPE.upper())
                with profile(
                    activities=[ProfilerActivity.CPU, activity],
                    on_trace_ready=inductor_trace_handler(
                        trace_dir, worker_name="worker"
                    ),
                ):
                    compiled_fn(x)
                    torch.get_device_module(GPU_TYPE).synchronize()

                trace_files = [
                    filename
                    for filename in os.listdir(trace_dir)
                    if filename.endswith(".pt.trace.json")
                ]
                self.assertEqual(len(trace_files), 1)
                with open(os.path.join(trace_dir, trace_files[0])) as f:
                    trace = json.load(f)

            kernel_stacks = [
                event.get("args", {}).get("stack")
                for event in trace["traceEvents"]
                if event.get("cat") == "kernel"
            ]
            self.assertTrue(
                any(stack for stack in kernel_stacks),
                "Expected a generated kernel in the exported trace to carry a stack",
            )
            self.assertEqual(inductor_debug.get_kernel_information_jsons(), {})
        finally:
            inductor_debug.get_kernel_information_jsons().clear()
            inductor_debug.get_kernel_information_jsons().update(
                previous_kernel_information_jsons
            )


if __name__ == "__main__":
    run_tests()
