# Owner(s): ["oncall: profiler"]

import json
import os
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import torch
from torch.testing._internal.common_utils import (
    lazy_skip_if,
    preserves_unittest_skip_marks,
    run_tests,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.common_xpu import _pti_version_at_least


Verbose = False


@preserves_unittest_skip_marks()
class XpuScopeProfilerTest(TestCase):
    def __init__(self, arg):
        super().__init__(arg)

        self.metrics_names = [
            "GpuTime",
            "GpuCoreClocks",
            "AvgGpuCoreFrequencyMHz",
            "XVE_INST_EXECUTED_ALU0_ALL_UTILIZATION",
            "XVE_ACTIVE",
            "XVE_STALL",
        ]

    def count_metrics(self, event, counter):
        self.assertTrue("args" in event)
        self.assertTrue(isinstance(event["args"], dict))

        for arg in event["args"]:
            counter[arg] += 1

    def check_metrics(self, counter):
        rev_counter = defaultdict(int)

        for metric_name_in_json in counter:
            # Kineto emits the metric either bare (counter "C" events) or with a
            # unit suffix. The scope profiler's per-kernel metadata uses
            # "<name>::<unit>" (e.g. "GpuTime::ns"); some loggers use "<name> [..]".
            metric_name_in_json_valid = sum(
                metric_name_in_json == metric_name
                or metric_name_in_json.startswith(
                    (metric_name + "::", metric_name + " [")
                )
                for metric_name in self.metrics_names
            )
            self.assertTrue(metric_name_in_json_valid <= 1)
            if metric_name_in_json_valid == 1:
                rev_counter[counter[metric_name_in_json]] += 1

        if Verbose:
            print(f"{rev_counter=}")

        # keys are amounts of certain metrics
        # only one dict element means all metrics have the same amount
        self.assertEqual(len(rev_counter), 1)
        first_value = next(iter(rev_counter.values()))
        self.assertEqual(first_value, len(self.metrics_names))

    def gen_and_check_json(self, p, json_file):
        p.export_chrome_trace(json_file)

        with open(json_file) as f:
            data = json.load(f)
            self.assertTrue("traceEvents" in data)

            trace_events = data["traceEvents"]
            self.assertTrue(isinstance(trace_events, list))
            self.assertTrue(len(trace_events) > 0)

            count_names = defaultdict(int)
            count_cats = defaultdict(int)
            count_x_metrics = defaultdict(int)
            count_c_metrics = defaultdict(int)
            for event in trace_events:
                self.assertTrue("ph" in event)
                self.assertTrue("name" in event)

                if event["ph"] == "X":
                    self.assertTrue("cat" in event)
                    count_names[event["name"]] += 1
                    count_cats[event["cat"]] += 1

                    if event["name"].startswith("metrics: "):
                        self.count_metrics(event, count_x_metrics)

                elif event["ph"] == "C":
                    self.count_metrics(event, count_c_metrics)

            if Verbose:
                print(f"{count_names=}")
                print(f"{count_cats=}")
                print(f"{count_x_metrics=}")
                print(f"{count_c_metrics=}")

            metric_name_in_json_valid = sum(
                name.startswith("metrics: ") for name in count_names
            )
            self.assertTrue(metric_name_in_json_valid > 0)

            self.assertTrue("xpu_runtime" in count_cats)
            self.assertTrue("kernel" in count_cats)

            self.check_metrics(count_x_metrics)
            self.check_metrics(count_c_metrics)

    def required_paranoid_setting(self, paranoid_path):
        try:
            paranoid_content = Path(paranoid_path).read_text().strip()
            if Verbose:
                print(f"{paranoid_path} contains: {paranoid_content}")
            return paranoid_content == "0"

        except FileNotFoundError:
            if Verbose:
                print(f"{paranoid_path} doesn't exists")
            return False

    def required_paranoid_settings(self):
        return any(
            self.required_paranoid_setting(paranoid)
            for paranoid in [
                "/proc/sys/dev/xe/observation_paranoid",
                "/proc/sys/dev/i915/perf_stream_paranoid",
            ]
        )

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    @lazy_skip_if(
        lambda: TEST_XPU
        and os.environ.get("ZET_ENABLE_METRICS") != "1"
        and not _pti_version_at_least(1, 2, 0),
        "ZET_ENABLE_METRICS=1 required for PTI version < 1.2.0",
    )
    def test_scope_profiler(self):
        if not self.required_paranoid_settings():
            self.skipTest("paranoid settings missing")

        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        # Hardware metrics are requested through the fine-grained activity dict:
        # {ProfilerActivity.XPU: [<metric names>]} enables the XPUPTI scope
        # profiler and forwards the metric names to it. The dict collects only
        # what it lists, so XPU_RUNTIME is listed for the check below.
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {
                    torch.profiler.ProfilerActivity.XPU: [
                        "XPU_RUNTIME",
                        *self.metrics_names,
                    ]
                },
            ],
        ) as p:
            r1 = torch.matmul(a, b)
            r2 = torch.add(r1, 1.0)
            result = torch.abs(r2)

        self.assertTrue(result.numel() > 0)

        json_file = os.environ.get("JSON_FILE")

        if json_file:
            self.gen_and_check_json(p, json_file)
        else:
            with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
                self.gen_and_check_json(p, tmp.name)

        if Verbose:
            print(p.key_averages().table())

        count_metrics = sum(
            event.key.startswith("metrics: ") for event in p.key_averages()
        )
        self.assertTrue(count_metrics > 0)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_activity_type_filter_does_not_enable_scope_profiler(self):
        """A fine-grained XPU dict that lists only activity type names (no
        hardware metric names) filters activities as in #176351 and must not
        turn on the per-kernel scope profiler. Needs no metrics hardware."""
        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {torch.profiler.ProfilerActivity.XPU: ["CONCURRENT_KERNEL"]},
            ],
        ) as p:
            result = torch.matmul(a, b)

        self.assertTrue(result.numel() > 0)
        count_metrics = sum(
            event.key.startswith("metrics: ") for event in p.key_averages()
        )
        self.assertEqual(count_metrics, 0)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_available_scope_profiler_metrics(self):
        if os.environ.get("ZET_ENABLE_METRICS") != "1":
            self.skipTest("ZET_ENABLE_METRICS not set")

        groups = torch.xpu.profiler.available_scope_profiler_metrics()
        self.assertEqual(
            groups,
            torch.xpu.profiler.available_scope_profiler_metrics(
                torch.xpu.current_device()
            ),
        )
        with self.assertRaises(TypeError):
            groups[""] = ()  # type: ignore[index]
        for group, names in groups.items():
            self.assertIsInstance(group, str)
            self.assertTrue(group)
            self.assertTrue(names)
            for name in names:
                self.assertIsInstance(name, str)
                self.assertTrue(name)

        with self.assertRaisesRegex(RuntimeError, "out of range"):
            torch._C._xpu_availableScopeProfilerMetrics(torch.xpu.device_count())

        if not self.required_paranoid_settings():
            self.skipTest("paranoid settings missing")

        if not groups:
            self.skipTest("device has no event-based metric group")

        # Metrics collected together must come from one group.
        group_name, group_metrics = next(iter(groups.items()))
        names = list(group_metrics[:2])
        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {torch.profiler.ProfilerActivity.XPU: names},
            ],
        ) as p:
            torch.matmul(a, b)

        count_metrics = sum(
            event.key.startswith("metrics: ") for event in p.key_averages()
        )
        self.assertGreater(
            count_metrics, 0, f"no metric events for {names} from group {group_name}"
        )


if __name__ == "__main__":
    run_tests()
