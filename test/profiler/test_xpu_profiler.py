# Owner(s): ["oncall: profiler"]


import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections import defaultdict

import torch
from torch.profiler import DeviceType
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TEST_XPU,
    TestCase,
)


Verbose = False


def find_ac2g_flow_finishes_off_device(events):
    """Return the ac2g flow-finish events that do not land on a GPU device track.

    ac2g means Async CPU-to-GPU: every such flow starts at a host launch and
    must end at the device op, so a flow finish (ph='f') must sit on a GPU
    device track. GPU tracks are the pids labelled "GPU ..." by the chrome-trace
    process_labels metadata; a finish on any other (host) track is malformed --
    e.g. a redundant arrow to a driver/overhead subspan, or an orphan host
    finish. Type-agnostic (does not look at record-type names).
    """
    gpu_pids = {
        e.get("pid")
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_labels"
        and str((e.get("args") or {}).get("labels", "")).startswith("GPU")
    }
    return [
        e
        for e in events
        if e.get("cat") == "ac2g"
        and e.get("ph") == "f"
        and e.get("pid") not in gpu_pids
    ]


class XpuProfilerTest(TestCase):
    hw_classification = HardwareClassification.XPU

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler(self):
        t = torch.empty(1000, dtype=torch.int, device="xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.XPU,
            ]
        ) as p:
            for _ in range(10):
                t.zero_()

        events = defaultdict(int)
        for event in p.events():
            events[event.device_type] += 1

        if Verbose:
            print(f"{events=}")

        self.assertEqual(len(events), 2)
        self.assertTrue(DeviceType.CPU in events)
        self.assertTrue(DeviceType.XPU in events)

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
            for event in trace_events:
                self.assertTrue("ph" in event)
                self.assertTrue("name" in event)

                if event["ph"] == "X":
                    self.assertTrue("cat" in event)
                    count_names[event["name"]] += 1
                    count_cats[event["cat"]] += 1

            if Verbose:
                print(f"{count_names=}")
                print(f"{count_cats=}")

            self.assertTrue("xpu_runtime" in count_cats)
            self.assertTrue("xpu_driver" in count_cats)
            self.assertTrue("kernel" in count_cats)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_warmup_records_are_dropped_quietly(self):
        # PTI already records during warmup, and Kineto drops those records as
        # outside the profiling window. That is expected: it is only a debug
        # note, never a warning or an error. Kineto logs to stderr, so the
        # trace is taken in a subprocess whose stderr goes to a file.
        script = textwrap.dedent(
            """
            import os
            import sys
            import time

            log_path = sys.argv[1]
            with open(log_path, "w") as log:
                os.dup2(log.fileno(), 2)

            import torch


            def logged(text):
                with open(log_path) as log:
                    return text in log.read()


            t = torch.empty(1000, dtype=torch.int, device="xpu")
            xpu_events = []
            if sys.argv[2:] == ["wait-for-config"]:
                # Kineto applies the config file on a thread it starts with the
                # first profile, and says so in the log once it has.
                xpu_only = [torch.profiler.ProfilerActivity.XPU]
                with torch.profiler.profile(activities=xpu_only):
                    pass
                deadline = time.monotonic() + 120
                while not logged("Detected base config change"):
                    if time.monotonic() > deadline:
                        sys.exit("Kineto did not apply KINETO_CONFIG")
                    time.sleep(0.05)

            def ready(p):
                xpu = torch.profiler.DeviceType.XPU
                xpu_events.append(sum(e.device_type == xpu for e in p.events()))

            schedule = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.XPU],
                schedule=schedule,
                on_trace_ready=ready,
            ) as p:
                for _ in range(2):
                    t.zero_()
                    torch.xpu.synchronize()
                    p.step()
            print(xpu_events[0])
            """
        )

        def run(*args, **env):
            with tempfile.TemporaryDirectory() as tmp:
                log_path = os.path.join(tmp, "stderr.log")
                result = subprocess.run(
                    [sys.executable, "-c", script, log_path, *args],
                    capture_output=True,
                    text=True,
                    env={**os.environ, **env},
                    # A hung child must fail this test, not the whole shard.
                    timeout=300,
                )
                log = ""
                if os.path.exists(log_path):
                    with open(log_path) as f:
                        log = f.read()
            self.assertEqual(result.returncode, 0, result.stderr + log)
            self.assertGreater(int(result.stdout.split()[-1]), 0)
            # The plugin's report on records outside the window.
            return [
                line
                for line in log.splitlines()
                if "XPU trace records" in line and "profiling window" in line
            ]

        reports = run(KINETO_LOG_LEVEL="1")
        self.assertEqual(reports, [])

        # With VLOG on, the debug note shows that the warmup records were seen.
        # Closed before the child starts: on Windows an open temporary file
        # cannot be opened again.
        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "kineto.conf")
            with open(config, "w") as f:
                f.write("VERBOSE_LOG_LEVEL=0\n")
            reports = run("wait-for-config", KINETO_LOG_LEVEL="0", KINETO_CONFIG=config)
        warmup = [line for line in reports if "came from warmup" in line]
        self.assertEqual(len(warmup), 1, reports)
        # Records from after the window ended are a debug note too.
        for line in reports:
            if line not in warmup:
                self.assertIn("came after the profiled steps", line, reports)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler_overhead(self):
        # The OVERHEAD activity type surfaces the profiler's own collection cost
        # on a dedicated track, matching CUDA behaviour. It is enabled together
        # with ProfilerActivity.XPU via kXpuTypes. PTI instruments the device
        # operations it traces, so a workload that issues device ops is expected
        # to produce overhead records.
        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ],
        ) as p:
            for _ in range(10):
                r = torch.matmul(a, b)

        self.assertTrue(r.numel() > 0)

        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
            p.export_chrome_trace(tmp.name)
            with open(tmp.name) as f:
                data = json.load(f)

            overhead_events = [
                e
                for e in data["traceEvents"]
                if e.get("ph") == "X" and e.get("cat") == "overhead"
            ]

            if Verbose:
                print(f"{len(overhead_events) = }")

            self.assertGreater(len(overhead_events), 0)
            for e in overhead_events:
                args = e.get("args", {})
                self.assertIn("overhead cost", args)
                self.assertIn("overhead count", args)
                self.assertIn("overhead api id", args)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler_xpu_driver(self):
        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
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

    def trace_events(self, p):
        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
            p.export_chrome_trace(tmp.name)
            with open(tmp.name) as f:
                return json.load(f)["traceEvents"]

    @staticmethod
    def complete_event_categories(events):
        return {e.get("cat") for e in events if e.get("ph") == "X"}

    def profile_with_sync(self, activities):
        a = torch.rand([100, 200], device="xpu")
        b = torch.rand([200, 300], device="xpu")
        with torch.profiler.profile(activities=activities) as p:
            r = torch.matmul(a, b)
            torch.xpu.synchronize()
        self.assertTrue(r.numel() > 0)
        return p

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_xpu_sync_collected_by_default(self):
        p = self.profile_with_sync(
            [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        )
        sync_events = [
            e
            for e in self.trace_events(p)
            if e.get("ph") == "X" and e.get("cat") == "xpu_sync"
        ]

        if Verbose:
            print(f"{len(sync_events) = }")

        self.assertTrue(sync_events, "no xpu_sync events captured")
        for e in sync_events:
            sync_type = e.get("args", {}).get("Type")
            self.assertIsNotNone(sync_type, e["name"])
            # xpupti's fallback for a PTI synchronization type it has no name for.
            self.assertFalse(
                sync_type.startswith("404: Not found"), f"{e['name']}: {sync_type}"
            )

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_xpu_sync_selectable_by_name(self):
        # An unrecognised name would be read as a hardware metric and force
        # kernel tracing on, so an absent "kernel" proves the name matched.
        p = self.profile_with_sync(
            [
                torch.profiler.ProfilerActivity.CPU,
                {torch.profiler.ProfilerActivity.XPU: ["XPU_SYNC"]},
            ]
        )
        categories = self.complete_event_categories(self.trace_events(p))

        if Verbose:
            print(f"{sorted(categories) = }")

        self.assertIn("xpu_sync", categories)
        self.assertNotIn("kernel", categories)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_xpu_sync_can_be_opted_out(self):
        p = self.profile_with_sync(
            [
                torch.profiler.ProfilerActivity.CPU,
                {torch.profiler.ProfilerActivity.XPU: ["CONCURRENT_KERNEL"]},
            ]
        )
        categories = self.complete_event_categories(self.trace_events(p))

        if Verbose:
            print(f"{sorted(categories) = }")

        self.assertIn("kernel", categories)
        self.assertNotIn("xpu_sync", categories)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_xpu_sync_reported_on_device(self):
        p = self.profile_with_sync(
            [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        )
        # XPUPTI names a sync record after the L0 API it came from, which is
        # also the name of the XPU_DRIVER record for the same call, so match on
        # the activity type rather than the event name.
        sync_events = [e for e in p.events() if e.activity_type == "xpu_sync"]

        if Verbose:
            print(f"{len(sync_events) = }")

        self.assertTrue(sync_events, "no xpu_sync events captured")
        for event in sync_events:
            self.assertEqual(event.device_type, DeviceType.XPU)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler_xpu_filter_excludes_driver(self):
        # A bare ProfilerActivity.CPU must not add back the XPU_DRIVER records
        # that the XPU dict leaves out.
        a = torch.rand([8, 16], device="xpu")
        b = torch.rand([16, 32], device="xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {
                    torch.profiler.ProfilerActivity.XPU: [
                        "CONCURRENT_KERNEL",
                        "XPU_RUNTIME",
                    ]
                },
            ],
        ) as p:
            torch.matmul(a, b)
            torch.xpu.synchronize()

        categories = self.complete_event_categories(self.trace_events(p))
        if Verbose:
            print(f"{categories = }")

        self.assertIn("kernel", categories)
        self.assertIn("xpu_runtime", categories)
        self.assertNotIn("xpu_driver", categories)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_ac2g_flows_end_on_device(self):
        # ac2g = Async CPU-to-GPU: every CPU->GPU flow arrow starts at a host
        # launch and must end at the device op, so no flow may both start and
        # end on the host (e.g. a redundant arrow from a host span to its own
        # nested host subspan, or an orphan host finish).
        a = torch.rand([10, 20], device="xpu")
        b = torch.rand([20, 30], device="xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ],
        ) as p:
            for _ in range(3):
                r = torch.abs(torch.add(torch.matmul(a, b), 1.0))

        self.assertTrue(r.numel() > 0)

        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
            p.export_chrome_trace(tmp.name)
            with open(tmp.name) as f:
                events = json.load(f)["traceEvents"]

        # Sanity: the workload must actually produce CPU->GPU flows, otherwise
        # the check below would pass vacuously.
        ac2g_finishes = [
            e for e in events if e.get("cat") == "ac2g" and e.get("ph") == "f"
        ]
        self.assertTrue(ac2g_finishes, "no ac2g CPU->GPU flows captured")

        off_device = find_ac2g_flow_finishes_off_device(events)
        self.assertEqual(
            len(off_device),
            0,
            "ac2g flow(s) finish off the device (should end on a GPU track): "
            f"{[(e.get('pid'), e.get('tid')) for e in off_device][:3]}",
        )


if __name__ == "__main__":
    run_tests()
