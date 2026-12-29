# Owner(s): ["oncall: profiler"]


import json
import os
import subprocess
import sys
import tempfile
import unittest
import uuid
from collections import defaultdict
from unittest.mock import patch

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
    def test_kernels_carry_their_torch_xpu_device_index(self):
        """A kernel's device is its torch.xpu device index."""
        for device in range(min(torch.xpu.device_count(), 2)):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.XPU,
                ]
            ) as p:
                torch.ones(8, 16, device=f"xpu:{device}").sum()
                torch.xpu.synchronize(device)
            kernels = [e for e in p.events() if e.activity_type == "kernel"]
            self.assertTrue(kernels, "no kernel events captured")
            self.assertEqual({e.device_index for e in kernels}, {device})

    def _profiler_extensions_of(self, prof):
        with patch("torch.autograd.profiler._prepare_profiler") as prepare:
            prof._prepare_trace()
        return prepare.call_args.kwargs["profiler_extensions"]

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler_passes_the_torch_xpu_device_order(self):
        """Kineto gets the torch.xpu devices' UUIDs in index order, so that it
        numbers the trace's devices as torch.xpu does."""
        extensions = self._profiler_extensions_of(
            torch.autograd.profiler.profile(use_device="xpu", use_kineto=True)
        )
        expected = [
            uuid.UUID(str(torch.xpu.get_device_properties(i).uuid)).hex
            for i in range(torch.xpu.device_count())
        ]
        self.assertEqual(extensions["XPUPTI_TORCH_DEVICE_UUIDS"].split(","), expected)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_profiler_start_leaves_torch_xpu_uninitialized(self):
        """Lazy init sets up the caching allocator, after which it can no
        longer be swapped, so starting the profiler must not trigger it."""
        script = """\
import torch
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]):
    print("initialized:", torch.xpu.is_initialized())
"""
        # A fresh process: the other tests have initialized torch.xpu here.
        output = subprocess.check_output([sys.executable, "-c", script], text=True)
        self.assertIn("initialized: False", output.splitlines())

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_trace_device_properties_follow_torch_xpu_indices(self):
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.XPU,
            ]
        ) as p:
            torch.ones(8, 16, device="xpu").sum()
            torch.xpu.synchronize()
        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
            p.export_chrome_trace(tmp.name)
            with open(tmp.name) as f:
                devices = json.load(f)["deviceProperties"]
        for i in range(torch.xpu.device_count()):
            self.assertEqual(devices[i]["id"], i)
            self.assertEqual(devices[i]["name"], torch.xpu.get_device_name(i))

    def test_profiler_passes_no_xpu_device_order_without_xpu(self):
        extensions = self._profiler_extensions_of(
            torch.autograd.profiler.profile(use_kineto=True)
        )
        self.assertNotIn("XPUPTI_TORCH_DEVICE_UUIDS", extensions)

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
