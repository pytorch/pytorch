# Owner(s): ["module: devx"]

import contextlib
import importlib.util
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfWindows,
    TestCase,
)


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    REPO_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(REPO_ROOT))
    from tools.ramjet import worker

    sys.path.remove(str(REPO_ROOT))


def record(case, start, end, outcome="passed", rerun=0):
    return {
        "type": "run",
        "file": "test/test_a.py",
        "suite": "TestA",
        "case_name": case,
        "started_at": start,
        "ended_at": end,
        "outcome": outcome,
        "rerun_number": rerun,
    }


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
@instantiate_parametrized_tests
class TestWorkerSample(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_completed(self):
        rows = [
            record("test_pass", 4000, 4250),
            record("test_first", 1000, 4000),
            record("test_skip", 4250, 4255, "skipped"),
            record("test_xfail", 4255, 4300, "xfailed"),
            record("test_failure", 4300, 4500, "failed"),
            record("test_retry", 4500, 4800, rerun=1),
            record("test_repeated", 4800, 5000),
            record("test_ambiguous", 5000, 5200),
            record("test_bad_time", 5200, 5100),
            record("test_missing", 5200, None),
        ]
        ids = [("test/test_a.py", "TestA", row["case_name"]) for row in rows]
        sample = worker.Sample(Counter([*ids, ids[7]]))
        for key, row in zip(ids, rows):
            sample.record(key, row)
        sample.record(ids[6], rows[6])
        sample.record(
            ("test/test_a.py", "TestA", "test_other"), record("test_other", 0, 6000)
        )
        self.assertEqual(sample.seconds(), [0.25, 0.005, 0.045])

    def test_inflight(self):
        first, second = [
            ("test/test_a.py", "TestA", case) for case in ("test_a", "test_b")
        ]
        sample = worker.Sample(Counter([first, second]))
        flight = {"started_at": 4.25, "rerun_number": 0}
        with mock.patch.object(worker.time, "time", return_value=5.5):
            self.assertEqual(sample.seconds((Path(), flight, first)), [])
            sample.record(first, record("test_a", 1000, 4200))
            active = Path(), flight, second
            self.assertEqual(sample.seconds(active), [1.25])
            flight["rerun_number"] = 1
            self.assertEqual(sample.seconds(active), [])
            flight["rerun_number"] = 0
            sample.record(second, record("test_b", 4250, 5000))
            self.assertEqual(sample.seconds(active), [0.75])

    @parametrize("sample", [True, False])
    def test_worker_messages(self, sample):
        tests = {"test_a": [f"test/test_a.py::TestA::test_{i}" for i in "abc"]}
        process = SimpleNamespace(pid=123, returncode=None)
        usage = SimpleNamespace(ru_utime=0, ru_stime=0)
        child = worker.Worker()
        child.fetched = True

        def launch(cmd, **kwargs):
            reports = next(
                arg.split("=", 1)[1]
                for arg in cmd
                if arg.startswith("--save-torchci-reports=")
            )
            Path(reports).mkdir()
            rows = [record("test_a", 1000, 2000), record("test_b", 2000, 2250)]
            Path(reports, "run.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            return process

        flight = {"started_at": 2.5, "rerun_number": 0}
        active = Path(), flight, worker.identity(tests["test_a"][2])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.multiple(worker, ROOT=tmp, TELL_SECONDS=0),
            mock.patch.object(
                worker, "gauged", return_value=contextlib.nullcontext([])
            ),
            mock.patch.object(worker, "in_use", return_value=0),
            mock.patch.object(worker.Watch, "active_inflight", return_value=active),
            mock.patch.object(worker.modal, "Queue") as queue,
            mock.patch.object(worker.subprocess, "Popen", side_effect=launch),
            mock.patch.object(
                worker.os,
                "wait4",
                side_effect=[(0, 0, None), (0, 0, None), (123, 0, usage)],
            ),
            mock.patch.object(worker.time, "time", return_value=4.5),
        ):
            ran = child.run(3, tests, "qu-test", 1, [], sample=sample)
        calls = queue.from_id.return_value.put.call_args_list
        messages = [call.args[0] for call in calls]
        self.assertEqual(len(messages[0]), 5)
        if sample:
            self.assertEqual([m[5] for m in messages[1:]], [[0.25, 2.0], [0.25, 2.0]])
            self.assertEqual(ran["sample_seconds"], [0.25])
        else:
            self.assertEqual([len(m) for m in messages], [5, 5])
            self.assertNotIn("sample_seconds", ran)


if __name__ == "__main__":
    run_tests()
