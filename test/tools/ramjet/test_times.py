# Owner(s): ["module: devx"]

import gzip
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from tools.ramjet import times


sys.path.remove(str(REPO_ROOT))

PROFILE = "cpu-c8-m32768-p6-t4"
GROUP = times.Group("a" * 32, "b" * 32, "pool", False, False, ("dynamo",))
KEY = times.digest("test/test_a.py::TestA::test_x[1]")


def run(index: int, when: float, ms: int) -> dict[str, Any]:
    return {
        "v": 1,
        "profile": PROFILE,
        "run_id": f"{index:032x}",
        "finished_at": times.stamp(when),
        "groups": [{**vars(GROUP), "modes": ["dynamo"], "times_ms": {KEY: ms}}],
    }


@instantiate_parametrized_tests
class TestTimes(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_run(self):
        self.assertEqual(times.digest("abc"), "ba7816bf8f01cfea414140de5dae2223")
        self.assertEqual(times.digest("abc"), times.digest(b"abc"))
        timings = {GROUP: {KEY: 123}}
        with mock.patch.object(times.time, "time", return_value=1_700_000_000):
            payload = times.encode(PROFILE, timings)
            other = times.encode(PROFILE, timings)
        expected = run(0, 1_700_000_000, 123)
        expected["run_id"] = json.loads(gzip.decompress(payload))["run_id"]
        self.assertRegex(expected["run_id"], "^[0-9a-f]{32}$")
        self.assertEqual(expected["finished_at"], "2023-11-14T22:13:20Z")
        self.assertEqual(times.decode(payload, PROFILE), expected)
        self.assertNotEqual(other, payload)
        self.assertIsNone(times.decode(payload, "other"))

    def test_merge(self):
        now = time.time()
        history = times.History()
        history.merge(run(2, now, 300))
        history.merge(run(1, now, 100))
        self.assertEqual(history.seconds(GROUP, KEY), 0.2)
        payload = history.snapshot(PROFILE)
        snapshot = json.loads(gzip.decompress(payload))
        self.assertEqual(times.decode(payload, PROFILE), snapshot)
        self.assertEqual(
            snapshot["groups"][0]["samples_ms"], {KEY: [[0, 100], [1, 300]]}
        )
        combined = times.History()
        combined.merge(run(1, now, 100))
        combined.merge(snapshot)
        combined.merge(snapshot)
        combined.merge(run(2, now, 300))
        self.assertEqual(combined.samples, history.samples)
        for index in range(12, 2, -1):
            combined.merge(run(index, now, 100 * index))
        combined.merge(run(13, now - 1, 1))
        retained = [s[2] for s in combined.samples[GROUP][KEY]]
        self.assertEqual(retained, list(range(300, 1300, 100)))
        self.assertEqual(combined.seconds(GROUP, KEY), 0.75)
        self.assertIsNone(combined.seconds(replace(GROUP, pool="solo"), KEY))
        self.assertIsNone(combined.seconds(replace(GROUP, source="c" * 32), KEY))
        self.assertIsNone(combined.seconds(GROUP, "d" * 32))

    def test_overlapping_snapshots(self):
        now = time.time()
        left, right = times.digest("left"), times.digest("right")
        snapshots = []
        for key, indices in [(left, range(2, 10)), (right, range(5, 13))]:
            partial = run(1, now, 100)
            partial["groups"][0]["times_ms"][key] = 50
            history = times.History()
            history.merge(partial)
            for i in indices:
                history.merge(run(i, now, i * 100))
            snapshots.append(json.loads(gzip.decompress(history.snapshot(PROFILE))))

        expected = times.History()
        full = run(1, now, 100)
        full["groups"][0]["times_ms"].update({left: 50, right: 50})
        expected.merge(full)
        for i in range(2, 13):
            expected.merge(run(i, now, i * 100))
        for first, second in [snapshots, snapshots[::-1]]:
            combined = times.History()
            combined.merge(first)
            combined.merge(second)
            combined.merge(first)
            self.assertEqual(combined.snapshot(PROFILE), expected.snapshot(PROFILE))
            combined.merge(full)
            self.assertEqual(combined.samples, expected.samples)

    def test_previous_seconds(self):
        now = time.time()
        current = replace(GROUP, source="c" * 32)
        other = times.digest("other")
        history = times.History()
        history.merge(run(1, now - 20, 100))
        history.merge(run(2, now - 10, 300))
        self.assertEqual(history.previous_seconds(current, KEY), 0.2)
        self.assertIsNone(history.previous_seconds(GROUP, KEY))

        recent = run(3, now - 5, 900)
        recent["groups"][0]["source"] = "d" * 32
        recent["groups"][0]["times_ms"][other] = 600
        history.merge(recent)
        self.assertEqual(history.previous_seconds(current, KEY), 0.9)
        history.merge(run(4, now, 400))
        self.assertEqual(history.previous_seconds(current, KEY), 0.3)
        self.assertEqual(history.previous_seconds(current, other), 0.6)
        self.assertIsNone(history.previous_seconds(current, times.digest("new")))

    def test_previous_seconds_isolation(self):
        now = time.time()
        current = replace(GROUP, source="c" * 32)
        history = times.History()
        history.merge(run(1, now - times.TTL, 100))
        self.assertIsNone(history.previous_seconds(current, KEY))
        history.merge(run(2, now, 200))
        skipped = run(3, now, 1)
        skipped["groups"][0]["modes"] = ["dynamo", "skipped"]
        history.merge(skipped)
        self.assertEqual(history.previous_seconds(current, KEY), 0.2)
        for group in (
            replace(current, file="d" * 32),
            replace(current, source=""),
            replace(current, pool="solo"),
            replace(current, subprocess=True),
            replace(current, slow=True),
            replace(current, modes=()),
            replace(current, modes=("dynamo", "skipped")),
        ):
            self.assertIsNone(history.previous_seconds(group, KEY))

    def test_expiry(self):
        now = time.time()
        history = times.History()
        history.merge(run(1, now - 3600, 500))
        history.merge(run(2, now, 100))
        snapshot = json.loads(gzip.decompress(history.snapshot(PROFILE)))
        later = times.History()
        with mock.patch.object(times.time, "time", return_value=now + times.TTL - 3600):
            later.merge(snapshot)
            later.merge(run(1, now - 3600, 500))
        self.assertEqual(later.seconds(GROUP, KEY), 0.1)
        expired = times.History()
        with mock.patch.object(times.time, "time", return_value=now + times.TTL):
            expired.merge(snapshot)
        self.assertFalse(expired.samples)

    def test_bounds(self):
        payload = times.encode(PROFILE, {GROUP: {KEY: 1}})
        with mock.patch.object(times, "MAX_BYTES", len(payload) - 1):
            self.assertIsNone(times.decode(payload, PROFILE))
        with mock.patch.object(times, "MAX_DECODED", 100):
            self.assertIsNone(times.decode(payload, PROFILE))
        self.assertIsNone(times.decode(payload[:-1], PROFILE))
        self.assertIsNone(times.decode(payload + payload, PROFILE))
        self.assertIsNone(times.decode(gzip.compress(b"{"), PROFILE))
        self.assertIsNone(times.decode(b"not gzip", PROFILE))

    @parametrize("limit", ["MAX_BYTES", "MAX_DECODED"])
    def test_split_snapshots(self, limit):
        now = time.time()
        newest = run(1, now, 100)
        older = run(2, now - 60, 200)
        other_case = run(3, now - 120, 300)
        other_case["groups"][0]["times_ms"] = {times.digest("other"): 300}
        newest["groups"][0]["times_ms"][times.digest("other")] = 123
        other_group = run(4, now - 180, 400)
        other_group["groups"][0]["pool"] = "solo"
        history = times.History()
        records = (newest, other_group, older, other_case)
        for record in records:
            history.merge(record)
        complete = history.snapshot(PROFILE)
        self.assertEqual(list(history.snapshots(PROFILE)), [complete])
        self.assertEqual(list(times.History().snapshots(PROFILE)), [])

        reverse = times.History()
        for record in reversed(records):
            reverse.merge(record)
        single = times.History()
        single.merge(older)
        if limit == "MAX_BYTES":
            size = len(complete) - 1
        else:
            size = len(gzip.decompress(single.snapshot(PROFILE)))
        with mock.patch.object(times, limit, size):
            parts = list(history.snapshots(PROFILE))
            self.assertGreater(len(parts), 1)
            if limit == "MAX_DECODED":
                self.assertEqual(len(parts), 5)
            self.assertEqual(parts, list(reverse.snapshots(PROFILE)))
            restored = times.History()
            for part in reversed(parts):
                decoded = times.decode(part, PROFILE)
                self.assertIsNotNone(decoded)
                restored.merge(decoded)
            self.assertEqual(restored.samples, history.samples)
        with mock.patch.object(times, limit, 1):
            self.assertEqual(next(history.snapshots(PROFILE)), b"")
        self.assertEqual(history.snapshot(PROFILE), complete)

    @parametrize(
        "field,value",
        [
            ("v", True),
            ("v", 2),
            ("run_id", "x" * 32),
            ("finished_at", "2025-02-29T00:00:00Z"),
            ("finished_at", "9999-01-01T00:00:00Z"),
            ("other", 1),
            ("groups", None),
            ("file", "test/test_a.py"),
            ("slow", 1),
            ("modes", ["dynamo", "dynamo"]),
            ("times_ms", {"raw_id": 100}),
            ("times_ms", {KEY: 0}),
            ("times_ms", {KEY: True}),
            ("times_ms", {KEY: 1.5}),
            ("times_ms", {KEY: times.MAX_MS + 1}),
        ],
    )
    def test_invalid_run(self, field, value):
        record = run(1, time.time(), 100)
        row = record["groups"][0]
        (row if field in row else record)[field] = value
        payload = gzip.compress(json.dumps(record).encode())
        self.assertIsNone(times.decode(payload, PROFILE))

    @parametrize(
        "pairs",
        [[[1, 10]], [[-1, 10]], [[True, 10]], [[0, 10], [0, 20]], [[0, 0]]],
    )
    def test_invalid_snapshot(self, pairs):
        history = times.History()
        history.merge(run(1, time.time(), 100))
        record = json.loads(gzip.decompress(history.snapshot(PROFILE)))
        record["groups"][0]["samples_ms"][KEY] = pairs
        payload = gzip.compress(json.dumps(record).encode())
        self.assertIsNone(times.decode(payload, PROFILE))


if __name__ == "__main__":
    run_tests()
