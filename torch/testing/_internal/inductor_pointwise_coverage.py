# Owner(s): ["module: inductor"]
"""Report strict pointwise coverage, including skips and unexecuted tests.

Use a fresh directory for each run:
    PYTORCH_POINTWISE_COVERAGE_DIR=/tmp/pointwise python test/inductor/test_strict_numerics.py
    python torch/testing/_internal/inductor_pointwise_coverage.py /tmp/pointwise

Workers write separate JSONL logs, archived by the existing CI log uploader.
The summary retains failed attempts across
reruns. A matched row describes the executed comparisons, with kernel generation
checked per test; it does not prove every signature used a generated kernel.
Copies, representation views and evaluation dropout may match without a kernel;
these comparisons have a separate matched_without_kernel status.
Matching graphs with native fallback calls report matched_with_fallback, even
when they also generate Triton kernels for copies or other operations.

The combined forward/backward cases report comparison counts for ordinary and
edge samples separately. A run missing either family is unverified. Routine
runs use representative OpInfo samples and small raw-bit vectors; set
PYTORCH_ALL_SAMPLES=1 for complete reference inputs and large raw-bit sweeps.

Test classes opt in by deriving from PointwiseCoverageMixin; records are filled from
each test's sweep counters (`test._stats`).
"""

import argparse
import contextlib
import json
import os
import unittest
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


FAMILIES = ("test_pointwise_backward", "test_pointwise_bitwise")
_WORKER_ID = uuid.uuid4().hex


def coverage_case(method):
    for family in FAMILIES:
        if method.startswith(family + "_"):
            op, separator, dtype = method[len(family) + 1 :].rpartition("_cuda_")
            if separator:
                return {"test": method, "family": family, "op": op, "dtype": dtype}
    return None


def write_event(directory, event, worker=None):
    """Append `event` to this worker's log; `worker` defaults to a per-process id."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    worker = worker or f"{_WORKER_ID}-{os.getpid()}"
    with (path / f"pointwise-{worker}.log").open("a") as output:
        output.write(json.dumps(event) + "\n")


def write_manifest(directory, test_class, configuration):
    cases = []
    if test_class is not None:
        cases = [
            case
            for method in unittest.defaultTestLoader.getTestCaseNames(test_class)
            if (case := coverage_case(method)) is not None
        ]
    write_event(
        directory,
        {"kind": "manifest", "configuration": configuration, "cases": cases},
    )


@dataclass
class CoverageRecord:
    case: dict
    compared: int = 0
    matched: int = 0
    generated_kernels: int = 0
    generated_fallbacks: int = 0
    kernel_required: bool = True
    mismatches: Counter = field(default_factory=Counter)
    filters: Counter = field(default_factory=Counter)
    required_sample_kinds: tuple[str, ...] = ()
    compared_by_sample_kind: Counter = field(default_factory=Counter)
    status: str = "not_run"
    reason: str = ""

    def load(self, stats):
        """Copy a test's sweep counters (a SweepStats) into this record."""
        self.filters = Counter(stats.filters)
        self.compared = sum(stats.compared.values())
        self.compared_by_sample_kind = Counter(stats.compared)
        self.matched = stats.matched
        self.mismatches = Counter(stats.mismatches)
        self.kernel_required = stats.kernel_required
        self.generated_kernels = stats.generated_kernels
        self.generated_fallbacks = stats.generated_fallbacks

    def passing_status(self):
        """Status of a test that passed, judged from its counters."""
        if (
            all(
                self.compared_by_sample_kind[kind]
                for kind in self.required_sample_kinds
            )
            and self.compared > 0
            and self.matched == self.compared
            and (self.generated_kernels > 0 or not self.kernel_required)
        ):
            if self.generated_fallbacks > 0:
                return "matched_with_fallback"
            return "matched" if self.generated_kernels > 0 else "matched_without_kernel"
        return "unverified"

    def event(self):
        return {
            "kind": "result",
            **self.case,
            "status": self.status,
            "reason": self.reason,
            "compared": self.compared,
            "matched": self.matched,
            "generated_kernels": self.generated_kernels,
            "generated_fallbacks": self.generated_fallbacks,
            "kernel_required": self.kernel_required,
            "mismatches": dict(self.mismatches),
            "filters": dict(self.filters),
            "required_sample_kinds": self.required_sample_kinds,
            "compared_by_sample_kind": dict(self.compared_by_sample_kind),
        }


@contextlib.contextmanager
def _class_fixture(cls, fixture):
    try:
        yield
    except BaseException as error:
        if cls.coverage_directory:
            status = "skipped" if isinstance(error, unittest.SkipTest) else "failed"
            write_event(
                cls.coverage_directory,
                {
                    "kind": "class_fixture",
                    "class": cls.__name__,
                    "fixture": fixture,
                    "status": status,
                    "reason": str(error),
                },
            )
        raise


class PointwiseCoverageMixin:
    """Write one result per coverage-case test when `coverage_directory` is set.

    Coverage cases run their sweep inside `coverage_sweep()`, which judges the result
    from the sweep's exception or, if it passes, from `self._stats`. Static skips are
    recorded by `run`, setUp failures by `setUp`, and tests that never reach the sweep
    (skipped by a decorator) by `tearDown`.
    """

    coverage_directory: str | None = None
    required_sample_kinds: tuple[str, ...] = ("opinfo", "edges")
    # The record of the running coverage case, or None.
    _coverage: CoverageRecord | None = None

    @classmethod
    def setUpClass(cls):
        with _class_fixture(cls, "setUpClass"):
            super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        with _class_fixture(cls, "tearDownClass"):
            super().tearDownClass()

    def run(self, result=None):
        case = coverage_case(self._testMethodName) if self.coverage_directory else None
        if case is None:
            return super().run(result)
        record = CoverageRecord(case, required_sample_kinds=self.required_sample_kinds)
        method = getattr(self, self._testMethodName)
        for item in (type(self), method):
            if getattr(item, "__unittest_skip__", False):
                record.status = "skipped"
                record.reason = getattr(item, "__unittest_skip_why__", "")
        self._coverage = record
        try:
            return super().run(result)
        finally:
            self._coverage = None
            write_event(self.coverage_directory, record.event())

    def setUp(self):
        try:
            super().setUp()
        except BaseException as error:
            if self._coverage is not None:
                self._coverage.status, self._coverage.reason = "failed", str(error)
            raise

    def tearDown(self):
        if self._coverage is not None and self._coverage.status == "not_run":
            self._coverage.status = "skipped"
            self._coverage.reason = "skipped before the sweep"
        super().tearDown()

    @contextlib.contextmanager
    def coverage_sweep(self):
        record = self._coverage
        if record is None:
            yield
            return
        method = getattr(self, self._testMethodName)
        expecting_failure = getattr(method, "__unittest_expecting_failure__", False)
        status, reason = None, ""
        try:
            yield
        except unittest.SkipTest as error:
            status, reason = "skipped", str(error)
            raise
        except BaseException as error:
            status = "expected_failure" if expecting_failure else "failed"
            reason = str(error)
            raise
        finally:
            record.load(self._stats)
            if status is None and expecting_failure:
                status, reason = "failed", "unexpected success"
            record.status = status or record.passing_status()
            record.reason = reason


def summarize(directory):
    cases = {}
    attempts = {}
    manifests = []
    class_fixtures = []
    for path in sorted(Path(directory).glob("pointwise-*.log")):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["kind"] == "manifest":
                manifests.append(event["configuration"])
                cases.update((case["test"], case) for case in event["cases"])
            elif event["kind"] == "class_fixture":
                class_fixtures.append(event)
            else:
                attempts.setdefault(event["test"], []).append(event)
    if not manifests:
        raise ValueError("No pointwise coverage manifest found")
    if any(configuration != manifests[0] for configuration in manifests[1:]):
        raise ValueError(
            "Use separate coverage directories for different configurations"
        )
    if attempts.keys() - cases.keys():
        raise ValueError("Coverage results contain tests absent from the manifest")
    priority = {
        "failed": 0,
        "expected_failure": 1,
        "unverified": 2,
        "skipped": 3,
        "matched_with_fallback": 4,
        "matched": 5,
        "matched_without_kernel": 5,
        "not_run": 6,
    }
    rows = []
    filters = Counter()
    for name, case in sorted(cases.items()):
        runs = attempts.get(name, [])
        row = (
            dict(min(runs, key=lambda run: priority[run["status"]]))
            if runs
            else {
                **case,
                "status": "not_run",
                "reason": "no completed result",
            }
        )
        row.pop("kind", None)
        row["attempts"] = len(runs)
        row["attempt_statuses"] = [run["status"] for run in runs]
        rows.append(row)
        for run in runs:
            filters.update(run["filters"])
    return {
        "configuration": manifests[0],
        "opinfos_without_generated_tests": sorted(
            set(manifests[0].get("selected_opinfo_ids", []))
            - {case["op"] for case in cases.values()}
        ),
        "kernel_check_scope": "per test, not per signature",
        "class_fixture_attempts": class_fixtures,
        "class_fixture_counts": dict(
            Counter(event["status"] for event in class_fixtures)
        ),
        "counts": dict(Counter(row["status"] for row in rows)),
        "numerical_tensor_call_comparisons": sum(
            row.get("compared", 0) for row in rows
        ),
        "filter_events_across_attempts": dict(filters),
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    summary = summarize(args.directory)
    output = args.directory / "summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print("| Outcome | Tests |\n|---|---:|")
    for status, count in sorted(summary["counts"].items()):
        print(f"| {status} | {count} |")
    if summary["class_fixture_counts"]:
        print("\n| Class fixture outcome | Attempts |\n|---|---:|")
        for status, count in sorted(summary["class_fixture_counts"].items()):
            print(f"| {status} | {count} |")
    print(f"\nDetails: {output}")
    print(
        f"Selected OpInfos without generated tests: {len(summary['opinfos_without_generated_tests'])}"
    )
    return int(
        any(
            summary["counts"].get(status, 0) > 0
            for status in ("failed", "unverified", "not_run")
        )
        or summary["class_fixture_counts"].get("failed", 0) > 0
        or bool(summary["opinfos_without_generated_tests"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
