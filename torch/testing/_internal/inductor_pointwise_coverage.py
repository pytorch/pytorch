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
Exact calls to deterministic native kernels report native_call_equivalent.
Their probe outputs are not numerical comparisons; their counts are separate.

The combined forward/backward cases report comparison counts for ordinary and
edge samples separately. A run missing either family is unverified. Routine
runs use representative OpInfo samples and small raw-bit vectors; set
PYTORCH_ALL_SAMPLES=1 for complete reference inputs and large raw-bit sweeps.

The test file opts in with install_coverage_report(); records are filled from each
test's sweep counters (`test._stats`), so the sweep itself does not depend on this module.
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
from unittest import mock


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


def record_class_fixtures(test_class, directory):
    def wrap(name):
        original = getattr(test_class, name)

        @classmethod
        def fixture(cls):
            try:
                return original()
            except BaseException as error:
                status = "skipped" if isinstance(error, unittest.SkipTest) else "failed"
                write_event(
                    directory,
                    {
                        "kind": "class_fixture",
                        "class": cls.__name__,
                        "fixture": name,
                        "status": status,
                        "reason": str(error),
                    },
                )
                raise

        return fixture

    test_class.setUpClass = wrap("setUpClass")
    test_class.tearDownClass = wrap("tearDownClass")


def write_manifest(directory, test_class, configuration):
    cases = []
    if test_class is not None:
        record_class_fixtures(test_class, directory)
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
    expected_mismatch: bool = False
    compared: int = 0
    matched: int = 0
    generated_kernels: int = 0
    generated_fallbacks: int = 0
    numerical_fallbacks: int = 0
    metadata_views: int = 0
    native_baseline_verified: bool = False
    kernel_required: bool = True
    mismatches: Counter = field(default_factory=Counter)
    filters: Counter = field(default_factory=Counter)
    required_sample_kinds: tuple[str, ...] = ()
    compared_by_sample_kind: Counter = field(default_factory=Counter)
    native_calls_compared: int = 0
    native_calls_matched: int = 0
    native_calls_by_sample_kind: Counter = field(default_factory=Counter)
    native_calls_by_source: Counter = field(default_factory=Counter)
    status: str = "not_run"
    reason: str = ""

    def load(self, stats):
        """Copy a test's sweep counters (a SweepStats) into this record."""
        skipped_subtests = self.filters["skipped_subtest"]
        self.filters = Counter(stats.filters)
        if skipped_subtests:
            self.filters["skipped_subtest"] += skipped_subtests
        self.compared = sum(stats.compared.values())
        self.compared_by_sample_kind = Counter(stats.compared)
        self.matched = stats.matched
        self.mismatches = Counter(stats.mismatches)
        self.native_calls_compared = sum(stats.native_calls.values())
        self.native_calls_by_sample_kind = Counter(stats.native_calls)
        self.native_calls_by_source = Counter(stats.native_calls_by_source)
        self.native_calls_matched = stats.native_calls_matched
        self.kernel_required = stats.kernel_required
        self.generated_kernels = stats.generated_kernels
        self.generated_fallbacks = stats.generated_fallbacks
        if stats.numerical_fallbacks is not None:
            self.native_baseline_verified = True
            self.numerical_fallbacks = stats.numerical_fallbacks
            self.metadata_views = stats.metadata_views

    def event(self):
        return {
            "kind": "result",
            **self.case,
            "status": self.status,
            "reason": self.reason,
            "expected_mismatch": self.expected_mismatch,
            "compared": self.compared,
            "matched": self.matched,
            "generated_kernels": self.generated_kernels,
            "generated_fallbacks": self.generated_fallbacks,
            "numerical_fallbacks": self.numerical_fallbacks,
            "metadata_views": self.metadata_views,
            "native_baseline_verified": self.native_baseline_verified,
            "kernel_required": self.kernel_required,
            "mismatches": dict(self.mismatches),
            "filters": dict(self.filters),
            "required_sample_kinds": self.required_sample_kinds,
            "compared_by_sample_kind": dict(self.compared_by_sample_kind),
            "native_calls_compared": self.native_calls_compared,
            "native_calls_matched": self.native_calls_matched,
            "native_calls_by_sample_kind": dict(self.native_calls_by_sample_kind),
            "native_calls_by_source": dict(self.native_calls_by_source),
        }


@contextlib.contextmanager
def record_result(record, result, test, sync=None):
    """Set record.status from the test's outcome; `sync()` runs before it is judged."""
    # Keep the original result object: common_utils dispatches on its type.
    with contextlib.ExitStack() as stack:

        def callback(name):
            original = getattr(result, name)

            def wrapped(item, *args):
                if item is test and name != "addSubTest" and sync is not None:
                    sync()
                if name == "addSkip" and item is not test:
                    record.filters["skipped_subtest"] += 1
                if item is test:
                    if name == "addSubTest" and args[1] is not None:
                        record.status, record.reason = "failed", str(args[1][1])
                    elif name in ("addFailure", "addError", "addUnexpectedSuccess"):
                        record.status = "failed"
                        record.reason = (
                            str(args[0][1]) if args else "unexpected success"
                        )
                    elif record.status != "failed":
                        if name == "addSkip":
                            record.status, record.reason = "skipped", str(args[0])
                        elif name == "addExpectedFailure":
                            record.status, record.reason = (
                                "expected_failure",
                                str(args[0][1]),
                            )
                        elif name == "addSuccess":
                            if any(
                                not (
                                    record.compared_by_sample_kind[kind]
                                    or record.native_calls_by_sample_kind[kind]
                                )
                                for kind in record.required_sample_kinds
                            ):
                                record.status = "unverified"
                            elif record.expected_mismatch and record.mismatches:
                                record.status = "known_mismatch"
                            elif (
                                not record.expected_mismatch
                                and not record.mismatches
                                and record.compared == 0
                                and record.native_calls_compared > 0
                                and record.native_calls_matched
                                == record.native_calls_compared
                                and record.native_baseline_verified
                                and record.numerical_fallbacks > 0
                            ):
                                record.status = "native_call_equivalent"
                            elif (
                                not record.expected_mismatch
                                and record.compared > 0
                                and record.native_calls_compared == 0
                                and record.matched == record.compared
                                and (
                                    record.generated_kernels > 0
                                    or not record.kernel_required
                                )
                            ):
                                record.status = (
                                    "matched_with_fallback"
                                    if (
                                        record.numerical_fallbacks
                                        if record.native_baseline_verified
                                        else record.generated_fallbacks
                                    )
                                    > 0
                                    else (
                                        "matched"
                                        if record.generated_kernels > 0
                                        else "matched_without_kernel"
                                    )
                                )
                            else:
                                record.status = "unverified"
                return original(item, *args)

            return wrapped

        for name in (
            "addSuccess",
            "addFailure",
            "addError",
            "addSkip",
            "addExpectedFailure",
            "addUnexpectedSuccess",
        ):
            stack.enter_context(mock.patch.object(result, name, callback(name)))
        if hasattr(result, "addSubTest"):
            stack.enter_context(
                mock.patch.object(result, "addSubTest", callback("addSubTest"))
            )
        yield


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
        "known_mismatch": 2,
        "unverified": 3,
        "skipped": 4,
        "matched_with_fallback": 5,
        "native_call_equivalent": 5,
        "matched": 6,
        "matched_without_kernel": 6,
        "not_run": 7,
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
        "native_call_equivalence_checks": sum(
            row.get("native_calls_compared", 0) for row in rows
        ),
        "filter_events_across_attempts": dict(filters),
        "rows": rows,
    }


def install_coverage_report(test_class, directory, configuration):
    """Write a manifest and record each coverage case of `test_class` (may be None)."""
    if test_class is not None:
        original_run = test_class.run

        def run(test, result=None):
            case = coverage_case(test._testMethodName)
            if case is None:
                return original_run(test, result)
            record = CoverageRecord(case, required_sample_kinds=("opinfo", "edges"))

            def sync():
                stats = getattr(test, "_stats", None)
                if stats is not None:
                    record.load(stats)

            if result is None:
                result = test.defaultTestResult()
            try:
                with record_result(record, result, test, sync):
                    return original_run(test, result)
            except BaseException as error:
                record.status, record.reason = "failed", str(error)
                raise
            finally:
                write_event(directory, record.event())

        test_class.run = run
    write_manifest(directory, test_class, configuration)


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
