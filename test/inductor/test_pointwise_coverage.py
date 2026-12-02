# Owner(s): ["module: inductor"]

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from torch._inductor.utils import _set_env
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_pointwise_coverage import (
    _WORKER_ID,
    coverage_case,
    CoverageRecord,
    main,
    PointwiseCoverageMixin,
    summarize,
    write_event,
    write_manifest,
)


CASE = "test_pointwise_bitwise_relu_cuda_float32"


def sweep_stats(opinfo=0, edges=0, matched=0, kernels=0, fallbacks=0, required=True):
    """The SweepStats fields that CoverageRecord.load reads."""
    return SimpleNamespace(
        filters=Counter(rng_call=1),
        compared=Counter(opinfo=opinfo, edges=edges),
        matched=matched,
        mismatches=Counter(),
        kernel_required=required,
        generated_kernels=kernels,
        generated_fallbacks=fallbacks,
    )


# outcome -> (stats after a passing sweep, expected status)
PASSING = {
    "matched": (sweep_stats(1, 1, 2, kernels=1), "matched"),
    "matched_without_kernel": (
        sweep_stats(1, 1, 2, required=False),
        "matched_without_kernel",
    ),
    "matched_with_fallback": (
        sweep_stats(1, 1, 2, kernels=1, fallbacks=1),
        "matched_with_fallback",
    ),
    "missing_kernel": (sweep_stats(1, 1, 2), "unverified"),
    "missing_edges": (sweep_stats(1, 0, 1, kernels=1), "unverified"),
    "mismatch": (sweep_stats(1, 1, 1, kernels=1), "unverified"),
}
# outcome -> expected status, for outcomes decided by the test's control flow
CONTROL = {
    "skipped": "skipped",
    "failed": "failed",
    "setup_error": "failed",
    "class_skip": "skipped",
    "method_skip": "skipped",
    "skip_before_sweep": "skipped",
    "expected_failure": "expected_failure",
    "unexpected_success": "failed",
}


class TestPointwiseCoverage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_strict_suite_has_no_duplicate_test_ids(self):
        spec = importlib.util.spec_from_file_location(
            f"{__name__}.strict_numerics_collection",
            Path(__file__).with_name("test_strict_numerics.py"),
        )
        module = importlib.util.module_from_spec(spec)
        with (
            tempfile.TemporaryDirectory() as directory,
            _set_env("PYTORCH_POINTWISE_COVERAGE_DIR", directory),
        ):
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
                suite = unittest.defaultTestLoader.loadTestsFromModule(module)
            finally:
                del sys.modules[spec.name]

        def test_ids(tests):
            for test in tests:
                if isinstance(test, unittest.TestSuite):
                    yield from test_ids(test)
                else:
                    yield test.id()

        ids = list(test_ids(suite))
        self.assertTrue(ids)
        self.assertEqual(len(ids), len(set(ids)))

    @parametrize("outcome", (*PASSING, *CONTROL))
    def test_runner_outcomes(self, outcome):
        stats, expected = PASSING.get(outcome, (sweep_stats(1, 1, 2, kernels=1), None))
        expected = expected or CONTROL[outcome]
        decorate = {
            "method_skip": unittest.skip("no CUDA"),
            "expected_failure": unittest.expectedFailure,
            "unexpected_success": unittest.expectedFailure,
        }.get(outcome, lambda f: f)

        class Base(unittest.TestCase):
            def setUp(self):
                if outcome == "setup_error":
                    raise RuntimeError("setup failed")

        with tempfile.TemporaryDirectory() as directory:

            class Example(PointwiseCoverageMixin, Base):
                coverage_directory = directory

                def setUp(self):
                    super().setUp()
                    self._stats = sweep_stats()

                @decorate
                def test_pointwise_bitwise_relu_cuda_float32(self):
                    if outcome == "skip_before_sweep":
                        self.skipTest("unsupported dtype")
                    with self.coverage_sweep():
                        if outcome == "skipped":
                            self.skipTest("no usable sample")
                        if outcome in ("failed", "expected_failure"):
                            self.fail("numerical mismatch")
                        self._stats = stats

                # Not a coverage case, so it writes no result.
                def test_other(self):
                    pass

            if outcome == "class_skip":
                Example = unittest.skip("unsupported hardware")(Example)
            write_manifest(directory, Example, {})
            result = unittest.TestResult()
            unittest.defaultTestLoader.loadTestsFromTestCase(Example).run(result)
            summary = summarize(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                code = main([directory])
        [row] = summary["rows"]
        self.assertEqual(row["status"], expected)
        self.assertEqual(row["attempts"], 1)
        self.assertEqual(code, int(expected in ("failed", "unverified")))
        if outcome == "matched":
            self.assertEqual(row["compared_by_sample_kind"], {"opinfo": 1, "edges": 1})
            self.assertEqual(row["filters"], {"rng_call": 1})
        # Recording does not change the unittest outcome.
        outcomes = Counter(
            failed=len(result.failures) + len(result.errors),
            expected_failure=len(result.expectedFailures),
            unexpected_success=len(result.unexpectedSuccesses),
            skipped=len(result.skipped),
        )
        unittest_outcome = {
            "setup_error": "failed",
            "unexpected_success": "unexpected_success",
        }.get(outcome, expected)
        expected_outcomes = Counter()
        if unittest_outcome in outcomes:
            # The class skip and the setUp error also apply to test_other.
            both = outcome in ("class_skip", "setup_error")
            expected_outcomes[unittest_outcome] = 2 if both else 1
        self.assertEqual(+outcomes, expected_outcomes)
        self.assertEqual(result.testsRun, 2)

    @parametrize("skip", (False, True))
    @parametrize("fixture", ("setUpClass", "tearDownClass"))
    def test_class_fixture_outcomes(self, skip, fixture):
        def run_fixture(name):
            if name == fixture:
                if skip:
                    raise unittest.SkipTest("unsupported hardware")
                raise RuntimeError("CUDA allocation failed")

        class Base(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                run_fixture("setUpClass")

            @classmethod
            def tearDownClass(cls):
                run_fixture("tearDownClass")

        with tempfile.TemporaryDirectory() as directory:

            class Example(PointwiseCoverageMixin, Base):
                coverage_directory = directory

                def test_pointwise_bitwise_relu_cuda_float32(self):
                    with self.coverage_sweep():
                        self._stats = sweep_stats(1, 1, 2, kernels=1)

                def test_pointwise_bitwise_log_cuda_float32(self):
                    self.fail("unselected method must not run")

            write_manifest(directory, Example, {})
            result = unittest.TestResult()
            unittest.TestSuite([Example(CASE)]).run(result)
            summary = summarize(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([directory]), 1)
        expected = "skipped" if skip else "failed"
        self.assertEqual(summary["class_fixture_counts"], {expected: 1})
        self.assertEqual(
            summary["counts"],
            {"not_run": 1, "matched": 1}
            if fixture == "tearDownClass"
            else {"not_run": 2},
        )
        self.assertEqual(result.wasSuccessful(), skip)
        self.assertEqual(len(result.skipped), int(skip))
        self.assertEqual(len(result.errors), int(not skip))
        self.assertEqual(result.testsRun, int(fixture == "tearDownClass"))
        self.assertEqual(summary["class_fixture_attempts"][0]["fixture"], fixture)

    def test_worker_filenames_across_containers(self):
        with tempfile.TemporaryDirectory() as directory:
            for worker in ("first-1", "second-1", None):
                write_event(directory, {"kind": "manifest"}, worker=worker)
            self.assertEqual(
                sorted(path.name for path in Path(directory).glob("pointwise-*.log")),
                sorted(
                    f"pointwise-{name}.log"
                    for name in ("first-1", "second-1", f"{_WORKER_ID}-{os.getpid()}")
                ),
            )

    def test_worker_merge_and_unexecuted_cases(self):
        methods = [
            f"test_pointwise_bitwise_{op}_cuda_float32"
            for op in ("relu", "float_power", "signbit", "log", "batch_norm")
        ]
        cases = [coverage_case(method) for method in methods]
        manifest = {
            "kind": "manifest",
            "configuration": {"all_samples": False},
            "cases": cases,
        }
        known = CoverageRecord(cases[1], status="expected_failure")
        known.mismatches["value"] = 1
        known.filters["backward_requires_reduction"] = 2
        records = {
            "1": [
                CoverageRecord(cases[0], status="failed", reason="value mismatch"),
                known,
                CoverageRecord(
                    cases[4], status="matched_with_fallback", generated_fallbacks=1
                ),
            ],
            "2": [
                CoverageRecord(cases[0], status="matched"),
                CoverageRecord(cases[2], status="skipped", reason="no kernel"),
                CoverageRecord(cases[4], status="matched"),
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            for worker, worker_records in records.items():
                write_event(directory, manifest, worker=worker)
                for record in worker_records:
                    write_event(directory, record.event(), worker=worker)
            summary = summarize(directory)
            self.assertEqual(len(list(Path(directory).glob("pointwise-*.log"))), 2)
        self.assertEqual(
            summary["counts"],
            {
                "failed": 1,
                "expected_failure": 1,
                "skipped": 1,
                "not_run": 1,
                "matched_with_fallback": 1,
            },
        )
        rows = {row["op"]: row for row in summary["rows"]}
        self.assertEqual(rows["relu"]["attempts"], 2)
        self.assertEqual(rows["relu"]["attempt_statuses"], ["failed", "matched"])
        self.assertEqual(rows["batch_norm"]["generated_fallbacks"], 1)
        self.assertEqual(
            rows["batch_norm"]["attempt_statuses"], ["matched_with_fallback", "matched"]
        )
        self.assertEqual(
            summary["filter_events_across_attempts"], {"backward_requires_reduction": 2}
        )

    def test_mixed_configurations_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for all_samples in (False, True):
                write_event(
                    directory,
                    {
                        "kind": "manifest",
                        "configuration": {"all_samples": all_samples},
                        "cases": [],
                    },
                )
            with self.assertRaisesRegex(ValueError, "different configurations"):
                summarize(directory)

    def test_missing_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            write_event(directory, CoverageRecord({"test": "example"}).event())
            with self.assertRaisesRegex(ValueError, "manifest"):
                summarize(directory)

    def test_selected_opinfo_without_generated_tests_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            write_event(
                directory,
                {
                    "kind": "manifest",
                    "configuration": {"selected_opinfo_ids": ["relu"]},
                    "cases": [],
                },
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main([directory]), 1)
            self.assertEqual(
                summarize(directory)["opinfos_without_generated_tests"], ["relu"]
            )

    @parametrize("family", ("test_pointwise_bitwise", "test_pointwise_backward"))
    def test_case_identity(self, family):
        case = coverage_case(f"{family}_nn_functional_silu_complex_cuda_complex128")
        self.assertEqual(case["op"], "nn_functional_silu_complex")
        self.assertEqual(case["dtype"], "complex128")
        self.assertEqual(case["family"], family)
        self.assertIsNone(coverage_case("test_keyword_input_grads_cuda_float16"))


instantiate_parametrized_tests(TestPointwiseCoverage)

if __name__ == "__main__":
    run_tests()
