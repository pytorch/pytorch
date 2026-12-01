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
    install_coverage_report,
    main,
    record_class_fixtures,
    record_result,
    summarize,
    write_event,
)


class TestPointwiseCoverage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("missing", ("none", "edge", "baseline", "matching_call"))
    def test_native_calls_are_reported_separately(self, missing):
        record = CoverageRecord(
            {"test": "native_polynomial"}, required_sample_kinds=("opinfo", "edges")
        )
        record.native_calls_compared = 2
        record.native_calls_matched = 1 if missing == "matching_call" else 2
        record.native_calls_by_sample_kind["opinfo"] = 1
        if missing != "edge":
            record.native_calls_by_sample_kind["edges"] = 1
        record.native_baseline_verified = missing != "baseline"
        record.numerical_fallbacks = 1
        case = unittest.FunctionTestCase(lambda: None)
        result = unittest.TestResult()
        with record_result(record, result, case):
            case.run(result)
        self.assertEqual(
            record.status,
            "native_call_equivalent" if missing == "none" else "unverified",
        )
        event = record.event()
        self.assertEqual(event["compared"], 0)
        self.assertEqual(event["matched"], 0)
        self.assertEqual(event["native_calls_compared"], 2)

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

    @parametrize(
        "outcome",
        (
            "matched",
            "matched_without_kernel",
            "matched_with_fallback",
            "matched_metadata_views",
            "matched_existing_fallback",
            "unverified",
            "known_mismatch",
            "skipped",
            "failed",
            "setup_error",
            "class_skip",
            "expected_failure",
            "matched_both_samples",
            "incomplete_samples",
            "incomplete_known_mismatch",
        ),
    )
    def test_runner_outcomes(self, outcome):
        record = CoverageRecord(
            coverage_case("test_pointwise_bitwise_relu_cuda_float32"),
            expected_mismatch=outcome
            in ("known_mismatch", "incomplete_known_mismatch"),
            kernel_required=outcome != "matched_without_kernel",
            required_sample_kinds=("opinfo", "edges")
            if outcome
            in (
                "matched_both_samples",
                "incomplete_samples",
                "incomplete_known_mismatch",
            )
            else (),
        )

        class Example(unittest.TestCase):
            def setUp(self):
                if outcome == "setup_error":
                    raise RuntimeError("setup failed")

            def runTest(self):
                if outcome == "skipped":
                    self.skipTest("no Triton kernel generated")
                if outcome in ("failed", "expected_failure"):
                    self.fail("numerical mismatch")
                record.compared = 1
                if record.required_sample_kinds:
                    record.compared_by_sample_kind["opinfo"] = 1
                    if outcome == "matched_both_samples":
                        record.compared_by_sample_kind["edges"] = 1
                        record.compared = 2
                record.generated_kernels = int(
                    outcome not in ("matched_without_kernel", "unverified")
                )
                record.generated_fallbacks = int(
                    outcome
                    in (
                        "matched_with_fallback",
                        "matched_metadata_views",
                        "matched_existing_fallback",
                    )
                )
                record.native_baseline_verified = outcome in (
                    "matched_metadata_views",
                    "matched_existing_fallback",
                )
                record.numerical_fallbacks = int(outcome == "matched_existing_fallback")
                record.metadata_views = int(outcome == "matched_metadata_views")
                if record.expected_mismatch:
                    record.mismatches["value"] += 1
                else:
                    record.matched = record.compared

        if outcome == "class_skip":
            Example = unittest.skip("unsupported hardware")(Example)
        if outcome == "expected_failure":
            Example.runTest = unittest.expectedFailure(Example.runTest)
        result = unittest.TestResult()
        original = result.addSuccess
        test = Example()
        with record_result(record, result, test):
            test.run(result)
        self.assertEqual(result.addSuccess, original)
        expected = {
            "setup_error": "failed",
            "class_skip": "skipped",
            "matched_both_samples": "matched",
            "matched_metadata_views": "matched",
            "matched_existing_fallback": "matched_with_fallback",
            "incomplete_samples": "unverified",
            "incomplete_known_mismatch": "unverified",
        }.get(outcome, outcome)
        self.assertEqual(record.status, expected)
        self.assertEqual(result.testsRun, 1)
        self.assertEqual(
            len(result.failures) + len(result.errors), int(expected == "failed")
        )
        self.assertEqual(len(result.skipped), int(expected == "skipped"))
        with tempfile.TemporaryDirectory() as directory:
            write_event(
                directory,
                {"kind": "manifest", "configuration": {}, "cases": [record.case]},
            )
            write_event(directory, record.event())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main([directory]), int(expected in ("failed", "unverified"))
                )

    def test_failed_subtest(self):
        record = CoverageRecord({"test": "example"})

        class Example(unittest.TestCase):
            def runTest(self):
                with self.subTest("sample"):
                    self.fail("value mismatch")

        test = Example()
        result = unittest.TestResult()
        with record_result(record, result, test):
            test.run(result)
        self.assertFalse(result.wasSuccessful())
        self.assertEqual(record.status, "failed")

    @parametrize("skip", (False, True))
    @parametrize("fixture", ("setUpClass", "tearDownClass"))
    def test_class_fixture_outcomes(self, skip, fixture):
        class Example(unittest.TestCase):
            def run(self, result=None):
                record = CoverageRecord(
                    coverage_case(self._testMethodName),
                    compared=1,
                    matched=1,
                    generated_kernels=1,
                )
                with record_result(record, result, self):
                    super().run(result)
                write_event(directory, record.event())

            def test_pointwise_bitwise_relu_cuda_float32(self):
                pass

            def test_pointwise_bitwise_log_cuda_float32(self):
                self.fail("unselected method must not run")

        @classmethod
        def fail_fixture(cls):
            if skip:
                raise unittest.SkipTest("unsupported hardware")
            raise RuntimeError("CUDA allocation failed")

        setattr(Example, fixture, fail_fixture)
        method = "test_pointwise_bitwise_relu_cuda_float32"
        with tempfile.TemporaryDirectory() as directory:
            write_event(
                directory,
                {
                    "kind": "manifest",
                    "configuration": {},
                    "cases": [
                        coverage_case(name)
                        for name in unittest.defaultTestLoader.getTestCaseNames(Example)
                    ],
                },
            )
            record_class_fixtures(Example, directory)
            result = unittest.TestResult()
            unittest.TestSuite([Example(method)]).run(result)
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
        known = CoverageRecord(
            cases[1], expected_mismatch=True, status="known_mismatch"
        )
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
                "known_mismatch": 1,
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

    def test_install_coverage_report(self):
        class Example(unittest.TestCase):
            def setUp(self):
                self._stats = SimpleNamespace(
                    filters=Counter(rng_call=1),
                    compared=Counter(opinfo=2, edges=1),
                    matched=3,
                    mismatches=Counter(),
                    native_calls=Counter(),
                    native_calls_by_source=Counter(),
                    native_calls_matched=0,
                    kernel_required=True,
                    generated_kernels=1,
                    generated_fallbacks=0,
                    numerical_fallbacks=None,
                    metadata_views=0,
                )

            def test_pointwise_bitwise_relu_cuda_float32(self):
                pass

            def test_other(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            install_coverage_report(Example, directory, {})
            result = unittest.TestResult()
            unittest.defaultTestLoader.loadTestsFromTestCase(Example).run(result)
            summary = summarize(directory)
        self.assertTrue(result.wasSuccessful())
        [row] = summary["rows"]
        self.assertEqual(row["status"], "matched")
        self.assertEqual(row["compared_by_sample_kind"], {"opinfo": 2, "edges": 1})
        self.assertEqual(row["filters"], {"rng_call": 1})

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
