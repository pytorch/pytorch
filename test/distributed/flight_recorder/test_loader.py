# Owner(s): ["oncall: distributed"]

import argparse
import gc
import os
import pickle
import tempfile
from unittest.mock import patch

from torch.distributed.flight_recorder.components.loader import read_dir, read_dump
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class FlightRecorderLoaderTest(TestCase):
    def setUp(self):
        super().setUp()
        restore_gc = gc.enable if gc.isenabled() else gc.disable
        self.addCleanup(restore_gc)

    def _write_dump(self, trace_dir):
        path = os.path.join(trace_dir, "dump0")
        with open(path, "wb") as output:
            pickle.dump(
                {
                    "entries": [],
                    "version": "2.8",
                    "pg_config": {},
                },
                output,
            )

    def test_read_dir_restores_enabled_gc_after_success(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            gc.enable()

            read_dir(argparse.Namespace(trace_dir=trace_dir, prefix="dump"))

            self.assertTrue(gc.isenabled())

    def test_read_dir_restores_enabled_gc_after_failure(self):
        gc.enable()

        with self.assertRaisesRegex(AssertionError, "does not exist"):
            read_dir(
                argparse.Namespace(
                    trace_dir="missing-flight-recorder-dir",
                    prefix=None,
                )
            )

        self.assertTrue(gc.isenabled())

    def test_read_dir_preserves_disabled_gc(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            gc.disable()

            read_dir(argparse.Namespace(trace_dir=trace_dir, prefix="dump"))

            self.assertFalse(gc.isenabled())

    def test_read_dir_skips_empty_and_invalid_pickles(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            for filename, contents in (
                ("dump1", b""),
                ("dump2", b"not a pickle"),
                ("dump3", pickle.dumps({"entries": []})[:-2]),
            ):
                with open(os.path.join(trace_dir, filename), "wb") as output:
                    output.write(contents)

            skipped = []
            with self.assertLogs("Flight Recorder", level="WARNING") as logs:
                details, version = read_dir(
                    argparse.Namespace(trace_dir=trace_dir, prefix="dump"), skipped
                )

            self.assertEqual(set(details), {"dump0"})
            self.assertEqual(
                sorted(os.path.basename(f) for f in skipped),
                ["dump1", "dump2", "dump3"],
            )
            self.assertEqual(details["dump0"]["rank"], 0)
            self.assertEqual(version, "2.8")
            self.assertEqual(len(logs.output), 3)
            for filename in ("dump1", "dump2", "dump3"):
                self.assertTrue(any(filename in message for message in logs.output))
            self.assertTrue(
                any("dump1: EOFError" in message for message in logs.output)
            )
            self.assertTrue(
                any("dump3: UnpicklingError" in message for message in logs.output)
            )

    def test_read_dir_still_fails_when_no_dump_is_readable(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            with open(os.path.join(trace_dir, "dump0"), "wb"):
                pass
            with self.assertLogs("Flight Recorder", level="WARNING"):
                with self.assertRaisesRegex(AssertionError, "no files loaded"):
                    read_dir(argparse.Namespace(trace_dir=trace_dir, prefix="dump"))

    @parametrize(
        "exc",
        [ImportError("cannot import dump class"), OSError("read failed")],
        name_fn=lambda exc: type(exc).__name__,
    )
    def test_resource_import_and_unexpected_errors_are_not_skipped(self, exc):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            with patch("pickle.load", side_effect=exc):
                with self.assertRaises(type(exc)) as raised:
                    read_dir(argparse.Namespace(trace_dir=trace_dir, prefix="dump"))
            self.assertIs(raised.exception, exc)

    _RESTARTS = [
        # Attempt 0 on 3 ranks, restart 1 on rank 0, restart 2 on ranks 0-1.
        ("rank_0", "2.8"),
        ("rank_1", "2.8"),
        ("rank_2", "2.8"),
        ("restart1.rank_0", "2.8"),
        ("restart2.rank_0", "2.9"),
        ("restart2.rank_1", "2.9"),
    ]

    def _write_restarts(self, trace_dir, names=_RESTARTS):
        for name, version in names:
            with open(os.path.join(trace_dir, name), "wb") as output:
                pickle.dump(
                    {"entries": [], "version": version, "pg_config": {}}, output
                )

    @parametrize(
        "restart,files,ranks,version",
        [
            # Default: the attempt with the most dumps.
            (None, ["rank_0", "rank_1", "rank_2"], [0, 1, 2], "2.8"),
            (1, ["restart1.rank_0"], [0], "2.8"),
            (2, ["restart2.rank_0", "restart2.rank_1"], [0, 1], "2.9"),
        ],
    )
    def test_read_dir_keeps_one_restart(self, restart, files, ranks, version):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(trace_dir)
            for prefix in ("rank_", None):
                details, got_version = read_dir(
                    argparse.Namespace(
                        trace_dir=trace_dir, prefix=prefix, restart=restart
                    )
                )
                self.assertEqual(sorted(details), files)
                self.assertEqual(sorted(d["rank"] for d in details.values()), ranks)
                self.assertEqual(got_version, version)

    @parametrize("prefix", ["rank_", ""])
    def test_read_dir_prefers_the_latest_of_equally_complete_restarts(self, prefix):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(
                trace_dir,
                [
                    (f"{prefix}0", "2.8"),
                    (f"{prefix}1", "2.8"),
                    (f"restart1.{prefix}0", "2.9"),
                    (f"restart1.{prefix}1", "2.9"),
                ],
            )
            for arg_prefix in (prefix, None):
                details, version = read_dir(
                    argparse.Namespace(trace_dir=trace_dir, prefix=arg_prefix)
                )
                self.assertEqual(
                    sorted(details), [f"restart1.{prefix}0", f"restart1.{prefix}1"]
                )
                self.assertEqual(version, "2.9")
                details0, _ = read_dir(
                    argparse.Namespace(
                        trace_dir=trace_dir, prefix=arg_prefix, restart=0
                    )
                )
                self.assertEqual(sorted(details0), [f"{prefix}0", f"{prefix}1"])

    def test_read_dir_skips_files_that_are_not_dumps(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(trace_dir, [("rank_0", "2.8"), ("rank_1", "2.8")])
            for name in (".rank_1.0.tmp", "rank_1.tmp", "rank_notes"):
                with open(os.path.join(trace_dir, name), "wb") as output:
                    output.write(b"partial")
            for prefix in ("rank_", None):
                details, _ = read_dir(
                    argparse.Namespace(trace_dir=trace_dir, prefix=prefix)
                )
                self.assertEqual(sorted(details), ["rank_0", "rank_1"])

    def test_read_dir_without_the_requested_restart(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(trace_dir)
            with self.assertRaisesRegex(AssertionError, "no dumps of restart 3"):
                read_dir(
                    argparse.Namespace(trace_dir=trace_dir, prefix="rank_", restart=3)
                )

    def test_read_dump_preserves_pickle_errors_and_scopes_skipped_files(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(trace_dir, [("restart1.rank_0", "2.9")])
            bad_attempt0 = os.path.join(trace_dir, "rank_0")
            unrelated = os.path.join(trace_dir, "old_rank_0")
            with open(bad_attempt0, "wb") as output:
                output.write(b"")
            with open(unrelated, "wb") as output:
                pickle.dump({"entries": [], "version": "2.8", "pg_config": {}}, output)

            with self.assertRaises(EOFError):
                read_dump("rank_", bad_attempt0)

            skipped = []
            details, version = read_dir(
                argparse.Namespace(trace_dir=trace_dir, prefix="rank_", restart=1),
                skipped,
            )
            self.assertEqual(sorted(details), ["restart1.rank_0"])
            self.assertEqual(version, "2.9")
            self.assertEqual(skipped, [])

    def test_read_dir_accepts_restart_included_in_prefix(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_restarts(
                trace_dir, [("rank_0", "2.8"), ("restart1.rank_0", "2.9")]
            )
            details, version = read_dir(
                argparse.Namespace(trace_dir=trace_dir, prefix="restart1.rank_")
            )
            self.assertEqual(sorted(details), ["restart1.rank_0"])
            self.assertEqual(version, "2.9")

    def test_read_dir_infers_prefix_with_empty_top_level_and_preserves_duplicate_basenames(
        self,
    ):
        with tempfile.TemporaryDirectory() as trace_dir:
            for sub in ("sub0", "sub1"):
                os.makedirs(os.path.join(trace_dir, sub))
                self._write_restarts(
                    os.path.join(trace_dir, sub),
                    [("rank_0", "2.8"), ("restart1.rank_0", "2.9")],
                )
            details, version = read_dir(
                argparse.Namespace(trace_dir=trace_dir, prefix=None)
            )
            self.assertEqual(
                sorted(details),
                [
                    os.path.join("sub0", "restart1.rank_0"),
                    os.path.join("sub1", "restart1.rank_0"),
                ],
            )
            self.assertEqual(version, "2.9")


instantiate_parametrized_tests(FlightRecorderLoaderTest)


if __name__ == "__main__":
    run_tests()
