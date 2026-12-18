# Owner(s): ["oncall: distributed"]

import argparse
import gc
import os
import pickle
import tempfile

from torch.distributed.flight_recorder.components.loader import read_dir, read_dump
from torch.testing._internal.common_utils import run_tests, TestCase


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

    def test_read_dir_skips_unreadable_and_preserves_direct_errors(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            for name, data in (
                ("dump1", b""),
                ("dump2", b"not a pickle"),
                ("dump3", pickle.dumps({"entries": []})[:-2]),
            ):
                with open(os.path.join(trace_dir, name), "wb") as out:
                    out.write(data)
            with self.assertRaisesRegex(EOFError, "Ran out of input"):
                read_dump("dump", os.path.join(trace_dir, "dump1"))
            skipped = []
            with self.assertLogs("Flight Recorder", level="WARNING") as logs:
                details, version = read_dir(self._ns(trace_dir, "dump"), skipped)
            self.assertEqual(set(details), {"dump0"})
            self.assertEqual(
                sorted(os.path.basename(f) for f in skipped),
                ["dump1", "dump2", "dump3"],
            )
            self.assertEqual((details["dump0"]["rank"], version), (0, "2.8"))
            joined = "\n".join(logs.output)
            for token in ("dump1: EOFError", "dump2", "dump3: UnpicklingError"):
                self.assertIn(token, joined)
        with tempfile.TemporaryDirectory() as empty_dir:
            open(os.path.join(empty_dir, "dump0"), "wb").close()
            empty_skipped = []
            with self.assertLogs("Flight Recorder", level="WARNING"):
                with self.assertRaisesRegex(
                    AssertionError, r"no files loaded.*skipped 1 unreadable"
                ):
                    read_dir(self._ns(empty_dir, "dump"), empty_skipped)
            self.assertEqual([os.path.basename(f) for f in empty_skipped], ["dump0"])

    _RESTARTS = [
        ("rank_0", "2.8"),
        ("rank_1", "2.8"),
        ("rank_2", "2.8"),
        ("restart1.rank_0", "2.8"),
        ("restart2.rank_0", "2.9"),
        ("restart2.rank_1", "2.9"),
    ]

    def _ns(self, trace_dir, prefix="rank_", restart=None):
        return argparse.Namespace(trace_dir=trace_dir, prefix=prefix, restart=restart)

    def _write_restarts(self, trace_dir, names=_RESTARTS):
        for name, version in names:
            with open(os.path.join(trace_dir, name), "wb") as output:
                pickle.dump(
                    {"entries": [], "version": version, "pg_config": {}}, output
                )

    def test_read_dir_restart_selection(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_restarts(d)
            for restart, files, ranks, ver in (
                (None, ["rank_0", "rank_1", "rank_2"], [0, 1, 2], "2.8"),
                (1, ["restart1.rank_0"], [0], "2.8"),
                (2, ["restart2.rank_0", "restart2.rank_1"], [0, 1], "2.9"),
            ):
                for prefix in ("rank_", None):
                    with self.subTest(restart=restart, prefix=prefix):
                        details, got_ver = read_dir(self._ns(d, prefix, restart))
                        self.assertEqual((sorted(details), got_ver), (files, ver))
                        self.assertEqual(
                            sorted(v["rank"] for v in details.values()), ranks
                        )
            with self.assertRaisesRegex(AssertionError, "no dumps of restart 3"):
                read_dir(self._ns(d, "rank_", restart=3))
            details, ver = read_dir(self._ns(d, "restart1.rank_"))
            self.assertEqual((sorted(details), ver), (["restart1.rank_0"], "2.8"))
            open(os.path.join(d, "rank_0"), "wb").close()
            skipped = []
            details, _ = read_dir(self._ns(d, "rank_", restart=1), skipped)
            self.assertEqual((sorted(details), skipped), (["restart1.rank_0"], []))

    def test_read_dir_prefers_latest_tie(self):
        for prefix in ("rank_", ""):
            with tempfile.TemporaryDirectory() as d:
                pairs = [
                    (f"{prefix}0", "2.8"),
                    (f"{prefix}1", "2.8"),
                    (f"restart1.{prefix}0", "2.9"),
                    (f"restart1.{prefix}1", "2.9"),
                ]
                self._write_restarts(d, pairs)
                for arg_prefix in (prefix, None):
                    with self.subTest(prefix=prefix, arg_prefix=arg_prefix):
                        details, ver = read_dir(self._ns(d, arg_prefix))
                        self.assertEqual(
                            (sorted(details), ver),
                            ([f"restart1.{prefix}0", f"restart1.{prefix}1"], "2.9"),
                        )
                        details0, _ = read_dir(self._ns(d, arg_prefix, restart=0))
                        self.assertEqual(sorted(details0), [f"{prefix}0", f"{prefix}1"])

    def test_read_dir_filename_matching(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_restarts(
                d, [("rank_0", "2.8"), ("rank_1", "2.8"), (".rank_0", "2.8")]
            )
            for name in (".rank_1.0.tmp", "rank_1.tmp", "rank_notes"):
                with open(os.path.join(d, name), "wb") as out:
                    out.write(b"partial")
            for prefix in ("rank_", None):
                skipped = []
                details, _ = read_dir(self._ns(d, prefix), skipped)
                self.assertEqual((sorted(details), skipped), (["rank_0", "rank_1"], []))
        with tempfile.TemporaryDirectory() as d:
            self._write_restarts(d, [("host0_rank_0", "2.8"), ("host1_rank_1", "2.8")])
            details, _ = read_dir(self._ns(d, "rank_"))
            self.assertEqual(sorted(v["rank"] for v in details.values()), [0, 1])
        with tempfile.TemporaryDirectory() as d:
            self._write_restarts(
                d,
                [
                    ("fr.rank_0", "2.8"),
                    ("fr.rank_1", "2.8"),
                    ("restart1.fr.rank_0", "2.9"),
                ],
            )
            details, ver = read_dir(self._ns(d, None))
            self.assertEqual(
                (sorted(details), ver), (["fr.rank_0", "fr.rank_1"], "2.8")
            )
            details1, ver1 = read_dir(self._ns(d, None, restart=1))
            self.assertEqual((sorted(details1), ver1), (["restart1.fr.rank_0"], "2.9"))


if __name__ == "__main__":
    run_tests()
