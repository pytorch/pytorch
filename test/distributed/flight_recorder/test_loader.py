# Owner(s): ["oncall: distributed"]

import argparse
import gc
import os
import pickle
import tempfile

from torch.distributed.flight_recorder.components.loader import read_dir
from torch.testing._internal.common_utils import run_tests, TestCase


class FlightRecorderLoaderTest(TestCase):
    def setUp(self):
        super().setUp()
        restore_gc = gc.enable if gc.isenabled() else gc.disable
        self.addCleanup(restore_gc)

    def _write_dump(self, trace_dir, name="dump0"):
        path = os.path.join(trace_dir, name)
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

    def test_read_dir_skips_unreadable_and_temp_files(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir)
            open(os.path.join(trace_dir, "dump1"), "wb").close()
            with open(os.path.join(trace_dir, "dump2"), "wb") as out:
                out.write(b"not a pickle")
            with open(os.path.join(trace_dir, "dump3"), "wb") as out:
                out.write(b"INFO: not a pickle\n")
            for ignored in (
                ".dump0.123.0.tmp",
                ".dump4",
                ".other4",
                "dump1.tmp",
                "dump_notes",
            ):
                open(os.path.join(trace_dir, ignored), "wb").close()

            for prefix in ("dump", None):
                with self.subTest(prefix=prefix):
                    skipped = []
                    details, ver = read_dir(
                        argparse.Namespace(trace_dir=trace_dir, prefix=prefix),
                        skipped_files=skipped,
                    )
                    self.assertEqual((sorted(details), ver), (["dump0"], "2.8"))
                    self.assertEqual(skipped, ["dump1", "dump2", "dump3"])

        with tempfile.TemporaryDirectory() as trace_dir:
            open(os.path.join(trace_dir, "dump0"), "wb").close()
            skipped = []
            with self.assertRaisesRegex(AssertionError, "no files loaded"):
                read_dir(
                    argparse.Namespace(trace_dir=trace_dir, prefix="dump"),
                    skipped_files=skipped,
                )
            self.assertEqual(skipped, ["dump0"])

    def test_read_dir_accepts_text_before_prefix(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            for name in ("host0_rank_0", "host1_rank_1"):
                self._write_dump(trace_dir, name=name)
            details, ver = read_dir(
                argparse.Namespace(trace_dir=trace_dir, prefix="rank_")
            )
            self.assertEqual(
                (sorted(details), ver), (["host0_rank_0", "host1_rank_1"], "2.8")
            )
            self.assertEqual(sorted(v["rank"] for v in details.values()), [0, 1])

    def test_read_dir_allows_explicit_dot_prefix(self):
        with tempfile.TemporaryDirectory() as trace_dir:
            self._write_dump(trace_dir, name=".dump0")
            for ignored in (".dump0.123.0.tmp", ".other0"):
                open(os.path.join(trace_dir, ignored), "wb").close()
            skipped = []
            details, ver = read_dir(
                argparse.Namespace(trace_dir=trace_dir, prefix=".dump"),
                skipped_files=skipped,
            )
            self.assertEqual((sorted(details), ver), ([".dump0"], "2.8"))
            self.assertEqual(skipped, [])


if __name__ == "__main__":
    run_tests()
