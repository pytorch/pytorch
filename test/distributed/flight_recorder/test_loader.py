# Owner(s): ["oncall: distributed"]

import argparse
import gc
import os
import pickle
import tempfile
from unittest.mock import patch

from torch.distributed.flight_recorder.components.loader import read_dir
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


instantiate_parametrized_tests(FlightRecorderLoaderTest)


if __name__ == "__main__":
    run_tests()
