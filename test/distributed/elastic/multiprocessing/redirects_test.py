#!/usr/bin/env python3
# Owner(s): ["oncall: r2p"]

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import contextlib
import ctypes
import errno
import io
import logging
import os
import sys
import tempfile
import unittest
from unittest import mock

from torch.distributed.elastic.multiprocessing.redirects import (
    redirect,
    redirect_stderr,
    redirect_stdout,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    run_tests,
    TestCase,
)


if IS_LINUX:
    libc = ctypes.CDLL("libc.so.6")
    c_stderr = ctypes.c_void_p.in_dll(libc, "stderr")


@unittest.skipUnless(IS_LINUX, "Requires Linux libc streams")
@instantiate_parametrized_tests
class RedirectsTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.test_dir = self.enterContext(tempfile.TemporaryDirectory())

        # Restore stdout and stderr before deleting the logs so failures stay visible.
        for std_fd in (1, 2):
            saved_fd = os.dup(std_fd)
            was_inheritable = os.get_inheritable(std_fd)
            self.addCleanup(os.close, saved_fd)
            self.addCleanup(os.dup2, saved_fd, std_fd, inheritable=was_inheritable)

    def _assert_log_contents(self, log_path, expected):
        with open(log_path, encoding="utf-8") as log_file:
            self.assertEqual(log_file.read(), expected)

    def test_redirect_invalid_std(self):
        with self.assertRaises(ValueError):
            with redirect("stdfoo", os.path.join(self.test_dir, "stdfoo.log")):
                pass

    @parametrize("file_backed", [True, False])
    def test_redirect_wrapped_stdout(self, file_backed):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with (
            tempfile.TemporaryFile("w+") if file_backed else io.StringIO() as capture,
            contextlib.redirect_stdout(capture),
        ):
            original_stdout_stat = os.fstat(1)
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                with redirect_stdout(stdout_log):
                    capture.write("capture only\n")
                    os.write(1, b"native\n")
                    # Leave text buffered when the worker fails.
                    print("python", end="")
                    raise RuntimeError("worker failed")
            self.assertIs(sys.stdout, capture)
            self.assertTrue(os.path.samestat(original_stdout_stat, os.fstat(1)))
            print("restored")
            capture.seek(0)
            self.assertEqual(capture.read(), "capture only\nrestored\n")

        self._assert_log_contents(stdout_log, "native\npython")

    def test_redirect_open_failure_leaves_stdout_closed(self):
        missing_log = os.path.join(self.test_dir, "missing", "stdout.log")
        with contextlib.redirect_stdout(io.StringIO()):
            os.close(1)
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                with redirect_stdout(missing_log):
                    pass
            self._assert_fd_closed(1)

    def test_redirect_interrupted_during_setup(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        original_stdout_stat = os.fstat(1)
        with (
            open(stdout_log, "w+b") as log_file,
            mock.patch("builtins.open") as open_log,
        ):
            open_log.return_value.__enter__.return_value = log_file
            open_log.return_value.__exit__.side_effect = KeyboardInterrupt("Ctrl-C")
            with self.assertRaisesRegex(KeyboardInterrupt, "Ctrl-C"):
                with redirect_stdout(stdout_log):
                    self.fail("Redirect setup should have been interrupted")
        self.assertTrue(os.path.samestat(original_stdout_stat, os.fstat(1)))

    @parametrize("use_std_fd", [True, False])
    def test_redirect_failed_flush(self, use_std_fd):
        outer_log = os.path.join(self.test_dir, "outer.log")
        with (
            redirect_stdout(outer_log),
            os.fdopen(1, "w", closefd=False) if use_std_fd else io.StringIO() as stdout,
            contextlib.redirect_stdout(stdout),
        ):
            with self.assertRaises(OSError) as error:
                with redirect_stdout("/dev/full"):
                    inner_stdout = sys.stdout
                    print("inner only", end="")
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            # A later flush must not send the failed write to the outer log.
            inner_stdout.write("after\n")
            inner_stdout.flush()

        self._assert_log_contents(outer_log, "after\n")

    def test_redirect_preserves_standard_stream(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with (
            os.fdopen(1, "w", closefd=False) as stdout,
            contextlib.redirect_stdout(stdout),
        ):
            with redirect_stdout(stdout_log):
                self.assertIs(sys.stdout, stdout)
                print("buffered", end="")
            self.assertIs(sys.stdout, stdout)

        self._assert_log_contents(stdout_log, "buffered")

    def test_redirect_missing_python_stream(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with contextlib.redirect_stdout(None):
            with redirect_stdout(stdout_log):
                print("temporary")
            self.assertIsNone(sys.stdout)

        self._assert_log_contents(stdout_log, "temporary\n")

    def test_redirect_restores_non_inheritable_stdout(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        os.set_inheritable(1, False)
        with redirect_stdout(stdout_log):
            self.assertTrue(os.get_inheritable(1))
        self.assertFalse(os.get_inheritable(1))

    def test_redirect_capture_encoding(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with contextlib.redirect_stdout(io.StringIO()), redirect_stdout(stdout_log):
            print("é\udcff")
        self._assert_log_contents(stdout_log, "é?\n")

    def _assert_fd_closed(self, fd):
        with self.assertRaises(OSError) as error:
            os.fstat(fd)
        self.assertEqual(error.exception.errno, errno.EBADF)

    def _assert_stderr_is_devnull(self):
        self.assertTrue(os.path.samestat(os.fstat(2), os.stat(os.devnull)))
        self.assertFalse(os.get_inheritable(2))

    @parametrize("close_stdout", [False, True])
    def test_redirect_closed_stderr(self, close_stdout):
        stderr_log = os.path.join(self.test_dir, "stderr.log")
        with contextlib.redirect_stderr(io.StringIO()) as capture:
            os.close(2)
            if close_stdout:
                # The next file we open can take fd 1 instead of fd 2.
                os.close(1)

            with redirect_stderr(stderr_log):
                if close_stdout:
                    self._assert_fd_closed(1)
                handler = logging.StreamHandler()
                self.addCleanup(handler.close)
                retained_stderr_fd = sys.stderr.fileno()
                print("python", file=sys.stderr)
                os.system("echo child >&2")
            self.assertIs(sys.stderr, capture)
            if close_stdout:
                self._assert_fd_closed(1)

            with tempfile.TemporaryFile() as unrelated_file:
                handler.handle(logging.makeLogRecord({"msg": "after"}))
                os.write(retained_stderr_fd, b"after\n")
                self.assertEqual(os.fstat(unrelated_file.fileno()).st_size, 0)
            self._assert_stderr_is_devnull()

        with open(stderr_log) as log_file:
            self.assertCountEqual(log_file.readlines(), ["python\n", "child\n"])

    def test_nested_redirect_with_closed_stderr(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        stderr_log = os.path.join(self.test_dir, "stderr.log")
        os.close(2)
        with redirect_stdout(stdout_log):
            self._assert_fd_closed(2)
            with redirect_stderr(stderr_log):
                os.write(2, b"stderr\n")

        self._assert_stderr_is_devnull()
        self._assert_log_contents(stderr_log, "stderr\n")

    def test_redirect_worker_closes_stderr(self):
        stderr_log = os.path.join(self.test_dir, "stderr.log")
        os.close(2)
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            with redirect_stderr(stderr_log):
                os.close(2)
                raise RuntimeError("worker failed")
        self._assert_stderr_is_devnull()

    def test_redirect_retained_stderr_handler(self):
        outer_log = os.path.join(self.test_dir, "outer.log")
        inner_log = os.path.join(self.test_dir, "inner.log")
        with redirect_stderr(outer_log), contextlib.redirect_stderr(io.StringIO()):
            with redirect_stderr(inner_log):
                handler = logging.StreamHandler()
                self.addCleanup(handler.close)
                handler.handle(logging.makeLogRecord({"msg": "inside"}))
            self.assertFalse(handler.stream.closed)
            self.assertEqual(handler.stream.fileno(), 2)
            handler.handle(logging.makeLogRecord({"msg": "after"}))

        self._assert_log_contents(inner_log, "inside\n")
        self._assert_log_contents(outer_log, "after\n")

    def test_redirect_stdout(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")

        # printing to stdout before redirect should go to console not stdout.log
        print("foo first from python")
        libc.printf(b"foo first from c\n")
        os.system("echo foo first from cmd")

        with redirect_stdout(stdout_log):
            print("foo from python")
            libc.printf(b"foo from c\n")
            os.system("echo foo from cmd")

        # make sure stdout is restored
        print("foo again from python")
        libc.printf(b"foo again from c\n")
        os.system("echo foo again from cmd")

        with open(stdout_log) as f:
            # since we print from python, c, cmd -> the stream is not ordered
            # do a set comparison
            lines = set(f.readlines())
            self.assertEqual(
                {"foo from python\n", "foo from c\n", "foo from cmd\n"}, lines
            )

    def test_redirect_stderr(self):
        stderr_log = os.path.join(self.test_dir, "stderr.log")

        print("bar first from python", file=sys.stderr)
        libc.fprintf(c_stderr, b"bar first from c\n")
        os.system("echo bar first from cmd 1>&2")

        with redirect_stderr(stderr_log):
            print("bar from python", file=sys.stderr)
            libc.fprintf(c_stderr, b"bar from c\n")
            os.system("echo bar from cmd 1>&2")

        print("bar again from python", file=sys.stderr)
        libc.fprintf(c_stderr, b"bar again from c\n")
        os.system("echo bar again from cmd 1>&2")

        with open(stderr_log) as f:
            lines = set(f.readlines())
            self.assertEqual(
                {"bar from python\n", "bar from c\n", "bar from cmd\n"}, lines
            )

    def test_redirect_both(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        stderr_log = os.path.join(self.test_dir, "stderr.log")

        print("first stdout from python")
        libc.printf(b"first stdout from c\n")

        print("first stderr from python", file=sys.stderr)
        libc.fprintf(c_stderr, b"first stderr from c\n")

        with redirect_stdout(stdout_log), redirect_stderr(stderr_log):
            print("redir stdout from python")
            print("redir stderr from python", file=sys.stderr)
            libc.printf(b"redir stdout from c\n")
            libc.fprintf(c_stderr, b"redir stderr from c\n")

        print("again stdout from python")
        libc.fprintf(c_stderr, b"again stderr from c\n")

        with open(stdout_log) as f:
            lines = set(f.readlines())
            self.assertEqual(
                {"redir stdout from python\n", "redir stdout from c\n"}, lines
            )

        with open(stderr_log) as f:
            lines = set(f.readlines())
            self.assertEqual(
                {"redir stderr from python\n", "redir stderr from c\n"}, lines
            )

    def _redirect_large_buffer(self, print_fn, num_lines=500_000):
        stdout_log = os.path.join(self.test_dir, "stdout.log")

        with redirect_stdout(stdout_log):
            for i in range(num_lines):
                print_fn(i)

        with open(stdout_log) as fp:
            actual = {int(line.split(":")[1]) for line in fp}
            expected = set(range(num_lines))
            self.assertSetEqual(expected, actual)

    def test_redirect_large_buffer_py(self):
        def py_print(i):
            print(f"py:{i}")

        self._redirect_large_buffer(py_print)

    def test_redirect_large_buffer_c(self):
        def c_print(i):
            libc.printf(bytes(f"c:{i}\n", "utf-8"))

        self._redirect_large_buffer(c_print)


if __name__ == "__main__":
    run_tests()
