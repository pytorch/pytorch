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
import shutil
import sys
import tempfile
import unittest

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
        self.test_dir = tempfile.mkdtemp(prefix=f"{self.__class__.__name__}_")
        self.addCleanup(shutil.rmtree, self.test_dir)

        # Keep failure reports visible even if redirect() fails to restore
        # stdout or stderr. Cleanups run in reverse registration order.
        for fd in (1, 2):
            saved_fd = os.dup(fd)
            self.addCleanup(os.close, saved_fd)
            self.addCleanup(os.dup2, saved_fd, fd, inheritable=os.get_inheritable(fd))

    def test_redirect_invalid_std(self):
        with self.assertRaises(ValueError):
            with redirect("stdfoo", os.path.join(self.test_dir, "stdfoo.log")):
                pass

    @parametrize("capture_has_fd", [True, False])
    def test_redirect_wrapped_stdout(self, capture_has_fd):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        # A capture stream may have a different fd from stdout, or none at all.
        with (
            (
                tempfile.TemporaryFile(mode="w+") if capture_has_fd else io.StringIO()
            ) as capture,
            contextlib.redirect_stdout(capture),
        ):
            original_stdout_stat = os.fstat(1)
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                with redirect_stdout(stdout_log):
                    os.write(1, b"native\n")
                    # No newline: cleanup must flush buffered text on exception.
                    print("python", end="")
                    raise RuntimeError("worker failed")
            self.assertIs(sys.stdout, capture)
            self.assertTrue(os.path.samestat(original_stdout_stat, os.fstat(1)))
            print("restored")
            capture.seek(0)
            self.assertEqual(capture.read(), "restored\n")

        with open(stdout_log) as f:
            self.assertEqual(f.read(), "native\npython")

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

        with open(stdout_log) as f:
            self.assertEqual(f.read(), "buffered")

    def test_redirect_missing_python_stream(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with contextlib.redirect_stdout(None):
            with redirect_stdout(stdout_log):
                print("temporary")
            self.assertIsNone(sys.stdout)

        with open(stdout_log) as f:
            self.assertEqual(f.read(), "temporary\n")

    def test_redirect_restores_non_inheritable_stdout(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        was_inheritable = os.get_inheritable(1)
        try:
            os.set_inheritable(1, False)
            with redirect_stdout(stdout_log):
                self.assertTrue(os.get_inheritable(1))
            self.assertFalse(os.get_inheritable(1))
        finally:
            os.set_inheritable(1, was_inheritable)

    def test_redirect_capture_encoding(self):
        stdout_log = os.path.join(self.test_dir, "stdout.log")
        with contextlib.redirect_stdout(io.StringIO()), redirect_stdout(stdout_log):
            print("é\udcff")
        with open(stdout_log, encoding="utf-8") as f:
            self.assertEqual(f.read(), "é?\n")

    def _assert_fd_closed(self, fd):
        with self.assertRaises(OSError) as error:
            os.fstat(fd)
        self.assertEqual(error.exception.errno, errno.EBADF)

    @parametrize("close_stdout", [False, True])
    def test_redirect_closed_stderr(self, close_stdout):
        stderr_log = os.path.join(self.test_dir, "stderr.log")
        unrelated_log = os.path.join(self.test_dir, "unrelated.log")
        # With stdout closed too, open() can reuse fd 1 instead of fd 2.
        with contextlib.ExitStack() as stack:
            capture = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            closed_fds = (2, 1) if close_stdout else (2,)
            for fd in closed_fds:
                saved_fd = os.dup(fd)
                stack.callback(os.close, saved_fd)
                stack.callback(
                    os.dup2, saved_fd, fd, inheritable=os.get_inheritable(fd)
                )
            for fd in closed_fds:
                os.close(fd)

            with redirect_stderr(stderr_log):
                if close_stdout:
                    self._assert_fd_closed(1)
                handler = logging.StreamHandler()
                stack.callback(handler.close)
                retained_fd = sys.stderr.fileno()
                print("python", file=sys.stderr)
                os.system("echo child >&2")
            self.assertIs(sys.stderr, capture)
            if close_stdout:
                self._assert_fd_closed(1)

            # Neither a retained handler nor a cached fd may write to a new file.
            with open(unrelated_log, "w+b") as unrelated:
                handler.handle(logging.makeLogRecord({"msg": "after"}))
                os.write(retained_fd, b"after\n")
                self.assertEqual(os.fstat(unrelated.fileno()).st_size, 0)
            self.assertTrue(os.path.samestat(os.fstat(2), os.stat(os.devnull)))
            self.assertFalse(os.get_inheritable(2))

        with open(stderr_log) as f:
            self.assertCountEqual(f.readlines(), ["python\n", "child\n"])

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

        with open(inner_log) as f:
            self.assertEqual(f.read(), "inside\n")
        with open(outer_log) as f:
            self.assertEqual(f.read(), "after\n")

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
