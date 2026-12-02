# Owner(s): ["module: inductor"]

import functools
import operator
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from torch._inductor import autotune_process
from torch._inductor.autotune_process import TuningProcess
from torch._inductor.utils import python_subprocess_env
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


@unittest.skipUnless(sys.platform == "win32", "Windows pipe lifecycle regression")
class TestAutotuneProcessWindows(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def create_process(self):
        process = TuningProcess(None)
        self.addCleanup(process.kill)
        return process

    def assert_reaped(self, process, reader):
        self.assertIsNotNone(process.process.poll())
        self.assertFalse(process.running)
        self.assertTrue(process.read_pipe.closed)
        self.assertTrue(process.write_pipe.closed)
        self.assertFalse(reader.is_alive())

    def test_binary_roundtrip_and_shutdown(self):
        process = self.create_process()
        reader = process._read_thread
        payload = bytes(range(256)) * 16384 + b"\r\n\x1a\x00\xff"
        process.put(functools.partial(operator.add, payload, b""))
        reply = process.get()
        self.assertIsInstance(reply, bytes)
        self.assertTrue(reply == payload)
        for value in (b"first\r\n\x1a", b"second\x00\xff"):
            process.put(functools.partial(operator.add, value, b""))
        for value in (b"first\r\n\x1a", b"second\x00\xff"):
            self.assertEqual(process.get(), value)
        process.shutdown()
        self.assertEqual(process.process.returncode, 0)
        self.assert_reaped(process, reader)

    def test_timeout_with_delayed_pipe_eof(self):
        held_writers = []
        original_pipe_fds = autotune_process._subprocess_pipe_fds

        def pipe_fds_with_extra_writer(fds):
            held_writers.append(os.dup(fds[1]))
            return original_pipe_fds(fds)

        try:
            with mock.patch.object(
                autotune_process,
                "_subprocess_pipe_fds",
                side_effect=pipe_fds_with_extra_writer,
            ):
                process = self.create_process()
            reader = process._read_thread
            self.assertEqual(len(held_writers), 1)
            process.put(os.getpid)
            self.assertEqual(process.get(), process.process.pid)
            process.put(functools.partial(time.sleep, 30))
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                process.get(timeout=0.2)
            self.assertLess(time.monotonic() - started, 10)
            self.assert_reaped(process, reader)
        finally:
            for writer in held_writers:
                os.close(writer)

    def test_busy_worker_exits_after_parent(self):
        import _winapi

        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "busy"
            job = (
                "import os, time; from pathlib import Path; "
                f"marker = Path({str(marker)!r}); temporary = marker.with_suffix('.tmp'); "
                "temporary.write_text(str(os.getpid()), encoding='ascii'); "
                "temporary.replace(marker); time.sleep(120)"
            )
            script = f"""
import functools
import os
import sys
from torch._inductor.autotune_process import TuningProcess

process = TuningProcess(None)
process.put(functools.partial(exec, {job!r}))
sys.stdin.readline()
os._exit(0)
"""
            parent = subprocess.Popen(
                [sys.executable, "-c", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                env=python_subprocess_env(),
            )
            worker_handle = None
            try:
                deadline = time.monotonic() + 120
                while not marker.exists():
                    self.assertIsNone(
                        parent.poll(), "parent exited before the busy job"
                    )
                    self.assertLess(
                        time.monotonic(), deadline, "worker startup timed out"
                    )
                    time.sleep(0.01)
                worker_pid = int(marker.read_text(encoding="ascii"))
                worker_handle = _winapi.OpenProcess(0x100001, False, worker_pid)
                self.assertEqual(_winapi.WaitForSingleObject(worker_handle, 0), 258)
                parent.stdin.close()
                self.assertEqual(parent.wait(timeout=10), 0)
                self.assertEqual(_winapi.WaitForSingleObject(worker_handle, 10000), 0)
            finally:
                parent.stdin.close()
                try:
                    parent.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    parent.kill()
                    parent.wait(timeout=10)
                if worker_handle is not None:
                    if _winapi.WaitForSingleObject(worker_handle, 0) == 258:
                        _winapi.TerminateProcess(worker_handle, 1)
                        _winapi.WaitForSingleObject(worker_handle, 10000)
                    _winapi.CloseHandle(worker_handle)


if __name__ == "__main__":
    run_tests()
