import functools
import io
import json
import operator
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from torch._inductor import autotune_process
from torch._inductor.autotune_process import TuningProcess
from torch._inductor.compile_worker import utils
from torch._inductor.utils import python_subprocess_env
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class TestAutotuneProcessIPC(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def create_process(self):
        process = TuningProcess(None)
        self.addCleanup(process.kill)
        return process

    def assert_reaped(self, process):
        if sys.platform != "win32":
            process.process.wait(timeout=10)
        self.assertIsNotNone(process.process.poll())
        self.assertFalse(process.running)
        self.assertTrue(process.read_pipe.closed)
        self.assertTrue(process.write_pipe.closed)
        if process._read_thread is not None:
            self.assertFalse(process._read_thread.is_alive())

    def test_binary_roundtrip_and_queued_replies(self):
        process = self.create_process()
        payload = bytes(range(256)) * 16384 + b"\r\n\x1a\x00\xff"
        process.put(functools.partial(operator.add, payload, b""))
        reply = process.get()
        self.assertIsInstance(reply, bytes)
        self.assertTrue(reply == payload)
        for value in (b"first\r\n\x1a", b"second\x00\xff"):
            process.put(functools.partial(operator.add, value, b""))
        self.assertEqual(process.get(), b"first\r\n\x1a")
        self.assertEqual(process.get(), b"second\x00\xff")
        process.shutdown()
        self.assert_reaped(process)

    def test_independent_overlapping_callers(self):
        barrier = threading.Barrier(3)

        def caller(index):
            barrier.wait(timeout=30)
            process = TuningProcess(None)
            try:
                process.put(os.getpid)
                actual_pid = process.get()
                if sys.platform == "win32":
                    self.assertEqual(actual_pid, process.process.pid)
                payload = bytes([index]) * 131072 + b"\r\n\x1a"
                for _ in range(3):
                    process.put(functools.partial(operator.add, payload, b""))
                    self.assertTrue(process.get() == payload)
                process.shutdown()
                self.assert_reaped(process)
                return actual_pid
            finally:
                process.kill()

        with ThreadPoolExecutor(max_workers=3) as executor:
            worker_pids = list(executor.map(caller, range(3)))
        self.assertEqual(len(set(worker_pids)), 3)

    def test_timeout_reaps_worker_and_restarts(self):
        process = self.create_process()
        process.put(os.getpid)
        actual_pid = process.get()
        if sys.platform == "win32":
            self.assertEqual(actual_pid, process.process.pid)
        previous = process.process
        process.put(functools.partial(time.sleep, 30))
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            process.get(timeout=0.2)
        self.assertLess(time.monotonic() - started, 10)
        self.assert_reaped(process)
        self.assertIsNotNone(previous.returncode)
        process.put(os.getpid)
        self.assertNotEqual(process.get(), actual_pid)
        process.shutdown()
        self.assert_reaped(process)

    def test_crash_eof_reaps_worker_and_restarts(self):
        process = self.create_process()
        process.put(os.getpid)
        actual_pid = process.get()
        previous = process.process
        process.put(functools.partial(os._exit, 17))
        with self.assertRaises(EOFError):
            process.get()
        self.assert_reaped(process)
        self.assertEqual(previous.returncode, 17)
        process.put(os.getpid)
        self.assertNotEqual(process.get(), actual_pid)

    def test_job_exception_keeps_worker_usable(self):
        process = self.create_process()
        process.put(functools.partial(int, "not an integer"))
        with self.assertRaises(ValueError):
            process.get()
        self.assertTrue(process.alive())
        process.put(functools.partial(operator.add, 19, 23))
        self.assertEqual(process.get(), 42)

    def test_natural_exit_and_idempotent_cleanup(self):
        process = self.create_process()
        process.put(os.getpid)
        self.assertIsInstance(process.get(), int)
        process.shutdown(wait=False)
        process.wait()
        self.assert_reaped(process)
        self.assertEqual(process.process.returncode, 0)
        process.close()
        process.kill()
        process.shutdown()

    def test_launch_failure_closes_all_descriptors(self):
        descriptors = []
        original_pipe = os.pipe

        def create_pipe():
            pair = original_pipe()
            descriptors.extend(pair)
            return pair

        with (
            mock.patch.object(autotune_process.os, "pipe", side_effect=create_pipe),
            mock.patch.object(
                autotune_process.subprocess,
                "Popen",
                side_effect=OSError("injected launch failure"),
            ),
            self.assertRaisesRegex(OSError, "injected launch failure"),
        ):
            TuningProcess(None)
        self.assertEqual(len(descriptors), 4)
        for descriptor in descriptors:
            with self.assertRaises(OSError):
                os.fstat(descriptor)


@unittest.skipUnless(sys.platform == "win32", "Windows handle transport")
@instantiate_parametrized_tests
class TestWindowsAutotuneProcessIPC(TestCase):
    hw_classification = HardwareClassification.GENERIC
    create_process = TestAutotuneProcessIPC.create_process
    assert_reaped = TestAutotuneProcessIPC.assert_reaped

    @parametrize("timeout", [-1.0, 0.0, 60.0, 90.0])
    def test_startup_timeout_configuration(self, timeout):
        with autotune_process.config.patch(
            max_autotune_subproc_result_timeout_seconds=timeout
        ):
            self.assertEqual(TuningProcess._startup_timeout(), max(60.0, timeout))

    @parametrize("timeout", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_startup_timeout_rejected(self, timeout):
        with (
            autotune_process.config.patch(
                max_autotune_subproc_result_timeout_seconds=timeout
            ),
            self.assertRaisesRegex(ValueError, "must be finite"),
        ):
            TuningProcess._startup_timeout()

    @parametrize("failure", ["kill", "wait"])
    def test_direct_close_failure_is_retryable(self, failure):
        process = self.create_process()
        try:
            with tempfile.TemporaryDirectory() as directory:
                marker = Path(directory) / "busy"
                process.put(
                    functools.partial(
                        exec,
                        f"import time; open({str(marker)!r}, 'w').close(); time.sleep(120)",
                    )
                )
                deadline = time.monotonic() + 10
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(marker.exists())
                if failure == "kill":
                    patches = (
                        mock.patch.object(
                            process.process,
                            "kill",
                            side_effect=OSError("injected kill failure"),
                        ),
                        mock.patch.object(process.process, "wait", wraps=process.process.wait),
                    )
                else:
                    patches = (
                        mock.patch.object(process.process, "kill"),
                        mock.patch.object(
                            process.process,
                            "wait",
                            side_effect=subprocess.TimeoutExpired("injected wait failure", 5),
                        ),
                    )
                expected_error = OSError if failure == "kill" else subprocess.TimeoutExpired
                with patches[0], patches[1], self.assertRaisesRegex(expected_error, "injected"):
                    process.close()
                self.assertFalse(process.running)
                self.assertFalse(process.alive())
                self.assertIsNone(process.process.poll())
                self.assertTrue(process.write_pipe.closed)
                self.assertFalse(process._read_thread.is_alive())
                process.close()
                self.assert_reaped(process)
        finally:
            process.kill()
            self.assert_reaped(process)

    @parametrize("route", ["put", "pool"])
    def test_cleanup_failure_then_put_reaps_owned_worker(self, route):
        process = self.create_process()
        original_process = process.process
        pool = autotune_process.TuningProcessPool.__new__(
            autotune_process.TuningProcessPool
        )
        pool.process_queue = queue.Queue()
        pool.process_queue.put(process)
        choice = mock.Mock()
        choice.bmreq.benchmark = os.getpid
        try:
            with tempfile.TemporaryDirectory() as directory:
                marker = Path(directory) / "busy"
                process.put(
                    functools.partial(
                        exec,
                        f"import time; open({str(marker)!r}, 'w').close(); time.sleep(120)",
                    )
                )
                deadline = time.monotonic() + 10
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(marker.exists())
                with (
                    mock.patch.object(
                        original_process,
                        "kill",
                        side_effect=OSError("injected initial kill failure"),
                    ),
                    self.assertRaisesRegex(OSError, "injected initial kill failure"),
                ):
                    process.close()
                self.assertIsNone(original_process.poll())
                self.assertTrue(process.write_pipe.closed)
                self.assertFalse(process._read_thread.is_alive())
                if route == "pool":
                    with (
                        mock.patch.object(
                            original_process,
                            "kill",
                            side_effect=OSError("injected retry kill failure"),
                        ),
                        self.assertRaisesRegex(OSError, "injected retry kill failure"),
                    ):
                        pool.target(choice)
                    self.assertEqual(pool.process_queue.qsize(), 1)
                    reply = pool.target(choice)
                    self.assertEqual(pool.process_queue.qsize(), 1)
                else:
                    process.put(os.getpid)
                    reply = process.get(timeout=10)
                self.assertIsNotNone(original_process.poll())
                self.assertIsNot(process.process, original_process)
                self.assertEqual(reply, process.process.pid)
                process.shutdown()
                self.assertEqual(process.process.returncode, 0)
                self.assert_reaped(process)
        finally:
            print(
                json.dumps(
                    dict(
                        route=route,
                        pool_queue_entries=pool.process_queue.qsize(),
                        original_child_alive=original_process.poll() is None,
                    )
                ),
                flush=True,
            )
            process.kill()
            self.assert_reaped(process)

    def test_pipe_arguments_do_not_expose_inheritable_handles(self):
        read_fd, write_fd = os.pipe()
        try:
            originals = [os.get_inheritable(read_fd), os.get_inheritable(write_fd)]
            handles = []
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with utils._subprocess_pipe_fds((read_fd, write_fd)) as (handles, kwargs):
                    self.assertEqual(
                        [os.get_inheritable(read_fd), os.get_inheritable(write_fd)],
                        originals,
                    )
                    self.assertTrue(kwargs["close_fds"])
                    self.assertNotIn("startupinfo", kwargs)
                    self.assertNotIn("pass_fds", kwargs)
                    for handle in handles:
                        self.assertFalse(os.get_handle_inheritable(handle))
                    raise RuntimeError("injected")
            self.assertEqual(
                [os.get_inheritable(read_fd), os.get_inheritable(write_fd)], originals
            )
            for handle in handles:
                self.assertFalse(os.get_handle_inheritable(handle))
            os.set_inheritable(write_fd, True)
            with self.assertRaisesRegex(ValueError, "non-inheritable"):
                with utils._subprocess_pipe_fds((read_fd, write_fd)):
                    self.fail("inheritable source handles must not be accepted")
            self.assertTrue(os.get_inheritable(write_fd))
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_duplicate_open_failure_closes_created_handle(self):
        import _winapi
        import msvcrt

        read_fd, write_fd = os.pipe()
        duplicate_handle = _winapi.DuplicateHandle
        handles = []

        def duplicate(*args):
            handle = duplicate_handle(*args)
            handles.append(handle)
            return handle

        try:
            with (
                mock.patch.object(_winapi, "DuplicateHandle", side_effect=duplicate),
                mock.patch.object(
                    msvcrt, "open_osfhandle", side_effect=OSError("injected open failure")
                ),
                self.assertRaisesRegex(OSError, "injected open failure"),
            ):
                utils._open_pipe_from_parent(
                    msvcrt.get_osfhandle(read_fd), "rb", _winapi.GetCurrentProcess()
                )
            with self.assertRaises(OSError):
                os.get_handle_inheritable(handles[0])
            self.assertFalse(os.get_inheritable(read_fd))
            self.assertFalse(os.get_inheritable(write_fd))
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_reader_start_failure_reaps_launched_process(self):
        processes = []
        original_popen = subprocess.Popen
        original_start = threading.Thread.start
        process = TuningProcess.__new__(TuningProcess)

        def launch(*args, **kwargs):
            process = original_popen(*args, **kwargs)
            processes.append(process)
            return process

        def start_thread(thread):
            if thread.name == "InductorAutotune":
                raise RuntimeError("injected reader failure")
            return original_start(thread)

        with (
            mock.patch.object(autotune_process.subprocess, "Popen", side_effect=launch),
            mock.patch.object(
                threading.Thread,
                "start",
                autospec=True,
                side_effect=start_thread,
            ),
            self.assertRaisesRegex(RuntimeError, "injected reader failure"),
        ):
            process.__init__(None)
        self.assertEqual(len(processes), 1)
        self.assertIsNotNone(processes[0].returncode)
        self.assert_reaped(process)

    def test_child_pipe_setup_failure_is_not_clean_exit(self):
        original_popen = subprocess.Popen
        process = TuningProcess.__new__(TuningProcess)

        def launch(command, **kwargs):
            command = [
                "--read-fd=0" if argument.startswith("--read-fd=") else argument
                for argument in command
            ]
            return original_popen(command, **kwargs)

        with (
            mock.patch.object(autotune_process.subprocess, "Popen", side_effect=launch),
            self.assertRaisesRegex(RuntimeError, "exited during setup"),
        ):
            process.__init__(None)
        self.assert_reaped(process)
        self.assertNotEqual(process.process.returncode, 0)

    def test_read_errors_are_not_eof(self):
        responses = queue.Queue()
        TuningProcess._read_responses(io.BytesIO(b"invalid pickle"), responses)
        response, error = responses.get_nowait()
        self.assertIsNone(response)
        self.assertIsNotNone(error)
        self.assertNotIsInstance(error, EOFError)
        process = self.create_process()
        process._responses.put((None, OSError("injected invalid handle")))
        with self.assertRaisesRegex(OSError, "injected invalid handle"):
            process.get()
        self.assert_reaped(process)

    def test_parent_inspection_errors_propagate(self):
        import _winapi

        with (
            mock.patch.object(
                _winapi, "OpenProcess", side_effect=PermissionError("injected access failure")
            ),
            mock.patch.object(os, "_exit") as exit_process,
            self.assertRaisesRegex(PermissionError, "injected access failure"),
        ):
            utils._open_parent_process(os.getpid())
        exit_process.assert_not_called()
        with (
            mock.patch.object(utils, "_parent_handle", 123),
            mock.patch.object(
                _winapi,
                "WaitForSingleObject",
                side_effect=OSError("injected invalid parent handle"),
            ),
            self.assertRaisesRegex(OSError, "injected invalid parent handle"),
        ):
            utils.has_parent_changed()


    def test_timeout_with_delayed_eof_is_bounded(self):
        import _winapi

        held_handles = []
        original_popen = subprocess.Popen

        def launch(command, **kwargs):
            current_process = _winapi.GetCurrentProcess()
            writer = int(
                next(argument.split("=", 1)[1] for argument in command if argument.startswith("--write-fd="))
            )
            held_handles.append(
                _winapi.DuplicateHandle(
                    current_process,
                    writer,
                    current_process,
                    0,
                    False,
                    _winapi.DUPLICATE_SAME_ACCESS,
                )
            )
            return original_popen(command, **kwargs)

        try:
            with mock.patch.object(autotune_process.subprocess, "Popen", side_effect=launch):
                process = self.create_process()
            process.put(os.getpid)
            self.assertEqual(process.get(), process.process.pid)
            process.put(functools.partial(time.sleep, 30))
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                process.get(timeout=0.2)
            self.assertLess(time.monotonic() - started, 10)
            self.assert_reaped(process)
            self.assertFalse(os.get_handle_inheritable(held_handles[0]))
        finally:
            for handle in held_handles:
                _winapi.CloseHandle(handle)

    def test_busy_worker_exits_when_parent_exits(self):
        import _winapi

        script = """
import functools, json, os, sys, time
from torch._inductor.autotune_process import TuningProcess
process = TuningProcess(None)
process.put(os.getpid)
worker_pid = process.get()
process.put(functools.partial(time.sleep, 120))
print(json.dumps(dict(worker_pid=worker_pid, popen_pid=process.process.pid)), flush=True)
sys.stdin.readline()
os._exit(0)
"""
        parent = subprocess.Popen(
            [sys.executable, "-c", script],
            env=python_subprocess_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        lines = queue.Queue()
        reader = threading.Thread(
            target=lambda: lines.put(parent.stdout.readline()), daemon=True
        )
        reader.start()
        handle = None
        try:
            record = json.loads(lines.get(timeout=120))
            self.assertEqual(record["worker_pid"], record["popen_pid"])
            handle = _winapi.OpenProcess(0x00100000, False, record["worker_pid"])
            parent.communicate(input="exit\n", timeout=30)
            self.assertEqual(parent.returncode, 0)
            self.assertEqual(
                _winapi.WaitForSingleObject(handle, 10000), _winapi.WAIT_OBJECT_0
            )
        finally:
            if parent.poll() is None:
                parent.kill()
            parent.wait()
            if handle is not None:
                _winapi.CloseHandle(handle)
            parent.stdout.close()
            parent.stdin.close()
            reader.join(timeout=10)


    def test_reader_cancel_error_releases_resources(self):
        import _winapi

        held_handles = []
        original_popen = subprocess.Popen
        original_recv = TuningProcess.recv
        reader_waiting = threading.Event()
        reads = 0

        def launch(command, **kwargs):
            current = _winapi.GetCurrentProcess()
            writer = int(
                next(argument.split("=", 1)[1] for argument in command if argument.startswith("--write-fd="))
            )
            held_handles.append(
                _winapi.DuplicateHandle(
                    current, writer, current, 0, False, _winapi.DUPLICATE_SAME_ACCESS
                )
            )
            return original_popen(command, **kwargs)

        def recv(pipe):
            nonlocal reads
            reads += 1
            if reads == 3:
                reader_waiting.set()
            return original_recv(pipe)

        process = None
        try:
            with mock.patch.object(subprocess, "Popen", side_effect=launch):
                with mock.patch.object(TuningProcess, "recv", side_effect=recv):
                    process = self.create_process()
                    process.put(os.getpid)
                    self.assertEqual(process.get(timeout=90), process.process.pid)
                    self.assertTrue(reader_waiting.wait(timeout=5))
                    with mock.patch.object(
                        TuningProcess,
                        "_stop_reader",
                        side_effect=OSError("injected CancelSynchronousIo failure"),
                    ):
                        with self.assertRaisesRegex(OSError, "injected"):
                            process.close()
                    self.assertFalse(process.running)
                    self.assertIsNotNone(process.process.returncode)
                    self.assertTrue(process.write_pipe.closed)
                    self.assertTrue(process._read_thread.is_alive())
                    self.assertFalse(process.read_pipe.closed)
                    started = time.monotonic()
                    process.close()
                    self.assertLess(time.monotonic() - started, 10)
                    self.assert_reaped(process)
        finally:
            for handle in held_handles:
                _winapi.CloseHandle(handle)
            if process is not None:
                process.kill()
                process._read_thread.join(timeout=5)
                self.assert_reaped(process)


if __name__ == "__main__":
    run_tests()
