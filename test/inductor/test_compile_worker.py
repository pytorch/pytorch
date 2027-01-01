# Owner(s): ["module: inductor"]
import io
import json
import operator
import os
import select
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from concurrent.futures import Future, TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from threading import Event
from unittest.mock import patch

import torch
import torch._inductor.config as config
from torch._inductor.compile_worker import subproc_pool, watchdog
from torch._inductor.compile_worker.subproc_pool import (
    _recv_msg,
    _SubprocExceptionInfo,
    MsgHeader,
    raise_testexc,
    SubprocException,
    SubprocKind,
    SubprocMain,
    SubprocPickler,
    SubprocPool,
)
from torch._inductor.compile_worker.timer import Timer
from torch._inductor.test_case import TestCase
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_LINUX,
    parametrize,
    skipIfWindows,
    subtest,
)
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_TRITON
from torch.utils._triton import has_triton_package
from torch.utils.cpp_extension import CUDA_HOME


class TestCompileWorker(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def make_pool(self, size):
        return SubprocPool(size)

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_basic_jobs(self):
        pool = self.make_pool(2)
        try:
            a = pool.submit(operator.add, 100, 1)
            b = pool.submit(operator.sub, 100, 1)
            self.assertEqual(a.result(), 101)
            self.assertEqual(b.result(), 99)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_exception(self):
        pool = self.make_pool(2)
        try:
            a = pool.submit(raise_testexc)
            with self.assertRaisesRegex(
                SubprocException,
                "torch._inductor.compile_worker.subproc_pool.TestException",
            ):
                a.result()
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_crash(self):
        pool = self.make_pool(2)
        try:
            with self.assertRaises(Exception):
                a = pool.submit(os._exit, 1)
                a.result()

            # Pool should still be usable after a crash
            b = pool.submit(operator.add, 100, 1)
            c = pool.submit(operator.sub, 100, 1)
            self.assertEqual(b.result(), 101)
            self.assertEqual(c.result(), 99)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_sidecar_death_fails_pending_futures(self):
        # If the sidecar (SubprocMain) process dies, its forked compile workers
        # keep the write pipe open, so the parent never sees EOF and would
        # otherwise block forever in _recv_msg. The liveness watchdog must
        # detect the dead sidecar and fail pending futures instead of hanging.
        pool = self.make_pool(2)
        try:
            # Warm the pool so workers are forked and holding the pipe fd.
            self.assertEqual(pool.submit(operator.add, 1, 2).result(), 3)
            fut = pool.submit(time.sleep, 600)
            time.sleep(1.0)
            pool.process.kill()
            try:
                fut.result(timeout=60)
            except FuturesTimeoutError:
                self.fail("pending future did not resolve after sidecar death")
            except Exception:
                pass  # expected: the watchdog fails the future
            else:
                self.fail("expected an exception after sidecar death")
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_sidecar_death_eofs_without_watchdog(self):
        # With the liveness watchdog disabled, sidecar death must still fail
        # pending futures via a clean pipe EOF -- which only happens if neither
        # the parent nor the compile workers keep the result pipe's write end
        # open. Proves the fd-close fix stands on its own.
        with patch.object(SubprocPool, "_health_monitor", lambda self: None):
            pool = self.make_pool(2)
            try:
                self.assertEqual(pool.submit(operator.add, 1, 2).result(), 3)
                fut = pool.submit(time.sleep, 600)
                time.sleep(1.0)
                pool.process.kill()
                try:
                    fut.result(timeout=60)
                except FuturesTimeoutError:
                    self.fail("future did not resolve via EOF after sidecar death")
                except Exception:
                    pass  # expected: EOF path fails the future
                else:
                    self.fail("expected an exception after sidecar death")
            finally:
                pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_spawn_pool_basic_jobs(self):
        # compile_fx_subproc.py runs the pool with kind=SPAWN. The worker
        # fd-close must be gated to fork; otherwise a spawned worker closes an
        # unrelated (reused) fd and wedges the pool via a BrokenProcessPool loop.
        pool = SubprocPool(2, kind=SubprocKind.SPAWN)
        try:
            a = pool.submit(operator.add, 100, 1)
            b = pool.submit(operator.sub, 100, 1)
            self.assertEqual(a.result(), 101)
            self.assertEqual(b.result(), 99)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_watchdog_fails_futures_when_no_eof(self):
        # Isolate the liveness watchdog from the fd/EOF fix. Disabling _read_thread
        # kills the result-pipe path entirely, standing in for the "sidecar dies
        # but EOF never arrives" case: with that path dead, only _health_monitor
        # -> _on_sidecar_death can resolve pending futures. (The complementary
        # test_sidecar_death_eofs_without_watchdog covers the EOF path in
        # isolation by disabling the watchdog instead.) The injected diagnostic
        # failure proves pending futures are failed before best-effort reporting.
        with (
            patch.object(SubprocPool, "_read_thread", lambda self: None),
            patch.object(
                SubprocPool,
                "_log_sidecar_death_diagnostics",
                side_effect=SystemExit(3),
            ),
        ):
            pool = self.make_pool(2)
            try:
                fut = pool.submit(time.sleep, 600)
                time.sleep(1.0)  # let the sidecar fork workers and start the job
                pool.process.kill()
                try:
                    fut.result(timeout=60)
                except FuturesTimeoutError:
                    self.fail("watchdog did not fail the future without an EOF")
                except Exception:
                    pass  # expected: the watchdog fails the future
                else:
                    self.fail("expected an exception after sidecar death")
            finally:
                pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_quiesce(self):
        pool = self.make_pool(2)
        try:
            a = pool.submit(operator.add, 100, 1)
            pool.quiesce()
            pool.wakeup()
            b = pool.submit(operator.sub, 100, 1)
            self.assertEqual(a.result(), 101)
            self.assertEqual(b.result(), 99)
        finally:
            pool.shutdown()

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/176968")
    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_quiesce_repeatedly(self):
        pool = SubprocPool(2)
        try:
            a = pool.submit(operator.add, 100, 1)
            pool.quiesce()
            pool.wakeup()
            b = pool.submit(operator.sub, 100, 1)
            pool.quiesce()
            pool.quiesce()
            pool.wakeup()
            b = pool.submit(operator.sub, 100, 1)
            self.assertEqual(a.result(), 101)
            self.assertEqual(b.result(), 99)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_logging(self):
        os.environ["MAST_HPC_JOB_NAME"] = "test_job"
        os.environ["ROLE_RANK"] = "0"
        with tempfile.NamedTemporaryFile(delete=True) as temp_log:
            os.environ["TORCHINDUCTOR_WORKER_LOGPATH"] = temp_log.name
            pool = self.make_pool(2)
            try:
                pool.submit(operator.add, 100, 1)
                self.assertEqual(os.path.exists(temp_log.name), True)
            finally:
                pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_shutdown_kills_wedged_worker(self):
        # A compile worker that ignores SIGTERM must not stall pool teardown:
        # the sidecar has to escalate to SIGKILL rather than block indefinitely
        # in pool.shutdown(wait=True) (which the parent only bounds at 300s).
        code = textwrap.dedent(
            """
            import operator
            import time

            from torch._inductor.compile_worker.subproc_pool import (
                _ignore_sigterm_and_sleep_for_test,
                SubprocPool,
            )

            pool = SubprocPool(2)
            assert pool.submit(operator.add, 1, 2).result() == 3
            pool.submit(_ignore_sigterm_and_sleep_for_test)
            time.sleep(1.0)

            start = time.time()
            pool.shutdown()
            elapsed = time.time() - start
            assert elapsed < 120, f"shutdown stalled for {elapsed}s"
            print(f"shutdown returned in {elapsed:.1f}s")
            """
        )
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=180,
            )
        self.assertEqual(
            result.returncode,
            0,
            lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("shutdown returned", result.stdout)

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_shutdown_terminates_sidecar_worker_pool(self):
        code = textwrap.dedent(
            """
            import operator
            import os
            import subprocess
            import time

            from torch._inductor.compile_worker.subproc_pool import (
                _test_signal_then_sleep,
                SubprocPool,
            )

            # Warm the pool so the sidecar and its worker pool are fully up.
            pool = SubprocPool(2)
            assert pool.submit(operator.add, 1, 2).result() == 3

            # Submit a job that signals (via a sentinel file) once a worker is
            # actually executing it, then blocks far longer than the shutdown
            # timeout below.
            signal_path = os.environ["WORKER_SIGNAL_PATH"]
            pool.submit(_test_signal_then_sleep, signal_path, 120)

            # Readiness barrier: wait until a worker is provably running the job
            # before timing the shutdown, so process/worker startup cost stays
            # out of the shutdown budget.
            deadline = time.time() + 60
            while not os.path.exists(signal_path):
                if time.time() >= deadline:
                    raise RuntimeError("worker never started the long-running job")
                time.sleep(0.05)

            # Bound the shutdown well below the running job's sleep so a
            # regression that waits for the in-flight job (instead of
            # terminating it) is detected quickly.
            wait = pool.process.wait

            def short_wait(timeout=None):
                return wait(timeout=30)

            pool.process.wait = short_wait

            try:
                pool.shutdown()
            except subprocess.TimeoutExpired:
                pool.process.kill()
                pool.process.wait()
                raise

            print("shutdown returned")
            """
        )
        with tempfile.TemporaryDirectory() as cwd:
            signal_path = os.path.join(cwd, "worker_started")
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=cwd,
                capture_output=True,
                text=True,
                env={**os.environ, "WORKER_SIGNAL_PATH": signal_path},
                # Generous backstop: the child pays multiple heavyweight process
                # cold-starts (esp. in fbcode). A real regression still fails
                # fast via the bounded shutdown wait above.
                timeout=120,
            )
        self.assertEqual(
            result.returncode,
            0,
            lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("shutdown returned", result.stdout)


@config.patch("quiesce_async_compile_time", 0.1)
class TestCompileWorkerWithTimer(TestCompileWorker):
    hw_classification = HardwareClassification.GENERIC

    def make_pool(self, size):
        return SubprocPool(size, quiesce=True)


_FORK_AFTER_QUIESCE_PRELUDE = """
import functools
import gc
import operator
import os
import select
import threading
import time

from torch._inductor.compile_worker import subproc_pool
from torch._inductor.compile_worker.subproc_pool import (
    _recv_msg,
    SubprocKind,
    SubprocMain,
    SubprocPickler,
)

pickler = SubprocPickler()
jobs_r, jobs_w = os.pipe()
res_r, res_w = os.pipe()
results = os.fdopen(res_r, "rb")
main = SubprocMain(
    pickler, SubprocKind.FORK, 2, os.fdopen(jobs_r, "rb"), os.fdopen(res_w, "wb")
)


def submit(job_id, fn, *args):
    main.submit(job_id, pickler.dumps(functools.partial(fn, *args)))


def recv(timeout):
    # Time out instead of hanging if the job is lost.
    if not select.select([results], [], [], timeout)[0]:
        return None
    _, job_id, data = _recv_msg(results)
    return job_id, pickler.loads(data)


def close(old_workers=()):
    main.running = False
    main._shutdown_pool(terminate_workers=True)
    # A quiesced pool no longer lists its workers, so the caller passes them in.
    for process in old_workers:
        process.kill()
        process.join(10)
    for f in (results, main.read_pipe, main.write_pipe):
        f.close()
    os.close(jobs_w)
"""


class TestSubprocMainForkAfterQuiesce(TestCase):
    # https://github.com/pytorch/pytorch/issues/200848: the pool started after a
    # quiesce must not fork while the old pool's manager thread holds its lock.
    # Each case forks real workers, so it runs in a child process with a timeout.
    hw_classification = HardwareClassification.GENERIC

    def _run(self, body: str, expect: str) -> None:
        code = _FORK_AFTER_QUIESCE_PRELUDE + textwrap.dedent(body)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(
            result.returncode,
            0,
            lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn(expect, result.stdout)

    @skipIfWindows(msg="fork only")
    def test_job_after_quiesce_completes_while_old_pool_holds_its_lock(self):
        self._run(
            """
            try:
                # Quiesce while a job runs, so that the pool's manager thread is
                # still alive, and hold the pool's _shutdown_lock across the next
                # fork, as that thread does while it joins the old workers.
                submit(0, time.sleep, 1)
                lock = main.pool._shutdown_lock
                main._quiesce()
                held = threading.Event()

                def hold_lock():
                    with lock:
                        held.set()
                        time.sleep(3)

                threading.Thread(target=hold_lock, daemon=True).start()
                assert held.wait(5)
                assert recv(30) == (0, None)
                # Job 0's future keeps the old executor alive until a GC; collect
                # it so that the workers forked next free the executor as they start.
                gc.collect()
                submit(1, operator.add, 2, 2)
                assert recv(20) == (1, 4), "the job after the quiesce never returned"
                print("job after quiesce completed")
            finally:
                close()
            """,
            "job after quiesce completed",
        )

    @skipIfWindows(msg="fork only")
    def test_job_after_quiesce_completes_while_old_pool_still_runs(self):
        self._run(
            """
            subproc_pool._QUIESCED_POOL_JOIN_TIMEOUT_SECONDS = 1.0
            old_workers = []
            try:
                # A job that outlives the join timeout keeps the quiesced pool's
                # manager thread alive; the next job must start a pool anyway.
                submit(0, time.sleep, 60)
                old_workers = list(main.pool._processes.values())
                main._quiesce()
                start = time.monotonic()
                submit(1, operator.add, 2, 2)
                assert recv(20) == (1, 4), "the job after the quiesce never returned"
                assert time.monotonic() - start < 15
                print("job after a busy quiesced pool completed")
            finally:
                close(old_workers)
            """,
            "job after a busy quiesced pool completed",
        )


class TestSubprocPoolCallbackSafety(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_done_callback_can_submit_job(self):
        code = textwrap.dedent(
            """
            import operator
            import threading
            import time

            from torch._inductor.compile_worker.subproc_pool import SubprocPool

            pool = SubprocPool(2)
            callback_done = threading.Event()
            chained = []

            def callback(future):
                chained.append(pool.submit(operator.add, 20, 22))
                callback_done.set()

            first = pool.submit(time.sleep, 1)
            first.add_done_callback(callback)
            assert first.result(timeout=60) is None
            assert callback_done.wait(60), "done callback deadlocked in pool.submit()"
            assert chained[0].result(timeout=60) == 42
            pool.shutdown()
            print("reentrant callback completed")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(
            result.returncode,
            0,
            lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("reentrant callback completed", result.stdout)

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_sidecar_death_completes_all_futures_after_callback_base_exception(self):
        code = textwrap.dedent(
            """
            import threading
            import time

            from torch._inductor.compile_worker.subproc_pool import SubprocPool

            pool = SubprocPool(2)
            callback_done = threading.Event()
            first = pool.submit(time.sleep, 600)
            second = pool.submit(time.sleep, 600)

            class BrokenWaitCounter:
                def __exit__(
                    self, exc_type=None, exc_value=None, traceback=None
                ):
                    raise SystemExit(3)

            first_job_id = next(iter(pool.pending_jobs))
            pool.pending_jobs[first_job_id].waitcounter = BrokenWaitCounter()

            def reentrant_callback(future):
                try:
                    pool.submit(time.sleep, 0)
                except RuntimeError:
                    callback_done.set()
                else:
                    raise AssertionError("submit unexpectedly succeeded on dead pool")

            def base_exception_callback(future):
                raise SystemExit(3)

            first.add_done_callback(reentrant_callback)
            first.add_done_callback(base_exception_callback)
            time.sleep(1)
            pool.process.kill()

            for future in (first, second):
                try:
                    future.result(timeout=60)
                except Exception:
                    pass
                else:
                    raise AssertionError("sidecar death unexpectedly succeeded")
            assert callback_done.wait(60), "sidecar-death callback did not run"
            pool.shutdown()
            print("all pending futures completed")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(
            result.returncode,
            0,
            lambda msg: f"{msg}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("all pending futures completed", result.stdout)


class _UnpicklableError(Exception):
    """Stands in for a job exception that the pickler cannot serialize."""


class _FailingPickler(SubprocPickler):
    def dumps(self, obj):
        if isinstance(obj, _UnpicklableError):
            raise RuntimeError("cannot pickle this exception")
        return super().dumps(obj)


class _RefusesFailurePickler(_FailingPickler):
    """Also refuses the failure details, forcing the empty-payload last resort."""

    def dumps(self, obj):
        if isinstance(obj, _SubprocExceptionInfo):
            raise RuntimeError("cannot pickle the failure payload either")
        return super().dumps(obj)


class _RaisesBaseExceptionPickler(SubprocPickler):
    def dumps(self, obj):
        raise SystemExit(3)


class _RaisesOnBadLoadPickler(SubprocPickler):
    def loads(self, data):
        if data == b"bad":
            raise SystemExit(3)
        return super().loads(data)


class _DoneFuture:
    """
    A finished future that runs done callbacks the way concurrent.futures does:
    inline, swallowing anything they raise. That swallowing is what turned a
    dead callback into a silent hang, so the fake has to reproduce it.
    """

    def __init__(self, result=None, exc=None, cancelled=False):
        self._result = result
        self._exc = exc
        self._cancelled = cancelled

    def cancelled(self):
        return self._cancelled

    def exception(self, timeout=None):
        if self._cancelled:
            raise AssertionError("exception() must not be called on a cancelled future")
        return self._exc

    def result(self, timeout=None):
        if self._exc is not None:
            raise self._exc
        return self._result

    def add_done_callback(self, fn):
        try:
            fn(self)
        except Exception:
            pass


class _FakePool:
    def __init__(self, future):
        self._future = future

    def submit(self, fn, *args, **kwargs):
        return self._future


class _EmptyTolerantPickler(SubprocPickler):
    """
    Returns a value for empty input instead of raising. Custom picklers are a
    supported hook (SubprocPool takes one), so "unpickling empty data throws"
    is not something the parent gets to assume.
    """

    def loads(self, data):
        return None if not data else super().loads(data)


def _run_callback(future, job_id, pickler):
    """
    Run SubprocMain's result callback in-process for a finished job and return
    the bytes it put on the wire, or b"" if it sent nothing.
    """
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as parent_read:
        with os.fdopen(write_fd, "wb") as sidecar_write:
            # SubprocMain only reads its command pipe from main(), which we
            # bypass by calling _submit_inner directly.
            main = SubprocMain(
                pickler, SubprocKind.FORK, 1, io.BytesIO(), sidecar_write
            )
            # Presetting the pool keeps _start_pool from forking real workers.
            main.pool = _FakePool(future)
            with main._inflight_lock:
                main._inflight[job_id] = time.monotonic()

            main._submit_inner(job_id, b"")
        # The callback ran inline above and the write end is closed now, so this
        # reads whatever was sent and then hits EOF. A callback that sent nothing
        # surfaces as no bytes rather than as a hang.
        return parent_read.read()


@instantiate_parametrized_tests
class TestSubprocMainResultDelivery(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # Drive SubprocMain's result callback in-process against a fake pool, so the
    # two escapes in the pre-send work can be reproduced directly. Running the
    # callback here rather than through a real sidecar is what lets these tests
    # fail -- instead of hanging -- when it dies without sending anything.

    @parametrize(
        "future",
        [
            # The job raised and the pickler cannot serialize the exception.
            subtest(
                _DoneFuture(exc=_UnpicklableError("boom")),
                name="unpicklable_exception",
            ),
            # A BaseException must become a job failure rather than a successful
            # result containing the exception object.
            subtest(_DoneFuture(exc=SystemExit(3)), name="base_exception"),
            # Future.exception() raises on cancellation, so cancellation must be
            # handled before reading the outcome.
            subtest(_DoneFuture(cancelled=True), name="cancelled"),
            # do_job is supposed to hand back bytes; anything else trips the
            # isinstance check just before the send.
            subtest(_DoneFuture(result="not bytes"), name="non_bytes_result"),
        ],
    )
    def test_callback_escape_fails_the_job(self, future):
        pickler = _FailingPickler()
        delivered = _run_callback(future, 7, pickler)

        self.assertTrue(
            delivered, "callback sent nothing: the parent's future would hang forever"
        )
        msg_header, job_id, data = _recv_msg(io.BytesIO(delivered))
        self.assertEqual(msg_header, MsgHeader.JOB)
        self.assertEqual(job_id, 7)
        result = pickler.loads(data)
        self.assertIsInstance(result, _SubprocExceptionInfo)
        self.assertIn(
            "SubprocPool failed to deliver a result for job 7", result.details
        )

    def test_unpicklable_failure_sends_error_frame(self):
        # Last resort: the pickler refuses even _SubprocExceptionInfo, so there
        # is no way to describe the failure. Sending an empty payload is still
        # better than sending nothing. A distinct header keeps an empty success
        # payload unambiguous (see test_empty_payload_can_be_a_success).
        delivered = _run_callback(
            _DoneFuture(exc=_UnpicklableError("boom")), 7, _RefusesFailurePickler()
        )

        self.assertTrue(
            delivered, "callback sent nothing: the parent's future would hang forever"
        )
        msg_header, job_id, data = _recv_msg(io.BytesIO(delivered))
        self.assertEqual(msg_header, MsgHeader.JOB_ERROR)
        self.assertEqual(job_id, 7)
        self.assertEqual(data, b"")

    def test_base_exception_from_failure_pickler_sends_error_frame(self):
        delivered = _run_callback(
            _DoneFuture(exc=_UnpicklableError("boom")),
            7,
            _RaisesBaseExceptionPickler(),
        )

        self.assertTrue(delivered)
        msg_header, job_id, data = _recv_msg(io.BytesIO(delivered))
        self.assertEqual(msg_header, MsgHeader.JOB_ERROR)
        self.assertEqual(job_id, 7)
        self.assertEqual(data, b"")

    def test_failed_delivery_terminates_sidecar(self):
        main = SubprocMain(
            SubprocPickler(), SubprocKind.FORK, 1, io.BytesIO(), io.BytesIO()
        )
        main.pool = _FakePool(_DoneFuture(result=b"result"))
        with main._inflight_lock:
            main._inflight[7] = time.monotonic()

        def fail_delivery(*args, **kwargs):
            self.assertIn(7, main._inflight)
            raise BrokenPipeError("closed result pipe")

        with patch(
            "torch._inductor.compile_worker.subproc_pool._send_msg",
            side_effect=fail_delivery,
        ):
            with patch(
                "torch._inductor.compile_worker.subproc_pool._exit_sidecar"
            ) as exit_sidecar:
                main._submit_inner(7, b"")

        exit_sidecar.assert_called_once_with()
        self.assertIn(7, main._inflight)

    def test_broken_pool_submit_retries_are_bounded(self):
        write_pipe = io.BytesIO()
        main = SubprocMain(
            SubprocPickler(), SubprocKind.FORK, 1, io.BytesIO(), write_pipe
        )
        with patch.object(
            main,
            "_submit_inner",
            side_effect=BrokenProcessPool("pool is broken"),
        ) as submit:
            main.submit(7, b"")

        self.assertEqual(submit.call_count, 3)
        msg_header, job_id, data = _recv_msg(io.BytesIO(write_pipe.getvalue()))
        self.assertEqual(msg_header, MsgHeader.JOB)
        self.assertEqual(job_id, 7)
        result = main.pickler.loads(data)
        self.assertIsInstance(result, _SubprocExceptionInfo)
        self.assertIn("3 consecutive submit attempts", result.details)
        self.assertNotIn(7, main._inflight)


class TestSubprocPoolResultHandling(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # The job submitted in these tests is one that never finishes, so the
    # sidecar has no real reply to race the payload injected for it. That lets
    # the read thread keep running, so the follow-up jobs below are ordinary
    # round trips through a real pool.

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_bookkeeping_failure_does_not_strand_result(self):
        class BrokenWaitCounter:
            def __exit__(self, exc_type=None, exc_value=None, traceback=None):
                raise SystemExit(3)

        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            pool.pending_jobs[job_id].waitcounter = BrokenWaitCounter()

            pool._handle_job_result(job_id, pool.pickler.dumps(42))
            self.assertEqual(fut.result(timeout=60), 42)
            self.assertEqual(pool.submit(operator.add, 100, 1).result(timeout=60), 101)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_base_exception_payload_surfaces_as_subproc_exception(self):
        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            delivered = _run_callback(
                _DoneFuture(exc=SystemExit(3)), job_id, SubprocPickler()
            )
            _, _, data = _recv_msg(io.BytesIO(delivered))

            pool._handle_job_result(job_id, data)
            expected_error = "the job raised SystemExit"
            with self.assertRaisesRegex(SubprocException, expected_error):
                fut.result(timeout=60)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_failure_payload_surfaces_as_subproc_exception(self):
        # Join the two halves: the exact bytes SubprocMain sends when its
        # callback dies, handed to a real parent, must fail that job and leave
        # the pool usable. Only the pipe between them is stubbed out, and every
        # other test in this file runs a real one.
        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            delivered = _run_callback(
                _DoneFuture(exc=_UnpicklableError("boom")), job_id, _FailingPickler()
            )
            _, _, data = _recv_msg(io.BytesIO(delivered))

            pool._handle_job_result(job_id, data)
            with self.assertRaisesRegex(
                SubprocException, "SubprocPool failed to deliver a result"
            ):
                fut.result(timeout=60)

            # One failed delivery must not take the pool down.
            self.assertEqual(pool.submit(operator.add, 100, 1).result(timeout=60), 101)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_empty_payload_can_be_a_success(self):
        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            with patch.object(pool, "pickler", _EmptyTolerantPickler()):
                pool._handle_job_result(job_id, b"")
            self.assertIsNone(fut.result(timeout=60))

            self.assertEqual(pool.submit(operator.add, 100, 1).result(timeout=60), 101)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_error_frame_fails_the_job_without_unpickling(self):
        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            with patch.object(pool, "pickler", _EmptyTolerantPickler()):
                pool._handle_job_result(job_id, b"", failed=True)
            with self.assertRaisesRegex(
                SubprocException, "SubprocPool failed to deliver a result"
            ):
                fut.result(timeout=60)

            self.assertEqual(pool.submit(operator.add, 100, 1).result(timeout=60), 101)
        finally:
            pool.shutdown()

    @skipIfWindows(msg="pass_fds not supported on Windows.")
    def test_base_exception_from_load_fails_only_that_job(self):
        pool = SubprocPool(2)
        try:
            fut = pool.submit(time.sleep, 600)
            (job_id,) = pool.pending_jobs
            with patch.object(pool, "pickler", _RaisesOnBadLoadPickler()):
                pool._handle_job_result(job_id, b"bad")
            with self.assertRaisesRegex(SubprocException, "pickler raised SystemExit"):
                fut.result(timeout=60)

            self.assertEqual(pool.submit(operator.add, 100, 1).result(timeout=60), 101)
        finally:
            pool.shutdown()


class TestCompileWorkerWatchdog(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def run_watchdog(
        self, starts, *, kind=SubprocKind.FORK, phases=None, ticks=(10.0,), completed=()
    ):
        pickler = SubprocPickler()
        output = io.BytesIO()
        main = SubprocMain(pickler, kind, 2, io.BytesIO(), output)
        main._inflight.update(starts)
        state = dict(_heartbeat=None, _counter=None, _nprocs=0, _slot=None)
        stops = [False] * len(ticks) + [True]
        with (
            config.patch("compile_worker_watchdog_interval_seconds", 1.0),
            patch.multiple(watchdog, **state),
            patch.object(main._watchdog_stop, "wait", side_effect=stops),
            patch.object(subproc_pool, "time") as clock,
            patch.object(watchdog, "time") as phase_clock,
            patch.object(subproc_pool.threading, "Thread") as thread,
            patch.object(output, "close"),
        ):

            def run_ticks():
                clock.monotonic.return_value = 0.0
                self.complete_jobs(main, completed)
                phase_times = [8_500_000_000, 9_000_000_000]
                phase_clock.monotonic_ns.side_effect = phase_times * len(phases or {})
                for job_id, phase in (phases or {}).items():
                    watchdog.init_worker_slot()
                    watchdog.set_current_job(job_id)
                    watchdog.report_phase(phase)
                clock.monotonic.side_effect = ticks
                clock.monotonic_ns.side_effect = [int(t * 1e9) for t in ticks]
                kwargs = thread.call_args.kwargs
                kwargs["target"](*kwargs["args"])

            thread.return_value.start.side_effect = run_ticks
            main.main()
            thread.return_value.start.assert_called_once_with()
        wire = io.BytesIO(output.getvalue())
        output.close()
        return self.read_watchdog_reports(wire, pickler, completed)

    def complete_jobs(self, main, completed):
        for job_id in completed:
            future = Future()
            main.pool = _FakePool(future)
            main.submit(job_id, b"")
            self.assertIn(job_id, main._inflight)
            future.set_result(main.pickler.dumps(None))
            self.assertNotIn(job_id, main._inflight)
        main.pool = None

    def read_watchdog_reports(self, wire, pickler, completed):
        reports = []
        results = []
        while True:
            header, job_id, data = _recv_msg(wire)
            if header == MsgHeader.SHUTDOWN:
                self.assertCountEqual(results, completed)
                self.assertEqual(wire.read(), b"")
                return reports
            if header == MsgHeader.JOB:
                results.append(job_id)
                self.assertIn(job_id, completed)
                self.assertIsNone(pickler.loads(data))
                continue
            self.assertEqual(header, MsgHeader.STATUS)
            report = pickler.loads(data)
            self.assertEqual(report["job_id"], job_id)
            reports.append(report)

    @skipIfWindows(msg="fork not supported on Windows.")
    def test_watchdog_reports_slow_jobs(self):
        reports = self.run_watchdog({7: 8.0, 8: 9.0, 9: 9.5}, ticks=(10.0, 11.0))
        observed = sorted((r["job_id"], r["elapsed_s"]) for r in reports)
        self.assertEqual(observed, [(7, 2.0), (7, 3.0), (8, 1.0), (8, 2.0), (9, 1.5)])

    @skipIfWindows(msg="fork not supported on Windows.")
    def test_watchdog_silent_for_fast_jobs(self):
        self.assertEqual(self.run_watchdog({7: 9.5}), [])
        self.assertEqual(self.run_watchdog({}), [])
        self.assertEqual(self.run_watchdog({}, completed=(7,)), [])

    @skipIfWindows(msg="fork not supported on Windows.")
    def test_watchdog_reports_worker_phase(self):
        reports = self.run_watchdog({7: 8.0}, phases={7: watchdog.Phase.QUERYING_CACHE})
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["phase"], "querying_cache")
        self.assertEqual(reports[0]["phase_elapsed_s"], 1.0)
        self.assertEqual(reports[0]["worker_pid"], os.getpid())

    @skipIfWindows(msg="fork not supported on Windows.")
    def test_watchdog_reports_queued_job(self):
        reports = self.run_watchdog(
            {7: 8.0, 8: 8.0}, phases={7: watchdog.Phase.RUNNING}
        )
        by_job = {r["job_id"]: r for r in reports}
        phases = {job: r["phase"] for job, r in by_job.items()}
        self.assertEqual(phases, {7: "running", 8: "queued"})
        self.assertNotIn("worker_pid", by_job[8])

    def test_watchdog_duration_only_for_spawn_pool(self):
        reports = self.run_watchdog({7: 8.0}, kind=SubprocKind.SPAWN)
        self.assertEqual(reports, [{"job_id": 7, "elapsed_s": 2.0}])


_WATCHDOG_GATED_JOB = """
import os
import select
from torch._inductor.compile_worker import watchdog

gate = os.open(gate_path, os.O_RDONLY | os.O_NONBLOCK)
try:
    ready = os.open(ready_path, os.O_WRONLY | os.O_NONBLOCK)
    try:
        os.write(ready, b"x")
    finally:
        os.close(ready)
    watchdog.report_phase(watchdog.Phase.QUERYING_CACHE)
    readable, _, _ = select.select([gate], [], [], 60)
    if not readable:
        raise RuntimeError("watchdog test release timed out")
    os.read(gate, 1)
finally:
    os.close(gate)
"""


@instantiate_parametrized_tests
class TestCompileWorkerDiagnostics(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @contextmanager
    def gated_pool(self, kind):
        env = {"TORCHINDUCTOR_COMPILE_WORKER_WATCHDOG_INTERVAL": "1"}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env):
            gate_path = os.path.join(directory, "release")
            ready_path = os.path.join(directory, "ready")
            os.mkfifo(gate_path)
            os.mkfifo(ready_path)
            flags = os.O_RDWR | os.O_NONBLOCK
            with (
                os.fdopen(os.open(gate_path, flags), "wb", buffering=0) as gate,
                os.fdopen(os.open(ready_path, flags), "rb", buffering=0) as ready,
            ):
                pool = SubprocPool(1, kind=kind)
                try:
                    paths = {"gate_path": gate_path, "ready_path": ready_path}
                    yield pool, gate, ready, paths
                finally:
                    gate.close()
                    wait = pool.process.wait
                    deadline = time.monotonic() + 30

                    def bounded_wait(timeout=None):
                        return wait(timeout=max(0.0, deadline - time.monotonic()))

                    pool.process.wait = bounded_wait
                    pool.shutdown()

    @skipIfWindows(msg="mkfifo not supported on Windows.")
    @parametrize("kind", [SubprocKind.FORK, SubprocKind.SPAWN])
    def test_watchdog_end_to_end(self, kind):
        reports = []
        got_report = Event()

        def trace_status(name, *args, **kwargs):
            metadata = kwargs.get("metadata_fn", dict)()
            if name == "artifact" and metadata.get("name") == "compile_worker_status":
                report = json.loads(kwargs["payload_fn"]())
                is_phase = report.get("phase") == "querying_cache"
                if kind == SubprocKind.SPAWN or is_phase:
                    reports.append(report)
                    got_report.set()

        with (
            patch.object(subproc_pool, "trace_structured", trace_status),
            self.gated_pool(kind) as (pool, gate, ready, paths),
        ):
            future = pool.submit(exec, _WATCHDOG_GATED_JOB, paths)
            readable, _, _ = select.select([ready], [], [], 60)
            self.assertTrue(readable, "worker did not reach the release gate")
            self.assertEqual(ready.read(1), b"x")
            self.assertTrue(got_report.wait(30), f"no watchdog report; got {reports}")
            self.assertFalse(future.done())
            if kind == SubprocKind.FORK:
                self.assertNotEqual(reports[0]["worker_pid"], os.getpid())
                self.assertIn("phase_elapsed_s", reports[0])
            else:
                self.assertNotIn("phase", reports[0])
                self.assertNotIn("worker_pid", reports[0])
            gate.write(b"x")
            self.assertIsNone(future.result(timeout=10))


class TestTimer(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_basics(self):
        done = Event()

        def doit():
            done.set()

        t = Timer(0.1, doit)
        t.sleep_time = 0.1
        t.record_call()
        self.assertTrue(done.wait(4))
        t.quit()

    def test_repeated_calls(self):
        done = Event()

        def doit():
            done.set()

        t = Timer(0.1, doit)
        t.sleep_time = 0.1
        for _ in range(10):
            t.record_call()
            self.assertTrue(done.wait(4))
            done.clear()
        t.quit()

    def test_never_fires(self):
        done = Event()

        def doit():
            done.set()

        t = Timer(999, doit)
        t.sleep_time = 0.1
        t.record_call()
        self.assertFalse(done.wait(4))
        t.quit()

    def test_spammy_calls(self):
        done = Event()

        def doit():
            done.set()

        t = Timer(1, doit)
        t.sleep_time = 0.1
        for _ in range(400):
            t.record_call()
        self.assertTrue(done.wait(4))
        t.quit()


class _FakeTritonKernel:
    def __init__(self):
        self.precompiled = False
        self.prepared_for_pickle = False

    def precompile(self, *, warm_cache_only):
        self.precompiled = warm_cache_only

    def prepare_for_pickle(self):
        self.prepared_for_pickle = True


class TestSubprocessEnv(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def assert_path_in_dir(self, path, expected_dir):
        expected_dir = os.path.abspath(expected_dir)
        self.assertEqual(
            os.path.commonpath([os.path.abspath(path), expected_dir]),
            expected_dir,
        )

    def test_pycodecache_kernel_compile_sends_full_cache_env(self):
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.runtime.compile_tasks import (
            _worker_compile_pycodecache_kernel,
        )

        class FakeFuture:
            def result(self):
                return "key", "/tmp/kernel.py", 0

        class FakePool:
            def __init__(self):
                self.calls = []

            def submit(self, fn, *args):
                self.calls.append((fn, args))
                return FakeFuture()

        env_keys = [
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CUTLASS_DIR",
        ]
        old_env = {key: os.environ.get(key) for key in env_keys}
        pool = FakePool()

        try:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/current-inductor-cache"
            os.environ.pop("TRITON_CACHE_DIR", None)
            os.environ.pop("TORCHINDUCTOR_CUTLASS_DIR", None)

            with (
                patch.object(AsyncCompile, "use_process_pool", return_value=True),
                patch.object(AsyncCompile, "process_pool", return_value=pool),
            ):
                AsyncCompile().cutedsl("kernel", "def kernel_main():\n    pass\n")
                AsyncCompile().nv_universal_gemm(
                    "kernel", "def kernel_main():\n    pass\n"
                )

            self.assertEqual(len(pool.calls), 2)
            for fn, args in pool.calls:
                self.assertIs(fn, _worker_compile_pycodecache_kernel)
                self.assertEqual(
                    args[3],
                    {
                        "TORCHINDUCTOR_CACHE_DIR": "/tmp/current-inductor-cache",
                        "TRITON_CACHE_DIR": None,
                        "TORCHINDUCTOR_CUTLASS_DIR": None,
                    },
                )
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_worker_compile_pycodecache_kernel_clears_cache_env(self):
        import torch._inductor.runtime.compile_tasks as compile_tasks
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir

        old_env = {
            "TORCHINDUCTOR_CACHE_DIR": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
            "TORCHINDUCTOR_CUTLASS_DIR": os.environ.get("TORCHINDUCTOR_CUTLASS_DIR"),
        }
        old_last_applied_cache_env = compile_tasks._last_applied_cache_env
        source_code = "def kernel_main():\n    pass\n"

        try:
            compile_tasks._last_applied_cache_env = None
            with tempfile.TemporaryDirectory() as cache_dir:
                triton_cache_dir = os.path.join(cache_dir, "triton")
                _, path_1, _ = compile_tasks._worker_compile_pycodecache_kernel(
                    "kernel",
                    source_code,
                    "main",
                    {
                        "TORCHINDUCTOR_CACHE_DIR": cache_dir,
                        "TRITON_CACHE_DIR": triton_cache_dir,
                        "TORCHINDUCTOR_CUTLASS_DIR": None,
                    },
                )
                self.assert_path_in_dir(path_1, cache_dir)
                self.assertEqual(os.environ["TORCHINDUCTOR_CACHE_DIR"], cache_dir)
                self.assertEqual(os.environ["TRITON_CACHE_DIR"], triton_cache_dir)
                self.assertNotIn("TORCHINDUCTOR_CUTLASS_DIR", os.environ)

                _, path_2, _ = compile_tasks._worker_compile_pycodecache_kernel(
                    "kernel",
                    source_code,
                    "main",
                    {
                        "TORCHINDUCTOR_CACHE_DIR": None,
                        "TRITON_CACHE_DIR": None,
                        "TORCHINDUCTOR_CUTLASS_DIR": None,
                    },
                )
                self.assert_path_in_dir(path_2, default_cache_dir())
                self.assertNotEqual(path_1, path_2)
                self.assertNotIn("TRITON_CACHE_DIR", os.environ)
                self.assertNotIn("TORCHINDUCTOR_CUTLASS_DIR", os.environ)
        finally:
            compile_tasks._last_applied_cache_env = old_last_applied_cache_env
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_nvgemm_precompile_sends_full_cache_env(self):
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.codegen.nv_universal_gemm.nv_universal_gemm_kernel import (
            _worker_nvgemm_autotuning_precompile,
        )

        class FakeFuture:
            def result(self):
                return None, 0

        class FakePool:
            def __init__(self):
                self.calls = []

            def submit(self, fn, *args):
                self.calls.append((fn, args))
                return FakeFuture()

        env_keys = [
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CUTLASS_DIR",
        ]
        old_env = {key: os.environ.get(key) for key in env_keys}
        pool = FakePool()

        try:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/current-inductor-cache"
            os.environ.pop("TRITON_CACHE_DIR", None)
            os.environ.pop("TORCHINDUCTOR_CUTLASS_DIR", None)

            with patch.object(AsyncCompile, "process_pool", return_value=pool):
                AsyncCompile().nvgemm_precompile(
                    "kernel",
                    "GEMM",
                    "accumulator",
                    (),
                    None,
                    types.SimpleNamespace(
                        max_active_clusters=None, device_capability=(9, 0)
                    ),
                )

            self.assertEqual(len(pool.calls), 1)
            fn, args = pool.calls[0]
            self.assertIs(fn, _worker_nvgemm_autotuning_precompile)
            self.assertEqual(
                args[5],
                {
                    "TORCHINDUCTOR_CACHE_DIR": "/tmp/current-inductor-cache",
                    "TRITON_CACHE_DIR": None,
                    "TORCHINDUCTOR_CUTLASS_DIR": None,
                },
            )
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_worker_nvgemm_precompile_clears_cache_env(self):
        import torch
        import torch._inductor.runtime.compile_tasks as compile_tasks
        from torch._inductor.codegen.nv_universal_gemm import (
            nv_universal_gemm_kernel as nvgemm_kernel,
        )

        old_env = {
            "TORCHINDUCTOR_CACHE_DIR": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
            "TORCHINDUCTOR_CUTLASS_DIR": os.environ.get("TORCHINDUCTOR_CUTLASS_DIR"),
        }
        old_last_applied_cache_env = compile_tasks._last_applied_cache_env
        meta = types.SimpleNamespace(
            sizes=(1, 1), strides=(1, 1), device="cpu", dtype=torch.float32
        )
        cuda_ctx = types.SimpleNamespace(
            max_active_clusters=None, device_capability=(9, 0)
        )

        try:
            compile_tasks._last_applied_cache_env = None
            with (
                tempfile.TemporaryDirectory() as cache_dir,
                patch.object(
                    nvgemm_kernel,
                    "_compile_nvgemm",
                    return_value=(object(), None, None, False),
                ),
                patch("torch._inductor.utils._ensure_fp4_dtype_registered"),
                patch.object(
                    nvgemm_kernel, "_patch_max_active_clusters", return_value=[]
                ),
            ):
                triton_cache_dir = os.path.join(cache_dir, "triton")
                nvgemm_kernel._worker_nvgemm_autotuning_precompile(
                    "kernel",
                    "GEMM",
                    "accumulator",
                    (meta, meta),
                    meta,
                    {
                        "TORCHINDUCTOR_CACHE_DIR": cache_dir,
                        "TRITON_CACHE_DIR": triton_cache_dir,
                        "TORCHINDUCTOR_CUTLASS_DIR": None,
                    },
                    cuda_ctx,
                )
                self.assertEqual(os.environ["TORCHINDUCTOR_CACHE_DIR"], cache_dir)
                self.assertEqual(os.environ["TRITON_CACHE_DIR"], triton_cache_dir)
                self.assertNotIn("TORCHINDUCTOR_CUTLASS_DIR", os.environ)

                nvgemm_kernel._worker_nvgemm_autotuning_precompile(
                    "kernel",
                    "GEMM",
                    "accumulator",
                    (meta, meta),
                    meta,
                    {
                        "TORCHINDUCTOR_CACHE_DIR": None,
                        "TRITON_CACHE_DIR": None,
                        "TORCHINDUCTOR_CUTLASS_DIR": None,
                    },
                    cuda_ctx,
                )
                self.assertNotIn("TORCHINDUCTOR_CACHE_DIR", os.environ)
                self.assertNotIn("TRITON_CACHE_DIR", os.environ)
                self.assertNotIn("TORCHINDUCTOR_CUTLASS_DIR", os.environ)
        finally:
            compile_tasks._last_applied_cache_env = old_last_applied_cache_env
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    @unittest.skipIf(not has_triton_package(), "triton not available")
    def test_worker_compile_triton_clears_libdevice_path(self):
        try:
            from triton import knobs
        except ImportError:
            self.skipTest("triton not available")

        from torch._inductor.runtime.compile_tasks import _worker_compile_triton

        old_env = os.environ.get("TRITON_LIBDEVICE_PATH")
        old_knob = knobs.nvidia.libdevice_path
        stale_libdevice_path = "/tmp/stale-libdevice.bc"

        try:
            kernel, _ = _worker_compile_triton(
                _FakeTritonKernel,
                {"TRITON_LIBDEVICE_PATH": stale_libdevice_path},
                {},
            )
            self.assertTrue(kernel.precompiled)
            self.assertTrue(kernel.prepared_for_pickle)
            self.assertEqual(os.environ["TRITON_LIBDEVICE_PATH"], stale_libdevice_path)
            self.assertEqual(knobs.nvidia.libdevice_path, stale_libdevice_path)

            _worker_compile_triton(
                _FakeTritonKernel,
                {"TRITON_LIBDEVICE_PATH": None},
                {},
            )
            self.assertNotIn("TRITON_LIBDEVICE_PATH", os.environ)
            self.assertIsNone(knobs.nvidia.libdevice_path)
        finally:
            if old_env is None:
                os.environ.pop("TRITON_LIBDEVICE_PATH", None)
            else:
                os.environ["TRITON_LIBDEVICE_PATH"] = old_env
            knobs.nvidia.libdevice_path = old_knob

    def test_serialized_fx_compile_restores_subprocess_env(self):
        from torch._inductor.compile_fx_ext import _SerializedFxCompile

        key = "TEST_INDUCTOR_SUBPROCESS_ENV"
        mutated_key = "TEST_INDUCTOR_SUBPROCESS_ENV_MUTATED"
        old_env = os.environ.get(key)
        old_mutated_env = os.environ.get(mutated_key)
        os.environ[key] = "parent-value"
        os.environ.pop(mutated_key, None)

        class StopAfterEnvCheck(Exception):
            pass

        testcase = self

        class Input:
            def deserialize(self):
                testcase.assertNotIn(key, os.environ)
                os.environ[mutated_key] = "child-value"
                raise StopAfterEnvCheck

        try:
            with self.assertRaises(StopAfterEnvCheck):
                _SerializedFxCompile._run_in_child(Input(), {key: None})
            self.assertEqual(os.environ[key], "parent-value")
            self.assertNotIn(mutated_key, os.environ)
        finally:
            if old_env is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_env
            if old_mutated_env is None:
                os.environ.pop(mutated_key, None)
            else:
                os.environ[mutated_key] = old_mutated_env


class TestSetTritonLibdevicePath(TestCase):
    hw_classification = HardwareClassification.CUDA

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @unittest.skipIf(CUDA_HOME is None, "CUDA_HOME not set")
    @config.patch({"compile_threads": 1, "emulate_precision_casts": True})
    def test_emulate_precision_casts_sets_libdevice_path(self):
        """Test eager numerics mode sets libdevice path for CUDA libdevice calls."""
        self._test_libdevice_path_with_compilation()

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @unittest.skipIf(CUDA_HOME is None, "CUDA_HOME not set")
    @config.patch({"compile_threads": 1, "eager_numerics.use_pytorch_libdevice": True})
    def test_libdevice_path_no_subprocess(self):
        """Test libdevice path is set with compile_threads=1 (no subprocess)."""
        self._test_libdevice_path_with_compilation()

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @unittest.skipIf(CUDA_HOME is None, "CUDA_HOME not set")
    @config.patch("eager_numerics.use_pytorch_libdevice", True)
    def test_libdevice_path_default_threads(self):
        """Test libdevice path is set with default compile_threads (subprocess)."""
        self._test_libdevice_path_with_compilation()

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @unittest.skipIf(CUDA_HOME is None, "CUDA_HOME not set")
    @config.patch(
        {
            "eager_numerics.use_pytorch_libdevice": True,
            "eager_numerics.division_rounding": True,
            "emulate_precision_casts": True,
            "compile_threads": 1,
        }
    )
    def test_pow_bitwise_precision(self):
        """Test that compiled pow matches eager bitwise with system libdevice."""
        import torch
        from torch.utils.cpp_extension import CUDA_HOME

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if CUDA_HOME is None:
            self.skipTest("CUDA_HOME not set")
        expected = os.path.join(CUDA_HOME, "nvvm", "libdevice", "libdevice.10.bc")
        if not os.path.isfile(expected):
            self.skipTest(f"libdevice not found at {expected}")

        torch._dynamo.reset()
        torch.manual_seed(42)
        base = torch.randn(1000, device="cuda", dtype=torch.float32).abs() + 1e-6
        exp = torch.randn(1000, device="cuda", dtype=torch.float32)

        eager_result = torch.pow(base, exp)
        compiled_result = torch.compile(torch.pow)(base, exp)
        self.assertEqual(eager_result, compiled_result, atol=0, rtol=0)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    @unittest.skipIf(CUDA_HOME is None, "CUDA_HOME not set")
    @config.patch({"compile_threads": 1, "emulate_precision_casts": True})
    def test_erf_bitwise_precision_with_emulate_precision_casts(self):
        """Test that erf matches eager bitwise when eager numerics mode is active."""
        import torch
        from torch.utils.cpp_extension import CUDA_HOME

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if CUDA_HOME is None:
            self.skipTest("CUDA_HOME not set")
        expected = os.path.join(CUDA_HOME, "nvvm", "libdevice", "libdevice.10.bc")
        if not os.path.isfile(expected):
            self.skipTest(f"libdevice not found at {expected}")

        torch._dynamo.reset()
        values = torch.tensor(
            [
                -3.9194295406341553,
                -3.9188895225524902,
                0.0,
                1.0,
                3.9194295406341553,
            ],
            device="cuda",
            dtype=torch.float32,
        )

        def fn(x):
            return torch.erf(x)

        eager_result = fn(values)
        compiled_result = torch.compile(fn)(values)
        self.assertEqual(eager_result, compiled_result, atol=0, rtol=0)

    def _test_libdevice_path_with_compilation(self):
        import torch
        from torch.utils.cpp_extension import CUDA_HOME

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        if CUDA_HOME is None:
            self.skipTest("CUDA_HOME not set")

        expected = os.path.join(CUDA_HOME, "nvvm", "libdevice", "libdevice.10.bc")
        if not os.path.isfile(expected):
            self.skipTest(f"libdevice not found at {expected}")

        # Compile a simple function that uses pow (which uses libdevice)
        @torch.compile
        def fn(x):
            return torch.pow(x, 2.0)

        x = torch.randn(10, device="cuda", dtype=torch.float32)
        fn(x)

        # Verify libdevice path was set. The exact path is environment-specific
        # (OSS uses the CUDA_HOME toolkit copy; fbcode uses Triton's bundled
        # copy), so verify a libdevice bitcode path was set rather than pinning
        # it to the CUDA_HOME location.
        from triton import knobs

        actual = knobs.nvidia.libdevice_path
        self.assertTrue(actual, "libdevice path was not set")
        self.assertTrue(
            actual.endswith("libdevice.10.bc") and os.path.isfile(actual),
            f"expected a valid libdevice path, got {actual!r}",
        )


class TestTritonCompileWorker(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @unittest.skipIf(not HAS_TRITON, "requires triton")
    def test_worker_compile_triton_warm_cache_skips_gpu_driver_setup(self):
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.runtime.compile_tasks import _worker_compile_triton

        class RaisingDriver:
            @staticmethod
            def is_active():
                raise RuntimeError("0 active drivers ([]). There should only be one.")

        class FakeKernel:
            def __init__(self):
                self.precompile_calls = []
                self.prepared = False

            def precompile(self, warm_cache_only=False):
                self.precompile_calls.append(warm_cache_only)
                triton_helpers.set_driver_to_gpu()

            def prepare_for_pickle(self):
                self.prepared = True

        kernel = FakeKernel()

        def load_kernel():
            triton_helpers.set_driver_to_gpu()
            return kernel

        fake_backends = {"nvidia": types.SimpleNamespace(driver=RaisingDriver)}
        with patch.object(triton_helpers.triton.backends, "backends", fake_backends):
            result, _elapsed_us = _worker_compile_triton(load_kernel, {}, {})
            self.assertIs(result, kernel)
            self.assertEqual(kernel.precompile_calls, [True])
            self.assertTrue(kernel.prepared)

            # The skip is scoped to the worker compile call and restored afterward.
            with self.assertRaisesRegex(RuntimeError, "0 active drivers"):
                triton_helpers.set_driver_to_gpu()

    @unittest.skipIf(not HAS_TRITON, "requires triton")
    def test_worker_compile_triton_restores_gpu_driver_setup_after_error(self):
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.runtime.compile_tasks import _worker_compile_triton

        class RaisingDriver:
            @staticmethod
            def is_active():
                raise RuntimeError("0 active drivers ([]). There should only be one.")

        def load_kernel():
            triton_helpers.set_driver_to_gpu()
            raise ValueError("compile failed")

        fake_backends = {"nvidia": types.SimpleNamespace(driver=RaisingDriver)}
        with patch.object(triton_helpers.triton.backends, "backends", fake_backends):
            with self.assertRaisesRegex(ValueError, "compile failed"):
                _worker_compile_triton(load_kernel, {}, {})

            # The skip is restored even if worker compilation raises.
            with self.assertRaisesRegex(RuntimeError, "0 active drivers"):
                triton_helpers.set_driver_to_gpu()


if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU:
        run_tests()
