# Owner(s): ["oncall: distributed"]

"""Checks how MultiProcContinuousTest combines rank results and shuts down."""

import multiprocessing
import time
import unittest
from unittest.mock import patch

import torch.testing._internal.common_distributed as cd
from torch.testing._internal.common_utils import run_tests, TestCase


# Built in a function so unittest doesn't collect and spawn them.
def _classes():
    class Fake(cd.MultiProcContinuousTest):
        def test_x(self):
            pass

    class Hung(cd.MultiProcContinuousTest):
        pass

    return Fake, Hung


def _sleep():
    time.sleep(1000)


def _put_and_sleep(completion_queue, rv):
    completion_queue.put(rv)
    time.sleep(1000)


def _block(completion_queue):
    # Like a rank blocked in a collective with a rank that failed
    time.sleep(1000)


def _exit(completion_queue):
    pass


class TestMultiProcContinuousHarness(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.Fake, cls.Hung = _classes()

    def _wait(self, results, first_done=None):
        self.Fake.poison_pill = False
        t = self.Fake("test_x")
        t.rank = t.MAIN_PROCESS_RANK
        rvs = {i: t.id() if r == "ok" else r for i, r in enumerate(results)}
        with patch.object(
            self.Fake, "_wait_for_workers", lambda self: (rvs, first_done)
        ):
            t.test_x()

    def _start(self, targets):
        ctx = multiprocessing.get_context("spawn")
        t = self.Fake("test_x")
        t.processes, t.completion_queues = [], []
        for target, *args in targets:
            q = ctx.Queue()
            p = ctx.Process(target=target, args=(q, *args), daemon=True)
            p.start()
            t.processes.append(p)
            t.completion_queues.append(q)
        self.addCleanup(lambda: [p.kill() for p in t.processes])
        return t

    def test_failure_beats_skip(self):
        for results in (
            [unittest.SkipTest("s"), ValueError("v")],
            [ValueError("v"), unittest.SkipTest("s")],
        ):
            with self.assertRaises(ValueError):
                self._wait(results)
            self.assertTrue(self.Fake.poison_pill)

    def test_wrong_result_is_failure(self):
        with self.assertRaisesRegex(AssertionError, "Expected rv"):
            self._wait(["other", unittest.SkipTest("s")])
        self.assertTrue(self.Fake.poison_pill)

    def test_skip(self):
        with self.assertRaises(unittest.SkipTest):
            self._wait([unittest.SkipTest("s"), "ok"])
        self.assertFalse(self.Fake.poison_pill)

    def test_pass(self):
        self._wait(["ok", "ok"])
        self.assertFalse(self.Fake.poison_pill)

    def test_first_failure_is_raised(self):
        # A rank killed while blocked on the failed rank is not the root cause.
        with self.assertRaises(ValueError):
            self._wait([RuntimeError("killed"), ValueError("v")], first_done=1)

    def test_failure_kills_blocked_ranks(self):
        t = self._start([(_block,), (_put_and_sleep, ValueError("v"))])
        start = time.monotonic()
        with patch.object(t, "failure_grace_seconds", 1.0):
            results, first_done = t._wait_for_workers()
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(first_done, 1)
        self.assertIsInstance(results[1], ValueError)
        self.assertRegex(str(results[0]), "Killed: still running .* after rank 1")
        self.assertFalse(t.processes[0].is_alive())

    def test_exited_rank_is_failure(self):
        t = self._start([(_exit,)])
        results, first_done = t._wait_for_workers()
        self.assertEqual(first_done, 0)
        self.assertRegex(str(results[0]), "Exited with 0")

    def test_poison_pill_not_inherited(self):
        # A failure in a base test class must not skip a subclass's tests.
        Sub = type("Sub", (self.Fake,), {"task_queues": []})
        self.Fake.poison_pill = True
        try:
            with patch.object(Sub, "_ensure_processes_spawned"):
                Sub("test_x").setUp()
                Sub.poison_pill = True
                with self.assertRaisesRegex(unittest.SkipTest, "Previous test failed"):
                    Sub("test_x").setUp()
        finally:
            self.Fake.poison_pill = False

    def test_teardown_kills_hung_ranks(self):
        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=_sleep, daemon=True) for _ in range(3)]
        for p in procs:
            p.start()
        self.Hung._processes_spawned = True
        self.Hung.processes = procs
        self.Hung.task_queues = []
        self.Hung.rdvz_file = "/nonexistent"
        start = time.monotonic()
        with patch.object(cd, "TIMEOUT_DEFAULT", 2):
            with self.assertRaisesRegex(
                RuntimeError, r"ranks \[0, 1, 2\] did not exit"
            ):
                self.Hung.tearDownClass()
        # One shared deadline, not one per rank.
        self.assertLess(time.monotonic() - start, 5)
        for p in procs:
            self.assertFalse(p.is_alive())


if __name__ == "__main__":
    run_tests()
