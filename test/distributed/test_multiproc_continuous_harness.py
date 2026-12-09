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


def _exit_immediately():
    import os

    os._exit(1)


def _exit_after_put(q):
    q.put("done")


class TestMultiProcContinuousHarness(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.Fake, cls.Hung = _classes()

    def _wait(self, results):
        self.Fake.poison_pill = False
        t = self.Fake("test_x")
        t.rank = t.MAIN_PROCESS_RANK
        t.processes = [None] * len(results)
        t.completion_queues = [None] * len(results)
        it = iter(t.id() if r == "ok" else r for r in results)
        with patch.object(
            cd, "retrieve_result_from_completion_queue", lambda *a, **k: next(it)
        ):
            t.test_x()
        # Every queue must be drained so the next test sees its own results.
        self.assertIsNone(next(it, None))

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

    def test_root_cause_beats_generic_crash(self):
        with self.assertRaisesRegex(ValueError, "root cause"):
            self._wait([RuntimeError("Exited with -6"), ValueError("root cause")])
        self.assertTrue(self.Fake.poison_pill)

    def test_retrieve_result_detects_dead_worker_quickly(self):
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_exit_immediately, daemon=True)
        p.start()
        p.join()
        start = time.monotonic()
        rv = cd.retrieve_result_from_completion_queue(p, q, timeout=300)
        elapsed = time.monotonic() - start
        self.assertIsInstance(rv, RuntimeError)
        self.assertIn("Exited with 1", str(rv))
        # Must not sleep for timeout // 4 (75s) when worker is already dead.
        self.assertLess(elapsed, 2.0)

    def test_retrieve_result_returns_queued_item_after_exit(self):
        ctx = multiprocessing.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_exit_after_put, args=(q,), daemon=True)
        p.start()
        p.join()
        rv = cd.retrieve_result_from_completion_queue(p, q, timeout=30)
        self.assertEqual(rv, "done")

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
