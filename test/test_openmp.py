# Owner(s): ["module: unknown"]

import collections
import threading
import unittest

import torch
from torch.testing._internal.common_utils import run_tests, TestCase


try:
    import psutil

    HAS_PSUTIL = True
except ModuleNotFoundError:
    HAS_PSUTIL = False
    psutil = None


device = torch.device("cpu")


class Network(torch.nn.Module):
    maxp1 = torch.nn.MaxPool2d(1, 1)

    def forward(self, x):
        return self.maxp1(x)


@unittest.skipIf(not HAS_PSUTIL, "Requires psutil to run")
class TestOpenMP_ParallelFor(TestCase):
    batch = 20
    channels = 1
    side_dim = 80
    x = torch.randn([batch, channels, side_dim, side_dim], device=device)
    model = Network()

    def func(self, runs):
        p = psutil.Process()
        # warm up for 5 runs, then things should be stable for the last 5
        last_rss = collections.deque(maxlen=5)
        for _ in range(10):
            for _ in range(runs):
                self.model(self.x)
            last_rss.append(p.memory_info().rss)
        return last_rss

    def func_rss(self, runs):
        last_rss = list(self.func(runs))
        # Check that the sequence is not strictly increasing
        is_increasing = True
        for idx in range(len(last_rss)):
            if idx == 0:
                continue
            is_increasing = is_increasing and (last_rss[idx] > last_rss[idx - 1])
        self.assertTrue(
            not is_increasing,
            msg=lambda msg: f"{msg}\nmemory usage is increasing, {str(last_rss)}",
        )

    def test_one_thread(self):
        """Make sure there is no memory leak with one thread: issue gh-32284"""
        torch.set_num_threads(1)
        self.func_rss(300)

    def test_n_threads(self):
        """Make sure there is no memory leak with many threads"""
        ncores = min(5, psutil.cpu_count(logical=False))
        torch.set_num_threads(ncores)
        self.func_rss(300)


def _num_threads_in_new_thread(setup=None):
    result = []

    def run():
        try:
            if setup is not None:
                setup()
            result.append(torch.get_num_threads())
        except Exception as e:
            result.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if isinstance(result[0], Exception):
        raise result[0]
    return result[0]


OPENMP_BACKEND = "ATen parallel backend: OpenMP" in torch.__config__.parallel_info()


@unittest.skipIf(not OPENMP_BACKEND, "Requires the OpenMP parallel backend")
class TestOpenMP_ThreadLocalNumThreads(TestCase):
    def setUp(self):
        super().setUp()
        self.orig_num_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    def tearDown(self):
        torch.set_num_threads(self.orig_num_threads)
        super().tearDown()

    def test_set_thread_local_num_threads(self):
        def set_one():
            torch._C._set_thread_local_num_threads(1)

        self.assertEqual(_num_threads_in_new_thread(set_one), 1)
        self.assertEqual(torch.get_num_threads(), 2)
        self.assertEqual(_num_threads_in_new_thread(), 2)


class TestSetThreadLocalNumThreadsInvalid(TestCase):
    def test_set_thread_local_num_threads_invalid(self):
        for invalid in (0, -1):
            with self.assertRaisesRegex(RuntimeError, "expects a positive integer"):
                torch._C._set_thread_local_num_threads(invalid)


if __name__ == "__main__":
    run_tests()
