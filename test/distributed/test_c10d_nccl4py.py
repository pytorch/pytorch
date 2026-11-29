# Owner(s): ["oncall: distributed"]

import os
import sys
import unittest
from datetime import timedelta
from unittest import mock

import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import torch
from torch._C._distributed_c10d import WorkResult
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    run_tests,
    serialTestFile,
    TEST_WITH_ROCM,
    TestCase,
)


try:
    import nccl.core  # noqa: F401

    from torch.distributed._nccl4py import _create_nccl4py_backend, NCCL4PyBackend

    HAS_NCCL4PY = True
except ImportError:
    HAS_NCCL4PY = False

# nccl4py imports cleanly on ROCm but dlopens libnccl.so.2 on first use, which
# only NVIDIA ships.
HAS_CUDA = torch.cuda.is_available() and not TEST_WITH_ROCM


# No other test runs beside those of this file: test/run_test.py runs every file with
# "distributed" in its name so.
pytestmark = serialTestFile()


def skip_unless_nccl4py(func):
    return unittest.skipUnless(HAS_NCCL4PY and HAS_CUDA, "nccl4py and CUDA required")(
        func
    )


@skip_unless_nccl4py
class TestNCCL4PyBackendUnit(TestCase):
    """Single-process smoke tests (no real NCCL communication)."""

    def test_registration(self):
        dist.Backend.register_backend(
            "nccl4py_test",
            _create_nccl4py_backend,
            extended_api=True,
            devices=["cuda"],
        )
        self.assertIn("nccl4py_test", dist.Backend.backend_list)
        self.assertTrue(dist.Backend._plugins["NCCL4PY_TEST"].extended_api)

    def test_backend_name(self):
        store = dist.HashStore()
        backend = NCCL4PyBackend(
            store, 0, 1, timeout=torch.distributed.default_pg_timeout
        )
        self.assertEqual(backend.name(), "nccl4py")
        self.assertEqual(backend.rank(), 0)
        self.assertEqual(backend.size(), 1)
        self.assertTrue(backend.supports_splitting)
        self.assertEqual(backend.options.backend, "nccl4py")
        backend.shutdown()

    def test_get_future_result_pending_after_abort(self):
        backend = NCCL4PyBackend(
            dist.HashStore(), 0, 1, timeout=torch.distributed.default_pg_timeout
        )
        self.addCleanup(backend.abort)
        backend_mod = torch.distributed._nccl4py.backend

        def issue():
            t = torch.ones(4, device=backend._device)
            work = backend.allreduce([t], dist.AllreduceOptions())
            with mock.patch.object(backend_mod, "stream_complete") as monitor:
                result = work.get_future_result()
            self.assertIs(work.get_future_result(), result)
            # Cancels the timeout handle.
            work.wait()
            return result, monitor.call_args.args[0]

        result, on_complete = issue()
        on_complete()
        self.assertTrue(result.done())
        self.assertEqual(WorkResult(result.wait()), WorkResult.SUCCESS)

        # Kernels cut short by abort() also complete their events.
        result, on_complete = issue()
        backend.abort()
        on_complete()
        self.assertFalse(result.done())


@skip_unless_nccl4py
@unittest.skipIf(torch.cuda.device_count() < 2, "2 CUDA GPUs required")
class TestNCCL4PyBackendCollectives(MultiProcContinuousTest):
    world_size = 2
    timeout = dist.default_pg_timeout

    @classmethod
    def backend_str(cls, device):
        dist.Backend.register_backend(
            "nccl4py",
            _create_nccl4py_backend,
            extended_api=True,
            devices=["cuda"],
        )
        return "nccl4py"

    @skip_if_lt_x_gpu(2)
    def test_allreduce(self):
        device = torch.device(f"cuda:{self.rank}")
        pg = dist.distributed_c10d._get_default_group()
        backend = pg._get_backend(device)
        self.assertEqual(
            backend.options.group_name,
            dist.distributed_c10d._get_process_group_name(pg),
        )
        t = torch.ones(4, device=device) * (self.rank + 1)
        dist.all_reduce(t)
        # SUM of [1,1,1,1] and [2,2,2,2] = [3,3,3,3]
        expected = torch.full((4,), 3.0, device=device)
        torch.cuda.synchronize(device)
        self.assertEqual(t, expected)

    @skip_if_lt_x_gpu(2)
    def test_allreduce_async(self):
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, device=device) * (self.rank + 1)
        work = dist.all_reduce(t, async_op=True)
        self.assertIsNotNone(work)
        work.wait()
        expected = torch.full((4,), 3.0, device=device)
        torch.cuda.synchronize(device)
        self.assertEqual(t, expected)

    @skip_if_lt_x_gpu(2)
    def test_broadcast(self):
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, device=device) * (self.rank + 1)
        dist.broadcast(t, src=0)
        expected = torch.ones(4, device=device)
        torch.cuda.synchronize(device)
        self.assertEqual(t, expected)

    @skip_if_lt_x_gpu(2)
    def test_reduce(self):
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, device=device) * (self.rank + 1)
        dist.reduce(t, dst=0)
        torch.cuda.synchronize(device)
        if self.rank == 0:
            expected = torch.full((4,), 3.0, device=device)
            self.assertEqual(t, expected)

    @skip_if_lt_x_gpu(2)
    def test_allgather(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = torch.ones(4, device=device) * (self.rank + 1)
        out = [torch.zeros(4, device=device) for _ in range(self.world_size)]
        dist.all_gather(out, inp)
        torch.cuda.synchronize(device)
        self.assertEqual(out[0], torch.ones(4, device=device))
        self.assertEqual(out[1], torch.full((4,), 2.0, device=device))

    @skip_if_lt_x_gpu(2)
    def test_all_gather_into_tensor(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = torch.ones(4, device=device) * (self.rank + 1)
        out = torch.zeros(8, device=device)
        dist.all_gather_into_tensor(out, inp)
        torch.cuda.synchronize(device)
        expected = torch.cat(
            [torch.ones(4, device=device), torch.full((4,), 2.0, device=device)]
        )
        self.assertEqual(out, expected)

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_tensor(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = torch.ones(8, device=device) * (self.rank + 1)
        out = torch.zeros(4, device=device)
        dist.reduce_scatter_tensor(out, inp)
        torch.cuda.synchronize(device)
        # SUM: each rank gets chunk of (1+2)=3
        expected = torch.full((4,), 3.0, device=device)
        self.assertEqual(out, expected)

    @skip_if_lt_x_gpu(2)
    def test_scatter(self):
        device = torch.device(f"cuda:{self.rank}")
        out = torch.zeros(4, device=device)
        if self.rank == 0:
            inp = [
                torch.ones(4, device=device),
                torch.full((4,), 2.0, device=device),
            ]
            dist.scatter(out, inp, src=0)
        else:
            dist.scatter(out, src=0)
        torch.cuda.synchronize(device)
        expected = torch.full((4,), float(self.rank + 1), device=device)
        self.assertEqual(out, expected)

    @skip_if_lt_x_gpu(2)
    def test_gather(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = torch.ones(4, device=device) * (self.rank + 1)
        if self.rank == 0:
            out = [torch.zeros(4, device=device) for _ in range(self.world_size)]
            dist.gather(inp, out, dst=0)
        else:
            dist.gather(inp, dst=0)
        torch.cuda.synchronize(device)
        if self.rank == 0:
            self.assertEqual(out[0], torch.ones(4, device=device))
            self.assertEqual(out[1], torch.full((4,), 2.0, device=device))

    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = torch.ones(8, device=device) * (self.rank + 1)
        out = torch.zeros(8, device=device)
        dist.all_to_all_single(out, inp)
        torch.cuda.synchronize(device)
        expected = torch.cat(
            [torch.ones(4, device=device), torch.full((4,), 2.0, device=device)]
        )
        self.assertEqual(out, expected)

    @skip_if_lt_x_gpu(2)
    def test_send_recv(self):
        device = torch.device(f"cuda:{self.rank}")
        peer = (self.rank + 1) % self.world_size
        send_t = torch.ones(4, device=device) * (self.rank + 1)
        recv_t = torch.zeros(4, device=device)

        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send_t, peer),
                dist.P2POp(dist.irecv, recv_t, peer),
            ]
        )
        for w in works:
            w.wait()
        torch.cuda.synchronize(device)
        expected = torch.full((4,), float(peer + 1), device=device)
        self.assertEqual(recv_t, expected)

    @skip_if_lt_x_gpu(2)
    def test_barrier(self):
        dist.barrier()

    @skip_if_lt_x_gpu(2)
    def test_alltoall(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = [
            torch.full((4,), float(self.rank + 1), device=device)
            for _ in range(self.world_size)
        ]
        out = [torch.zeros(4, device=device) for _ in range(self.world_size)]
        dist.all_to_all(out, inp)
        torch.cuda.synchronize(device)
        for i in range(self.world_size):
            self.assertEqual(out[i], torch.full((4,), float(i + 1), device=device))

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter(self):
        device = torch.device(f"cuda:{self.rank}")
        inp = [
            torch.ones(4, device=device) * (self.rank + 1)
            for _ in range(self.world_size)
        ]
        out = torch.zeros(4, device=device)
        dist.reduce_scatter(out, inp)
        torch.cuda.synchronize(device)
        expected = torch.full((4,), 3.0, device=device)
        self.assertEqual(out, expected)

    @skip_if_lt_x_gpu(2)
    def test_all_to_all_single_uneven(self):
        device = torch.device(f"cuda:{self.rank}")
        if self.rank == 0:
            inp = torch.tensor([1.0, 2.0, 3.0], device=device)
            out = torch.zeros(2, device=device)
            in_splits = [1, 2]
            out_splits = [1, 1]
        else:
            inp = torch.tensor([4.0, 5.0, 6.0], device=device)
            out = torch.zeros(4, device=device)
            in_splits = [1, 2]
            out_splits = [2, 2]
        dist.all_to_all_single(out, inp, out_splits, in_splits)
        torch.cuda.synchronize(device)
        if self.rank == 0:
            self.assertEqual(out, torch.tensor([1.0, 4.0], device=device))
        else:
            self.assertEqual(out, torch.tensor([2.0, 3.0, 5.0, 6.0], device=device))

    @skip_if_lt_x_gpu(2)
    def test_coalescing(self):
        device = torch.device(f"cuda:{self.rank}")
        pg = dist.distributed_c10d._get_default_group()
        backend = pg._get_backend(torch.device(device))
        t1 = torch.ones(4, device=device) * (self.rank + 1)
        t2 = torch.ones(4, device=device) * (self.rank + 1) * 10
        backend.start_coalescing()
        coalesced = backend.allreduce([t1], dist.AllreduceOptions())
        backend.allreduce([t2], dist.AllreduceOptions())
        # Through PyWork, as FlightRecorderHook calls it at issue.
        coalesced_result = dist.Work.get_future_result(coalesced)
        self.assertFalse(coalesced_result.done())
        work = backend.end_coalescing()
        result = dist.Work.get_future_result(work)
        self.assertEqual(WorkResult(result.wait()), WorkResult.SUCCESS)
        self.assertEqual(WorkResult(coalesced_result.wait()), WorkResult.SUCCESS)
        work.wait()
        torch.cuda.synchronize(device)
        self.assertEqual(t1, torch.full((4,), 3.0, device=device))
        self.assertEqual(t2, torch.full((4,), 30.0, device=device))

    @skip_if_lt_x_gpu(2)
    def test_get_future(self):
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, device=device) * (self.rank + 1)
        work = dist.all_reduce(t, async_op=True)
        fut = work.get_future()
        fut.wait()
        torch.cuda.synchronize(device)
        expected = torch.full((4,), 3.0, device=device)
        self.assertEqual(t, expected)

    @skip_if_lt_x_gpu(2)
    def test_get_future_result(self):
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, device=device) * (self.rank + 1)
        work = dist.all_reduce(t, async_op=True)
        result = work.get_future_result().wait()
        self.assertEqual(WorkResult(result), WorkResult.SUCCESS)
        self.assertEqual(t, torch.full((4,), 3.0, device=device))

        # wait() clears the events; the result still tracks the kernels. On the
        # backend directly: FlightRecorderHook requests the result at issue.
        backend = dist.distributed_c10d._get_default_group()._get_backend(device)
        work = backend.allreduce([t], dist.AllreduceOptions())
        work.wait()
        backend_mod = torch.distributed._nccl4py.backend
        with mock.patch.object(
            backend_mod, "stream_complete", wraps=backend_mod.stream_complete
        ) as monitor:
            result = dist.Work.get_future_result(work)
        self.assertEqual(monitor.call_count, 1)
        self.assertEqual(WorkResult(result.wait()), WorkResult.SUCCESS)


@skip_unless_nccl4py
class TestNCCL4PyBackendLifecycle(MultiProcessTestCase):
    def setUp(self):
        super().setUp()
        self._spawn_processes()

    def tearDown(self):
        super().tearDown()
        try:
            os.remove(self.file_name)
        except OSError:
            pass

    @property
    def world_size(self):
        return 2

    def _init_pg(self, device_id=None):
        dist.Backend.register_backend(
            "nccl4py",
            _create_nccl4py_backend,
            extended_api=True,
            devices=["cuda"],
        )
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(
            "nccl4py",
            store=store,
            rank=self.rank,
            world_size=self.world_size,
            device_id=device_id,
        )

    def _destroy_pg(self):
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_split(self):
        self._init_pg()
        device = torch.device(f"cuda:{self.rank}")
        # Create a subgroup containing only rank 0
        subgroup = dist.new_group([0])
        if self.rank == 0:
            t = torch.ones(4, device=device) * 42.0
            dist.all_reduce(t, group=subgroup)
            torch.cuda.synchronize(device)
            self.assertEqual(t, torch.full((4,), 42.0, device=device))
        dist.barrier()
        self._destroy_pg()

    @skip_if_lt_x_gpu(2)
    def test_subgroup_preserves_device(self):
        # Subgroup {1} has group-local rank 0 on physical device cuda:1. The
        # extended creator must preserve the device bound by the default group
        # when it splits the communicator, or the collective runs against a
        # comm on the wrong GPU.
        self._init_pg()
        device = torch.device(f"cuda:{self.rank}")
        subgroup = dist.new_group([1])
        if self.rank == 1:
            t = torch.ones(4, device=device) * 7.0
            dist.all_reduce(t, group=subgroup)
            torch.cuda.synchronize(device)
            self.assertEqual(t, torch.full((4,), 7.0, device=device))
        dist.barrier()
        self._destroy_pg()

    def _split_pg(self, device, timeout=None):
        self._init_pg(device_id=device)
        subgroup = dist.split_group(split_ranks=[[0, 1]], timeout=timeout)
        return subgroup, subgroup._get_backend(device)

    @skip_if_lt_x_gpu(2)
    def test_split_group(self):
        device = torch.device(f"cuda:{self.rank}")
        subgroup, child = self._split_pg(device)
        self.assertEqual(child.rank(), self.rank)
        self.assertEqual(child.size(), self.world_size)
        self.assertEqual(child._device, device)
        self.assertEqual(child.options.global_ranks_in_group, [0, 1])
        t = torch.ones(4, device=device) * (self.rank + 1)
        dist.all_reduce(t, group=subgroup)
        torch.cuda.synchronize(device)
        self.assertEqual(t, torch.full((4,), 3.0, device=device))
        self._destroy_pg()

    @skip_if_lt_x_gpu(2)
    def test_split_group_coalescing(self):
        device = torch.device(f"cuda:{self.rank}")
        _, child = self._split_pg(device)
        t1 = torch.ones(4, device=device) * (self.rank + 1)
        t2 = torch.ones(4, device=device) * (self.rank + 1) * 10
        child.start_coalescing()
        child.allreduce([t1], dist.AllreduceOptions())
        child.allreduce([t2], dist.AllreduceOptions())
        child.end_coalescing().wait()
        torch.cuda.synchronize(device)
        self.assertEqual(t1, torch.full((4,), 3.0, device=device))
        self.assertEqual(t2, torch.full((4,), 30.0, device=device))
        self._destroy_pg()

    @skip_if_lt_x_gpu(2)
    def test_split_group_timeout(self):
        timeout = timedelta(seconds=123)
        device = torch.device(f"cuda:{self.rank}")
        _, child = self._split_pg(device, timeout=timeout)
        self.assertEqual(child.options._timeout, timeout)
        self._destroy_pg()

    @skip_if_lt_x_gpu(2)
    def test_allreduce_rejects_noncontiguous(self):
        self._init_pg()
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, 4, device=device)[::2]
        with self.assertRaises(ValueError):
            dist.all_reduce(t)
        self._destroy_pg()

    @skip_if_lt_x_gpu(2)
    def test_send_recv_rejects_noncontiguous(self):
        self._init_pg()
        device = torch.device(f"cuda:{self.rank}")
        t = torch.ones(4, 4, device=device)[::2]
        if self.rank == 0:
            with self.assertRaises(ValueError):
                dist.send(t, dst=1)
        elif self.rank == 1:
            with self.assertRaises(ValueError):
                dist.recv(t, src=0)
        self._destroy_pg()


if __name__ == "__main__":
    run_tests()
