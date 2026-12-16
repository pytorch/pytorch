# Owner(s): ["oncall: distributed"]

"""Run with: mpiexec -n 2 python test/distributed/test_c10d_mpi.py."""

import math
import sys
import unittest

import torch
import torch.distributed as dist


if not dist.is_available() or not dist.is_mpi_available():
    print("c10d MPI not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


class ProcessGroupMPITest(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    # Leak checks inspect every visible GPU, including those used by other ranks.
    _do_cuda_memory_leak_check = False
    # Parametrize CUDA tests without invoking setUpClass during discovery.
    primary_device = "cuda"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        dist.init_process_group("mpi")
        cls.addClassCleanup(dist.destroy_process_group)
        cls.rank = dist.get_rank()
        cls.world_size = dist.get_world_size()
        if cls.world_size < 2:
            raise unittest.SkipTest("Run MPI tests with mpiexec -n 2 or more ranks")

        if cls.device_type == "cuda":
            if cls.world_size != torch.cuda.device_count():
                raise unittest.SkipTest(
                    "CUDA tests require one MPI rank per available GPU"
                )
            torch.cuda.set_device(cls.rank)
            probe = torch.ones(1, device="cuda")
            torch.cuda.synchronize()
            try:
                dist.broadcast(probe, src=0)
            except RuntimeError as error:
                if "doesn't have CUDA-aware MPI support" not in str(error):
                    raise
                raise unittest.SkipTest("MPI does not support CUDA tensors") from error
            torch.cuda.synchronize()

    def _tensor(self, device, value, size=32):
        # Device parametrization captures an index before MPI assigns ranks.
        device = torch.device(device).type
        return torch.full((size,), value, dtype=torch.float32, device=device)

    def _synchronize(self):
        # MPI accesses CUDA buffers without using the current PyTorch stream.
        if self.device_type == "cuda":
            torch.cuda.synchronize()

    def _collective(self, operation, *args, async_op, **kwargs):
        self._synchronize()
        work = operation(*args, async_op=async_op, **kwargs)
        if async_op:
            self.assertIsInstance(work, dist.Work)
            work.wait()
            self.assertTrue(work.is_completed())
        else:
            self.assertIsNone(work)
        self._synchronize()

    @parametrize("async_op", [False, True])
    @parametrize("root", [0, 1])
    def test_broadcast(self, device, async_op, root):
        tensor = self._tensor(device, self.rank + 1)
        self._collective(dist.broadcast, tensor, src=root, async_op=async_op)
        self.assertEqual(tensor, self._tensor(device, root + 1))

    @parametrize("async_op", [False, True])
    @parametrize(
        "operation", ["all_reduce", "reduce", "reduce_scatter", "reduce_scatter_single"]
    )
    @parametrize("reduction", ["sum", "product", "min", "max"])
    def test_reduce(self, device, async_op, operation, reduction):
        tensor = self._tensor(device, self.rank + 1)
        op = getattr(dist.ReduceOp, reduction.upper())
        values = list(range(1, self.world_size + 1))
        if operation in ("reduce_scatter", "reduce_scatter_single"):
            inputs = [
                self._tensor(device, self.rank + 1 + i) for i in range(self.world_size)
            ]
            values = [value + self.rank for value in values]
            source = inputs if operation == "reduce_scatter" else torch.cat(inputs)
            self._collective(
                getattr(dist, operation), tensor, source, op=op, async_op=async_op
            )
        else:
            kwargs = {"dst": 1} if operation == "reduce" else {}
            self._collective(
                getattr(dist, operation), tensor, op=op, async_op=async_op, **kwargs
            )
        if operation != "reduce" or self.rank == 1:
            expected = {"sum": sum, "product": math.prod, "min": min, "max": max}
            self.assertEqual(tensor, self._tensor(device, expected[reduction](values)))

    @parametrize("async_op", [False, True])
    @parametrize("single_tensor", [False, True])
    def test_all_gather(self, device, async_op, single_tensor):
        tensor = self._tensor(device, self.rank + 1)
        output = [torch.empty_like(tensor) for _ in range(self.world_size)]
        expected = [self._tensor(device, i + 1) for i in range(self.world_size)]
        if single_tensor:
            output = torch.cat(output)
            expected = torch.cat(expected)
            operation = dist.all_gather_single
        else:
            operation = dist.all_gather
        self._collective(operation, output, tensor, async_op=async_op)
        self.assertEqual(output, expected)

    @parametrize("async_op", [False, True])
    @parametrize("root", [0, 1])
    def test_gather(self, device, async_op, root):
        tensor = self._tensor(device, self.rank + 1)
        output = (
            [torch.empty_like(tensor) for _ in range(self.world_size)]
            if self.rank == root
            else None
        )
        self._collective(
            dist.gather, tensor, gather_list=output, dst=root, async_op=async_op
        )
        if self.rank == root:
            expected = [self._tensor(device, i + 1) for i in range(self.world_size)]
            self.assertEqual(output, expected)

    @parametrize("async_op", [False, True])
    @parametrize("root", [0, 1])
    def test_scatter(self, device, async_op, root):
        output = self._tensor(device, -1)
        inputs = (
            [self._tensor(device, i + 1) for i in range(self.world_size)]
            if self.rank == root
            else None
        )
        self._collective(
            dist.scatter, output, scatter_list=inputs, src=root, async_op=async_op
        )
        self.assertEqual(output, self._tensor(device, self.rank + 1))

    @parametrize("async_op", [False, True])
    @parametrize("single_tensor", [False, True])
    @parametrize("uneven", [False, True])
    def test_all_to_all(self, device, async_op, single_tensor, uneven):
        splits = [i + 1 if uneven else 2 for i in range(self.world_size)]
        inputs = [
            self._tensor(device, self.rank * self.world_size + i, splits[i])
            for i in range(self.world_size)
        ]
        expected = [
            self._tensor(device, i * self.world_size + self.rank, splits[self.rank])
            for i in range(self.world_size)
        ]
        output = [torch.empty_like(tensor) for tensor in expected]
        if single_tensor:
            inputs = torch.cat(inputs)
            output = torch.cat(output)
            expected = torch.cat(expected)
            kwargs = (
                {
                    "input_split_sizes": splits,
                    "output_split_sizes": [splits[self.rank]] * self.world_size,
                }
                if uneven
                else {}
            )
            self._collective(
                dist.all_to_all_single, output, inputs, async_op=async_op, **kwargs
            )
        else:
            self._collective(dist.all_to_all, output, inputs, async_op=async_op)
        self.assertEqual(output, expected)

    @parametrize("async_op", [False, True])
    def test_barrier(self, device, async_op):
        self._collective(dist.barrier, async_op=async_op)

    @parametrize("async_op", [False, True])
    @parametrize("any_source", [False, True])
    def test_send_recv(self, device, async_op, any_source):
        source = (self.rank - 1) % self.world_size
        destination = (self.rank + 1) % self.world_size
        send = self._tensor(device, self.rank + 1)
        received = torch.empty_like(send)
        recv_source = None if any_source else source
        self._synchronize()
        if async_op:
            recv_work = dist.irecv(received, src=recv_source, tag=17)
            send_work = dist.isend(send, dst=destination, tag=17)
            recv_work.wait()
            send_work.wait()
            self.assertTrue(recv_work.is_completed())
            self.assertTrue(send_work.is_completed())
            self.assertEqual(recv_work._source_rank(), source)
        elif self.rank == 0:
            dist.send(send, dst=destination, tag=17)
            self.assertEqual(dist.recv(received, src=recv_source, tag=17), source)
        else:
            self.assertEqual(dist.recv(received, src=recv_source, tag=17), source)
            dist.send(send, dst=destination, tag=17)
        self._synchronize()
        self.assertEqual(received, self._tensor(device, source + 1))

    def test_batch_isend_irecv(self, device):
        source = (self.rank - 1) % self.world_size
        destination = (self.rank + 1) % self.world_size
        send = self._tensor(device, self.rank + 1)
        received = torch.empty_like(send)
        self._synchronize()
        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.irecv, received, source, tag=23),
                dist.P2POp(dist.isend, send, destination, tag=23),
            ]
        )
        self.assertEqual(len(works), 2)
        for work in works:
            work.wait()
            self.assertTrue(work.is_completed())
        self._synchronize()
        self.assertEqual(received, self._tensor(device, source + 1))


instantiate_device_type_tests(
    ProcessGroupMPITest,
    globals(),
    except_for=("mps", "xpu", "hpu", "privateuse1", "lazy", "xla"),
)


if __name__ == "__main__":
    run_tests()
