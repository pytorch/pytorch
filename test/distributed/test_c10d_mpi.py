# Owner(s): ["oncall: distributed"]

"""Run with: mpiexec -n 2 python test/distributed/test_c10d_mpi.py.

CUDA coverage requires CUDA-aware MPI and one visible GPU per MPI rank.
"""

import math
import os
import sys
import unittest

import pytest

import torch
import torch.distributed as dist


if not dist.is_available() or not dist.is_mpi_available():
    print("c10d MPI not available, skipping tests", file=sys.stderr)
    sys.exit(0)

# MPI may initialize accelerator transports during MPI_Init, before ranks exist.
if torch.accelerator.is_available():
    for rank_env in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "LOCAL_RANK",
    ):
        if rank_env in os.environ:
            local_rank = int(os.environ[rank_env])
            torch.accelerator.set_device_index(
                local_rank % torch.accelerator.device_count()
            )
            break

from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


class ProcessGroupMPITest(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    # Parametrize without invoking device-base setup during discovery.
    primary_device = str(torch.accelerator.current_accelerator() or "cpu")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        dist.init_process_group("mpi")
        cls.addClassCleanup(dist.destroy_process_group)
        cls.rank = dist.get_rank()
        cls.world_size = dist.get_world_size()
        if cls.world_size < 2:
            raise unittest.SkipTest("Run MPI tests with mpiexec -n 2 or more ranks")

        if cls.device_type != "cpu":
            if cls.world_size > torch.accelerator.device_count():
                raise unittest.SkipTest(
                    "Accelerator tests require one GPU per MPI rank"
                )
            torch.accelerator.set_device_index(cls.rank)
            probe = torch.ones(1, device=cls.device_type)
            torch.accelerator.synchronize()
            try:
                dist.broadcast(probe, src=0)
            except RuntimeError as error:
                if "doesn't have CUDA-aware MPI support" not in str(error):
                    raise
                raise unittest.SkipTest("MPI does not support CUDA tensors") from error
            torch.accelerator.synchronize()

    def _tensor(self, device, value, size=32):
        # Device parametrization captures an index before MPI assigns ranks.
        device = torch.device(device).type
        return torch.full((size,), value, dtype=torch.float32, device=device)

    def _synchronize(self):
        # MPI accesses accelerator buffers without using the current PyTorch stream.
        if self.device_type != "cpu":
            torch.accelerator.synchronize()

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
        tensor = self._tensor(device, self.rank + 1)
        self._collective(dist.all_reduce, tensor, async_op=async_op)
        self.assertEqual(
            tensor, self._tensor(device, sum(range(1, self.world_size + 1)))
        )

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


mpi_set_up_class = ProcessGroupMPITest.setUpClass.__func__
instantiate_device_type_tests(
    ProcessGroupMPITest,
    globals(),
    except_for=("mps", "xpu", "hpu", "privateuse1", "lazy", "xla"),
)

# instantiate_device_type_tests wraps setUpClass in closures that share the loop's
# final device base. When CUDA is enabled, even the CPU class can call CUDA setup,
# which allocates on GPU 0. Replace both wrappers with MPI setup to preserve the
# device selected for this rank before MPI initialization.
for class_name in ("ProcessGroupMPITestCPU", "ProcessGroupMPITestCUDA"):
    if class_name in globals():
        globals()[class_name].setUpClass = classmethod(mpi_set_up_class)

# The generated CUDA class inherits from CUDATestBase before ProcessGroupMPITest,
# so CUDATestBase's attribute values take precedence over the test template's.
# Apply overrides directly to the generated class so they take effect.
if "ProcessGroupMPITestCUDA" in globals():
    cuda_tests = globals()["ProcessGroupMPITestCUDA"]
    # The launcher creates ranks externally, so conftest cannot infer this marker.
    cuda_tests.pytestmark = pytest.mark.multigpu
    # The leak check and non-default-stream check initialize every visible GPU.
    # Disable them to keep each MPI rank confined to its assigned GPU.
    cuda_tests._do_cuda_memory_leak_check = False
    cuda_tests._do_cuda_non_default_stream = False
    del cuda_tests
del mpi_set_up_class


if __name__ == "__main__":
    try:
        run_tests()
    except SystemExit as error:
        if error.code not in (None, 0):
            # Skip collective MPI_Finalize on failure so mpiexec can terminate peers.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
