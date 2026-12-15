# Owner(s): ["oncall: distributed"]

import copy
import os
import tempfile
import unittest

from test_c10d_spawn import _torch_dist_nn_available, TestDistributedNNFunctions

import torch
import torch.distributed as c10d
import torch.nn as nn
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    skip_but_pass_in_sandcastle_if,
    TEST_WITH_DEV_DBG_ASAN,
    TestCase,
)


# Fails on Python-3.9, see https://github.com/pytorch/pytorch/issues/51619


def _backend_and_device(device, rank=None):
    device = torch.device(device)
    # Keep the original Gloo coverage wherever it supports the tensor type.
    backend = c10d.Backend.GLOO
    if device.type not in c10d.Backend.backend_capability[backend]:
        backend = c10d.Backend.default_device_backend_map.get(device.type)
    if (
        backend is None
        or device.type not in c10d.Backend.backend_capability.get(backend, ())
        or not c10d.is_backend_available(backend)
    ):
        raise unittest.SkipTest(f"No distributed backend available for {device.type}")

    if rank is not None and device.type != "cpu":
        torch.accelerator.set_device_index(rank)
        device = torch.device(device.type, rank)
    return backend, device


class DistributedDataParallelSingleProcessTest(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        self.rank = 0
        self.world_size = 1
        with tempfile.NamedTemporaryFile(delete=False) as f:
            self.file = f

    def tearDown(self):
        try:
            os.remove(self.file.name)
        except OSError:
            pass

    def _test_base(self, backend, net, inp, check_allclose=True):
        store = c10d.FileStore(self.file.name, self.world_size)
        c10d.init_process_group(
            backend=backend, store=store, rank=self.rank, world_size=self.world_size
        )
        self.addCleanup(c10d.destroy_process_group)
        process_group = c10d.distributed_c10d._get_default_group()
        if inp[0].device.type != "cpu":
            device_ids = [torch.accelerator.current_device_index()]
        else:
            device_ids = None

        ddp = nn.parallel.DistributedDataParallel(
            copy.deepcopy(net), device_ids=device_ids, process_group=process_group
        )

        net_opt = torch.optim.Adam(net.parameters(), lr=0.001)
        ddp_opt = torch.optim.Adam(ddp.parameters(), lr=0.001)

        for i, j in zip(ddp.parameters(), net.parameters()):
            self.assertTrue(i.allclose(j))

        for _ in range(10):
            net_out = net(*inp)
            ddp_out = ddp(*inp)

            net_out.sum().backward()
            ddp_out.sum().backward()

            net_opt.step()
            ddp_opt.step()

        if check_allclose:
            for i, j in zip(ddp.parameters(), net.parameters()):
                self.assertTrue(i.allclose(j))

    def test_linear(self, device):
        backend, device = _backend_and_device(device)
        self._test_base(
            backend, nn.Linear(2, 2).to(device), [torch.randn(30, 2).to(device)]
        )

    @onlyAccelerator
    def test_rnn(self, device):
        backend, device = _backend_and_device(device)
        # This test is inspired by the bug reported in
        # https://github.com/pytorch/pytorch/issues/36268
        BATCH_SIZE = 12  # Divisible by 2, 3, 4
        INPUT_DIM = 256
        OUTPUT_DIM = 256
        HIDDEN_DIM = 256
        N_LAYERS = 3
        SEQ_LEN = 100

        class Net(nn.Module):
            def __init__(self, input_dim, hidden_dim, output_dim, hidden_layers):
                super().__init__()
                self.input_dim = input_dim
                self.hidden_dim = hidden_dim
                self.output_dim = output_dim
                self.hidden_layers = hidden_layers

                self.lstm = nn.LSTM(
                    input_dim, hidden_dim, hidden_layers, batch_first=True
                )
                self.h2o = nn.Linear(hidden_dim, output_dim)

            def forward(self, x, y):
                self.lstm.flatten_parameters()
                h_t, _ = self.lstm(x)
                output = self.h2o(h_t)
                loss = nn.functional.mse_loss(output, y)
                return loss

        net = Net(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS).to(device)
        inp = [
            torch.randn((BATCH_SIZE, SEQ_LEN, INPUT_DIM)).to(device),
            torch.rand((BATCH_SIZE, SEQ_LEN, OUTPUT_DIM)).to(device),
        ]

        # Not checking result allclose as the parameter inconsistency exist
        # prior to this change. See #37079
        self._test_base(backend, net, inp, check_allclose=False)


instantiate_device_type_tests(DistributedDataParallelSingleProcessTest, globals())


# Skip dev-asan as torch + multiprocessing spawn have known issues
if not TEST_WITH_DEV_DBG_ASAN:

    class TestDistributedNNFunctionsGloo(TestDistributedNNFunctions):
        hw_classification = HardwareClassification.ACCELERATOR

        # Test Common Ops First.
        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_broadcast(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_broadcast(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_reduce(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_reduce(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_allreduce(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_allreduce(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_all_gather(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_all_gather(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_all_to_all(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_all_to_all(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_all_to_all_single(self, device):
            backend, device = _backend_and_device(device, self.rank)
            self._test_all_to_all_single(backend, device)

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_gather(self, device):
            backend, device = _backend_and_device(device, self.rank)
            store = c10d.FileStore(self.file_name, self.world_size)
            # This is required because these functions calls directly to the .dist and needs
            # the world to be initialized
            c10d.init_process_group(
                store=store, rank=self.rank, world_size=self.world_size, backend=backend
            )
            x = torch.ones(5, 5, device=device) + self.rank
            x.requires_grad = True
            tensors = torch.distributed.nn.gather(x, 1)
            if self.rank == 1:
                for i, t in enumerate(tensors):
                    self.assertEqual(t, torch.ones(5, 5, device=device) + i)
            elif self.rank == 0:
                for t in tensors:
                    zeros = torch.zeros(5, 5, device=device)
                    self.assertEqual(t, zeros)
            y = torch.sum(torch.stack(tensors), axis=0)
            z = y.sin().sum()
            z.backward()

            # Test gradient
            x_s = 3 * torch.ones(5, 5, device=device)
            self.assertEqual(x.grad, x_s.cos())

        @skip_if_lt_x_gpu(2)
        @onlyAccelerator
        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_scatter(self, device):
            backend, device = _backend_and_device(device, self.rank)
            store = c10d.FileStore(self.file_name, self.world_size)
            # This is required because these functions calls directly to the .dist and needs
            # the world to be initialized
            c10d.init_process_group(
                store=store, rank=self.rank, world_size=self.world_size, backend=backend
            )
            x0 = torch.ones(5, 5, device=device)
            x1 = torch.ones(5, 5, device=device) + 1
            x0.requires_grad = True
            x1.requires_grad = True

            y = torch.distributed.nn.scatter([x0, x1], 1)
            if self.rank == 1:
                self.assertEqual(y, 1 + torch.ones(5, 5, device=device))
            elif self.rank == 0:
                self.assertEqual(y, torch.ones(5, 5, device=device))
            z = y.sin().sum()
            z.backward()

            # Test gradient
            if self.rank == 1:
                x0_s = torch.ones(5, 5, device=device).cos()
                x1_s = (2 * torch.ones(5, 5, device=device)).cos()
                self.assertEqual(x0.grad, x0_s)
                self.assertEqual(x1.grad, x1_s)
            if self.rank == 0:
                self.assertEqual(x0.grad, torch.zeros(5, 5, device=device))

        @skip_but_pass_in_sandcastle_if(
            not _torch_dist_nn_available, "torch.distributed.nn is not available"
        )
        def test_broadcast_subgroup_with_nonzero_global_src(self, device):
            if (
                torch.device(device).type != "cpu"
                and torch.accelerator.device_count() < self.world_size
            ):
                self.skipTest("This test requires one accelerator per rank")
            backend, device = _backend_and_device(device, self.rank)
            self._test_broadcast_subgroup_with_nonzero_global_src(backend, device)

    instantiate_device_type_tests(TestDistributedNNFunctionsGloo, globals())


if __name__ == "__main__":
    run_tests()
