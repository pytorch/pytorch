# Owner(s): ["oncall: distributed"]

import unittest
from copy import deepcopy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed._composable.replicate import replicate
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    MultiThreadedTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    IS_LINUX,
    run_tests,
    TEST_WITH_ROCM,
)


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, 2)
        self.fc2 = nn.Linear(2, 2)
        self.fc3 = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x)))


class ReplicateStateDictTest(MultiThreadedTestCase):
    hw_classification = HardwareClassification.GENERIC

    @property
    def world_size(self):
        return 4

    def setUp(self):
        super().setUp()
        self._spawn_threads()

    def _check_state_dict_parity(self, sd_1, sd_2):
        for k1, k2 in zip(sd_1.keys(), sd_2.keys()):
            self.assertEqual(k1, k2)

        for v1, v2 in zip(sd_1.values(), sd_2.values()):
            self.assertEqual(v1, v2)

    def test_replicate_single_module_save_load(self):
        """
        Tests that replicate() on a single module state_dict
        matches local module state_dict.
        """
        model = Net()
        replicate_model = replicate(deepcopy(model))
        local_sd = model.state_dict()
        ddp_sd = replicate_model.state_dict()
        self._check_state_dict_parity(local_sd, ddp_sd)

    def test_replicate_non_root_multiple_save_load(self):
        """
        Tests the replicate() on multiple submodules matches
        local module state_dict.
        """
        model = Net()
        replicate_model = deepcopy(model)
        replicate(replicate_model.fc1)
        replicate(replicate_model.fc2)
        replicate(replicate_model.fc3)

        local_sd = model.state_dict()
        ddp_sd = replicate_model.state_dict()
        self._check_state_dict_parity(local_sd, ddp_sd)


class ReplicateTest(MultiProcContinuousTest):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        return dist.get_default_backend_for_device(torch.device(device).type)

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        # Bind each worker to its rank device on the injected backend: the
        # tests place tensors with the unindexed device type, which follows
        # the current device, so without this binding every rank would land
        # on device 0. Variant classes carry device_type as a plain string;
        # non-variant subclasses (the CPU role) expose it as a property,
        # hence the normalization.
        device_type = cls.device_type
        if isinstance(device_type, property):
            device_type = device_type.fget(cls)
        if device_type != "cpu":
            torch.get_device_module(device_type).set_device(rank)
        super()._init_pg(rank, world_size, rdvz_file)

    def _compare_module(self, mod, replicate_mod, device):
        local_batch_size = 1
        global_batch_size = self.world_size * local_batch_size
        input = torch.randn(global_batch_size, 2, device=torch.device(device).type)
        target = torch.randn(global_batch_size, 2, device=torch.device(device).type)

        def step_model(model, input, target):
            model.train()
            output = model(input)
            loss = F.mse_loss(output, target)
            loss.backward()
            for param in model.parameters():
                with torch.no_grad():
                    param -= param.grad
                param.grad = None

        for iteration in range(2):
            step_model(mod, input, target)
            step_model(
                replicate_mod,
                input[
                    self.rank * local_batch_size : (self.rank + 1) * local_batch_size
                ],
                target[
                    self.rank * local_batch_size : (self.rank + 1) * local_batch_size
                ],
            )

            self.assertEqual(
                len(list(mod.parameters())),
                len(list(replicate_mod.parameters())),
            )
            for i, j in zip(mod.parameters(), replicate_mod.parameters()):
                self.assertEqual(i, j, rtol=1.3e-06, atol=5e-5)

            # Shuffle the input so that DDP input is different
            torch.manual_seed(iteration)
            input = input[torch.randperm(global_batch_size)]

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/180205")
    def test_replicate_single_module(self, device):
        model = Net().to(torch.device(device).type)
        replicate_model = replicate(deepcopy(model))
        self._compare_module(model, replicate_model, device)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_ROCM, "https://github.com/pytorch/pytorch/issues/180127"
    )
    def test_replicate_multi_module(self, device):
        model = Net().to(torch.device(device).type)
        replicate_model = deepcopy(model)
        replicate(replicate_model.fc1)
        replicate(replicate_model.fc2)
        replicate(replicate_model.fc3)
        self._compare_module(model, replicate_model, device)

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/180265")
    def test_replicate_with_kwargs(self, device):
        model = Net().to(torch.device(device).type)
        replicate_model = replicate(
            deepcopy(model), bucket_cap_mb=1, gradient_as_bucket_view=True
        )
        self._compare_module(model, replicate_model, device)

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/176155")
    def test_replicate_wrong_device_id_type(self, device):
        model = Net().to(torch.device(device).type)
        with self.assertRaisesRegex(
            RuntimeError, "Expected device_id to be int or torch.device"
        ):
            replicate(model, device_id=[torch.device(device)])


class ReplicateTestNoXPU(MultiProcContinuousTest):
    hw_classification = HardwareClassification.ACCELERATOR

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        return dist.get_default_backend_for_device(torch.device(device).type)

    @unittest.skipIf(
        IS_LINUX or TEST_WITH_ROCM, "https://github.com/pytorch/pytorch/issues/179948"
    )
    @skip_if_lt_x_gpu(2)
    def test_replicate_move_args_kwargs_to_device(self, device):
        class MyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(2, 2)

            def forward(self, inp, *, kwarg=None):
                if kwarg is not None:
                    inp = inp @ kwarg
                return self.a(inp)

        model = MyNet().to(torch.device(device).type)
        replicate(model, device_id=torch.accelerator.current_device_index())
        a, b = torch.randn(2, 2), torch.randn(2, 2)
        model(a, kwarg=b).sum().backward()

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/179854")
    @skip_if_lt_x_gpu(2)
    def test_replicate_ignore_module(self, device):
        # Seed ensures diff input and thus different local grads across ranks.
        torch.manual_seed(self.rank)
        model = Net().to(torch.device(device).type)
        replicate(model, ignored_modules=[model.fc1])
        inp = torch.randn(5, 2, device=torch.device(device).type) * (self.rank + 1)
        out = model(inp) * 10
        out.sum().backward()
        # FC1 grads should not be synchronized, FC2 and 3 should be.
        fc1_grad = model.fc1.weight.grad
        tensor_list = [torch.zeros_like(fc1_grad) for _ in range(dist.get_world_size())]
        dist.all_gather(tensor_list, fc1_grad)
        grad, rest = tensor_list[0], tensor_list[1:]
        for g in rest:
            self.assertNotEqual(grad, g)

        for dp_grad in [model.fc2.weight.grad, model.fc3.weight.grad]:
            tensor_list = [
                torch.zeros_like(dp_grad) for _ in range(dist.get_world_size())
            ]
            dist.all_gather(tensor_list, dp_grad)
            grad, rest = tensor_list[0], tensor_list[1:]
            for g in rest:
                self.assertEqual(grad, g)

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/179746")
    @skip_if_lt_x_gpu(2)
    def test_replicate_device_id(self, device):
        model = Net().to(torch.device(device).type)
        model_replica1 = deepcopy(model)
        model_replica2 = deepcopy(model)
        replicate(model, device_id=torch.accelerator.current_device_index())
        # DDP instance is attached in first pre forward
        model(torch.randn(2, 2, device=torch.device(device).type))
        replicate_ddp_weakref = replicate.state(model)._ddp_weakref()
        # device_id is an int matching the current device, which is the rank
        # device after the set_device above
        self.assertEqual([self.rank], replicate_ddp_weakref.device_ids)

        replicate(model_replica1, device_id=torch.device(device))
        # DDP instance is attached in first pre forward
        model_replica1(torch.randn(2, 2, device=torch.device(device).type))
        replicate_ddp_weakref = replicate.state(model_replica1)._ddp_weakref()
        # device_id is an explicit device object pinned to index 0
        self.assertEqual([0], replicate_ddp_weakref.device_ids)
        # Pass in int as device_id
        replicate(
            model_replica2, device_id=int(torch.accelerator.current_device_index())
        )
        # DDP instance is attached in first pre forward
        model_replica2(torch.randn(2, 2, device=torch.device(device).type))
        replicate_ddp_weakref = replicate.state(model_replica2)._ddp_weakref()
        self.assertEqual([self.rank], replicate_ddp_weakref.device_ids)


class ReplicateFullyShardInit(ReplicateTest):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/179810")
    @skip_if_lt_x_gpu(2)
    def test_replicate_fully_shard_init(self, device):
        class ToyModel(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.linears = nn.Sequential(
                    nn.Linear(dim, dim, bias=False),
                    nn.Linear(dim, dim, bias=False),
                    nn.Linear(dim, dim, bias=False),
                )
                self.proj = nn.Linear(dim, dim, bias=False)

            def forward(self, x: torch.Tensor):
                y = self.linears(x)
                y = self.proj(y)
                return y

        dim = 3
        bz = 2
        model = ToyModel(dim).to(torch.device(device).type)
        for linear in model.linears:
            fully_shard(linear)
        fully_shard(model.linears)
        replicate(model, device_id=torch.accelerator.current_device_index())
        for linear in model.linears:
            self.assertTrue(isinstance(linear.weight, DTensor))
        inp = torch.rand(bz, dim, device=torch.device(device).type)
        # trigger lazy init
        model(inp).sum()
        for linear in model.linears:
            self.assertTrue(isinstance(linear.weight, DTensor))


instantiate_device_type_tests(
    ReplicateTest,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
instantiate_device_type_tests(
    ReplicateTestNoXPU,
    globals(),
    except_for=["cpu"],
)
instantiate_device_type_tests(
    ReplicateFullyShardInit,
    globals(),
    except_for=["cpu"],
)

if __name__ == "__main__":
    run_tests()
