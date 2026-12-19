# Owner(s): ["oncall: distributed"]
import contextlib
import copy
import gc
import io
import mmap
import sys
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch.distributed._shard.sharded_tensor import (
    init_from_local_shards,
    Shard as ShardedTensorShard,
    ShardedTensor,
    ShardMetadata,
)
from torch.distributed._state_dict_utils import (
    _check_state_dict_similarity,
    _copy_state_dict,
    _create_cpu_state_dict,
    _distribute_tensors,
    _gather_state_dict,
    _offload_state_dict_to_cpu,
    _pin_shared_memory,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    skip_if_lt_x_gpu,
    with_comms,
)
from torch.testing._internal.distributed.fake_pg import FakeStore
from torch.testing._internal.two_tensor import TwoTensor


@contextlib.contextmanager
def _skip_if_xpu_cannot_pin(test_case):
    """Skip when XPU cannot register host memory (needs SYCL 2026.2+ and driver support)."""
    try:
        yield
    except RuntimeError as e:
        if TEST_XPU and (
            isinstance(e, NotImplementedError)
            or "ext_oneapi_register_host_memory" in str(e)
        ):
            test_case.skipTest(str(e))
        raise


class TestStateDictUtils(DTensorContinuousTestBase):
    world_size = min(4, torch.accelerator.device_count())

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_gather_state_dict_dtensor(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]
        torch.random.manual_seed(dist.get_rank())
        local_tensor = torch.randn(3, 3, 3)
        dist_tensor = DTensor.from_local(local_tensor, device_mesh, shard_spec)
        state_dict = {"dtensor": dist_tensor}

        gathered_state_dict = _gather_state_dict(state_dict)
        expected_gathered_dtensor = funcol.all_gather_single(
            dist_tensor.to_local(), gather_dim=0, group=(device_mesh, 0)
        )
        self.assertEqual(expected_gathered_dtensor, gathered_state_dict["dtensor"])
        self.assertEqual(gathered_state_dict["dtensor"].device.type, self.device_type)

    @with_comms
    @skip_if_lt_x_gpu(4)
    def test_gather_with_cpu_and_ranks_only(self):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]
        torch.random.manual_seed(dist.get_rank())
        local_tensor = torch.randn(3, 3, 3)
        dist_tensor = DTensor.from_local(local_tensor, device_mesh, shard_spec)
        state_dict = {"dtensor": dist_tensor}

        gathered_state_dict = _gather_state_dict(
            state_dict, cpu_offload=True, ranks_only=(0, 2)
        )
        expected_gathered_dtensor = funcol.all_gather_single(
            dist_tensor.to_local(), gather_dim=0, group=(device_mesh, 0)
        )
        if dist.get_rank() in (0, 2):
            self.assertEqual(expected_gathered_dtensor, gathered_state_dict["dtensor"])
            self.assertNotEqual(
                gathered_state_dict["dtensor"].device.type, self.device_type
            )
        else:
            self.assertEqual(gathered_state_dict, {})

    @with_comms
    @skip_if_lt_x_gpu(4)
    def test_cpu_and_ranks_only(self):
        device = torch.device(self.device_type)
        state_dict = {
            "tensor1": torch.arange(10, device=device),
            "tensor2": torch.ones(10, device=device),
        }

        cpu_state_dict = _offload_state_dict_to_cpu(state_dict, ranks_only=(0, 2))
        if dist.get_rank() in (0, 2):
            for v in cpu_state_dict.values():
                self.assertNotEqual(v.device.type, self.device_type)
            self.assertEqual(cpu_state_dict["tensor1"], torch.arange(10))
            self.assertEqual(cpu_state_dict["tensor2"], torch.ones(10))
        else:
            self.assertEqual(cpu_state_dict, {})

    @with_comms
    @skip_if_lt_x_gpu(4)
    def test_complicated_dict(self):
        def create_dtensor():
            device_mesh = self.build_device_mesh()
            shard_spec = [Shard(0)]
            torch.random.manual_seed(dist.get_rank())
            local_tensor = torch.randn(3, 3, 3)
            dist_tensor = DTensor.from_local(local_tensor, device_mesh, shard_spec)
            tensor = funcol.all_gather_single(
                dist_tensor.to_local(), gather_dim=0, group=(device_mesh, 0)
            )
            return tensor, dist_tensor

        ltensor, ldtensor = [], []
        for _ in range(10):
            tensor, dtensor = create_dtensor()
            ltensor.append(tensor)
            ltensor.append(torch.ones(10, device=torch.device(self.device_type)))
            ldtensor.append(dtensor)
            ldtensor.append(torch.ones(10, device=torch.device(self.device_type)))

        tensor, dtensor = create_dtensor()
        dist_state_dict = {
            "local": dtensor,
            "list": ldtensor,
            "arange": torch.arange(10, device=torch.device(self.device_type)),
        }
        state_dict = {
            "local": tensor,
            "list": ltensor,
            "arange": torch.arange(10, device=torch.device(self.device_type)),
        }
        self.assertEqual(state_dict, _gather_state_dict(dist_state_dict))

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_create_cpu_state_dict(self):
        device = torch.device(self.device_type)
        rank = dist.get_rank()
        # Scale tensors based on world size
        # to fit in the tensor shards accurately.
        scale_factor = self.world_size
        buffer = io.BytesIO()
        torch.save(torch.ones(10), buffer)
        buffer.seek(0)
        state_dict = {
            "tensor1": torch.arange(10, device=device),
            "tensor2": torch.ones(10, device=device),
            "sharded_tensor": init_from_local_shards(
                [
                    ShardedTensorShard(
                        tensor=torch.arange(
                            50 * rank, 50 + 50 * rank, device=device
                        ).reshape(5, 10),
                        metadata=ShardMetadata(
                            shard_offsets=[5 * rank, 0],
                            shard_sizes=[5, 10],
                            placement=f"rank:{rank}/{self.device_type}:{rank}",
                        ),
                    )
                ],
                torch.Size([5 * scale_factor, 10]),
            ),
            "dtensor": distribute_tensor(
                torch.arange(50 * scale_factor, device=device).reshape(
                    5 * scale_factor, 10
                ),
                init_device_mesh(self.device_type, mesh_shape=(self.world_size,)),
                [Shard(0)],
            ),
            "non_tensor_bytes_io": copy.deepcopy(buffer),
            "non_tensor_bytes": buffer.read(),
            "step": torch.tensor(7, dtype=torch.float),
            "lr": 1.5,
            "nested": {"list": [1, 2, 3, 4]},
        }

        def _verify(cpu_state_dict):
            # Verify the correctness of _check_state_dict_similarity()
            self.assertTrue(_check_state_dict_similarity(state_dict, cpu_state_dict))
            tensor1 = cpu_state_dict["tensor1"]
            cpu_state_dict["tensor1"] = torch.arange(11)
            self.assertFalse(_check_state_dict_similarity(state_dict, cpu_state_dict))
            cpu_state_dict["tensor1"] = tensor1

            _copy_state_dict(state_dict, cpu_state_dict)

            # Verify if _copy_state_dict works
            for v in cpu_state_dict.values():
                if isinstance(v, (torch.Tensor, DTensor, ShardedTensor)):
                    self.assertTrue(v.device == torch.device("cpu"))
            self.assertEqual(cpu_state_dict["tensor1"], torch.arange(10))
            self.assertEqual(cpu_state_dict["tensor2"], torch.ones(10))
            self.assertEqual(
                cpu_state_dict["sharded_tensor"].local_tensor(),
                torch.arange(50 * rank, 50 + 50 * rank).reshape(5, 10),
            )
            self.assertEqual(
                cpu_state_dict["dtensor"].to_local(),
                torch.arange(50 * rank, 50 + 50 * rank).reshape(5, 10),
            )
            self.assertNotEqual(
                cpu_state_dict["tensor1"].storage().data_ptr(),
                state_dict["tensor1"].storage().data_ptr(),
            )
            self.assertNotEqual(
                cpu_state_dict["tensor2"].storage().data_ptr(),
                state_dict["tensor2"].storage().data_ptr(),
            )
            self.assertNotEqual(
                cpu_state_dict["sharded_tensor"].local_tensor().storage().data_ptr(),
                state_dict["sharded_tensor"].local_tensor().storage().data_ptr(),
            )
            self.assertNotEqual(
                cpu_state_dict["dtensor"].to_local().storage().data_ptr(),
                state_dict["dtensor"].to_local().storage().data_ptr(),
            )
            buffer.seek(0)
            cpu_state_dict["non_tensor_bytes_io"].seek(0)
            self.assertEqual(
                cpu_state_dict["non_tensor_bytes_io"].read(), buffer.read()
            )
            buffer.seek(0)
            self.assertEqual(cpu_state_dict["non_tensor_bytes"], buffer.read())
            self.assertEqual(cpu_state_dict["lr"], 1.5)
            self.assertEqual(cpu_state_dict["step"], 7)
            self.assertEqual(cpu_state_dict["nested"], {"list": [1, 2, 3, 4]})

        def _verify_weakref_finalize(cpu_state_dict):
            import gc

            del cpu_state_dict["tensor1"]
            del cpu_state_dict
            gc.collect()

        cpu_state_dict = _create_cpu_state_dict(state_dict)
        _verify(cpu_state_dict)
        cpu_state_dict = _create_cpu_state_dict(state_dict, pin_memory=True)
        _verify(cpu_state_dict)
        cpu_state_dict = _create_cpu_state_dict(state_dict, share_memory=True)
        _verify(cpu_state_dict)
        with _skip_if_xpu_cannot_pin(self):
            cpu_state_dict = _create_cpu_state_dict(
                state_dict, share_memory=True, pin_memory=True
            )
        _verify(cpu_state_dict)
        _verify_weakref_finalize(cpu_state_dict)

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_state_dict_util_distribute_tensors(self):
        even_tensor = torch.randn(self.world_size, 2)
        uneven_tensor = torch.randn(1, 2)

        mesh = init_device_mesh(self.device_type, mesh_shape=(self.world_size,))
        even_dtensor = distribute_tensor(
            torch.randn(self.world_size, 2), mesh, [Shard(0)]
        )
        uneven_dtensor = distribute_tensor(torch.randn(1, 2), mesh, [Shard(0)])

        # the dtensor and tensor are different before _distribute_tensors is called.
        local_state_dict = {
            "even": [even_dtensor, even_tensor],
            "uneven": [uneven_dtensor, uneven_tensor],
        }
        ref_local_state_dict = copy.deepcopy(local_state_dict)
        keys = ["even", "uneven"]

        _distribute_tensors(local_state_dict, keys, self.device_type)
        for local_v, ref_v in zip(
            local_state_dict.values(), ref_local_state_dict.values()
        ):
            self.assertEqual(local_v.size(), ref_v[0].size())
            self.assertEqual(local_v.stride(), ref_v[0].stride())
            self.assertNotEqual(
                local_v_full_tensor := local_v.full_tensor(), ref_v[0].full_tensor()
            )
            self.assertEqual(local_v_full_tensor, ref_v[1])

    @with_comms
    @skip_if_lt_x_gpu(2)
    def test_cpu_offload_for_dtensor(self):
        device_mesh = init_device_mesh(self.device_type, mesh_shape=(self.world_size,))
        sd = {
            "k": DTensor.from_local(
                torch.ones(8, 8, device=self.device_type), device_mesh, [Shard(0)]
            )
        }
        cpu_sd = _create_cpu_state_dict(sd)

        self.assertTrue(isinstance(cpu_sd["k"], DTensor))
        self.assertTrue(isinstance(sd["k"], DTensor))
        self.assertTrue(cpu_sd["k"].is_cpu)
        self.assertTrue(cpu_sd["k"]._local_tensor.is_cpu)
        self.assertFalse(sd["k"].is_cpu)
        self.assertFalse(sd["k"]._local_tensor.is_cpu)

        self.assertFalse(torch.equal(sd["k"].cpu(), cpu_sd["k"]))
        _copy_state_dict(sd, cpu_sd, non_blocking=True)
        torch.accelerator.synchronize()
        self.assertTrue(torch.equal(sd["k"].cpu(), cpu_sd["k"]))
        sd["k"] += 1
        self.assertFalse(torch.equal(sd["k"].cpu(), cpu_sd["k"]))
        _copy_state_dict(sd, cpu_sd, non_blocking=True)
        torch.accelerator.synchronize()
        self.assertTrue(torch.equal(sd["k"].cpu(), cpu_sd["k"]))


class TestCreateCpuStateDictStorageOffset(TestCase):
    def setUp(self):
        super().setUp()
        dist.init_process_group(backend="fake", rank=0, world_size=1, store=FakeStore())

    def tearDown(self):
        super().tearDown()
        dist.destroy_process_group()

    @parametrize("pin_memory", [False, True])
    @parametrize("offset", [0, 4])
    def test_create_and_copy_cpu_state_dict(self, offset, pin_memory):
        if pin_memory and not torch.accelerator.is_available():
            self.skipTest("pin_memory requires an accelerator")
        mesh = init_device_mesh("cpu", (1,))
        a, b = torch.arange(12.0), torch.arange(12.0) + 100
        two_tensor = TwoTensor(a[offset : offset + 4], b[offset : offset + 4])
        state_dict = {
            "dtensor": DTensor.from_local(
                a[offset : offset + 4], mesh, [Shard(0)], run_check=False
            ),
            "two_tensor": two_tensor,
            "dtensor_of_two_tensor": DTensor.from_local(
                two_tensor, mesh, [Shard(0)], run_check=False
            ),
        }
        cpu_state_dict = _create_cpu_state_dict(state_dict, pin_memory=pin_memory)
        dt_local = cpu_state_dict["dtensor_of_two_tensor"].to_local()
        self.assertIs(type(cpu_state_dict["dtensor"]), DTensor)
        self.assertIs(type(cpu_state_dict["two_tensor"]), TwoTensor)
        self.assertIs(type(dt_local), TwoTensor)
        if pin_memory:
            self.assertTrue(cpu_state_dict["dtensor"].to_local().is_pinned())
            self.assertTrue(cpu_state_dict["two_tensor"].a.is_pinned())
            self.assertTrue(cpu_state_dict["two_tensor"].b.is_pinned())
            self.assertTrue(dt_local.a.is_pinned())
            self.assertTrue(dt_local.b.is_pinned())

        _copy_state_dict(state_dict, cpu_state_dict)
        self.assertEqual(
            cpu_state_dict["dtensor"].to_local(), state_dict["dtensor"].to_local()
        )
        self.assertEqual(cpu_state_dict["two_tensor"].a, two_tensor.a)
        self.assertEqual(cpu_state_dict["two_tensor"].b, two_tensor.b)
        dt_local = cpu_state_dict["dtensor_of_two_tensor"].to_local()
        self.assertEqual(dt_local.a, two_tensor.a)
        self.assertEqual(dt_local.b, two_tensor.b)


instantiate_parametrized_tests(TestCreateCpuStateDictStorageOffset)


@unittest.skipIf(not TEST_XPU, "covers the page-rounded XPU pinning of shared memory")
class TestCreateCpuStateDictSharedPinnedXPU(TestCase):
    def test_share_and_pin(self):
        # Pinned memory is created once, kept alive for the copies and freed once: on some
        # drivers XPU host registration breaks when pinned ranges are freed and re-created.
        mp = torch.multiprocessing
        self.addCleanup(mp.set_sharing_strategy, mp.get_sharing_strategy())
        pin_utils = torch.xpu._pin_memory_utils
        numels = (1, 1025, 1048577)
        strategies = sorted(mp.get_all_sharing_strategies())
        state_dict = {
            f"w{n}": torch.arange(n, dtype=torch.float32, device="xpu") for n in numels
        }
        with (
            mock.patch.object(sys, "unraisablehook") as hook,
            mock.patch.object(
                pin_utils, "unpin_memory", wraps=pin_utils.unpin_memory
            ) as unpin,
        ):
            cpu_state_dicts = []
            for strategy in strategies:
                mp.set_sharing_strategy(strategy)
                with _skip_if_xpu_cannot_pin(self):
                    cpu_state_dicts.append(
                        _create_cpu_state_dict(
                            state_dict, share_memory=True, pin_memory=True
                        )
                    )
            for cpu_state_dict in cpu_state_dicts:
                _copy_state_dict(state_dict, cpu_state_dict, non_blocking=True)
            torch.xpu.synchronize()
            for cpu_state_dict in cpu_state_dicts:
                for k, v in state_dict.items():
                    self.assertTrue(cpu_state_dict[k].is_shared())
                    self.assertTrue(cpu_state_dict[k].is_pinned())
                    self.assertEqual(cpu_state_dict[k], v.cpu())
            unpin.assert_not_called()
            del cpu_state_dicts, cpu_state_dict
            gc.collect()
            self.assertEqual(unpin.call_count, len(strategies) * len(numels))
            for call in unpin.call_args_list:
                self.assertEqual(call.args[0] % mmap.PAGESIZE, 0)
        hook.assert_not_called()

    def test_pin_rejects_non_shared(self):
        with self.assertRaisesRegex(AssertionError, "share_memory_"):
            _pin_shared_memory(torch.empty(3))


if __name__ == "__main__":
    run_tests()
