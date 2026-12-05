# Owner(s): ["oncall: distributed"]

import copy
import functools
import itertools
import math
import os
import re
import tempfile
import unittest
import warnings
import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch._C._autograd import DeviceType
from torch._C._distributed_c10d import _SymmetricMemory
from torch.distributed._composable import checkpoint, replicate
from torch.distributed._composable.replicate_with_fsdp import (
    replicate as replicate_with_fsdp,
)
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
)
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    fully_shard,
    MixedPrecisionPolicy,
    OffloadPolicy,
    share_comm_ctx,
)
from torch.distributed.fsdp._fully_shard._all_gather_layout import (
    AllGatherFinalizeMetadata,
    AllGatherLayout,
    AllGatherOutputs,
    AllGatherParamMetadata,
)
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    _default_all_gather_output_fn,
    _default_reduce_scatter_input_fn,
    _div_if_needed,
    _get_gradient_divide_factors,
    AllGatherResult,
    DefaultAllGather,
    DefaultAllReduce,
    DefaultReduceScatter,
    foreach_all_gather,
    foreach_all_gather_copy_out,
    foreach_reduce,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    ShardPlacementResult,
    TrainingState,
)
from torch.distributed.fsdp._fully_shard._fsdp_init import (
    _get_post_forward_mesh_info,
    _init_default_fully_shard_mesh,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam, ShardedState
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    AllGatherState,
    FSDPCommContext,
    FSDPParamGroup,
)
from torch.distributed.fsdp.experimental import (
    all_gather_output_fn_with_native_copy,
    DefaultAllGatherLayout,
    reduce_scatter_input_fn_with_native_copy,
)
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.experimental import implicit_replication
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module
from torch.profiler import profile, ProfilerActivity
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import SM90OrLater, TEST_CUDA, TEST_MULTIGPU
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
    onlyCUDA,
)
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    PLATFORM_SUPPORTS_SYMM_MEM,
    requires_nccl_version,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_fsdp import (
    check_sharded_parity,
    DoubleLinear,
    FSDPTest,
    FSDPTestContinuous,
    FSDPTestMultiThread,
    MLP,
    patch_post_backward,
    patch_reshard,
    patch_unshard,
)
from torch.testing._internal.common_utils import (
    device_sleep,
    get_cycles_per_ms,
    instantiate_parametrized_tests,
    parametrize,
    requires_cuda_p2p_access,
    run_tests,
    skip_but_pass_in_sandcastle_if,
    skipIfTorchInductor,
    TEST_WITH_ROCM,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    FeedForward,
    ModelArgs,
    Transformer,
    TransformerBlock,
)
from torch.testing._internal.inductor_utils import skipCUDAIf
from torch.utils._python_dispatch import TorchDispatchMode


c10d_ops = torch.ops.c10d

# For recording FSDP events like unshard or post-backward
EventType = tuple[str, str, TrainingState]

from torch.testing._internal.common_fsdp import get_devtype


device = torch.device(get_devtype())
device_module = torch.get_device_module(device)


class TestFSDPCommContext(TestCase):
    def test_release_all_gather_state_for_comm_reuse_before_lazy_init(self):
        comm_ctx = FSDPCommContext()
        comm_ctx.all_gather_state = AllGatherState(MagicMock(), MagicMock())

        comm_ctx.release_all_gather_state_for_comm_reuse()

        self.assertIsNone(comm_ctx.all_gather_state)

    def test_release_all_gather_state_on_current_stream_before_lazy_init(self):
        comm_ctx = FSDPCommContext()
        comm_ctx.all_gather_state = AllGatherState(MagicMock(), MagicMock())

        comm_ctx.release_all_gather_state_on_current_stream()

        self.assertIsNone(comm_ctx.all_gather_state)

    def test_release_all_gather_state_for_comm_reuse_orders_comm_streams(self):
        comm_ctx = FSDPCommContext()
        event = MagicMock()
        comm_ctx.all_gather_copy_in_stream = MagicMock()
        comm_ctx.all_gather_stream = MagicMock()
        comm_ctx.all_gather_state = AllGatherState(MagicMock(), event)

        comm_ctx.release_all_gather_state_for_comm_reuse()

        for stream in (
            comm_ctx.all_gather_copy_in_stream,
            comm_ctx.all_gather_stream,
        ):
            stream.wait_event.assert_called_once_with(event)
        self.assertIsNone(comm_ctx.all_gather_state)

    def test_release_all_gather_state_on_current_stream(self):
        comm_ctx = FSDPCommContext()
        event = MagicMock()
        current_stream = MagicMock()
        comm_ctx.device_handle = MagicMock()
        comm_ctx.device_handle.current_stream.return_value = current_stream
        comm_ctx.all_gather_copy_in_stream = MagicMock()
        comm_ctx.all_gather_stream = MagicMock()
        comm_ctx.all_gather_state = AllGatherState(MagicMock(), event)

        comm_ctx.release_all_gather_state_on_current_stream()

        current_stream.wait_event.assert_called_once_with(event)
        comm_ctx.all_gather_copy_in_stream.wait_event.assert_not_called()
        comm_ctx.all_gather_stream.wait_event.assert_not_called()
        self.assertIsNone(comm_ctx.all_gather_state)

    def test_backward_prefetch_slices_predecessor_groups(self):
        comm_ctx = FSDPCommContext()

        def make_group(
            modules: tuple[object, ...], index: int, num_groups: int
        ) -> FSDPParamGroup:
            group = FSDPParamGroup.__new__(FSDPParamGroup)
            group.comm_ctx = comm_ctx
            group.modules = modules
            group._param_group_index = index
            group._num_param_groups = num_groups
            group._post_forward_indices = []
            group._training_state = TrainingState.PRE_BACKWARD
            return group

        s0 = make_group((object(),), 0, 1)
        s1 = make_group((object(),), 0, 1)
        mod_a, mod_b, mod_c = (object(),), (object(),), (object(),)
        a0, a1, a2 = (
            make_group(mod_a, 0, 3),
            make_group(mod_a, 1, 3),
            make_group(mod_a, 2, 3),
        )
        b0, b1 = make_group(mod_b, 0, 2), make_group(mod_b, 1, 2)
        c0 = make_group(mod_c, 0, 1)

        # Forward 0: S0 -> S1 -> S1 -> A (3 groups) -> B (2 groups) -> B -> C
        comm_ctx.mark_forward_start()
        for group in (s0, s1, s1, a0, a1, a2, b0, b1, b0, b1, c0):
            group._record_post_forward()
        self.assertEqual(comm_ctx._forward_start_indices, {0})

        prefetched: list[tuple[FSDPParamGroup, str]] = []
        with patch.object(
            FSDPParamGroup,
            "_prefetch_unshard",
            staticmethod(
                lambda target, pass_type: prefetched.append((target, pass_type))
            ),
        ):
            # Non-PRE_BACKWARD state returns without popping or prefetching.
            c0._training_state = TrainingState.IDLE
            c0._backward_prefetch()
            self.assertEqual(prefetched, [])
            self.assertEqual(c0._post_forward_indices, [10])
            c0._training_state = TrainingState.PRE_BACKWARD

            # Single-group C prefetches all groups of multi-group B in reverse.
            c0._backward_prefetch()
            self.assertEqual(prefetched, [(b1, "backward"), (b0, "backward")])
            self.assertEqual(c0._post_forward_indices, [])
            prefetched.clear()

            # Groups run in forward order (0..N-1) per FSDPState._pre_backward.
            # Second B sees previous B (same modules) -> skips.
            b0._backward_prefetch()
            b1._backward_prefetch()
            self.assertEqual(prefetched, [])

            # First B prefetches all 3 groups of A in reverse; group 0 skips.
            b0._backward_prefetch()
            self.assertEqual(prefetched, [])
            b1._backward_prefetch()
            self.assertEqual(
                prefetched, [(a2, "backward"), (a1, "backward"), (a0, "backward")]
            )
            self.assertEqual(b0._post_forward_indices, [])
            self.assertEqual(b1._post_forward_indices, [])
            prefetched.clear()

            # 3-group A triggers once on its last group (index 2) and prefetches S1.
            a0._backward_prefetch()
            a1._backward_prefetch()
            self.assertEqual(prefetched, [])
            a2._backward_prefetch()
            self.assertEqual(prefetched, [(s1, "backward")])
            prefetched.clear()
            for g in (a0, a1, a2):
                self.assertEqual(g._post_forward_indices, [])

            # Second S1 sees previous S1 (same modules) -> skips; first S1 -> S0.
            s1._backward_prefetch()
            self.assertEqual(prefetched, [])
            s1._backward_prefetch()
            self.assertEqual(prefetched, [(s0, "backward")])
            prefetched.clear()

            # First module S0 has module_start == 0; extra call hits empty guard.
            s0._backward_prefetch()
            s0._backward_prefetch()
            self.assertEqual(prefetched, [])
            self.assertEqual(s0._post_forward_indices, [])

            # Forward 1 starts with A -> B after Forward 0 (idempotent 0-record
            # marks before A do not disturb the boundary): B still prefetches A,
            # and A stops at its forward start boundary.
            comm_ctx.mark_forward_start()
            comm_ctx.mark_forward_start()
            for group in (a0, a1, a2, b0, b1):
                group._record_post_forward()
            self.assertEqual(comm_ctx._forward_start_indices, {0, 11})
            b0._backward_prefetch()
            b1._backward_prefetch()
            self.assertEqual(
                prefetched, [(a2, "backward"), (a1, "backward"), (a0, "backward")]
            )
            prefetched.clear()
            a0._backward_prefetch()
            a1._backward_prefetch()
            a2._backward_prefetch()
            self.assertEqual(prefetched, [])
            for g in (a0, a1, a2, b0, b1):
                self.assertEqual(g._post_forward_indices, [])

        # Direct post_forward_order.clear() self-heals on next mark_forward_start().
        comm_ctx.post_forward_order.clear()
        self.assertEqual(comm_ctx._forward_start_indices, {0, 11})
        comm_ctx.mark_forward_start()
        self.assertEqual(comm_ctx._forward_start_indices, {0})

        comm_ctx.clear_post_forward_order()
        self.assertEqual(comm_ctx.post_forward_order, [])
        self.assertEqual(comm_ctx._forward_start_indices, set())

    def test_backward_prefetch_multi_group_at_start(self):
        # A multi-group module at index 0 has curr_index > 0 on its last group
        # while module_start == 0; it must not wrap around to order[-1].
        comm_ctx = FSDPCommContext()

        def make_group(
            modules: tuple[object, ...], index: int, num_groups: int
        ) -> FSDPParamGroup:
            group = FSDPParamGroup.__new__(FSDPParamGroup)
            group.comm_ctx = comm_ctx
            group.modules = modules
            group._param_group_index = index
            group._num_param_groups = num_groups
            group._post_forward_indices = []
            group._training_state = TrainingState.PRE_BACKWARD
            return group

        mod_a = (object(),)
        a0, a1 = make_group(mod_a, 0, 2), make_group(mod_a, 1, 2)
        b0 = make_group((object(),), 0, 1)
        for group in (a0, a1, b0):
            group._record_post_forward()

        prefetched: list[FSDPParamGroup] = []
        with patch.object(
            FSDPParamGroup,
            "_prefetch_unshard",
            staticmethod(lambda target, _: prefetched.append(target)),
        ):
            a0._backward_prefetch()
            a1._backward_prefetch()
        self.assertEqual(prefetched, [])


class TestFullyShardCustomAllReduceErrors(TestCase):
    def test_invalid_parameter_groups(self):
        cases = [
            ([], None),
            ([MagicMock(), MagicMock()], "multiple param groups"),
            ([MagicMock(mesh_info=MagicMock(spec=FSDPMeshInfo))], "replication mesh"),
        ]
        for groups, message in cases:
            with self.subTest(message=message):
                model = MagicMock(spec=FSDPModule)
                model._get_fsdp_state.return_value._fsdp_param_groups = groups
                if message:
                    with self.assertRaisesRegex(ValueError, message):
                        FSDPModule.set_custom_all_reduce(model, DefaultAllReduce())
                else:
                    FSDPModule.set_custom_all_reduce(model, DefaultAllReduce())

    def test_default_all_reduce(self):
        tensor, group, work = MagicMock(), MagicMock(), MagicMock()
        for async_op in (False, True):
            with self.subTest(async_op=async_op):
                with patch.object(dist, "all_reduce", return_value=work) as all_reduce:
                    result = DefaultAllReduce()(
                        tensor, group, dist.ReduceOp.SUM, async_op=async_op
                    )
                self.assertIs(result, work)
                all_reduce.assert_called_once_with(
                    tensor, group=group, op=dist.ReduceOp.SUM, async_op=async_op
                )


class TestFullyShardCustomAllReduce(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 4

    def test_custom_all_reduce(self):
        self.run_subtests(
            {
                "use_custom_all_reduce": [False, True],
                "config": [
                    (torch.float32, False, None),
                    (torch.float32, True, None),
                    (torch.float16, False, None),
                    (torch.float32, True, 8.0),
                ],
            },
            self._test_custom_all_reduce,
        )

    def test_custom_all_reduce_replicate(self):
        self.run_subtests(
            {
                "use_custom_all_reduce": [False, True],
                "config": [
                    (torch.float32, False, None),
                    (torch.float16, False, None),
                ],
                "use_replicate": [True],
            },
            self._test_custom_all_reduce,
        )

    def _test_custom_all_reduce(
        self, use_custom_all_reduce: bool, config: tuple, use_replicate: bool = False
    ):
        reduce_dtype, force_sum_reduction, divide_factor = config
        mesh = init_device_mesh(
            "cpu",
            (4,) if use_replicate else (2, 2),
            mesh_dim_names=("replicate",) if use_replicate else ("replicate", "shard"),
        )
        model = nn.Linear(4, 4, bias=False, device="cpu")
        parallelize = replicate_with_fsdp if use_replicate else fully_shard
        parallelize(
            model, mesh=mesh, mp_policy=MixedPrecisionPolicy(reduce_dtype=reduce_dtype)
        )
        model.set_force_sum_reduction_for_comms(force_sum_reduction)
        if divide_factor is not None:
            model.set_gradient_divide_factor(divide_factor)
        custom_all_reduce = MagicMock(wraps=DefaultAllReduce())
        if use_custom_all_reduce:
            model.set_custom_all_reduce(custom_all_reduce)

        def hook(_tensor):
            self.assertEqual(custom_all_reduce.call_count, int(use_custom_all_reduce))

        all_reduce_hook = MagicMock(side_effect=hook)
        model.set_all_reduce_hook(all_reduce_hook)
        inp = torch.full((2, 4), float(self.rank + 1), device="cpu")
        model(inp).sum().backward()

        all_reduce_hook.assert_called_once()
        if use_custom_all_reduce:
            custom_all_reduce.assert_called_once()
            kwargs = custom_all_reduce.call_args.kwargs
            tensor, group, op = kwargs["tensor"], kwargs["group"], kwargs["op"]
            self.assertIs(group, mesh.get_group("replicate"))
            self.assertEqual(tensor.dtype, reduce_dtype)
            self.assertEqual(
                op,
                dist.ReduceOp.SUM
                if force_sum_reduction or reduce_dtype == torch.float16
                else dist.ReduceOp.AVG,
            )
            self.assertIs(all_reduce_hook.call_args.args[0], tensor)
        else:
            custom_all_reduce.assert_not_called()
        self.assertEqual(
            model.weight.grad.full_tensor(),
            torch.full((4, 4), 20.0 / (divide_factor or self.world_size), device="cpu"),
        )

    def test_custom_all_reduce_accumulation(self):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "shard"))
        model = nn.Linear(4, 4, bias=False, device="cpu")
        fully_shard(model, mesh=mesh)
        custom_all_reduce = MagicMock(wraps=DefaultAllReduce())
        model.set_custom_all_reduce(custom_all_reduce)
        hook = MagicMock()
        model.set_all_reduce_hook(hook)
        inp = torch.full((2, 4), float(self.rank + 1), device="cpu")

        model.set_requires_all_reduce(False)
        model(inp).sum().backward()
        custom_all_reduce.assert_not_called()
        hook.assert_not_called()
        model.set_requires_all_reduce(True)
        model(inp).sum().backward()
        custom_all_reduce.assert_called_once()
        hook.assert_called_once()
        self.assertEqual(model.weight.grad.full_tensor(), torch.full((4, 4), 10.0))

    def test_restore_default_all_reduce(self):
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replicate", "shard"))
        model = nn.Linear(4, 4, bias=False, device="cpu")
        fully_shard(model, mesh=mesh)
        custom_all_reduce = MagicMock(wraps=DefaultAllReduce())
        model.set_custom_all_reduce(custom_all_reduce)
        model.set_custom_all_reduce(None)
        self.assertIsInstance(
            model._get_fsdp_state()._fsdp_param_groups[0]._all_reduce_comm,
            DefaultAllReduce,
        )
        model(torch.full((2, 4), float(self.rank + 1), device="cpu")).sum().backward()
        custom_all_reduce.assert_not_called()
        self.assertEqual(model.weight.grad.full_tensor(), torch.full((4, 4), 5.0))


class TestFullyShardCollectiveOps(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 16

    @property
    def device(self) -> torch.device:
        return torch.device(device.type, 0)

    def _get_param_sizes(self) -> list[torch.Size]:
        # Cover dim0 < world_size (empty shards), dim0 == world_size // 2,
        # exact multiples, and dim0 > world_size with uneven padding.
        return [
            torch.Size([5, 33]),
            torch.Size([5]),
            torch.Size([8, 39]),
            torch.Size([8]),
            torch.Size([8, 8]),
            torch.Size([64, 8]),
            torch.Size([32]),
            torch.Size([17, 37]),
        ]

    def _init_params(self, param_sizes: list[torch.Size]) -> list[nn.Parameter]:
        torch.manual_seed(42)
        orig_params = [
            nn.Parameter(torch.randn(size, device=self.device)) for size in param_sizes
        ]
        # Since seed is per process, not per thread, we broadcast to ensure the
        # same original parameters across ranks
        for orig_param in orig_params:
            dist.broadcast(orig_param, src=0)
        return orig_params

    def _init_fsdp_param_group(
        self, params: list[nn.Parameter], reshard_after_forward: bool | int
    ):
        module = nn.ParameterList([param.detach().clone() for param in params])
        mesh_info = FSDPMeshInfo(_init_default_fully_shard_mesh(), shard_mesh_dim=0)
        post_forward_mesh_info = _get_post_forward_mesh_info(
            reshard_after_forward, mesh_info
        )
        fsdp_param_group = FSDPParamGroup(
            list(module.parameters()),
            (module,),
            mesh_info,
            post_forward_mesh_info,
            self.device,
            None,  # shard_placement_fn
            MixedPrecisionPolicy(),
            OffloadPolicy(),
        )
        fsdp_param_group.lazy_init()
        return fsdp_param_group

    @skip_if_lt_x_gpu(1)
    def test_all_gather_fp32(self):
        param_sizes = self._get_param_sizes()
        default_stream = device_module.current_stream()
        stream1, stream2 = (
            device_module.Stream(),
            device_module.Stream(),
        )
        for async_op, streams, reshard_after_forward in itertools.product(
            (False, True),
            ((default_stream, default_stream), (stream1, stream2)),
            (True, 4),
        ):
            all_gather_copy_in_stream, all_gather_stream = streams
            # Save test time by only testing reshard after forward as an int
            # for non-async and non-default streams (like in pre-backward)
            if type(reshard_after_forward) is int and (
                async_op or all_gather_stream is default_stream
            ):
                continue
            self._test_all_gather(
                param_sizes,
                reshard_after_forward=reshard_after_forward,
                async_op=async_op,
                all_gather_copy_in_stream=all_gather_copy_in_stream,
                all_gather_stream=all_gather_stream,
            )

    def _test_all_gather(
        self,
        param_sizes: list[torch.Size],
        reshard_after_forward: bool | int,
        async_op: bool,
        all_gather_copy_in_stream,
        all_gather_stream,
    ):
        def all_gather(fsdp_param_group: FSDPParamGroup, group: dist.ProcessGroup):
            all_gather_comm = DefaultAllGather()
            all_gather_result = foreach_all_gather(
                fsdp_param_group.fsdp_params,
                group,
                async_op=async_op,
                all_gather_copy_in_stream=all_gather_copy_in_stream,
                all_gather_stream=all_gather_stream,
                device=self.device,
                all_gather_comm=all_gather_comm,
            )
            fsdp_param_group._all_gather_buffers = foreach_all_gather_copy_out(
                all_gather_result,
                fsdp_params,
                group,
                fsdp_param_group._all_gather_buffers,
            )
            # Transition to unsharded state to register unsharded parameters
            for fsdp_param in fsdp_param_group.fsdp_params:
                fsdp_param.init_unsharded_param()
            fsdp_param_group._to_unsharded()

        def check_all_gathered_params(
            orig_params: list[nn.Parameter], module: nn.Module
        ):
            for orig_param, param in zip(orig_params, module.parameters()):
                self.assertIsInstance(param, torch.Tensor)
                self.assertIsInstance(param, nn.Parameter)
                self.assertEqual(param, orig_param.to(param.dtype))

        # Set up the reference parameters and construct the FSDP group
        orig_params = self._init_params(param_sizes)
        fsdp_param_group = self._init_fsdp_param_group(
            orig_params, reshard_after_forward
        )
        fsdp_params = fsdp_param_group.fsdp_params
        module = fsdp_param_group.modules[0]

        # Sanity check that the parameter sharding is as expected
        for orig_param, param in zip(orig_params, module.parameters()):
            self.assertTrue(isinstance(param, DTensor))
            self.assertEqual(param.full_tensor(), orig_param)

        # Run the foreach all-gather (including copy-in and copy-out)
        all_gather(fsdp_param_group, fsdp_param_group.mesh_info.shard_process_group)

        # Check all-gather correctness
        check_all_gathered_params(orig_params, module)

        # For reshard after after forward as an int, further test emulating the
        # pre-backward all-gather
        if type(reshard_after_forward) is not int:
            return
        fsdp_param_group._to_sharded_post_forward()
        # The post-forward shards were just cloned on the current stream; the
        # all-gather streams must wait for them, as unshard() does after reshard().
        current_stream = device_module.current_stream()
        all_gather_copy_in_stream.wait_stream(current_stream)
        all_gather_stream.wait_stream(current_stream)
        all_gather(
            fsdp_param_group,
            fsdp_param_group.post_forward_mesh_info.shard_process_group,
        )
        check_all_gathered_params(orig_params, module)

    @skip_if_lt_x_gpu(1)
    def test_reduce_scatter_fp32(self):
        param_sizes = self._get_param_sizes()
        default_stream = device_module.current_stream()
        stream = device_module.Stream()
        for reduce_scatter_stream in (default_stream, stream):
            self._test_reduce_scatter(
                param_sizes,
                reduce_scatter_stream=reduce_scatter_stream,
                reduce_scatter_dtype=torch.float32,
            )

    @skip_if_lt_x_gpu(1)
    def test_reduce_scatter_fp16(self):
        param_sizes = self._get_param_sizes()
        default_stream = torch.get_device_module(device).current_stream()
        stream = device_module.Stream()
        for reduce_scatter_stream in (default_stream, stream):
            self._test_reduce_scatter(
                param_sizes,
                reduce_scatter_stream=reduce_scatter_stream,
                reduce_scatter_dtype=torch.float16,
            )

    def _test_reduce_scatter(
        self,
        param_sizes: list[torch.Size],
        reduce_scatter_stream,
        reduce_scatter_dtype: torch.dtype,
    ):
        # Set up the reference parameters and construct the FSDP group
        orig_params = self._init_params(param_sizes)
        fsdp_param_group = self._init_fsdp_param_group(orig_params, True)
        fsdp_params = fsdp_param_group.fsdp_params
        fsdp_param_group.comm_ctx.lazy_init(self.device)

        # Run one unshard to initialize metadata
        fsdp_param_group.unshard()
        fsdp_param_group.wait_for_unshard()
        fsdp_param_group.reshard()

        # Run the foreach reduce-scatter (including copy-in and view-out)
        torch.manual_seed(42)
        # Keep sequential fp16 sums exactly representable in the threaded PG.
        unsharded_grads = [
            torch.ones_like(param) * (self.rank % 8) for param in orig_params
        ]
        reduced_grads = [grad.detach().clone() for grad in unsharded_grads]
        group = fsdp_param_group.mesh_info.shard_process_group
        self.assertEqual(group.size(), self.world_size)
        all_reduce_stream = device_module.Stream()
        comm = DefaultReduceScatter()
        (
            _,
            _,
            _,
            post_reduce_event,
            _,
            _,
            _,
        ) = foreach_reduce(
            fsdp_params,
            unsharded_grads,
            group,
            reduce_scatter_stream,
            comm,
            reduce_dtype=reduce_scatter_dtype,
            device=self.device,
            gradient_divide_factor=None,
            all_reduce_group=None,
            all_reduce_stream=all_reduce_stream,
            all_reduce_hook=None,
            all_reduce_grads=True,
            partial_reduce_output=None,
        )
        torch.get_device_module(device).current_stream().wait_event(post_reduce_event)

        # Check reduce-scatter correctness
        (
            predivide_factor,
            postdivide_factor,
            _,
            all_reduce_op,
        ) = _get_gradient_divide_factors(group, None, reduce_scatter_dtype)
        for grad in reduced_grads:
            _div_if_needed(grad, predivide_factor)
            dist.all_reduce(
                grad,
                group=group,
                op=all_reduce_op,
            )
            _div_if_needed(grad, postdivide_factor)
        for fsdp_param, reduced_grad in zip(fsdp_params, reduced_grads):
            sharded_grad = fsdp_param.sharded_param.grad
            self.assertIsInstance(sharded_grad, DTensor)
            self.assertEqual(sharded_grad.full_tensor(), reduced_grad)


class TestFullyShardChunkCatMixedDtype(TestCase):
    def test_numerics(self, device):
        bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32
        # Dim-0 sizes that need padding, multi-dim, and one large enough for
        # the vectorized cast
        sizes = [(5, 3), (7,), (2049, 2, 2)]
        # On CUDA: the fused kernel, a composite fallback, then the fused kernel
        # casting fp16
        for input_dtypes, noncontiguous in (
            ((bf16, fp32, bf16), False),
            ((bf16, fp32, bf16), True),
            ((fp16, fp32, fp16), False),
        ):
            tensors = [
                torch.randn(size, device=device, dtype=dtype)
                for size, dtype in zip(sizes, input_dtypes)
            ]
            if noncontiguous:
                tensors = [torch.cat([t, t], dim=-1)[..., ::2] for t in tensors]
                self.assertFalse(tensors[0].is_contiguous())
            expected = torch._chunk_cat([t.to(fp32) for t in tensors], 0, 4)
            out = torch.empty_like(expected)
            version = out._version
            torch.ops.fsdp.chunk_cat_mixed_dtype(tensors, 0, 4, out=out)
            self.assertEqual(out, expected, atol=0, rtol=0)
            # Autograd must see the in-place write to out
            self.assertGreater(out._version, version)

    @onlyCUDA
    def test_numerics_cast_alignments(self, device):
        # The fp32 input shifts the destination alignment of every chunk, and the
        # source alignment changes from chunk to chunk. Each chunk of the
        # low-precision input spans several cast blocks, and its last chunk is
        # one row, i.e. `width` elements, short. The (8, 1000) input with 5
        # chunks has a last chunk that is all padding.
        for dtype, num_chunks in itertools.product(
            (torch.bfloat16, torch.float16), (3, 5)
        ):
            base = torch.randn(num_chunks * 8012 + 8, device=device, dtype=dtype)
            cases = []
            for dst_offset, width in itertools.product(range(1, 5), range(1, 12)):
                num_rows = num_chunks * (8001 // width + 1) - 1
                offset = (width + dst_offset) % 8
                flat = base[offset : offset + num_rows * width]
                cases.append((dst_offset, flat.view(num_rows, width)))
            cases.append((1, torch.randn(8, 1000, device=device, dtype=dtype)))
            for dst_offset, low_precision in cases:
                tensors = [
                    torch.randn(num_chunks * dst_offset, device=device),
                    low_precision,
                ]
                expected = torch._chunk_cat([t.float() for t in tensors], 0, num_chunks)
                out = torch.full_like(expected, float("nan"))
                torch.ops.fsdp.chunk_cat_mixed_dtype(tensors, 0, num_chunks, out=out)
                msg = f"{dtype} {num_chunks} {dst_offset} {tuple(low_precision.shape)}"
                self.assertEqual(out, expected, atol=0, rtol=0, msg=msg)

    @onlyCUDA
    @largeTensorTest("1GB")
    def test_numerics_cast_several_units_per_thread(self, device):
        # 50M bf16 elements are enough for each thread to cast 4 units on GPUs
        # with up to 304 SMs. The fp32 input makes every chunk unaligned.
        num_chunks = 3
        tensors = [
            torch.randn(num_chunks, device=device),
            torch.randn(3 * 4194304 - 1, 4, device=device, dtype=torch.bfloat16),
        ]
        expected = torch._chunk_cat([t.float() for t in tensors], 0, num_chunks)
        out = torch.full_like(expected, float("nan"))
        torch.ops.fsdp.chunk_cat_mixed_dtype(tensors, 0, num_chunks, out=out)
        self.assertEqual(out, expected, atol=0, rtol=0)

    def test_numerics_with_leading_dims(self, device):
        bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32
        # Shard(1) and Shard(2) inputs next to a dim-0 input that needs padding
        sizes = [(5, 3), (2, 8, 3), (3, 2, 4)]
        num_leading_dims = [0, 1, 2]
        # On CUDA: the fused kernel copying, casting bf16, casting fp16, then the
        # composite fallback for two cast dtypes
        for input_dtypes in (
            (fp32, fp32, fp32),
            (bf16, fp32, bf16),
            (fp16, fp16, fp16),
            (bf16, fp16, fp32),
        ):
            tensors = [
                torch.randn(size, device=device, dtype=dtype)
                for size, dtype in zip(sizes, input_dtypes)
            ]
            # FSDP2's default reorder: each Shard(i) input's chunks along dim 0
            reordered = [
                torch.cat(torch.chunk(t, 4, dim=dim), dim=0) if dim else t
                for t, dim in zip(tensors, num_leading_dims)
            ]
            expected = torch._chunk_cat([t.to(fp32) for t in reordered], 0, 4)
            out = torch.empty_like(expected)
            version = out._version
            torch.ops.fsdp.chunk_cat_mixed_dtype(
                tensors, 0, 4, out=out, num_leading_dims=num_leading_dims
            )
            self.assertEqual(out, expected, atol=0, rtol=0)
            self.assertGreater(out._version, version)

    @onlyCUDA
    def test_kernels(self, device):
        bf16, fp32 = torch.bfloat16, torch.float32
        for size, num_leading_dims in (((8, 3), None), ((2, 8, 3), [1, 1])):
            tensors = [torch.randn(size, device=device, dtype=d) for d in (bf16, fp32)]
            out = torch.empty(2, tensors[0].numel(), device=device)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                torch.ops.fsdp.chunk_cat_mixed_dtype(
                    tensors, 0, 2, out=out, num_leading_dims=num_leading_dims
                )
                torch.cuda.synchronize()
            chunk_cat_kernels = [
                event.name
                for event in prof.events()
                if event.device_type == DeviceType.CUDA
                and "chunk_cat_cuda_kernel" in event.name
            ]
            # One launch copies the fp32 input and a second casts the bf16 one.
            # The composite fallback casts separately and launches _chunk_cat once.
            self.assertEqual(len(chunk_cat_kernels), 2, str(chunk_cat_kernels))


instantiate_device_type_tests(
    TestFullyShardChunkCatMixedDtype, globals(), only_for=("cpu", "cuda", "xpu")
)


class TestFullyShardNativeCollectiveCopy(TestCase):
    @parametrize("outer_size", [1, 2])
    def test_opcheck(self, device, outer_size):
        tensor = make_tensor((outer_size, 8, 3), device=device, dtype=torch.float32)
        packed = torch.stack([t.flatten() for t in torch.chunk(tensor, 4, dim=1)])
        torch.library.opcheck(
            torch.ops.fsdp._all_gather_copy_out_.default,
            ([torch.empty_like(tensor)], packed, [packed.size(1)], [outer_size], 4),
        )
        # Mixed dtypes chunked along dim 1, then flattened and chunked along dim 0
        tensors = [tensor, tensor.bfloat16()]
        for inputs, num_leading_dims in (
            (tensors, [1, 1]),
            ([t.flatten() for t in tensors], None),
        ):
            torch.library.opcheck(
                torch.ops.fsdp.chunk_cat_mixed_dtype.default,
                (inputs, 0, 4),
                {"out": packed.repeat(1, 2), "num_leading_dims": num_leading_dims},
            )

    @onlyCUDA
    def test_cuda_graph(self, device):
        tensor = make_tensor((128, 8, 3), device=device, dtype=torch.bfloat16)
        packed = tensor.new_empty((4, tensor.numel() // 4))
        output = torch.empty_like(tensor)

        def copy():
            torch.ops.fsdp.chunk_cat_mixed_dtype(
                [tensor], 0, 4, out=packed, num_leading_dims=[1]
            )
            torch.ops.fsdp._all_gather_copy_out_(
                [output], packed, [packed.size(1)], [128], 4
            )

        copy()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy()
        for _ in range(3):
            tensor.add_(1)
            graph.replay()
            # The round trip only matches if both copies replay on the new data
            self.assertEqual(output, tensor, atol=0, rtol=0)


instantiate_device_type_tests(
    TestFullyShardNativeCollectiveCopy, globals(), only_for=("cpu", "cuda", "xpu")
)


class TestFullyShardPythonCustomOpRegistrations(TestCase):
    # op -> the composite alias key its device-generic impl registers to
    OPS = {
        "fsdp::all_gather_copy_in": "CompositeExplicitAutogradNonFunctional",
        "fsdp::split_with_sizes_copy": "CompositeExplicitAutograd",
        "fsdp::chunk_cat": "CompositeExplicitAutograd",
        "fsdp::copy_": "CompositeExplicitAutograd",
    }

    def test_every_backend_has_a_kernel(self):
        backends = ["CPU", "CUDA", "XPU", "HPU", "MTIA", "PrivateUse1", "MPS", "Meta"]
        for op, alias_key in self.OPS.items():
            self.assertTrue(
                torch._C._dispatch_has_kernel_for_dispatch_key(op, alias_key), op
            )
            # The NonFunctional key leaves out the functional backends
            functional = [] if alias_key.endswith("NonFunctional") else ["XLA", "Lazy"]
            for key in backends + functional:
                self.assertTrue(
                    torch._C._dispatch_has_computed_kernel_for_dispatch_key(op, key),
                    f"{op} has no kernel for {key}",
                )

    def test_not_decomposed(self):
        # A CompositeImplicitAutograd kernel would decompose the ops before
        # functionalization and Inductor, which match on them
        for op in self.OPS:
            self.assertFalse(
                torch._C._dispatch_has_kernel_for_dispatch_key(
                    op, "CompositeImplicitAutograd"
                ),
                op,
            )
        self.assertTrue(
            torch._C._dispatch_has_kernel_for_dispatch_key(
                "fsdp::copy_", "Functionalize"
            )
        )

    def test_all_gather_copy_in_meta_skips_copy(self):
        # Inputs that don't match inp_split_sizes: only the copy would notice
        def call(device):
            inputs = [torch.empty(3, device=device)]
            output = torch.empty(8, device=device)
            return torch.ops.fsdp.all_gather_copy_in(inputs, output, [4], 4, 1)

        all_gather_input, all_gather_output = call("meta")
        self.assertEqual(all_gather_input.shape, (4,))
        self.assertEqual(all_gather_output.shape, (8,))
        with self.assertRaises(RuntimeError):
            call("cpu")


class TestFullyShardDefaultAllGatherOutputFn(TestCase):
    # Only uint8 buffers hold bytes, not those of other 1-byte dtypes such as int8
    @dtypes(torch.float32, torch.int8)
    @parametrize("byte_buffer", [False, True])
    def test_smaller_payload_fills_prefix(self, device, dtype, byte_buffer: bool):
        # Two ranks gather two elements each into an output sized for eight each
        output = torch.full((16,), -1.0, device=device, dtype=dtype)
        all_gather_output = torch.arange(4.0, device=device).to(dtype)
        if byte_buffer:
            all_gather_output = all_gather_output.view(torch.uint8)
        with warnings.catch_warnings():
            # e.g. the deprecated resize of a mismatched out=
            warnings.simplefilter("error")
            _default_all_gather_output_fn(
                all_gather_output,
                [output],
                split_sizes=[all_gather_output.numel() // 2],
                outer_sizes=[1],
                world_size=2,
            )
        expected = torch.tensor([0.0, 1, 2, 3] + [-1] * 12, device=device)
        self.assertEqual(output, expected.to(dtype))

    def test_byte_buffer_reassembles_typed_rows(self, device):
        # Mixed dtypes gather bytes: per rank, a (2, 2) chunk of a parameter
        # gathered along dim 1, then two bf16 tags
        base = torch.arange(4.0, device=device).view(2, 2)
        chunks = [base + 10 * rank for rank in range(2)]
        tags = [torch.full((2,), rank, device=device).bfloat16() for rank in range(2)]
        all_gather_output = torch.cat(
            [t.view(torch.uint8).view(-1) for pair in zip(chunks, tags) for t in pair]
        )
        outputs = [torch.empty(8, device=device), torch.empty_like(tags[0]).repeat(2)]
        cat_dtypes: list[torch.dtype] = []

        class RecordCatDtypes(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func == torch.ops.aten.cat.out:
                    cat_dtypes.append(kwargs["out"].dtype)
                return func(*args, **kwargs)

        with RecordCatDtypes(), warnings.catch_warnings():
            warnings.simplefilter("error")
            _default_all_gather_output_fn(
                all_gather_output,
                outputs,
                split_sizes=[16, 4],
                outer_sizes=[2, 1],
                world_size=2,
            )
        self.assertEqual(outputs[0].view(2, 4), torch.cat(chunks, dim=1))
        self.assertEqual(outputs[1], torch.cat(tags))
        # Typed rows get vectorized cat kernels that bytes may not
        self.assertEqual(cat_dtypes, [torch.float32])


instantiate_device_type_tests(
    TestFullyShardDefaultAllGatherOutputFn, globals(), only_for=("cpu", "cuda", "xpu")
)


class TestFullyShardNativeReduceScatterInputFn(TestCase):
    def test_noncontiguous_grads_match_default(self, device):
        # Noncontiguous gradients sharded on a nonzero dim take the default reorder
        grads = [torch.randn(8, 4, device=device).t(), torch.randn(4, 6, device=device)]
        outputs = []
        for input_fn in (
            _default_reduce_scatter_input_fn,
            reduce_scatter_input_fn_with_native_copy,
        ):
            output = torch.empty(56, device=device)
            unsharded_grads = [grad.clone() for grad in grads]
            input_fn(unsharded_grads, shard_dims=[1, 1], world_size=2)(output)
            outputs.append(output)
        self.assertEqual(outputs[0], outputs[1])

    def test_uneven_grads_raise(self, device):
        # 5 columns over 4 ranks need padding, which the native copy-in doesn't
        # write, so it raises on every rank before the reduce-scatter
        grad = torch.randn(2, 5, device=device)
        with self.assertRaisesRegex(
            NotImplementedError,
            "does not support gradients sharded unevenly on dim 1: size \\(2, 5\\)",
        ):
            reduce_scatter_input_fn_with_native_copy(
                [grad], shard_dims=[1], world_size=4
            )


instantiate_device_type_tests(
    TestFullyShardNativeReduceScatterInputFn, globals(), only_for=("cpu", "cuda", "xpu")
)


class TestFullyShardCollectiveCopies(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(1)
    def test_single_rank_copy(self):
        # A size-1 shard mesh copies each sharded parameter into its output
        mesh = init_device_mesh(
            device.type,
            (self.world_size, 1),
            mesh_dim_names=("replicate", "shard"),
        )["shard"]

        def init_models():
            model = nn.Sequential(
                nn.Linear(8, 8, device=device), nn.Linear(8, 8, device=device)
            )
            ref_model = copy.deepcopy(model)
            for module in (*model, model):
                fully_shard(module, mesh=mesh)
            return model, ref_model

        inp = torch.randn((2, 8), device=device)
        # The inner modules all-gather again in backward, keeping version counters
        model, ref_model = init_models()
        for _ in range(2):
            model(inp).sum().backward()
            ref_model(inp).sum().backward()
            check_sharded_parity(self, ref_model, model)
        # Outputs created under inference mode have no version counter
        model, ref_model = init_models()
        with torch.inference_mode():
            for _ in range(2):
                self.assertEqual(model(inp), ref_model(inp))

    @skip_if_lt_x_gpu(1)
    def test_single_rank_unshard_casts_once(self):
        # Unsharding casts the shards straight into the unsharded parameters
        mesh = init_device_mesh(
            device.type,
            (self.world_size, 1),
            mesh_dim_names=("replicate", "shard"),
        )["shard"]
        model = fully_shard(
            nn.Linear(16, 33, device=device),
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
        )
        ops = []

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                ops.append(func)
                return func(*args, **(kwargs or {}))

        with RecordOps():
            model.unshard()
        # One copy for each of the weight and bias, and no separate casts
        self.assertNotIn(torch.ops.aten._to_copy.default, ops)
        self.assertEqual(ops.count(torch.ops.aten.copy_.default), 2)
        for fsdp_param in model._get_fsdp_state()._fsdp_param_group.fsdp_params:
            self.assertEqual(
                fsdp_param.unsharded_param,
                fsdp_param.sharded_param.to_local().to(torch.bfloat16),
                atol=0,
                rtol=0,
            )

    @skip_if_lt_x_gpu(1)
    def test_copy_fns(self):
        # Records what FSDP passes its copy functions, which delegate to the defaults
        model = nn.Sequential(
            nn.Linear(8, 8, device=device), nn.Linear(8, 4, device=device)
        )
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model)
        fully_shard(model, shard_placement_fn=lambda param: Shard(param.ndim - 1))
        all_gather_calls: list[dict[str, object]] = []
        copy_in_numels: list[int] = []
        grad_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        num_alive_grads: list[int] = []

        def all_gather_output_fn(output, outputs, **sizes):
            self.assertFalse(torch.is_grad_enabled())
            all_gather_calls.append(sizes)
            _default_all_gather_output_fn(output, outputs, **sizes)

        def reduce_scatter_input_fn(unsharded_grads, shard_dims, world_size):
            # Copies that only the returned copy-in holds
            grads = [grad.clone() for grad in unsharded_grads]
            copy_in = _default_reduce_scatter_input_fn(
                grads, shard_dims=shard_dims, world_size=world_size
            )
            grad_refs[:] = [weakref.ref(grad) for grad in grads]

            def recording_copy_in(reduce_scatter_input):
                copy_in_numels.append(reduce_scatter_input.numel())
                copy_in(reduce_scatter_input)

            return recording_copy_in

        class CountingReduceScatter(DefaultReduceScatter):
            def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
                num_alive_grads.append(sum(ref() is not None for ref in grad_refs))
                return super().__call__(
                    output_tensor, input_tensor, group, op, async_op
                )

        num_copy_ins = 0

        class CountingLayout(DefaultAllGatherLayout):
            def copy_in(self, *args):
                nonlocal num_copy_ins
                num_copy_ins += 1
                return super().copy_in(*args)

        model.set_all_gather_layout(CountingLayout(all_gather_output_fn))
        group = fully_shard.state(model)._fsdp_param_group
        group._prepare_reduce_scatter_inputs = reduce_scatter_input_fn
        model.set_custom_reduce_scatter(CountingReduceScatter())
        inp = torch.randn((2, 8), device=device)
        model(inp).sum().backward()
        ref_model(inp).sum().backward()
        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            dist.all_reduce(ref_param.grad)
            ref_param.grad.div_(self.world_size)
            self.assertEqual(param.grad.full_tensor(), ref_param.grad)
        # The Shard(1) weights' padded sharded sizes are (8, 2) and (4, 2)
        sizes = {"split_sizes": [16, 2, 8, 1], "outer_sizes": [8, 1, 4, 1]}
        self.assertEqual(all_gather_calls, [{**sizes, "world_size": self.world_size}])
        # The default layout's subclass packs the input and keeps per-output buffers
        self.assertEqual(num_copy_ins, 1)
        outputs = [t for p in group.fsdp_params for t in p.all_gather_outputs]
        for buf, out in zip(group._all_gather_buffers.tensors, outputs, strict=True):
            self.assertIs(buf, out)
        self.assertEqual(copy_in_numels, [27 * self.world_size])
        # FSDP frees the copy-in and its gradient copies before the reduce-scatter
        self.assertEqual(num_alive_grads, [0])
        # A callback with the 2.15 signature fails instead of misreading arguments
        group._prepare_reduce_scatter_inputs = (
            lambda fsdp_params, unsharded_grads, world_size: None
        )
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument"):
            model(inp).sum().backward()
        # The defaults take the sizes by keyword too
        with self.assertRaisesRegex(TypeError, "positional"):
            _default_reduce_scatter_input_fn([], [], 1)
        with self.assertRaisesRegex(TypeError, "positional"):
            _default_all_gather_output_fn(torch.empty(0), [], [], [], 1)

    @skip_if_lt_x_gpu(1)
    def test_post_forward_shard_dim1_parity(self):
        # Post-forward shards are flat, and an empty one needs no divisible dim 0
        model = nn.Sequential(
            nn.Linear(16, 8, bias=False, device=device),
            nn.Linear(8, 4, bias=False, device=device),
        )
        empty = nn.Parameter(torch.empty(3, 0, device=device), requires_grad=False)
        model.register_parameter("empty", empty)
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model)
        fully_shard(
            model, reshard_after_forward=2, shard_placement_fn=lambda param: Shard(1)
        )
        # The input gradient reads the all-gathered first weight
        inp = torch.randn((2, 16), device=device, requires_grad=True)
        ref_inp = inp.detach().clone().requires_grad_()
        model(inp).sum().backward()
        ref_model(ref_inp).sum().backward()
        self.assertEqual(inp.grad, ref_inp.grad)
        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            if ref_param.grad is None:
                continue
            dist.all_reduce(ref_param.grad)
            ref_param.grad.div_(self.world_size)
            self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    @skip_if_lt_x_gpu(1)
    def test_post_forward_shard_dim1_needs_divisible_dim0(self):
        # Post-forward shards chunk dim 0, which 2 ranks cannot split into 3 rows
        def init_model():
            model = nn.Sequential(
                nn.Linear(8, 4, bias=False, device=device),
                nn.Linear(4, 3, bias=False, device=device),
            )
            fully_shard(
                model,
                reshard_after_forward=2,
                shard_placement_fn=lambda param: Shard(1),
            )
            return model

        inp = torch.randn((2, 8), device=device)
        model = init_model()
        msg = "Resharding the Shard(1) parameter 1.weight to 2 ranks after forward requires dim 0 of its size (3, 4) to be divisible by 2"
        with self.assertRaisesRegex(NotImplementedError, re.escape(msg)):
            model(inp)
        # FSDP checks every parameter before resharding any
        fsdp_params = fully_shard.state(model)._fsdp_param_group.fsdp_params
        sharded_states = [fsdp_param.sharded_state for fsdp_param in fsdp_params]
        self.assertEqual(sharded_states, [ShardedState.UNSHARDED] * 2)
        # Configurations that never reshard to the post-forward mesh still work
        model = init_model()
        model.set_reshard_after_forward(True)
        model(inp).sum().backward()

    @skip_if_lt_x_gpu(1)
    def test_all_gather_output_fn_skipped_when_empty(self):
        # See Note [All-gather output fn]
        model = nn.Linear(0, 4, bias=False, device=device)
        fully_shard(model, reshard_after_forward=True)
        calls = []
        model.set_all_gather_layout(
            DefaultAllGatherLayout(lambda *args, **kwargs: calls.append(args))
        )
        with torch.no_grad():
            for _ in range(2):
                model(torch.randn((2, 0), device=device))
        self.assertEqual(calls, [])

    @skip_if_lt_x_gpu(1)
    def test_post_forward_shards_keep_their_mesh(self):
        # Post-forward shards are all-gathered over the mesh they were resharded to
        inp = torch.randn((2, 8), device=device)
        for reshard_after_forward in (True, False):
            model = nn.Linear(8, 8, device=device)
            for param in model.parameters():
                dist.broadcast(param.detach(), src=0)
            ref_model = copy.deepcopy(model)
            fully_shard(model, reshard_after_forward=2)
            with torch.no_grad():
                model(inp)
            model.set_reshard_after_forward(reshard_after_forward)
            group = fully_shard.state(model)._fsdp_param_group
            self.assertEqual(group._all_gather_process_group.size(), 2)
            self.assertEqual(model(inp), ref_model(inp))

    @skip_if_lt_x_gpu(1)
    def test_post_forward_reshard_dtensor(self):
        # A size-1 TP dim keeps the post-forward mesh the same on every rank
        mesh = init_device_mesh(device.type, (4, 1), mesh_dim_names=("dp", "tp"))
        model = nn.Sequential(nn.Linear(8, 8, device=device))
        parallelize_module(model[0], mesh["tp"], ColwiseParallel())
        fully_shard(model, mesh=mesh["dp"], reshard_after_forward=2)
        msg = "Resharding 0.weight to smaller mesh is not supported for DTensor parameters yet"
        with self.assertRaisesRegex(NotImplementedError, re.escape(msg)):
            model(torch.randn((2, 8), device=device))
        # Direct callers of to_sharded_post_forward hit the same limit
        fsdp_param = fully_shard.state(model)._fsdp_param_group.fsdp_params[0]
        with self.assertRaisesRegex(NotImplementedError, "not supported for DTensor"):
            fsdp_param.to_sharded_post_forward()

    @skip_if_lt_x_gpu(1)
    def test_reduce_scatter_input_fn_setter(self):
        # The native copy-in passes num_leading_dims and the default one does not
        num_leading_dims: list[list[int] | None] = []

        class RecordCopyIns(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func == torch.ops.fsdp.chunk_cat_mixed_dtype.default:
                    num_leading_dims.append(kwargs.get("num_leading_dims"))
                return func(*args, **kwargs)

        model = nn.Sequential(
            nn.Linear(8, 8, bias=False, device=device),
            nn.Linear(8, 8, bias=False, device=device),
        )
        for module in (model[0], model):
            fully_shard(module, shard_placement_fn=lambda param: Shard(1))
        inp = torch.randn((2, 8), device=device)

        def record_copy_ins():
            num_leading_dims.clear()
            loss = model(inp).sum()
            with RecordCopyIns():
                loss.backward()
            return num_leading_dims

        # Backward reduce-scatters the root's weight before model[0]'s
        model.set_reduce_scatter_input_fn(reduce_scatter_input_fn_with_native_copy)
        self.assertEqual(record_copy_ins(), [[1], [1]])
        model.set_reduce_scatter_input_fn(None, recurse=False)
        self.assertEqual(record_copy_ins(), [None, [1]])
        model.set_reduce_scatter_input_fn(None)
        self.assertEqual(record_copy_ins(), [None, None])


class _RecordFuncs(TorchDispatchMode):
    """Records the ops that run under it and returns their list on entry."""

    def __enter__(self) -> list[torch._ops.OpOverload]:
        super().__enter__()
        self.funcs: list[torch._ops.OpOverload] = []
        return self.funcs

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.funcs.append(func)
        return func(*args, **(kwargs or {}))


class TestFullyShardSingleRank(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    def _shard_mesh(self) -> DeviceMesh:
        # A size-1 shard group inside a world of 2
        return init_device_mesh(
            device.type, (self.world_size, 1), mesh_dim_names=("replicate", "shard")
        )["shard"]

    def _init_models(
        self,
        dtype: torch.dtype = torch.float32,
        bias_grad_dtype: torch.dtype | None = None,
        **fully_shard_kwargs,
    ) -> tuple[nn.Module, nn.Module]:
        # The reference takes foreach_reduce since its input fn is not the default
        model = nn.Sequential(
            nn.Linear(16, 33, device=device, dtype=dtype),
            nn.ReLU(),
            nn.Linear(33, 7, device=device, dtype=dtype),
        )
        # Gets no gradient in forward
        model[0].register_parameter(
            "unused", nn.Parameter(torch.randn(5, device=device, dtype=dtype))
        )
        ref_model = copy.deepcopy(model)
        for module in (model, ref_model):
            if bias_grad_dtype is not None:  # deepcopy does not copy it
                module[2].bias.grad_dtype = bias_grad_dtype
            for submodule in (module[0], module[2], module):
                fully_shard(
                    submodule,
                    shard_placement_fn=lambda param: Shard(param.ndim - 1),
                    **fully_shard_kwargs,
                )
        ref_model.set_reduce_scatter_input_fn(
            functools.partial(_default_reduce_scatter_input_fn)
        )
        return model, ref_model

    def _check_parity(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        dtype: torch.dtype,
        num_sync_microbatches: int = 3,
    ) -> None:
        """Trains both models and checks that they match bitwise. Only the last
        ``num_sync_microbatches`` of 3 microbatches reduce gradients."""
        optims = [
            # Plain SGD supports gradients with a dtype other than the parameter's
            torch.optim.SGD(module.parameters(), lr=1e-2, foreach=False)
            for module in (model, ref_model)
        ]
        hook_grads: list[list[torch.Tensor]] = [[], []]
        for module, grads in zip((model, ref_model), hook_grads):
            for param in module.parameters():
                param.register_post_accumulate_grad_hook(
                    lambda param, grads=grads: grads.append(
                        param.grad.to_local().clone()
                    )
                )
        generator = torch.Generator(device).manual_seed(self.rank)
        # Covers new sharded gradients and adds into zeroed ones
        for set_to_none in (True, False, True):
            for microbatch in range(3):
                inp = torch.randn(4, 16, device=device, generator=generator).to(dtype)
                sync = microbatch >= 3 - num_sync_microbatches
                losses, copy_ins = [], []
                for module in (model, ref_model):
                    module.set_requires_gradient_sync(sync)
                    losses.append(module(inp).sum())
                    with _RecordFuncs() as funcs:
                        losses[-1].backward()
                    copy_ins.append(
                        funcs.count(torch.ops.fsdp.chunk_cat_mixed_dtype.default)
                    )
                self.assertEqual(losses[0], losses[1], atol=0, rtol=0)
                # Only the reference copies into reduce-scatter inputs
                self.assertEqual(copy_ins, [0, 2 if sync else 0])
            for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                if (
                    ref_param.grad is None
                ):  # unused without reduce_scatter_unused_params
                    self.assertIsNone(param.grad)
                    continue
                grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
                self.assertEqual(grad.dtype, ref_grad.dtype)
                self.assertEqual(grad.stride(), ref_grad.stride())
                self.assertEqual(grad, ref_grad, atol=0, rtol=0)
            for optim in optims:
                optim.step()
                optim.zero_grad(set_to_none=set_to_none)
        self.assertEqual(len(hook_grads[0]), len(hook_grads[1]))
        self.assertEqual(hook_grads[0], hook_grads[1], atol=0, rtol=0)
        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            self.assertEqual(param.to_local(), ref_param.to_local(), atol=0, rtol=0)

    @skip_if_lt_x_gpu(1)
    def test_single_rank_matches_reduce_scatter_path(self):
        self.run_subtests(
            {
                # (orig_dtype, param_dtype, reduce_dtype)
                "dtypes": [
                    (torch.float32, None, None),
                    (torch.float32, None, torch.bfloat16),
                    (torch.float32, torch.bfloat16, torch.float32),
                    (torch.float32, torch.bfloat16, torch.bfloat16),
                    (torch.float32, torch.float16, torch.float16),
                    (torch.bfloat16, None, torch.float32),
                ],
                # (gradient divide factor, sum-only reductions)
                "division": [(None, False), (3.0, False), (3.0, True)],
            },
            self._test_single_rank_matches_reduce_scatter_path,
        )

    def _test_single_rank_matches_reduce_scatter_path(
        self,
        dtypes: tuple[torch.dtype, torch.dtype | None, torch.dtype | None],
        division: tuple[float | None, bool],
    ):
        orig_dtype, param_dtype, reduce_dtype = dtypes
        divide_factor, force_sum = division
        model, ref_model = self._init_models(
            orig_dtype,
            mesh=self._shard_mesh(),
            mp_policy=MixedPrecisionPolicy(param_dtype, reduce_dtype),
        )
        for module in (model, ref_model):
            for submodule in (module[0], module[2]):
                if divide_factor is not None:
                    submodule.set_gradient_divide_factor(divide_factor)
                submodule.set_force_sum_reduction_for_comms(force_sum)
        self._check_parity(model, ref_model, param_dtype or orig_dtype)

    @skip_if_lt_x_gpu(1)
    def test_single_rank_mixed_grad_dtypes(self):
        # A bf16 bias gradient next to fp32 gradients in one group, zero gradients
        # for an unused parameter, and gradients accumulated without sync
        self.run_subtests(
            {"num_sync_microbatches": [3, 1]},
            self._test_single_rank_mixed_grad_dtypes,
        )

    def _test_single_rank_mixed_grad_dtypes(self, num_sync_microbatches: int):
        model, ref_model = self._init_models(
            bias_grad_dtype=torch.bfloat16,
            mesh=self._shard_mesh(),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
        )
        for module in (model, ref_model):
            module.set_reduce_scatter_unused_params(True)
        for module in (model, ref_model):
            self.assertEqual(module[2].bias.grad_dtype, torch.bfloat16)
        self._check_parity(model, ref_model, torch.bfloat16, num_sync_microbatches)

    @skip_if_lt_x_gpu(1)
    def test_single_rank_grads_do_not_alias(self):
        # Without casts or divisions, new sharded gradients copy the unsharded ones
        model, ref_model = self._init_models(mesh=self._shard_mesh())
        inp = torch.randn(4, 16, device=device)
        for module in (model, ref_model):
            loss = module(inp).sum()
            unsharded_grads: list[torch.Tensor] = []
            for state in (module[0]._get_fsdp_state(), module[2]._get_fsdp_state()):
                for fsdp_param in state._fsdp_param_group.fsdp_params:
                    fsdp_param.unsharded_param.register_post_accumulate_grad_hook(
                        lambda param: unsharded_grads.append(param.grad)
                    )
            loss.backward()
            self.assertTrue(unsharded_grads)
            for grad in unsharded_grads:
                grad.fill_(float("nan"))
        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            if ref_param.grad is not None:
                self.assertEqual(param.grad.to_local(), ref_param.grad.to_local())

    @skip_if_lt_x_gpu(1)
    def test_single_rank_hook_reads_grad_before_free(self):
        # A hook that reads the gradient late on the reduce-scatter stream and
        # then drops it, as an optimizer step in backward does, reads the same
        # values as on the buffered path. The gradients are large enough that
        # the next group's copies reuse their blocks once freed.
        dim = 1024
        model = nn.Sequential(
            *(nn.Linear(dim, dim, bias=False, device=device) for _ in range(2))
        )
        ref_model = copy.deepcopy(model)
        for module in (model, ref_model):
            for submodule in (module[0], module[1], module):
                fully_shard(submodule, mesh=self._shard_mesh())
        ref_model.set_reduce_scatter_input_fn(
            functools.partial(_default_reduce_scatter_input_fn)
        )
        inp = torch.randn(4, dim, device=device)
        hook_grads: list[list[torch.Tensor]] = [[], []]
        num_copy_ins: list[int] = []
        for module, grads in zip((model, ref_model), hook_grads):

            def hook(param: nn.Parameter, grads=grads) -> None:
                device_sleep(device.type, 100_000_000)
                grads.append(param.grad.to_local().clone())
                param.grad = None

            for param in module.parameters():
                param.register_post_accumulate_grad_hook(hook)
            loss = module(inp).sum()
            with _RecordFuncs() as funcs:
                loss.backward()
            num_copy_ins.append(
                funcs.count(torch.ops.fsdp.chunk_cat_mixed_dtype.default)
            )
        device_module.synchronize()
        # Only the reference takes the buffered path
        self.assertEqual(num_copy_ins, [0, 2])
        self.assertEqual(len(hook_grads[0]), 2)
        self.assertEqual(hook_grads[0], hook_grads[1], atol=0, rtol=0)

    @skip_if_lt_x_gpu(1)
    def test_single_rank_zero_numel_params(self):
        # The weight of nn.Linear(0, 3) is (3, 0), with sharded size (0, 0) on
        # Shard(0). There is no reference model: the buffered path fails on
        # zero-numel gradients in chunk_cat.
        model = nn.Sequential(
            nn.Linear(0, 3, device=device), nn.Linear(3, 0, device=device)
        )
        fully_shard(model, mesh=self._shard_mesh())
        # New sharded gradients, then adds into them
        for _ in range(2):
            model(torch.randn(4, 0, device=device)).sum().backward()
        for fsdp_param in model._get_fsdp_state()._fsdp_param_group.fsdp_params:
            grad = fsdp_param.sharded_param.grad.to_local()
            self.assertEqual(grad.shape, fsdp_param.sharded_size)
            self.assertEqual(grad.stride(), fsdp_param.contiguous_sharded_stride)

    @skip_if_lt_x_gpu(1)
    def test_single_rank_reduce_fallbacks(self):
        # Returns how many reduce-scatter copy-ins one backward runs
        def num_copy_ins(model: FSDPModule) -> int:
            loss = model(torch.randn(2, 8, device=device)).sum()
            with _RecordFuncs() as funcs:
                loss.backward()
            return funcs.count(torch.ops.fsdp.chunk_cat_mixed_dtype.default)

        def init_model(**kwargs: object) -> FSDPModule:
            linear_device = "cpu" if "offload_policy" in kwargs else device
            kwargs.setdefault("mesh", self._shard_mesh())
            return fully_shard(nn.Linear(8, 8, device=linear_device), **kwargs)

        model = init_model()
        self.assertEqual(num_copy_ins(model), 0)
        model.set_allocate_memory_from_process_group_for_comm(True)
        self.assertEqual(num_copy_ins(model), 0)

        # A size-1 group never calls the comm, so any comm takes the fast path
        class CustomReduceScatter(DefaultReduceScatter):
            pass

        model.set_custom_reduce_scatter(CustomReduceScatter())
        self.assertEqual(num_copy_ins(model), 0)

        model = init_model()
        model.set_reduce_scatter_input_fn(reduce_scatter_input_fn_with_native_copy)
        self.assertEqual(num_copy_ins(model), 1)

        model = init_model()
        model.set_all_reduce_hook(lambda output: None)
        self.assertEqual(num_copy_ins(model), 1)

        model = init_model(offload_policy=CPUOffloadPolicy())
        self.assertEqual(num_copy_ins(model), 1)

        # HSDP with a size-1 shard dim all-reduces over the replicate dim
        mesh = init_device_mesh(
            device.type, (self.world_size, 1), mesh_dim_names=("replicate", "shard")
        )
        self.assertEqual(num_copy_ins(init_model(mesh=mesh)), 1)


class TestFullyShardCustomAllocation(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    @parametrize("shard_dim", [0, 1])
    @parametrize(
        "collective,native_copy",
        [
            ("all_gather", False),
            ("all_gather", True),
            ("reduce_scatter", False),
            ("reduce_scatter", True),
        ],
    )
    def test_strided_allocation(self, device, shard_dim, collective, native_copy):
        test_case = self
        model = nn.Linear(8, 4, bias=False, device=device)
        dist.broadcast(model.weight.detach(), src=0)
        reference = copy.deepcopy(model)
        shard_numel = model.weight.numel() // self.world_size
        num_strided_allocations = 0

        class StridedAlloc:
            def allocate(self, size, *, dtype, device):
                nonlocal num_strided_allocations
                # FSDP views the reduced gradient with contiguous strides.
                if collective == "reduce_scatter" and size == (shard_numel,):
                    return torch.empty(size, dtype=dtype, device=device)
                num_strided_allocations += 1
                buffer = torch.empty((*size, 2), dtype=dtype, device=device)[..., 0]
                test_case.assertFalse(buffer.is_contiguous())
                return buffer

        class StridedAllGather(StridedAlloc, DefaultAllGather):
            def __call__(self, output_tensor, input_tensor, group, async_op=False):
                output = torch.empty_like(output_tensor)
                super().__call__(output, input_tensor.contiguous(), group)
                output_tensor.copy_(output)

        class StridedReduceScatter(StridedAlloc, DefaultReduceScatter):
            def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
                output = torch.empty_like(output_tensor)
                super().__call__(output, input_tensor.contiguous(), group, op)
                output_tensor.copy_(output)

        fully_shard(
            model,
            mesh=init_device_mesh(torch.device(device).type, (self.world_size,)),
            shard_placement_fn=lambda param: Shard(shard_dim),
        )
        if collective == "all_gather":
            model.set_custom_all_gather(StridedAllGather())
            if native_copy:
                model.set_all_gather_layout(
                    DefaultAllGatherLayout(all_gather_output_fn_with_native_copy)
                )
        else:
            model.set_custom_reduce_scatter(StridedReduceScatter())
            if native_copy:
                model.set_reduce_scatter_input_fn(
                    reduce_scatter_input_fn_with_native_copy
                )
        native_ops = {
            "all_gather": torch.ops.fsdp._all_gather_copy_out_.default,
            "reduce_scatter": torch.ops.fsdp.chunk_cat_mixed_dtype.default,
        }

        class RecordCopies(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                # The default copy-in calls chunk_cat_mixed_dtype without
                # num_leading_dims
                is_default_copy_in = (
                    func == native_ops["reduce_scatter"]
                    and kwargs.get("num_leading_dims") is None
                )
                if func in native_counts and not is_default_copy_in:
                    native_counts[func] += 1
                return func(*args, **kwargs)

        optim = torch.optim.SGD(model.parameters(), lr=0.1)
        reference_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
        for iteration in range(2):
            # Distinct values make a reordered copy change the results
            inp = torch.arange(16.0, device=device).view(2, 8) + self.rank + iteration
            expected = reference(inp)
            expected.sum().backward()
            native_counts = dict.fromkeys(native_ops.values(), 0)
            with RecordCopies():
                actual = model(inp)
                actual.sum().backward()
            self.assertEqual(actual, expected)
            for direction, op in native_ops.items():
                self.assertEqual(
                    native_counts[op] > 0, native_copy and direction == collective
                )
            dist.all_reduce(reference.weight.grad)
            reference.weight.grad.div_(self.world_size)
            self.assertEqual(model.weight.grad.full_tensor(), reference.weight.grad)
            optim.step()
            reference_optim.step()
            optim.zero_grad()
            reference_optim.zero_grad()
        self.assertGreater(num_strided_allocations, 0)


instantiate_device_type_tests(
    TestFullyShardCustomAllocation, globals(), only_for=("cpu", "cuda", "xpu")
)


class _FullyShardPrefetchBase:
    @property
    def world_size(self) -> int:
        return min(4, torch.get_device_module(device).device_count())

    def _test_backward_prefetch_forward_backward(
        self,
        reshard_after_forward: bool | int | None,
        checkpoint_impl: str | None,
    ):
        n_layers = 3
        model, optim, inp = self._init_transformer(
            n_layers, reshard_after_forward, checkpoint_impl
        )
        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        # Check the order for normal 1 forward, 1 backward, 1 optimizer step
        with (
            patch_unshard(unshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            for iter_idx in range(3):
                loss = model(inp)
                expected_events = [
                    ("unshard", "", TrainingState.FORWARD),  # root
                    ("unshard", "layers.0", TrainingState.FORWARD),
                    ("unshard", "layers.1", TrainingState.FORWARD),
                    ("unshard", "layers.2", TrainingState.FORWARD),
                ]
                self.assertEqual(events, expected_events)
                events.clear()
                loss.sum().backward()
                expected_events = []
                # Root does not reshard after forward so there is no
                # unshard event for it in backward
                if reshard_after_forward is not None:
                    expected_events.append(("unshard", "", TrainingState.PRE_BACKWARD))
                expected_events.extend(
                    [
                        ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                        # Explicit backward prefetching moves the unshards early
                        # by one module (note how swapping each unshard down one
                        # event would give the natural event order)
                        ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                        ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
                        ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                        ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
                        ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                        ("post_backward", "", TrainingState.POST_BACKWARD),
                    ]
                )
                if reshard_after_forward is False:
                    # No reshard after forward means no backward unshards
                    expected_events = [e for e in expected_events if e[0] != "unshard"]
                self.assertEqual(events, expected_events)
                events.clear()
                optim.step()
                optim.zero_grad(set_to_none=(iter_idx % 2 == 0))

    def _test_backward_prefetch_multi_forward(
        self, reshard_after_forward: bool | int, checkpoint_impl: str | None
    ):
        n_layers = 3
        model, _, inp = self._init_transformer(
            n_layers, reshard_after_forward, checkpoint_impl
        )
        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        # Check the order for multiple forwards before 1 backward
        with (
            patch_unshard(unshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            loss1 = model(inp)
            loss2 = model(inp)
            expected_events = [
                ("unshard", "", TrainingState.FORWARD),  # root
                ("unshard", "layers.0", TrainingState.FORWARD),
                ("unshard", "layers.1", TrainingState.FORWARD),
                ("unshard", "layers.2", TrainingState.FORWARD),
            ]
            if reshard_after_forward is not None:
                expected_events.append(("unshard", "", TrainingState.FORWARD))
            expected_events.extend(
                [
                    ("unshard", "layers.0", TrainingState.FORWARD),
                    ("unshard", "layers.1", TrainingState.FORWARD),
                    ("unshard", "layers.2", TrainingState.FORWARD),
                ]
            )
            if reshard_after_forward is False:
                # No reshard after forward means no second set of unshards
                expected_events = expected_events[:-4]
            self.assertEqual(events, expected_events)
            events.clear()
            (loss1 + loss2).sum().backward()
            expected_events = []
            if reshard_after_forward is not None:
                expected_events.append(("unshard", "", TrainingState.PRE_BACKWARD))
            expected_events.extend(
                [
                    # Same as the single forward/backward case except the root's
                    # post-backward does not run until the end of backward in the
                    # final callback (since the input not requiring gradient means
                    # that we do not have a tensor on which to hook for
                    # post-backward)
                    ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                    ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                    ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
                    ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                    ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
                    ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                ]
            )
            if reshard_after_forward is False:
                # No reshard after forward means no backward unshards
                expected_events = [e for e in expected_events if e[0] != "unshard"]
                # However, the post-backward reshards, so the second set of
                # unshards will run as real ops
            expected_events += [
                # Repeat the same pattern except with the root's post-backward
                # at the end since the final callback runs
                ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
                ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                ("post_backward", "", TrainingState.POST_BACKWARD),
            ]
            self.assertEqual(events, expected_events)
            events.clear()

    def _init_transformer(
        self,
        n_layers: int,
        reshard_after_forward: bool | int | None,
        checkpoint_impl: str | None,
    ):
        model_args = ModelArgs(
            n_layers=n_layers, checkpoint_activations=(checkpoint_impl == "utils")
        )
        model = Transformer(model_args)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                if checkpoint_impl == "composable":
                    checkpoint(module)
                fully_shard(module, reshard_after_forward=reshard_after_forward)
        fully_shard(model, reshard_after_forward=reshard_after_forward)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        inp = torch.randint(
            0,
            model_args.vocab_size,
            (2, model_args.max_seq_len),
            device=device.type,
        )
        return model, optim, inp

    def _get_unshard_with_record(
        self, orig_unshard: Callable, events: list[EventType]
    ) -> Callable:
        def unshard_with_record(self, *args, **kwargs):
            nonlocal events
            if (
                self._all_gather_result is None
                and self._sharded_state != ShardedState.UNSHARDED
            ):  # skip no-ops
                events.append(("unshard", self._module_fqn, self._training_state))
            return orig_unshard(self, *args, **kwargs)

        return unshard_with_record

    def _get_reshard_with_record(
        self, orig_reshard: Callable, events: list[EventType]
    ) -> Callable:
        def reshard_with_record(self, *args, **kwargs):
            nonlocal events
            if (
                self._training_state == TrainingState.FORWARD
                and not self._reshard_after_forward
            ):  # skip no-ops
                return
            events.append(("reshard", self._module_fqn, self._training_state))
            return orig_reshard(self, *args, **kwargs)

        return reshard_with_record

    def _get_post_backward_with_record(
        self, orig_post_backward: Callable, events: list[EventType]
    ) -> Callable:
        def post_backward_with_record(self, *args, **kwargs):
            nonlocal events
            ret = orig_post_backward(self, *args, **kwargs)
            # Use training state after running post-backward to check that the
            # state is transitioned to `POST_BACKWARD` as expected
            events.append(("post_backward", self._module_fqn, self._training_state))
            return ret

        return post_backward_with_record


class TestFullyShardCommunication(_FullyShardPrefetchBase, FSDPTestContinuous):
    @skip_if_lt_x_gpu(2)
    def test_fully_shard_communication_count(self):
        """
        Tests that FSDP issues the expected number of all-gathers and
        reduce-scatters during forward and backward.
        """
        self.run_subtests(
            {"reshard_after_forward": [True, False, 2, None]},
            self._test_communication_count,
        )

    def _test_communication_count(
        self,
        reshard_after_forward: bool | int | None,
    ):
        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args)
        fully_shard_fn = functools.partial(
            fully_shard, reshard_after_forward=reshard_after_forward
        )
        num_blocks = 0
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard_fn(module)
                num_blocks += 1
        fully_shard_fn(model)
        # We construct `num_blocks` plus 1 FSDP states/communication groups

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)
        with CommDebugMode() as fwd_comm_mode:
            loss = model(inp)
        fwd_comm_counts = fwd_comm_mode.get_comm_counts()
        self.assertEqual(len(fwd_comm_counts), 1)
        self.assertEqual(fwd_comm_counts[c10d_ops._allgather_base_], num_blocks + 1)
        with CommDebugMode() as bwd_comm_mode:
            loss.sum().backward()
        bwd_comm_counts = bwd_comm_mode.get_comm_counts()
        if reshard_after_forward is None:
            # 2 means two types of collectives (all-gather, reduce-scatter)
            self.assertEqual(len(bwd_comm_counts), 2)
            # do not reshard root model
            self.assertEqual(bwd_comm_counts[c10d_ops._allgather_base_], num_blocks)
        elif reshard_after_forward:
            self.assertEqual(len(bwd_comm_counts), 2)
            self.assertEqual(bwd_comm_counts[c10d_ops._allgather_base_], num_blocks + 1)
        else:
            self.assertEqual(len(bwd_comm_counts), 1)
        self.assertEqual(
            bwd_comm_counts[c10d_ops._reduce_scatter_base_], num_blocks + 1
        )

    @skip_if_lt_x_gpu(2)
    def test_manual_reshard_with_reshard_after_forward_false(self):
        """
        Tests that we can manually call ``reshard`` on FSDP modules that were
        initialized with ``reshard_after_forward=False`` and still run unshard.
        """
        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, reshard_after_forward=False)
        model = fully_shard(model, reshard_after_forward=False)
        num_fsdp_modules = sum(
            isinstance(module, FSDPModule) for module in model.modules()
        )

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)
        with CommDebugMode() as fwd_comm_mode:
            loss = model(inp)
        fwd_comm_counts = fwd_comm_mode.get_comm_counts()
        self.assertEqual(len(fwd_comm_counts), 1)
        self.assertEqual(fwd_comm_counts[c10d_ops._allgather_base_], num_fsdp_modules)

        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

        with CommDebugMode() as bwd_comm_mode:
            loss.sum().backward()
        bwd_comm_counts = bwd_comm_mode.get_comm_counts()
        self.assertEqual(len(bwd_comm_counts), 2)
        self.assertEqual(bwd_comm_counts[c10d_ops._allgather_base_], num_fsdp_modules)
        self.assertEqual(
            bwd_comm_counts[c10d_ops._reduce_scatter_base_], num_fsdp_modules
        )

    @skip_if_lt_x_gpu(2)
    def test_set_reduce_scatter_divide_factor(self):
        self.run_subtests(
            {
                "divide_factor": [self.world_size * 2, self.world_size],
                "mesh_shape": [
                    (self.world_size,),
                    (self.world_size // 2, 2),
                    (self.world_size, 1),
                ],
            },
            self._test_set_reduce_scatter_divide_factor,
        )
        self.run_subtests(
            {"divide_factor": [self.world_size]},
            self._test_set_reduce_scatter_divide_factor_mixed_prevision,
        )

    def _test_set_reduce_scatter_divide_factor(
        self, divide_factor: float, mesh_shape: tuple[int] | tuple[int, int]
    ):
        torch.manual_seed(42)
        model_args = ModelArgs(dropout_p=0.0, weight_tying=False)
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model).to(device)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        mesh_dim_names = ("outer",) if len(mesh_shape) == 1 else ("outer", "inner")
        mesh = init_device_mesh(device.type, mesh_shape, mesh_dim_names=mesh_dim_names)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, reshard_after_forward=False, mesh=mesh)
        model = fully_shard(model, reshard_after_forward=False, mesh=mesh)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.set_gradient_divide_factor(divide_factor)

        # Get ref_model params which should have the specific division factor applied
        block_params = set()
        for ref_mod in ref_model.modules():
            if isinstance(ref_mod, TransformerBlock):
                block_params.update(ref_mod.parameters())
        non_block_params = set(ref_model.parameters()) - block_params

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)

        for _ in range(4):
            ref_loss = ref_model(inp).sum()
            ref_loss.backward()
            for param in ref_model.parameters():
                factor = divide_factor if param in non_block_params else self.world_size
                param.grad.mul_(1.0 / factor)
                dist.all_reduce(param.grad)
            loss = model(inp).sum()
            loss.backward()
            ref_optim.step()
            optim.step()
            self.assertEqual(ref_loss, loss)
            # Check parity before calling zero_grad so that grads are also checked
            check_sharded_parity(self, ref_model, model)
            ref_optim.zero_grad()
            optim.zero_grad()

    def _test_set_reduce_scatter_divide_factor_mixed_prevision(
        self, divide_factor: float
    ):
        torch.manual_seed(42)
        param_dtype = torch.bfloat16
        reduce_dtype = torch.float32
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        model = nn.Sequential(*[MLP(16) for _ in range(3)])
        ref_model = copy.deepcopy(model).to(device)
        ref_model_bf16 = copy.deepcopy(ref_model).to(param_dtype)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        for mlp in model:
            fully_shard(mlp, mp_policy=mp_policy)
        model = fully_shard(model, mp_policy=mp_policy)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.set_gradient_divide_factor(divide_factor)

        torch.manual_seed(42 + self.rank)
        inp = torch.randn((4, 16), device=device.type, dtype=param_dtype)

        for _ in range(4):
            loss = model(inp).sum()
            loss.backward()
            optim.step()
            optim.zero_grad()

            ref_loss = ref_model_bf16(inp.to(param_dtype)).sum()
            ref_loss.backward()
            for param in ref_model_bf16.parameters():
                param.grad.data = param.grad.to(torch.float32)
                param.grad.mul_(1.0 / divide_factor)
                dist.all_reduce(param.grad)
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_fp32.grad = param_bf16.grad
                param_bf16.grad = None
            ref_optim.step()
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_bf16.detach().copy_(param_fp32)
            ref_optim.zero_grad()

            self.assertEqual(ref_loss, loss)
            check_sharded_parity(self, ref_model, model)

    @skip_if_lt_x_gpu(2)
    def test_set_reduce_scatter_max_input_buffers(self):
        """
        Tests that ``set_reduce_scatter_max_input_buffers`` is a pure
        scheduling change: changing the in-flight reduce-scatter copy-in buffer
        cap (``2``, or an explicit ``1`` that matches the default) produces
        identical parameters and gradients to the default single-buffer
        behavior, across FSDP/HSDP and reshard-after-forward (under bf16 mixed
        precision, where the retained buffer is in the reduce dtype).
        """
        self.run_subtests(
            {
                "mesh_shape": [(self.world_size,), (self.world_size // 2, 2)],
                "reshard_after_forward": [True, False],
                "max_input_buffers": [1, 2],
            },
            self._test_set_reduce_scatter_max_input_buffers,
        )

    def _test_set_reduce_scatter_max_input_buffers(
        self,
        mesh_shape: tuple[int] | tuple[int, int],
        reshard_after_forward: bool,
        max_input_buffers: int,
    ):
        torch.manual_seed(42)
        model_args = ModelArgs(dropout_p=0.0, weight_tying=False)
        ref_model = Transformer(model_args)
        model = copy.deepcopy(ref_model)
        mesh_dim_names = ("outer",) if len(mesh_shape) == 1 else ("outer", "inner")
        mesh = init_device_mesh(device.type, mesh_shape, mesh_dim_names=mesh_dim_names)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        fsdp_kwargs = {
            "reshard_after_forward": reshard_after_forward,
            "mesh": mesh,
            "mp_policy": mp_policy,
        }
        # Reference model keeps the default (copy-in on the compute stream)
        for module in ref_model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, **fsdp_kwargs)
        ref_model = fully_shard(ref_model, **fsdp_kwargs)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        # Test model retains multiple reduce-scatter copy-in buffers in flight
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, **fsdp_kwargs)
        model = fully_shard(model, **fsdp_kwargs)
        model.set_reduce_scatter_max_input_buffers(max_input_buffers)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)
        for _ in range(3):
            ref_loss = ref_model(inp).sum()
            ref_loss.backward()
            ref_optim.step()
            loss = model(inp).sum()
            loss.backward()
            optim.step()
            self.assertEqual(ref_loss, loss)
            # Check parity before zero_grad so gradients are compared too
            check_sharded_parity(self, ref_model, model)
            ref_optim.zero_grad()
            optim.zero_grad()

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_max_input_buffers_resolves_to_max(self):
        """
        Per-module reduce-scatter input-buffer caps share one pipeline (a single
        ``comm_ctx.reduce_scatter_states`` list), so mixed caps must resolve to
        the max on the shared comm context: a lower-cap module cannot silently
        undo a higher-cap module's retention. The per-group values stay as set.
        """
        torch.manual_seed(42)
        model_args = ModelArgs(dropout_p=0.0)
        model = Transformer(model_args)
        blocks = [m for m in model.modules() if isinstance(m, TransformerBlock)]
        self.assertGreaterEqual(len(blocks), 2)
        for block in blocks:
            fully_shard(block)
        model = fully_shard(model)
        # Set a non-default cap on a single block only (recurse=False); every
        # other group (including the root) keeps the default of 1.
        expected_max = 3
        blocks[0].set_reduce_scatter_max_input_buffers(expected_max, recurse=False)

        # Resolution runs in lazy init on the first forward.
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)
        model(inp).sum().backward()

        comm_ctx = model._get_fsdp_state()._comm_ctx
        self.assertEqual(comm_ctx.reduce_scatter_max_input_buffers, expected_max)
        # Resolution leaves the per-group input values untouched.
        block0_pg = blocks[0]._get_fsdp_state()._fsdp_param_groups[0]
        block1_pg = blocks[1]._get_fsdp_state()._fsdp_param_groups[0]
        self.assertEqual(block0_pg.reduce_scatter_max_input_buffers, expected_max)
        self.assertEqual(block1_pg.reduce_scatter_max_input_buffers, 1)

    @skip_if_lt_x_gpu(2)
    def test_set_reduce_scatter_max_input_buffers_validation(self):
        model = fully_shard(nn.Linear(16, 16))
        # Non-positive -> ValueError
        with self.assertRaises(ValueError):
            model.set_reduce_scatter_max_input_buffers(0)
        # Non-int -> TypeError, even though 2.5 >= 1 numerically
        with self.assertRaises(TypeError):
            model.set_reduce_scatter_max_input_buffers(2.5)
        # bool is an int subclass but is not a valid count -> TypeError
        with self.assertRaises(TypeError):
            model.set_reduce_scatter_max_input_buffers(True)
        # A valid value is accepted
        model.set_reduce_scatter_max_input_buffers(2)

    @skip_if_lt_x_gpu(2)
    def test_set_reshard_after_forward(self):
        """
        Tests that FSDP issues the expected number of all-gathers and
        reduce-scatters during a train step when setting reshard_after_forward.
        comm_count should perform same as test_fully_shard_communication_count.
        """
        self.run_subtests(
            {
                "set_reshard_after_forward": [True, False, None],
                "recurse": [True, False],
            },
            self._test_set_reshard_after_forward_by_communication_count,
        )

    def _test_set_reshard_after_forward_by_communication_count(
        self,
        set_reshard_after_forward: bool | None,
        recurse: bool,
    ):
        if set_reshard_after_forward is None and not recurse:
            return
        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args).to(device)
        if set_reshard_after_forward is None:
            fully_shard_fn = fully_shard
        else:
            fully_shard_fn = functools.partial(
                fully_shard, reshard_after_forward=not set_reshard_after_forward
            )

        num_blocks = 0
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard_fn(module)
                num_blocks += 1
        fully_shard_fn(model)
        num_fsdp_modules = sum(
            isinstance(module, FSDPModule) for module in model.modules()
        )
        if set_reshard_after_forward is not None:
            model.set_reshard_after_forward(
                reshard_after_forward=set_reshard_after_forward, recurse=recurse
            )

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device.type)
        with CommDebugMode() as fwd_comm_mode:
            loss = model(inp)
        fwd_comm_counts = fwd_comm_mode.get_comm_counts()
        self.assertEqual(len(fwd_comm_counts), 1)
        self.assertEqual(fwd_comm_counts[c10d_ops._allgather_base_], num_fsdp_modules)

        with CommDebugMode() as bwd_comm_mode:
            loss.sum().backward()
        bwd_comm_counts = bwd_comm_mode.get_comm_counts()
        # If recurse is False, set_reshard_after_forward only affects the root module
        if set_reshard_after_forward is None:
            self.assertEqual(len(bwd_comm_counts), 2)
            self.assertEqual(bwd_comm_counts[c10d_ops._allgather_base_], num_blocks)
        elif set_reshard_after_forward:
            self.assertEqual(len(bwd_comm_counts), 2)
            self.assertEqual(
                bwd_comm_counts[c10d_ops._allgather_base_],
                num_blocks + 1 if recurse else 1,
            )
        else:
            if recurse:
                self.assertEqual(len(bwd_comm_counts), 1)
            else:
                self.assertEqual(len(bwd_comm_counts), 2)
                self.assertEqual(bwd_comm_counts[c10d_ops._allgather_base_], num_blocks)

        self.assertEqual(
            bwd_comm_counts[c10d_ops._reduce_scatter_base_], num_blocks + 1
        )

    @staticmethod
    def _run_backward_and_record(
        loss: torch.Tensor,
        *,
        prefetch_key: Callable[[FSDPParamGroup], Any] = lambda g: g._module_fqn,
    ) -> tuple[list[Any], list[str]]:
        orig_unshard = FSDPParamGroup.unshard
        orig_prefetch_unshard = FSDPParamGroup._prefetch_unshard
        bwd_prefetches: list[Any] = []
        sharded_unshards: list[str] = []

        def unshard_with_record(group, *args, **kwargs):
            if (
                group._all_gather_result is None
                and group._sharded_state != ShardedState.UNSHARDED
            ):
                sharded_unshards.append(group._module_fqn)
            return orig_unshard(group, *args, **kwargs)

        def prefetch_with_record(target_group, pass_type):
            if pass_type == "backward":
                bwd_prefetches.append(prefetch_key(target_group))
            return orig_prefetch_unshard(target_group, pass_type)

        with (
            patch_unshard(unshard_with_record),
            patch.object(
                FSDPParamGroup,
                "_prefetch_unshard",
                staticmethod(prefetch_with_record),
            ),
        ):
            loss.backward()
        return bwd_prefetches, sharded_unshards

    @skip_if_lt_x_gpu(2)
    def test_backward_prefetch_with_gradient_accumulation(self):
        self.run_subtests(
            {
                "explicit_backward_prefetch": [False, True],
                "reshard_after_backward_every_mb": [False, True],
                "unused_position": [None, "leading", "trailing"],
            },
            self._test_backward_prefetch_with_gradient_accumulation,
        )
        for name, fn in [
            (
                "reshard_after_forward",
                self._test_backward_prefetch_grad_accum_reshard_after_forward,
            ),
            (
                "rank_asymmetric_backward",
                self._test_backward_prefetch_rank_asymmetric_backward,
            ),
            (
                "interleaved_no_grad_and_multi_forward",
                self._test_backward_prefetch_interleaved_no_grad_and_multi_forward,
            ),
            ("pipelined_1f1b", self._test_backward_prefetch_pipelined_1f1b),
            (
                "share_comm_ctx_interleaved",
                self._test_backward_prefetch_share_comm_ctx_interleaved,
            ),
            ("reentrant_ac", self._test_backward_prefetch_reentrant_ac),
            (
                "multi_param_group",
                self._test_backward_prefetch_multi_param_group_grad_accum,
            ),
        ]:
            with self.subTest(case=name):
                fn()

    def _test_backward_prefetch_with_gradient_accumulation(
        self,
        explicit_backward_prefetch: bool,
        reshard_after_backward_every_mb: bool,
        unused_position: str | None,
    ):
        dim = 8

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))
                self.unused = nn.Linear(dim, dim)
                self.unused_pos: str | None = None

            def forward(self, x):
                if self.unused_pos == "leading":
                    _ = self.unused(x).detach()
                for layer in self.layers:
                    x = layer(x)
                if self.unused_pos == "trailing":
                    _ = self.unused(x).detach()
                return x

        model = Model()
        for layer in model.layers:
            fully_shard(layer, reshard_after_forward=False)
        fully_shard(model.unused, reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)
        if explicit_backward_prefetch:
            model.layers[2].set_modules_to_backward_prefetch([model.layers[1]])
            model.layers[1].set_modules_to_backward_prefetch([model.layers[0]])
        inp = torch.randn((4, dim), device=device.type)

        num_microbatches = 3
        for microbatch in range(num_microbatches):
            is_last = microbatch == num_microbatches - 1
            model.unused_pos = unused_position if microbatch == 0 else None
            model.set_is_last_backward(is_last)
            model.set_reshard_after_backward(
                True if reshard_after_backward_every_mb else is_last
            )
            model.set_requires_gradient_sync(is_last)
            bwd_prefetches, sharded_unshards = self._run_backward_and_record(
                model(inp).sum()
            )
            expected = (
                ["layers.1", "layers.0", "unused"]
                if unused_position == "leading" and microbatch == 0
                else ["layers.1", "layers.0"]
            )
            self.assertEqual(bwd_prefetches, expected)
            self.assertEqual(sharded_unshards, [])

    def _test_backward_prefetch_grad_accum_reshard_after_forward(self):
        # With default reshard_after_forward=True and reshard_after_backward=True,
        # intermediate microbatches leave no pending stale prefetch all-gather on
        # the last module for the next forward to inherit.
        dim = 8
        model = nn.Sequential(*(nn.Linear(dim, dim) for _ in range(3)))
        for layer in model:
            fully_shard(layer, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)
        inp = torch.randn((4, dim), device=device.type)
        last_group = model[2]._get_fsdp_state()._fsdp_param_groups[0]

        for microbatch in range(3):
            is_last = microbatch == 2
            model.set_is_last_backward(is_last)
            model.set_requires_gradient_sync(is_last)
            bwd_prefetches, sharded_unshards = self._run_backward_and_record(
                model(inp).sum()
            )
            self.assertEqual(bwd_prefetches, ["1", "0"])
            self.assertEqual(sharded_unshards, ["2", "1", "0"])
            self.assertIsNone(last_group._all_gather_result)

    def _test_backward_prefetch_rank_asymmetric_backward(self):
        # Ranks run the same forward on MB 0 (reshard_after_forward=False,
        # requires_gradient_sync=False), but rank 0 backprops through `head`
        # while other ranks stop before `head`. On MB 1 (symmetric, resharding
        # after backward), all ranks must agree to skip cross-microbatch
        # prefetching `head` instead of deadlocking on a one-sided all-gather.
        dim = 8

        class SplitHeadModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(2))
                self.head = nn.Linear(dim, dim)

            def forward(self, x):
                for layer in self.layers:
                    x = layer(x)
                return x, self.head(x)

        for explicit_head_prefetch in (False, True):
            with self.subTest(explicit_head_prefetch=explicit_head_prefetch):
                model = SplitHeadModel()
                for layer in model.layers:
                    fully_shard(layer, reshard_after_forward=False)
                fully_shard(model.head, reshard_after_forward=False)
                fully_shard(model, reshard_after_forward=False)
                if explicit_head_prefetch:
                    model.head.set_modules_to_backward_prefetch([model.layers[1]])
                    model.layers[1].set_modules_to_backward_prefetch([model.layers[0]])
                inp = torch.randn((4, dim), device=device.type)

                # MB 0: asymmetric backward participation across ranks.
                model.set_is_last_backward(False)
                model.set_reshard_after_backward(False)
                model.set_requires_gradient_sync(False)
                hidden, out = model(inp)
                loss0 = out.sum() if self.rank == 0 else hidden.sum()
                self._run_backward_and_record(loss0)

                # MB 1: symmetric backward with resharding; must not deadlock.
                model.set_is_last_backward(True)
                model.set_reshard_after_backward(True)
                model.set_requires_gradient_sync(True)
                _, out1 = model(inp)
                bwd_prefetches, sharded_unshards = self._run_backward_and_record(
                    out1.sum()
                )
                self.assertEqual(bwd_prefetches, ["layers.1", "layers.0"])
                self.assertEqual(sharded_unshards, [])

    def _test_backward_prefetch_interleaved_no_grad_and_multi_forward(self):
        # An outer no_grad eval forward (before or between microbatches) or a
        # multi-forward single-backward pass must not re-enable stale
        # cross-forward prefetch; end-of-step finalization, manual
        # finalization, and reset_iter_state must all clear
        # _forward_start_indices so subsequent steps keep intra-forward prefetch.
        dim = 8
        model = nn.Sequential(*(nn.Linear(dim, dim) for _ in range(3)))
        for layer in model:
            fully_shard(layer, reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)
        inp = torch.randn((4, dim), device=device.type)

        # Interleaved no_grad forward before training step.
        with torch.no_grad():
            _ = model(inp)
        comm_ctx = model._get_fsdp_state()._comm_ctx

        # MB 0: two forwards sharing one backward stay within each forward's
        # boundary and do not cross-prefetch between out1 and out0.
        model.set_is_last_backward(False)
        model.set_reshard_after_backward(False)
        model.set_requires_gradient_sync(False)
        out0, out1 = model(inp), model(inp)
        bwd_prefetches, sharded_unshards = self._run_backward_and_record(
            (out0 + out1).sum()
        )
        self.assertEqual(bwd_prefetches, ["1", "0", "1", "0"])
        self.assertEqual(sharded_unshards, [])

        # Interleaved no_grad forward between microbatches.
        with torch.no_grad():
            _ = model(inp)

        # MB 1: resharding last backward skips stale prefetch and clears starts.
        model.set_is_last_backward(True)
        model.set_reshard_after_backward(True)
        model.set_requires_gradient_sync(True)
        bwd_prefetches, sharded_unshards = self._run_backward_and_record(
            model(inp).sum()
        )
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertEqual(sharded_unshards, [])
        self.assertEqual(comm_ctx._forward_start_indices, set())

        # Step 2 (manual finalization): normal intra-forward prefetch still
        # fires and finalize_backward clears _forward_start_indices.
        model.set_manual_backward_finalization(True)
        model.set_reshard_after_backward(False)
        model.set_requires_gradient_sync(False)
        bwd_prefetches, _ = self._run_backward_and_record(model(inp).sum())
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertEqual(comm_ctx._forward_start_indices, {0})
        model.set_reshard_after_backward(True)
        model.set_requires_gradient_sync(True)
        model.finalize_backward()
        self.assertEqual(comm_ctx._forward_start_indices, set())
        model.set_manual_backward_finalization(False)

        # reset_iter_state also clears _forward_start_indices after a forward.
        _ = model(inp)
        self.assertEqual(comm_ctx._forward_start_indices, {0})
        model.reset_iter_state()
        self.assertEqual(comm_ctx._forward_start_indices, set())

    def _test_backward_prefetch_pipelined_1f1b(self):
        # F0, B0, F1, F2, B1, F3, B2, B3: implicit backward prefetch stays
        # within each forward's boundary and does not prefetch across microbatches.
        dim = 8
        model = nn.Sequential(*(nn.Linear(dim, dim) for _ in range(3)))
        for layer in model:
            fully_shard(layer, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)
        inp = torch.randn((4, dim), device=device.type)
        last_group = model[2]._get_fsdp_state()._fsdp_param_groups[0]

        model.set_is_last_backward(False)
        model.set_requires_gradient_sync(False)
        bwd_prefetches, _ = self._run_backward_and_record(model(inp).sum())
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertIsNone(last_group._all_gather_result)

        out1, out2 = model(inp), model(inp)
        bwd_prefetches, _ = self._run_backward_and_record(out1.sum())
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertIsNone(last_group._all_gather_result)

        out3 = model(inp)
        bwd_prefetches, _ = self._run_backward_and_record(out2.sum())
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertIsNone(last_group._all_gather_result)

        model.set_is_last_backward(True)
        model.set_requires_gradient_sync(True)
        bwd_prefetches, _ = self._run_backward_and_record(out3.sum())
        self.assertEqual(bwd_prefetches, ["1", "0"])
        self.assertEqual(
            model._get_fsdp_state()._comm_ctx._forward_start_indices, set()
        )

    def _test_backward_prefetch_share_comm_ctx_interleaved(self):
        # Multiple FSDP roots sharing a comm_ctx: each root forward stays within
        # its own forward boundary regardless of backward order (FIFO, LIFO, or
        # chained single-backward).
        dim = 8
        inp = torch.randn((4, dim), device=device.type)

        def build_shared_roots() -> list[nn.Sequential]:
            roots = []
            for _ in range(2):
                root = nn.Sequential(*(nn.Linear(dim, dim) for _ in range(2)))
                for layer in root:
                    fully_shard(layer, reshard_after_forward=False)
                fully_shard(root, reshard_after_forward=False)
                root._get_fsdp_state()._lazy_init()
                roots.append(root)
            share_comm_ctx(
                [m for r in roots for m in r.modules() if isinstance(m, FSDPModule)]
            )
            return roots

        def module_key(group: FSDPParamGroup) -> nn.Module:
            return group.modules[0]

        # FIFO backward: F_a, F_b, B_a, B_b -> B_b stops at root_b's start.
        roots = build_shared_roots()
        for root in roots:
            root.set_is_last_backward(False)
            root.set_reshard_after_backward(False)
        out_a, out_b = roots[0](inp), roots[1](inp)
        bwd_prefetches, _ = self._run_backward_and_record(
            out_a.sum(), prefetch_key=module_key
        )
        self.assertEqual(bwd_prefetches, [roots[0][0]])
        roots[1].set_is_last_backward(True)
        roots[1].set_reshard_after_backward(True)
        bwd_prefetches, _ = self._run_backward_and_record(
            out_b.sum(), prefetch_key=module_key
        )
        self.assertEqual(bwd_prefetches, [roots[1][0]])

        # LIFO backward: F_a, F_b, B_b, B_a, F_a2, B_a2.
        roots = build_shared_roots()
        for root in roots:
            root.set_is_last_backward(False)
            root.set_reshard_after_backward(False)
        out_a, out_b = roots[0](inp), roots[1](inp)
        bwd_prefetches, _ = self._run_backward_and_record(
            out_b.sum(), prefetch_key=module_key
        )
        self.assertEqual(bwd_prefetches, [roots[1][0]])
        bwd_prefetches, _ = self._run_backward_and_record(
            out_a.sum(), prefetch_key=module_key
        )
        self.assertEqual(bwd_prefetches, [roots[0][0]])
        roots[0].set_is_last_backward(True)
        roots[0].set_reshard_after_backward(True)
        bwd_prefetches, _ = self._run_backward_and_record(
            roots[0](inp).sum(), prefetch_key=module_key
        )
        self.assertEqual(bwd_prefetches, [roots[0][0]])

        # Chained single-backward: stage1(stage0(x)) across 2 microbatches.
        roots = build_shared_roots()
        for mb in range(2):
            is_last = mb == 1
            for root in roots:
                root.set_is_last_backward(is_last)
                root.set_reshard_after_backward(is_last)
                root.set_requires_gradient_sync(is_last)
            loss = roots[1](roots[0](inp)).sum()
            bwd_prefetches, sharded_unshards = self._run_backward_and_record(
                loss, prefetch_key=module_key
            )
            self.assertEqual(bwd_prefetches, [roots[1][0], roots[0][0]])
            self.assertEqual(sharded_unshards, [])

    def _test_backward_prefetch_reentrant_ac(self):
        dim = 8

        class CheckpointedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))

            def forward(self, x):
                for layer in self.layers:
                    x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=True)
                return x

        model = CheckpointedModel()
        for layer in model.layers:
            fully_shard(layer, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)
        inp = torch.randn((4, dim), device=device.type, requires_grad=True)

        for microbatch in range(2):
            is_last = microbatch == 1
            model.set_is_last_backward(is_last)
            model.set_requires_gradient_sync(is_last)
            loss = model(inp).sum()
            # Reentrant AC recomputation runs with is_bw()=True and must not
            # call mark_forward_start() during backward.
            comm_ctx = model._get_fsdp_state()._comm_ctx
            with patch.object(
                comm_ctx,
                "mark_forward_start",
                wraps=comm_ctx.mark_forward_start,
            ) as mock_mark_start:
                bwd_prefetches, _ = self._run_backward_and_record(loss)
            mock_mark_start.assert_not_called()
            self.assertEqual(bwd_prefetches, ["layers.1", "layers.0"])
            if microbatch == 0:
                self.assertEqual(comm_ctx._forward_start_indices, {0})
            else:
                self.assertEqual(comm_ctx._forward_start_indices, set())

    def _test_backward_prefetch_multi_param_group_grad_accum(self):
        if self.world_size % 2 != 0:
            return
        dim = 8
        world_mesh = init_device_mesh(
            device.type, (self.world_size,), mesh_dim_names=("world",)
        )
        dp_mesh = world_mesh._unflatten(0, (self.world_size,), ("fsdp",))["fsdp"]
        sub_mesh = dp_mesh._unflatten(0, (self.world_size // 2, 2), ("efsdp", "ep"))
        dp_mesh_info = FSDPMeshInfo(mesh=dp_mesh, shard_mesh_dim=0)
        efsdp_mesh_info = FSDPMeshInfo(mesh=sub_mesh["efsdp"], shard_mesh_dim=0)

        model = nn.Sequential(
            nn.Sequential(nn.Linear(dim, dim), nn.Linear(dim, dim)),
            nn.Sequential(nn.Linear(dim, dim), nn.Linear(dim, dim)),
        )
        for block in model:
            second_params = set(block[1].parameters())

            def _shard_placement_fn(param, _second_params=second_params):
                mesh_info = efsdp_mesh_info if param in _second_params else dp_mesh_info
                return ShardPlacementResult(placement=Shard(0), mesh_info=mesh_info)

            fully_shard(
                block,
                mesh=dp_mesh,
                reshard_after_forward=False,
                shard_placement_fn=_shard_placement_fn,
            )
        fully_shard(model, mesh=dp_mesh, reshard_after_forward=False)
        self.assertEqual(len(model[0]._get_fsdp_state()._fsdp_param_groups), 2)

        inp = torch.randn((4, dim), device=device.type)
        for microbatch in range(2):
            is_last = microbatch == 1
            model.set_is_last_backward(is_last)
            model.set_reshard_after_backward(is_last)
            model.set_requires_gradient_sync(is_last)
            bwd_prefetches, sharded_unshards = self._run_backward_and_record(
                model(inp).sum(),
                prefetch_key=lambda g: (g._module_fqn, g._param_group_index),
            )
            self.assertEqual(bwd_prefetches, [("0", 1), ("0", 0)])
            self.assertEqual(sharded_unshards, [])

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_backward_prefetch(self):
        # Activation checkpointing should not affect the expected FSDP events
        self.run_subtests(
            {
                "reshard_after_forward": [True, False, None],
                "checkpoint_impl": [None, "utils", "composable"],
            },
            self._test_backward_prefetch_forward_backward,
        )
        self.run_subtests(
            {
                "reshard_after_forward": [True, False, None],
                "checkpoint_impl": [None, "utils", "composable"],
            },
            self._test_backward_prefetch_multi_forward,
        )
        self._test_backward_prefetch_unused_in_backward(True)

    def _test_backward_prefetch_unused_in_backward(
        self, reshard_after_forward: bool | int | None
    ):
        """
        Test a model with a linear module then a split into two linear modules,
        where we run backward through one path first before the other, meaning
        that (1) only one linear of the two split is used per backward and (2)
        the initial shared linear is used in both backwards.
        """
        dim = 8
        model = nn.Sequential(nn.Linear(dim, dim), DoubleLinear(dim))
        fully_shard(model[0], reshard_after_forward=reshard_after_forward)
        fully_shard(model[1].lin1, reshard_after_forward=reshard_after_forward)
        fully_shard(model[1].lin2, reshard_after_forward=reshard_after_forward)
        fully_shard(model, reshard_after_forward=reshard_after_forward)
        inp = torch.randn((4, dim), device=device.type)
        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        with (
            patch_unshard(unshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            loss1, loss2 = model(inp)
            expected_events = [
                # Root has no parameters, so it does not have an unshard
                ("unshard", "0", TrainingState.FORWARD),
                ("unshard", "1.lin1", TrainingState.FORWARD),
                ("unshard", "1.lin2", TrainingState.FORWARD),
            ]
            self.assertEqual(events, expected_events)
            events.clear()

            model.set_is_last_backward(False)
            loss2.sum().backward(retain_graph=True)
            expected_events = [
                ("unshard", "1.lin2", TrainingState.PRE_BACKWARD),
                # NOTE: This `1.lin1` unshard is a mistargeted prefetch.
                ("unshard", "1.lin1", TrainingState.PRE_BACKWARD),
                ("post_backward", "1.lin2", TrainingState.POST_BACKWARD),
                ("unshard", "0", TrainingState.PRE_BACKWARD),
                ("post_backward", "0", TrainingState.POST_BACKWARD),
                # `1.lin1` post-backward hook runs but is a no-op
                ("post_backward", "1.lin1", TrainingState.POST_BACKWARD),
            ]
            self.assertEqual(events, expected_events)
            events.clear()

            model.set_is_last_backward(True)
            loss1.sum().backward()
            expected_events = [
                # NOTE: `1.lin1` is already unsharded from the mistargeted
                # prefetch in the first backward.
                # Prefetch `0`
                ("unshard", "0", TrainingState.PRE_BACKWARD),
                ("post_backward", "1.lin1", TrainingState.POST_BACKWARD),
                ("post_backward", "0", TrainingState.POST_BACKWARD),
                # `1.lin2` post-backward hook runs but is a no-op
                ("post_backward", "1.lin2", TrainingState.POST_BACKWARD),
            ]
            self.assertEqual(events, expected_events)
            events.clear()

    @skip_if_lt_x_gpu(2)
    def test_set_modules_to_forward_prefetch(self):
        n_layers = 4
        reshard_after_forward = True
        checkpoint_impl = "utils"
        model, _, inp = self._init_transformer(
            n_layers, reshard_after_forward, checkpoint_impl
        )

        def set_forward_prefetch(model: Transformer, num_to_prefetch: int) -> None:
            # Use model-specific knowledge to configure forward prefetching:
            # each transformer block (layer) prefetches for the next few
            for i, layer in enumerate(model.layers):
                if i >= len(model.layers) - num_to_prefetch:
                    break
                layers_to_prefetch = [
                    model.layers[i + j] for j in range(1, num_to_prefetch + 1)
                ]
                layer.set_modules_to_forward_prefetch(layers_to_prefetch)

        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        reshard_with_record = self._get_reshard_with_record(
            FSDPParamGroup.reshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        expected_backward_events = [
            # Default backward prefetching
            ("unshard", "", TrainingState.PRE_BACKWARD),
            ("unshard", "layers.3", TrainingState.PRE_BACKWARD),
            ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
            ("reshard", "layers.3", TrainingState.POST_BACKWARD),
            ("post_backward", "layers.3", TrainingState.POST_BACKWARD),
            ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
            ("reshard", "layers.2", TrainingState.POST_BACKWARD),
            ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
            ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
            ("reshard", "layers.1", TrainingState.POST_BACKWARD),
            ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
            ("reshard", "layers.0", TrainingState.POST_BACKWARD),
            ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
            ("reshard", "", TrainingState.POST_BACKWARD),
            ("post_backward", "", TrainingState.POST_BACKWARD),
        ]
        with (
            patch_unshard(unshard_with_record),
            patch_reshard(reshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            set_forward_prefetch(model, num_to_prefetch=1)
            loss = model(inp)
            expected_forward_events = [
                ("unshard", "", TrainingState.FORWARD),
                # `layers.i` prefetches `layers.i+1`
                ("unshard", "layers.0", TrainingState.FORWARD),
                ("unshard", "layers.1", TrainingState.FORWARD),
                ("reshard", "layers.0", TrainingState.FORWARD),
                ("unshard", "layers.2", TrainingState.FORWARD),
                ("reshard", "layers.1", TrainingState.FORWARD),
                ("unshard", "layers.3", TrainingState.FORWARD),
                ("reshard", "layers.2", TrainingState.FORWARD),
                ("reshard", "layers.3", TrainingState.FORWARD),
                ("reshard", "", TrainingState.FORWARD),
            ]
            self.assertEqual(events, expected_forward_events)
            events.clear()
            loss.sum().backward()
            self.assertEqual(events, expected_backward_events)
            events.clear()

            set_forward_prefetch(model, num_to_prefetch=2)
            loss = model(inp)
            expected_forward_events = [
                ("unshard", "", TrainingState.FORWARD),
                # `layers.i` prefetches `layers.i+1` and `layers.i+2`
                ("unshard", "layers.0", TrainingState.FORWARD),
                ("unshard", "layers.1", TrainingState.FORWARD),
                ("unshard", "layers.2", TrainingState.FORWARD),
                ("reshard", "layers.0", TrainingState.FORWARD),
                ("unshard", "layers.3", TrainingState.FORWARD),
                ("reshard", "layers.1", TrainingState.FORWARD),
                ("reshard", "layers.2", TrainingState.FORWARD),
                ("reshard", "layers.3", TrainingState.FORWARD),
                ("reshard", "", TrainingState.FORWARD),
            ]
            self.assertEqual(events, expected_forward_events)
            events.clear()
            loss.sum().backward()
            self.assertEqual(events, expected_backward_events)
            events.clear()

    @skip_if_lt_x_gpu(2)
    def test_set_modules_to_backward_prefetch(self):
        n_layers = 4
        reshard_after_forward = True
        checkpoint_impl = "utils"
        model, _, inp = self._init_transformer(
            n_layers, reshard_after_forward, checkpoint_impl
        )

        def set_backward_prefetch(model: Transformer, num_to_prefetch: int) -> None:
            # Use model-specific knowledge to configure backward prefetching:
            # each transformer block (layer) prefetches for the previous few
            for i, layer in enumerate(model.layers):
                if i < num_to_prefetch:
                    continue
                layers_to_prefetch = [
                    model.layers[i - j] for j in range(1, num_to_prefetch + 1)
                ]
                layer.set_modules_to_backward_prefetch(layers_to_prefetch)

        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        reshard_with_record = self._get_reshard_with_record(
            FSDPParamGroup.reshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        expected_forward_events = [
            # Default forward prefetching
            ("unshard", "", TrainingState.FORWARD),  # root
            ("unshard", "layers.0", TrainingState.FORWARD),
            ("reshard", "layers.0", TrainingState.FORWARD),
            ("unshard", "layers.1", TrainingState.FORWARD),
            ("reshard", "layers.1", TrainingState.FORWARD),
            ("unshard", "layers.2", TrainingState.FORWARD),
            ("reshard", "layers.2", TrainingState.FORWARD),
            ("unshard", "layers.3", TrainingState.FORWARD),
            ("reshard", "layers.3", TrainingState.FORWARD),
            ("reshard", "", TrainingState.FORWARD),
        ]
        with (
            patch_unshard(unshard_with_record),
            patch_reshard(reshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            set_backward_prefetch(model, num_to_prefetch=1)
            loss = model(inp)
            self.assertEqual(events, expected_forward_events)
            events.clear()
            loss.sum().backward()
            expected_backward_events = [
                ("unshard", "", TrainingState.PRE_BACKWARD),
                # Root prefetches `layers.3` per default
                ("unshard", "layers.3", TrainingState.PRE_BACKWARD),
                # `layers.i` prefetches for `layers.i-1` (same as default)
                ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                ("reshard", "layers.3", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.3", TrainingState.POST_BACKWARD),
                ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                ("reshard", "layers.2", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
                ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                ("reshard", "layers.1", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
                ("reshard", "layers.0", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                ("reshard", "", TrainingState.POST_BACKWARD),
                ("post_backward", "", TrainingState.POST_BACKWARD),
            ]
            self.assertEqual(events, expected_backward_events)
            events.clear()

            set_backward_prefetch(model, num_to_prefetch=2)
            loss = model(inp)
            self.assertEqual(events, expected_forward_events)
            events.clear()
            loss.sum().backward()
            expected_backward_events = [
                ("unshard", "", TrainingState.PRE_BACKWARD),
                # Root prefetches `layers.3` per default
                ("unshard", "layers.3", TrainingState.PRE_BACKWARD),
                # `layers.i` prefetches for `layers.i-1` and `layers.i-2`
                ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                ("reshard", "layers.3", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.3", TrainingState.POST_BACKWARD),
                ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                ("reshard", "layers.2", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.2", TrainingState.POST_BACKWARD),
                ("reshard", "layers.1", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.1", TrainingState.POST_BACKWARD),
                ("reshard", "layers.0", TrainingState.POST_BACKWARD),
                ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                ("reshard", "", TrainingState.POST_BACKWARD),
                ("post_backward", "", TrainingState.POST_BACKWARD),
            ]
            self.assertEqual(events, expected_backward_events)
            events.clear()

    @skip_if_lt_x_gpu(2)
    def test_set_modules_to_backward_prefetch_inside_ac(self):
        n_layers = 3
        reshard_after_forward = True
        # use checkpoint wrapper instead of torch.utils
        model_args = ModelArgs(
            n_layers=n_layers, checkpoint_activations=False, weight_tying=False
        )
        model = Transformer(model_args)
        apply_activation_checkpointing(
            model, check_fn=lambda m: isinstance(m, TransformerBlock)
        )
        apply_activation_checkpointing(
            model, check_fn=lambda m: isinstance(m, FeedForward)
        )
        fully_shard([model.tok_embeddings, model.pos_embeddings])
        for layer in model.layers:
            # mimic fully_shard(layer.moe.experts)
            fully_shard(
                layer.feed_forward.w1, reshard_after_forward=reshard_after_forward
            )
            fully_shard(layer, reshard_after_forward=reshard_after_forward)
        fully_shard(
            [model.norm, model.output], reshard_after_forward=reshard_after_forward
        )
        fully_shard(model, reshard_after_forward=reshard_after_forward)
        inp = torch.randint(
            0,
            model_args.vocab_size,
            (2, model_args.max_seq_len),
            device=device.type,
        )

        def set_backward_prefetch(model: Transformer) -> None:
            # tell pyre model.set_modules_to_backward_prefetch is available
            if not isinstance(model, FSDPModule):
                raise AssertionError(f"Expected FSDPModule, got {type(model)}")
            if not isinstance(model.output, FSDPModule):
                raise AssertionError(f"Expected FSDPModule, got {type(model.output)}")

            # mimic deepseek MOE
            # prefetch layer - 1 and its feedforward before cpu sync during a2a
            reversed_transformer_blocks = list(reversed(model.layers))
            prev_transformer_blocks = reversed_transformer_blocks[1:] + [None]

            if (
                model.norm is not None
                and model.output is not None
                and len(model.layers) > 0
            ):
                if not isinstance(reversed_transformer_blocks[0], FSDPModule):
                    raise AssertionError(
                        f"Expected FSDPModule, got {type(reversed_transformer_blocks[0])}"
                    )
                model.output.set_modules_to_backward_prefetch(
                    [reversed_transformer_blocks[0]]
                )

            for transformer_block, prev_transformer_block in zip(
                reversed_transformer_blocks, prev_transformer_blocks
            ):
                if not isinstance(transformer_block, FSDPModule):
                    raise AssertionError(
                        f"Expected FSDPModule, got {type(transformer_block)}"
                    )
                if prev_transformer_block is not None:
                    if not isinstance(prev_transformer_block, FSDPModule):
                        raise AssertionError(
                            f"Expected FSDPModule, got {type(prev_transformer_block)}"
                        )
                    if not hasattr(prev_transformer_block.feed_forward, "w1"):
                        raise AssertionError(
                            "Expected prev_transformer_block.feed_forward to have 'w1' attribute"
                        )
                    if not isinstance(
                        prev_transformer_block.feed_forward.w1, FSDPModule
                    ):
                        raise AssertionError(
                            f"Expected FSDPModule, got {type(prev_transformer_block.feed_forward.w1)}"
                        )
                    transformer_block.set_modules_to_backward_prefetch(
                        [
                            prev_transformer_block,
                            prev_transformer_block.feed_forward.w1,
                        ]
                    )
                elif model.tok_embeddings is not None:
                    if not isinstance(model.tok_embeddings, FSDPModule):
                        raise AssertionError(
                            f"Expected FSDPModule, got {type(model.tok_embeddings)}"
                        )
                    transformer_block.set_modules_to_backward_prefetch(
                        [model.tok_embeddings]
                    )

        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        reshard_with_record = self._get_reshard_with_record(
            FSDPParamGroup.reshard, events
        )
        with (
            patch_unshard(unshard_with_record),
            patch_reshard(reshard_with_record),
        ):
            loss = model(inp)
            events.clear()
            loss.sum().backward()
            expected_backward_events = [
                ("unshard", "norm, output", TrainingState.PRE_BACKWARD),
                ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                ("reshard", "norm, output", TrainingState.POST_BACKWARD),
                # layers.2 prefetch w1
                (
                    "unshard",
                    "layers.2._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.PRE_BACKWARD,
                ),
                # layers.2.w1 prefetch layers.1
                ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                (
                    "reshard",
                    "layers.2._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.2", TrainingState.POST_BACKWARD),
                (
                    "unshard",
                    "layers.1._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.PRE_BACKWARD,
                ),
                ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                (
                    "reshard",
                    "layers.1._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.1", TrainingState.POST_BACKWARD),
                (
                    "unshard",
                    "layers.0._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.PRE_BACKWARD,
                ),
                (
                    "unshard",
                    "tok_embeddings, pos_embeddings",
                    TrainingState.PRE_BACKWARD,
                ),
                (
                    "reshard",
                    "layers.0._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.0", TrainingState.POST_BACKWARD),
                (
                    "reshard",
                    "tok_embeddings, pos_embeddings",
                    TrainingState.POST_BACKWARD,
                ),
            ]
            self.assertEqual(events, expected_backward_events)
            events.clear()

            set_backward_prefetch(model)
            loss = model(inp)
            events.clear()
            loss.sum().backward()
            expected_backward_events = [
                ("unshard", "norm, output", TrainingState.PRE_BACKWARD),
                # root explicit prefetch layers.2
                ("unshard", "layers.2", TrainingState.PRE_BACKWARD),
                ("reshard", "norm, output", TrainingState.POST_BACKWARD),
                # layers.2 prefetch layers.1 and feed_forward
                ("unshard", "layers.1", TrainingState.PRE_BACKWARD),
                (
                    "unshard",
                    "layers.1._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.PRE_BACKWARD,
                ),
                # AC recompute_fn
                (
                    "unshard",
                    "layers.2._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.FORWARD,
                ),
                (
                    "reshard",
                    "layers.2._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.2", TrainingState.POST_BACKWARD),
                # layers.1 prefetch layers.0
                ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                (
                    "unshard",
                    "layers.0._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.PRE_BACKWARD,
                ),
                (
                    "reshard",
                    "layers.1._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.1", TrainingState.POST_BACKWARD),
                # layers.0 prefetch embeddings
                (
                    "unshard",
                    "tok_embeddings, pos_embeddings",
                    TrainingState.PRE_BACKWARD,
                ),
                (
                    "reshard",
                    "layers.0._checkpoint_wrapped_module.feed_forward._checkpoint_wrapped_module.w1",
                    TrainingState.POST_BACKWARD,
                ),
                ("reshard", "layers.0", TrainingState.POST_BACKWARD),
                (
                    "reshard",
                    "tok_embeddings, pos_embeddings",
                    TrainingState.POST_BACKWARD,
                ),
            ]
            self.assertEqual(events, expected_backward_events)
            events.clear()

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_multi_module_backward_prefetch(self):
        n_layers = 5
        model_args = ModelArgs(
            n_layers=n_layers, checkpoint_activations=True, weight_tying=False
        )
        model = Transformer(model_args)
        for i in range(n_layers):
            if i == 0:
                fully_shard(model.layers[i])
            elif i % 2 == 1:
                fully_shard([model.layers[i], model.layers[i + 1]])
        fully_shard([model.tok_embeddings, model.pos_embeddings])
        fully_shard([model.norm, model.output], reshard_after_forward=False)
        fully_shard(model)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        inp = torch.randint(
            0,
            model_args.vocab_size,
            (2, model_args.max_seq_len),
            device=device.type,
        )
        with (
            patch_unshard(unshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            for _ in range(3):
                loss = model(inp)
                expected_events = [
                    (
                        "unshard",
                        "tok_embeddings, pos_embeddings",
                        TrainingState.FORWARD,
                    ),
                    ("unshard", "layers.0", TrainingState.FORWARD),
                    ("unshard", "layers.1, layers.2", TrainingState.FORWARD),
                    ("unshard", "layers.3, layers.4", TrainingState.FORWARD),
                    ("unshard", "norm, output", TrainingState.FORWARD),
                ]
                self.assertEqual(events, expected_events)
                events.clear()
                loss.sum().backward()
                expected_events = [
                    # (norm, output) does not reshard after forward, so there is
                    # no unshard to begin backward
                    ("unshard", "layers.3, layers.4", TrainingState.PRE_BACKWARD),
                    ("post_backward", "norm, output", TrainingState.POST_BACKWARD),
                    ("unshard", "layers.1, layers.2", TrainingState.PRE_BACKWARD),
                    (
                        "post_backward",
                        "layers.3, layers.4",
                        TrainingState.POST_BACKWARD,
                    ),
                    ("unshard", "layers.0", TrainingState.PRE_BACKWARD),
                    (
                        "post_backward",
                        "layers.1, layers.2",
                        TrainingState.POST_BACKWARD,
                    ),
                    (
                        "unshard",
                        "tok_embeddings, pos_embeddings",
                        TrainingState.PRE_BACKWARD,
                    ),
                    ("post_backward", "layers.0", TrainingState.POST_BACKWARD),
                    (
                        "post_backward",
                        "tok_embeddings, pos_embeddings",
                        TrainingState.POST_BACKWARD,
                    ),
                ]
                events.clear()
                optim.step()
                optim.zero_grad()

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_multi_module_unused_module(self):
        class ModuleWithUnusedLinear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.unused_lin = nn.Linear(1, 1)
                self.lin = nn.Linear(16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return nn.functional.relu(self.lin(x))

        model = nn.Sequential(
            ModuleWithUnusedLinear(), ModuleWithUnusedLinear(), nn.Linear(16, 16)
        )
        fully_shard([model[0].unused_lin, model[0].lin], reshard_after_forward=True)
        fully_shard([model[1].unused_lin, model[1].lin], reshard_after_forward=True)
        fully_shard(model)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        events: list[EventType] = []
        unshard_with_record = self._get_unshard_with_record(
            FSDPParamGroup.unshard, events
        )
        post_backward_with_record = self._get_post_backward_with_record(
            FSDPParamGroup.post_backward, events
        )
        inp = torch.randn((2, 16), device=device.type)
        with (
            patch_unshard(unshard_with_record),
            patch_post_backward(post_backward_with_record),
        ):
            for _ in range(3):
                loss = model(inp)
                expected_events = [
                    ("unshard", "", TrainingState.FORWARD),
                    ("unshard", "0.unused_lin, 0.lin", TrainingState.FORWARD),
                    ("unshard", "1.unused_lin, 1.lin", TrainingState.FORWARD),
                ]
                self.assertEqual(events, expected_events)
                events.clear()
                loss.sum().backward()
                # `_force_complete_incomplete_states` completes post-forward
                # for the incomplete groups (both `model[0]` and `model[1]`
                # have `unused_lin` that never ran forward), reshards, and
                # registers pre-backward hooks on the root output; those
                # hooks fire at backward start (unshard events). Only
                # group1's post_backward fires via autograd (model[1]'s
                # input requires grad); root and group0's post_backwards
                # fire in the final callback in all-states pre-order.
                expected_events = [
                    ("unshard", "1.unused_lin, 1.lin", TrainingState.PRE_BACKWARD),
                    ("unshard", "0.unused_lin, 0.lin", TrainingState.PRE_BACKWARD),
                    (
                        "post_backward",
                        "1.unused_lin, 1.lin",
                        TrainingState.POST_BACKWARD,
                    ),
                    ("post_backward", "", TrainingState.POST_BACKWARD),
                    (
                        "post_backward",
                        "0.unused_lin, 0.lin",
                        TrainingState.POST_BACKWARD,
                    ),
                ]
                self.assertEqual(events, expected_events)
                events.clear()
                optim.step()
                optim.zero_grad()

    @skip_if_lt_x_gpu(2)
    def test_backward_misprefetch(self):
        torch.manual_seed(42)
        model = MLP(dim=16, device=device)
        ref_model = copy.deepcopy(model)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        fully_shard(model.in_proj)
        fully_shard(model.out_proj)
        fully_shard(model)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        # Backward should run through `out_proj` -> `in_proj`, so if `in_proj`
        # prefetches for `out_proj`, then this is a misprefetch, as `out_proj`
        # should not be needed anymore for backward.
        model.in_proj.set_modules_to_backward_prefetch([model.out_proj])

        torch.manual_seed(self.rank + 1)
        inp = torch.randn((2, 16), device=device.type)
        for _ in range(3):
            ref_optim.zero_grad()
            ref_loss = ref_model(inp).sum()
            ref_loss.backward()
            for param in ref_model.parameters():
                dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            ref_optim.step()
            optim.zero_grad()
            loss = model(inp).sum()
            loss.backward()
            optim.step()
            self.assertEqual(ref_loss, loss)

    @skip_if_lt_x_gpu(4)
    def test_unused_backward_prefetch_with_post_forward_mesh(self):
        """
        Tests that a backward prefetch of a group that backward does not use,
        which gathers over the post-forward mesh, is discarded when the group
        reshards instead of being copied out by the next forward.
        """

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin0, self.lin1, self.lin2 = (nn.Linear(16, 16) for _ in range(3))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = self.lin0(x)
                self.lin1(y)  # does not reach the loss
                return self.lin2(y)

        torch.manual_seed(42)
        model = Model().to(device)
        ref_model = copy.deepcopy(model)
        for lin in (model.lin0, model.lin1, model.lin2):
            fully_shard(lin, reshard_after_forward=2)
        fully_shard(model)
        optim = torch.optim.SGD(model.parameters(), lr=1e-2)
        ref_optim = torch.optim.SGD(ref_model.parameters(), lr=1e-2)
        unused_group = model.lin1._get_fsdp_state()._fsdp_param_group
        torch.manual_seed(42 + self.rank)
        for _ in range(2):
            # Gradient accumulation keeps the first backward from finalizing
            for is_last_backward in (False, True):
                model.set_is_last_backward(is_last_backward)
                model.set_requires_gradient_sync(is_last_backward)
                inp = torch.randn((4, 16), device=device.type)
                losses = [ref_model(inp).sum(), model(inp).sum()]
                for loss in losses:
                    loss.backward()
                self.assertEqual(losses[0], losses[1])
                self.assertIsNone(unused_group._all_gather_result)
            for param in ref_model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            for _optim in (ref_optim, optim):
                _optim.step()
                _optim.zero_grad()

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/149349")
    @skip_if_lt_x_gpu(2)
    def test_unshard_async(self):
        class ReduceModule(nn.Module):
            def __init__(self, dim: int, mesh: DeviceMesh):
                super().__init__()
                self.mesh = mesh
                self.weight = nn.Parameter(torch.randn(dim, dim))

            def forward(self, x: torch.Tensor):
                y = F.relu(x @ self.weight)
                # NOTE: This all-reduce is not differentiable and is included
                # to exercise the overlap.
                work = dist.all_reduce(y, group=self.mesh.get_group(), async_op=True)
                return y, work

        class MLPs(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.mlp1 = MLP(dim)
                self.mlp2 = MLP(dim)
                self.mlp3 = MLP(dim)

            def forward(self, ys: list[torch.Tensor], works: list[dist.Work]):
                (y1, y2, y3), (work1, work2, work3) = ys, works
                work1.wait()
                z1 = self.mlp1(y1)
                work2.wait()
                z2 = self.mlp2(y2)
                work3.wait()
                z3 = self.mlp3(y3)
                return z1 + z2 + z3

        class ReduceModel(nn.Module):
            def __init__(self, dim: int, mesh: DeviceMesh):
                super().__init__()
                self.reduce_module1 = ReduceModule(dim, mesh)
                self.reduce_module2 = ReduceModule(dim, mesh)
                self.reduce_module3 = ReduceModule(dim, mesh)
                self.mlps = MLPs(dim)

            def forward(self, x: torch.Tensor):
                y1, work1 = self.reduce_module1(x)
                if isinstance(self.mlps.mlp1, FSDPModule):
                    self.mlps.mlp1.unshard(async_op=True)
                y2, work2 = self.reduce_module2(x)
                if isinstance(self.mlps.mlp2, FSDPModule):
                    self.mlps.mlp2.unshard(async_op=True)
                y3, work3 = self.reduce_module3(x)
                if isinstance(self.mlps.mlp3, FSDPModule):
                    self.mlps.mlp3.unshard(async_op=True)
                return self.mlps([y1, y2, y3], [work1, work2, work3])

        mesh = init_device_mesh(device.type, (self.world_size,))
        batch_size, dim = 2, 8
        torch.manual_seed(42)
        ref_model = replicate(ReduceModel(dim, mesh).to(device))
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        torch.manual_seed(42)
        model = ReduceModel(dim, mesh)
        fully_shard(model.mlps.mlp1, reshard_after_forward=False)
        fully_shard(model.mlps.mlp2, reshard_after_forward=False)
        fully_shard(model.mlps.mlp3, reshard_after_forward=False)
        fully_shard(model.mlps)
        replicate(model.to(device))
        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=True)
        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn((batch_size, dim), device=device.type)
        for _ in range(4):
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                losses.append(_model(inp).sum())
                losses[-1].backward()
                with implicit_replication():
                    _optim.step()
                _optim.zero_grad()
            self.assertEqual(losses[0], losses[1])

    @skip_if_lt_x_gpu(2)
    def test_reduce_scatter_records_consumer_stream(self):
        # A backend can register a device impl of fsdp::record_grad_output_stream at
        # import time. Then the op is not a no-op on that device, so the not-opted-in
        # case is not testable there. Run only the opted-in case on such a device.
        import torch.distributed.fsdp._fully_shard._fsdp_collectives

        backend_has_impl = torch._C._dispatch_has_kernel_for_dispatch_key(
            "fsdp::record_grad_output_stream",
            torch._C._dispatch_key_for_device(device.type),
        )
        needs_record_stream = [True] if backend_has_impl else [True, False]
        self.run_subtests(
            {
                "needs_record_stream": needs_record_stream,
                "mixed_precision": [False, True],
            },
            self._test_reduce_scatter_records_consumer_stream,
        )

    def _test_reduce_scatter_records_consumer_stream(
        self, needs_record_stream: bool, mixed_precision: bool
    ):
        torch.manual_seed(42)
        model = nn.Sequential(*[nn.Linear(1024, 1024) for _ in range(3)]).to(device)
        if mixed_precision:
            model = model.to(torch.bfloat16)
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        mp_policy = (
            MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            if mixed_precision
            else None
        )
        for module in model:
            if mp_policy is not None:
                fully_shard(module, mp_policy=mp_policy)
            else:
                fully_shard(module)
        if mp_policy is not None:
            fully_shard(model, mp_policy=mp_policy)
        else:
            fully_shard(model)

        recorded_dtypes = []
        orig_record_stream = torch.Tensor.record_stream

        def _record_stream_spy(tensor, stream):
            recorded_dtypes.append(tensor.dtype)
            return orig_record_stream(tensor, stream)

        from torch.library import _scoped_library

        inp_dtype = torch.bfloat16 if mixed_precision else torch.float32

        def _run_backward():
            with patch.object(torch.Tensor, "record_stream", _record_stream_spy):
                for _ in range(2):
                    inp = torch.randn(8, 1024, device=device, dtype=inp_dtype)
                    model(inp).sum().backward()
                device_module.synchronize()

        if needs_record_stream:
            # Model a backend that opts in: register an impl of the
            # fsdp::record_grad_output_stream op for this device. The impl records
            # the consumer stream on the reduce-scatter output, exactly as a
            # backend whose free releases device memory must.
            with _scoped_library("fsdp", "FRAGMENT") as test_lib:

                @torch.library.impl(
                    "fsdp::record_grad_output_stream", device.type, lib=test_lib
                )
                def _record(buffer, stream_id, device_index, device_type_enum):
                    buffer.record_stream(
                        torch.Stream(
                            stream_id=stream_id,
                            device_index=device_index,
                            device_type=device_type_enum,
                        )
                    )

                _run_backward()
        else:
            # No impl registered: the op is the default no-op, so FSDP2 must not
            # record any stream.
            _run_backward()

        if needs_record_stream:
            # The reduce-scatter output that backs the sharded gradient is the POST-cast
            # tensor (orig_dtype). In mixed precision that is bf16, not the reduce_dtype
            # (fp32) buffer, so record_stream must land on the orig_dtype tensor.
            expected_dtype = torch.bfloat16 if mixed_precision else torch.float32
            self.assertIn(
                expected_dtype,
                recorded_dtypes,
                f"expected record_stream on the post-cast (orig_dtype={expected_dtype}) "
                f"reduce-scatter output; got {recorded_dtypes}",
            )
        else:
            self.assertEqual(
                recorded_dtypes,
                [],
                "record_stream must not be called when the backend does not advertise "
                "_needs_record_stream_on_free",
            )


class TestFullyShardPrefetchReshardToInt(_FullyShardPrefetchBase, FSDPTest):
    # reshard_after_forward=2 makes every fully_shard call build a new post-forward
    # mesh, and its NCCL communicators hold /dev/shm until the processes exit.
    # Full checkpoint_impl coverage lives in test_fully_shard_backward_prefetch,
    # so run one representative checkpoint_impl here.
    @skip_if_lt_x_gpu(2)
    def test_fully_shard_backward_prefetch_reshard_to_2(self):
        config = {"reshard_after_forward": [2], "checkpoint_impl": ["utils"]}
        self.run_subtests(config, self._test_backward_prefetch_forward_backward)
        self.run_subtests(config, self._test_backward_prefetch_multi_forward)


class TestFullyShardUnshardMultiThread(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    def test_unshard_no_param_group(self):
        # Check that we can call `unshard()` on a module with no parameter
        # group / no managed parameters without erroring
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        for lin in model:
            fully_shard(lin)
        fully_shard(model)
        handle = model.unshard(async_op=True)
        handle.wait()

    def test_unshard_without_lazy_init(self):
        torch.manual_seed(42)
        model = MLP(4)
        for param in model.parameters():
            dist.broadcast(param, src=0)
        ref_model = copy.deepcopy(model)
        fully_shard(model)
        model.unshard()  # no lazy init yet
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            self.assertEqual(ref_param, param)


class TestFullyShardAllocFromPG(FSDPTest):
    # The messages might change when we move to a different NCCL version.
    # Please update this test if it starts failing.
    MEMORY_REGISTER_RE = (
        "NCCL INFO register comm 0x[0-9a-f]+ buffer 0x[0-9a-f]+ size [0-9]+"
    )

    @classmethod
    def _run(cls, *args, **kwargs):
        cls.nccl_log_dir = tempfile.TemporaryDirectory()
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_DEBUG_SUBSYS"] = "INIT,ENV,REG"
        os.environ["NCCL_DEBUG_FILE"] = cls.nccl_log_dir.name + "/nccl_log"
        super()._run(*args, **kwargs)

    @skip_if_lt_x_gpu(2)
    # The NCCL PG refuses to allocate tensors if multicast is unavailable, see
    # https://github.com/pytorch/pytorch/blob/503362d019b3782581492af7767945dbd75ca1c9/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L5634
    def test_fully_shard_alloc_from_pg(self):
        # Run this check inside test instead of using @requires_multicast_support().
        # The decorator would trigger an initialization of SymmMem allocator
        # when Python statically initializes classes in this file, causing
        # SymmMem to fix the allocate backend to "CUDA". This is unfriendly for
        # other tests in this file that requires NCCL backend
        if not _SymmetricMemory.has_multicast_support(DeviceType.CUDA, 0):
            self.skipTest("multicast support is not available")

        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module)
        fully_shard(model)

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        with open(self.nccl_log_dir.name + "/nccl_log") as f:
            self.assertNotRegex(f.read(), self.MEMORY_REGISTER_RE)

        for module in model.modules():
            if isinstance(module, TransformerBlock):
                module.set_allocate_memory_from_process_group_for_comm(True)
        model.set_allocate_memory_from_process_group_for_comm(True)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        with open(self.nccl_log_dir.name + "/nccl_log") as f:
            self.assertRegex(f.read(), self.MEMORY_REGISTER_RE)


class TestFullyShardAllocFromPGValidation(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    def test_exception_when_used_together_with_comm_hooks(self):
        model = nn.Linear(16, 16)
        model = fully_shard(model)
        # ok
        model.set_allocate_memory_from_process_group_for_comm(True)

        # setting custom hook after is also ok
        # (overrides set_allocate_memory_from_process_group_for_comm)
        mock_all_gather = MagicMock(spec=AllGather)
        model.set_custom_all_gather(mock_all_gather)

        # setting this after custom comm is used is ko
        with self.assertRaises(AssertionError):
            model.set_allocate_memory_from_process_group_for_comm(True)


@requires_cuda_p2p_access()
@skip_but_pass_in_sandcastle_if(not TEST_MULTIGPU, "Not enough GPUs to run the test")
@unittest.skipIf(
    not PLATFORM_SUPPORTS_SYMM_MEM, "SymmMem is not supported on this platform"
)
@requires_nccl_version((2, 28), "Need NCCL 2.28+ for CE collectives")
@skipCUDAIf(not SM90OrLater, "requires sm90+")
class TestFullyShardSymmMem(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device) -> str | None:
        return "nccl"

    @classmethod
    def opts(cls):
        if not dist.is_nccl_available():
            return None
        # Enable Zero-CTA policy for CE collectives
        opts = dist.ProcessGroupNCCL.Options()
        opts.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        return opts

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    @parametrize("sum_reduction", [True, False])
    def test_fully_shard_symm_mem(self, sum_reduction: bool):
        torch.manual_seed(42 + self.rank)
        device = torch.device("cuda", self.rank)
        torch.cuda.set_device(device)
        seq_len = 64
        model_args = ModelArgs()
        model_args.dim = 4096
        model_args.max_seq_len = seq_len
        model = Transformer(model_args).to(device)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module)
                module.set_force_sum_reduction_for_comms(sum_reduction)
                module.set_symm_mem_for_comm()
        fully_shard(model)
        model.set_force_sum_reduction_for_comms(sum_reduction)
        model.set_symm_mem_for_comm()

        bs = 4
        inp = torch.randint(0, model_args.vocab_size, (bs, seq_len), device=device)

        def run():
            loss = model(inp)
            loss.sum().backward()

        run()
        torch.cuda.synchronize(device)


instantiate_parametrized_tests(TestFullyShardSymmMem)


class TestFullyShardForceSumReduction(FSDPTestContinuous):
    # The messages might change when we move to a different NCCL version.
    # Please update this test if it starts failing.

    world_size = min(4, device_module.device_count())

    if TEST_WITH_ROCM and torch.cuda.nccl.version()[:2] >= (2, 27):
        COLLECTIVE_RE = (
            r"NCCL INFO {coll}: opCount [0-9a-f]+ sendbuff 0x[0-9a-f]+ recvbuff 0x[0-9a-f]+ acc \(nil\) "
            "count {count} datatype [0-9]+ op {reduce_op} root [0-9]+ comm 0x[0-9a-f]+"
        )
    else:
        COLLECTIVE_RE = (
            "NCCL INFO {coll}: opCount [0-9a-f]+ sendbuff 0x[0-9a-f]+ recvbuff 0x[0-9a-f]+ "
            "count {count} datatype [0-9]+ op {reduce_op} root [0-9]+ comm 0x[0-9a-f]+"
        )
    # See here for the numerical values for each reduction op:
    # https://github.com/NVIDIA/nccl/blob/72d2432094d6ae36abd6e511c3a16a2d052dbf94/src/nccl.h.in#L260-L275
    SUM_REDUCTION = 0
    AVG_REDUCTION = 4

    @classmethod
    def setUpClass(cls):
        cls._saved_nccl_env = {
            k: os.environ.get(k)
            for k in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE")
        }
        cls.nccl_log_dir = tempfile.TemporaryDirectory()
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_DEBUG_SUBSYS"] = "COLL"
        os.environ["NCCL_DEBUG_FILE"] = cls.nccl_log_dir.name + "/nccl_log"
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            for k, v in cls._saved_nccl_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            cls.nccl_log_dir.cleanup()

    def _read_nccl_logs(self, offset: int) -> str:
        with open(os.environ["NCCL_DEBUG_FILE"]) as f:
            f.seek(offset)
            return f.read()

    # Test reduce-scatter only on plain FSDP on 2+ GPUs
    # This test verifies NCCL debug logs and is CUDA-specific.
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(
        not TEST_CUDA, "This test verifies NCCL debug logs and is CUDA-specific"
    )
    def test_fully_shard_force_sum_reduce_scatter(self):
        log_path = os.environ["NCCL_DEBUG_FILE"]
        log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module)
        fully_shard(model)

        # We target a specific count so that we don't pick up the barrier ops
        layer_numel = sum(w.numel() for w in model.layers[0].parameters())
        comms_size = layer_numel // self.world_size
        reduce_scatter_avg_re = self.COLLECTIVE_RE.format(
            coll="ReduceScatter", count=comms_size, reduce_op=self.AVG_REDUCTION
        )
        reduce_scatter_sum_re = self.COLLECTIVE_RE.format(
            coll="ReduceScatter", count=comms_size, reduce_op=self.SUM_REDUCTION
        )

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        logs = self._read_nccl_logs(log_offset)
        # At this stage we should have only AVG, no SUM
        self.assertRegex(logs, reduce_scatter_avg_re)
        self.assertNotRegex(logs, reduce_scatter_sum_re)

        for module in model.modules():
            if isinstance(module, TransformerBlock):
                module.set_force_sum_reduction_for_comms(True)
        model.set_force_sum_reduction_for_comms(True)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        logs = self._read_nccl_logs(log_offset)
        # Now we should also have SUM
        self.assertRegex(logs, reduce_scatter_sum_re)

    # Test both reduce-scatter and all-reduce on HSDP (DDP+FSDP) on 4 GPUs
    # This test verifies NCCL debug logs and is CUDA-specific.
    @skip_if_lt_x_gpu(4)
    @unittest.skipIf(
        not TEST_CUDA, "This test verifies NCCL debug logs and is CUDA-specific"
    )
    def test_fully_shard_force_sum_both_reductions(self):
        log_path = os.environ["NCCL_DEBUG_FILE"]
        log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        mesh = init_device_mesh(
            device.type, (2, self.world_size // 2), mesh_dim_names=("ddp", "fsdp")
        )

        torch.manual_seed(42)
        model_args = ModelArgs()
        model = Transformer(model_args)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, mesh=mesh)
        fully_shard(model, mesh=mesh)

        # We target a specific count so that we don't pick up the barrier ops
        layer_numel = sum(w.numel() for w in model.layers[0].parameters())
        comms_size = layer_numel // (self.world_size // 2)
        reduce_scatter_avg_re = self.COLLECTIVE_RE.format(
            coll="ReduceScatter", count=comms_size, reduce_op=self.AVG_REDUCTION
        )
        reduce_scatter_sum_re = self.COLLECTIVE_RE.format(
            coll="ReduceScatter", count=comms_size, reduce_op=self.SUM_REDUCTION
        )
        all_reduce_avg_re = self.COLLECTIVE_RE.format(
            coll="AllReduce", count=comms_size, reduce_op=self.AVG_REDUCTION
        )
        all_reduce_sum_re = self.COLLECTIVE_RE.format(
            coll="AllReduce", count=comms_size, reduce_op=self.SUM_REDUCTION
        )

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        logs = self._read_nccl_logs(log_offset)
        # At this stage we should have only AVG, no SUM
        self.assertRegex(logs, reduce_scatter_avg_re)
        self.assertRegex(logs, all_reduce_avg_re)
        self.assertNotRegex(logs, reduce_scatter_sum_re)
        self.assertNotRegex(logs, all_reduce_sum_re)

        for module in model.modules():
            if isinstance(module, TransformerBlock):
                module.set_force_sum_reduction_for_comms(True)
        model.set_force_sum_reduction_for_comms(True)

        loss = model(inp)
        loss.sum().backward()

        torch.distributed.barrier()
        torch.accelerator.synchronize()

        logs = self._read_nccl_logs(log_offset)
        # Now we should also have SUM
        self.assertRegex(logs, reduce_scatter_sum_re)
        self.assertRegex(logs, all_reduce_sum_re)


@instantiate_parametrized_tests
class TestFullyShardReduceOpWorldSize1(FSDPTestContinuous):
    @property
    def world_size(self) -> int:
        return 1

    @parametrize("divide_factor", [None, 1.0, 2.0])
    def test_singleton_reduce_reuses_input(self, divide_factor):
        ops = []

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                ops.append(func)
                return func(*args, **(kwargs or {}))

        model = nn.Linear(8, 4, bias=False, device=device)
        fully_shard(model, mesh=init_device_mesh(device.type, (1,)))
        if divide_factor is not None:
            model.set_gradient_divide_factor(divide_factor)
        inp = torch.ones(3, 8, device=device)
        loss = model(inp).sum()
        allocate = DefaultReduceScatter.allocate
        with (
            patch.object(
                DefaultReduceScatter, "allocate", autospec=True, side_effect=allocate
            ) as mock_allocate,
            RecordOps(),
        ):
            loss.backward()
        # The comm allocates nothing and the packed input is not copied to an output
        self.assertEqual(mock_allocate.call_count, 0)
        self.assertNotIn(torch.ops.aten.copy_.default, ops)
        div_ops = (torch.ops.aten.div.Tensor, torch.ops.aten.div_.Tensor)
        divisions = [op for op in ops if op in div_ops]
        self.assertEqual(len(divisions), int(divide_factor not in (None, 1)))
        expected = torch.full_like(inp[:1].expand(4, -1), 3 / (divide_factor or 1))
        self.assertEqual(model.weight.grad.to_local(), expected)

    @unittest.skipIf(not hasattr(device_module, "_sleep"), "requires device sleep")
    @parametrize("hsdp", [False, True])
    def test_singleton_reduce_accumulation_with_delayed_post_reduce(self, hsdp):
        # Delay reduce-scatter stream work so that reading a buffer released
        # too early would race with the next module's backward reusing it. The
        # sleep only widens that window; nothing relies on it for ordering.
        # hsdp=True checks that partial accumulation keeps a separate output.
        sleep_cycles = int(15 * get_cycles_per_ms(device.type))

        def delayed_div_if_needed(tensor, div_factor):
            device_sleep(device.type, sleep_cycles)
            _div_if_needed(tensor, div_factor)

        torch.manual_seed(42)
        dim, num_layers, num_microbatches = 2048, 8, 3
        layers = [nn.Linear(dim, dim, bias=False) for _ in range(num_layers)]
        ref_model = nn.Sequential(*layers).to(device)
        model = copy.deepcopy(ref_model)
        shape = (1, 1) if hsdp else (1,)
        names = ("replicate", "shard") if hsdp else None
        mesh = init_device_mesh(device.type, shape, mesh_dim_names=names)
        for layer in model:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        target = "torch.distributed.fsdp._fully_shard._fsdp_collectives._div_if_needed"
        with patch(target, delayed_div_if_needed):
            for microbatch_idx in range(num_microbatches):
                is_last_microbatch = microbatch_idx == num_microbatches - 1
                if hsdp:
                    model.set_requires_all_reduce(is_last_microbatch)
                inp = torch.randn(512, dim, device=device)
                ref_model(inp).square().mean().backward()
                model(inp).square().mean().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            self.assertEqual(param.grad.to_local(), ref_param.grad)

    @parametrize("hsdp", [False, True])
    def test_singleton_reduce_custom_comm_persistent_input(self, hsdp):
        class PersistentInputReduceScatter(DefaultReduceScatter):
            # Comm allows reusing a persistent buffer for the input
            def __init__(self):
                self.buffer = None
                self.next_allocation_is_input = True

            def allocate(self, size, *, dtype, device):
                is_input = self.next_allocation_is_input
                self.next_allocation_is_input = not is_input
                if not is_input:
                    return super().allocate(size, dtype=dtype, device=device)
                if self.buffer is None:
                    self.buffer = super().allocate(size, dtype=dtype, device=device)
                return self.buffer

        torch.manual_seed(42)
        layers = [nn.Linear(16, 16, bias=False) for _ in range(4)]
        ref_model = nn.Sequential(*layers).to(device)
        model = copy.deepcopy(ref_model)
        shape = (1, 1) if hsdp else (1,)
        names = ("replicate", "shard") if hsdp else None
        mesh = init_device_mesh(device.type, shape, mesh_dim_names=names)
        comm = PersistentInputReduceScatter()
        for layer in model:
            fully_shard(layer, mesh=mesh)
            layer.set_custom_reduce_scatter(comm)
        fully_shard(model, mesh=mesh)
        inp = torch.randn(8, 16, device=device)
        ref_model(inp).square().mean().backward()
        model(inp).square().mean().backward()
        # No reduce-scatter runs, so the comm is never asked for a buffer
        self.assertIsNone(comm.buffer)
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            self.assertEqual(param.grad.to_local(), ref_param.grad)

    @parametrize("hsdp", [False, True])
    @parametrize("split_by", ["fp16_reduce", "force_sum"])
    def test_singleton_split_divide_factor(self, split_by, hsdp):
        # fp16 and forced-sum reductions split the divide factor into pre/post
        # factors, so the singleton path must not divide by it again
        model = nn.Linear(8, 4, bias=False, device=device)
        shape = (1, 1) if hsdp else (1,)
        names = ("replicate", "shard") if hsdp else None
        mesh = init_device_mesh(device.type, shape, mesh_dim_names=names)
        reduce_dtype = torch.float16 if split_by == "fp16_reduce" else None
        mp_policy = MixedPrecisionPolicy(reduce_dtype=reduce_dtype)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)
        model.set_gradient_divide_factor(4.0)
        model.set_force_sum_reduction_for_comms(split_by == "force_sum")
        inp = torch.ones(3, 8, device=device)
        model(inp).sum().backward()
        expected = torch.full_like(inp[:1].expand(4, -1), 3 / 4)
        self.assertEqual(model.weight.grad.to_local(), expected)

    def test_size1_reduceop(self):
        from torch.distributed.distributed_c10d import ReduceOp

        model = nn.Linear(1024, 1025)
        ref_model = copy.deepcopy(model).to(device)
        ref_optim = torch.optim.Adam(ref_model.parameters())
        fully_shard(
            model,
            mesh=init_device_mesh(device.type, (1,)),
            reshard_after_forward=False,
        )
        optim = torch.optim.Adam(model.parameters())

        inp = torch.randn(1025, 1024, device=device.type)
        for _ in range(3):
            ref_optim.zero_grad()
            ref_loss = ref_model(inp).sum()
            ref_loss.backward()
            for param in ref_model.parameters():
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            ref_optim.step()

            optim.zero_grad()
            loss = model(inp).sum()
            loss.backward()
            optim.step()
            self.assertEqual(loss, ref_loss)
            self.assertEqual(
                model.bias.grad._local_tensor,
                ref_model.bias.grad,
            )

        state = model._get_fsdp_state()
        fsdp_param_group = state._fsdp_param_group
        group = fsdp_param_group.mesh_info.shard_process_group
        (
            _,
            _,
            _,
            all_reduce_op,
        ) = _get_gradient_divide_factors(group, None, torch.float32)
        self.assertEqual(all_reduce_op, ReduceOp.SUM)


def _param_contiguous_views(output, param_metadata, world_size):
    # One payload per parameter, each viewed with its own version counter
    numels = [param.input_numels[0] * world_size for param in param_metadata]
    return [[view.data] for view in output.split(numels)]


class _ReorderWork(dist.Work):
    def __init__(self, work, reorder):
        super().__init__()
        self.work = work
        self.reorder = reorder

    def wait(self, timeout=None):
        self.work.wait()
        self.reorder()
        return True


class _ParamContiguousAllGather(DefaultAllGather):
    """Writes parameter-contiguous output when the layout's metadata selects it,
    by reordering a rank-major all-gather. It keeps no per-call state, so one
    instance can serve several modules."""

    def __init__(self):
        self.param_contiguous_calls = self.rank_major_calls = self.async_calls = 0

    def __call__(
        self, output_tensor, input_tensor, group, async_op=False, output_metadata=None
    ):
        self.async_calls += int(async_op)
        if (split_sizes := output_metadata) is None:
            self.rank_major_calls += 1
            return super().__call__(output_tensor, input_tensor, group, async_op)
        self.param_contiguous_calls += 1
        # The layout's copy-in packs into storage independent of the output
        out_ptr = output_tensor.untyped_storage().data_ptr()
        if input_tensor.untyped_storage().data_ptr() == out_ptr:
            raise AssertionError("copy_in packed into the collective output")
        world_size = group.size()
        rank_major = torch.empty_like(output_tensor)
        work = super().__call__(rank_major, input_tensor, group, async_op)

        def reorder():
            outputs = output_tensor.split([size * world_size for size in split_sizes])
            torch.split_with_sizes_copy(
                rank_major.view(world_size, -1),
                split_sizes,
                dim=1,
                out=[output.view(world_size, -1) for output in outputs],
            )

        if work is None:
            reorder()
            return None
        return _ReorderWork(work, reorder)


class _ParamContiguousLayout(AllGatherLayout):
    """Backs a group's parameters with one FSDP-owned buffer that the
    parameter-contiguous output of its ``comm``, a ``_ParamContiguousAllGather``,
    refills with a single copy.

    ``mode`` is "custom" to always select parameter-contiguous output,
    "rank_major" to always fall back, or "alternate" to fall back on the first
    all-gather and then alternate. "rank_major" never selects
    parameter-contiguous output, so it also runs without a ``comm``, on FSDP's
    default all-gather.
    """

    def __init__(self, mode, comm=None):
        self.mode = mode
        self.comm = comm
        self.num_prepares = 0
        # This call's choice, which finalize checks against FSDP's metadata
        self.split_sizes = None
        self.single_copy_refills = 0

    def prepare_output(self, metadata):
        if self.mode == "alternate":
            custom = self.num_prepares % 2 == 1
        else:
            custom = self.mode == "custom"
        self.num_prepares += 1
        # Payloads gathered along dim 0 are contiguous within their parameter
        if custom and all(size == 1 for size in metadata.input_outer_sizes):
            self.split_sizes = metadata.input_split_sizes
        else:
            self.split_sizes = None
        return self.split_sizes

    def finalize_outputs(self, metadata):
        if metadata.output_metadata is not self.split_sizes:
            raise AssertionError("FSDP passed another call's output metadata")
        output, params = metadata.all_gather_output, metadata.param_metadata
        world_size, buffers = metadata.world_size, metadata.buffers
        if not buffers:
            buffer = output.clone()
            views = _param_contiguous_views(buffer, params, world_size)
            return AllGatherOutputs(tensors=views, buffers=[buffer])
        if any(buffer.untyped_storage().size() == 0 for buffer in buffers):
            raise AssertionError("FSDP passed a buffer without storage")
        if len(buffers) == 1 and buffers[0].numel() == output.numel():
            buffers[0].copy_(output)
            self.single_copy_refills += 1
        else:
            # A rank-major first all-gather gave each output its own buffer
            views = _param_contiguous_views(output, params, world_size)
            for param, (view,) in zip(params, views):
                param.outputs[0].copy_(view)
        return AllGatherOutputs(
            tensors=[param.outputs for param in params], buffers=buffers
        )


@instantiate_parametrized_tests
class TestAllGatherLayouts(TestCase):
    PASSING = ["fsdp_owned", "offset_buffer", "rebound_buffer"]
    ERRORS = {
        "no_buffers": "of lin.weight does not view the persistent",
        "not_viewing": "of lin.weight does not view the persistent",
        "strided_output": "of lin.bias must be a contiguous 1-D tensor of 4 elements",
        "wrong_dtype": "must have dtype torch.float32, but has torch.float64",
        "extra_param": "returned 3 parameter outputs for 2 parameters",
        "missing_output": "returned 0 outputs for the 1 payloads of lin.bias",
        "collective_buffer": "resizable storage of their own, not the collective's",
        "input_buffer": "not the collective's input or output",
        "fixed_storage": "resizable storage of their own",
        "meta_buffer": "on cpu with resizable storage",
    }
    REFILL_ERRORS = {
        "new_outputs": "did not refill",
        "extra_param_refill": "returned 3 parameter outputs for 2 parameters",
        "missing_output_refill": "did not refill",
        "swapped_output_refill": "did not refill the outputs of lin.weight",
    }

    @parametrize("case", [*PASSING, *ERRORS, *REFILL_ERRORS])
    def test_output_ownership(self, case):
        test, world_size = self, 2
        params = []
        for fqn in ("lin.weight", "lin.bias"):
            param = FSDPParam.__new__(FSDPParam)
            param.all_gather_outputs = []
            param._unsharded_inner_tensors = []
            param._param_fqn = fqn
            params.append(param)
        returned_buffers = []

        class Layout(AllGatherLayout):
            def prepare_output(self, metadata):
                return "custom"

            def finalize_outputs(self, metadata):
                output, params = metadata.all_gather_output, metadata.param_metadata
                if metadata.buffers:
                    test.assertGreater(metadata.buffers[0].untyped_storage().size(), 0)
                    metadata.buffers[0].copy_(output)
                    tensors = [param.outputs for param in params]
                    if case == "new_outputs":
                        tensors = _param_contiguous_views(
                            metadata.buffers[0], params, metadata.world_size
                        )
                    elif case == "extra_param_refill":
                        tensors.append([])
                    elif case == "missing_output_refill":
                        tensors = [[] for _ in params]
                    elif case == "swapped_output_refill":
                        params[0].outputs[0] = params[0].outputs[0].clone()
                    elif case == "rebound_buffer":  # FSDP keeps its own lists
                        for buffers in (metadata.buffers, returned_buffers[0]):
                            buffers[0] = buffers[0].clone()
                    return AllGatherOutputs(tensors=tensors, buffers=metadata.buffers)
                # The buffer may view the middle of a larger storage
                padded = case == "offset_buffer"
                buffer = torch.empty(output.numel() + 8)[4:-4] if padded else output
                buffer = buffer.clone() if not padded else buffer.copy_(output)
                if case == "wrong_dtype":
                    buffer = buffer.double()
                elif case == "collective_buffer":
                    buffer = output
                elif case == "input_buffer":
                    buffer = collective_input.copy_(output)
                elif case == "fixed_storage":
                    buffer = torch.from_numpy(buffer.numpy())  # not resizable
                elif case == "meta_buffer":
                    buffer = buffer.to("meta")
                views = _param_contiguous_views(buffer, params, metadata.world_size)
                buffers = [buffer]
                if case == "no_buffers":
                    buffers = []
                elif case == "not_viewing":
                    buffers = [torch.empty_like(output)]
                elif case == "strided_output":
                    views[1] = [buffer[::2]]
                elif case == "extra_param":
                    views.append([])
                elif case == "missing_output":
                    views[1] = []
                returned_buffers.append(buffers)  # a layout may keep this list
                return AllGatherOutputs(tensors=views, buffers=buffers)

        def finalize(source, persistent):
            result = AllGatherResult(
                source, None, None, [[source.dtype]] * 2, [[2], [2]], [2, 2], [1, 1]
            )
            # With the metadata that Layout's prepare_output returns
            result = result._replace(
                layout=Layout(),
                output_metadata="custom",
                all_gather_input=collective_input,
            )
            return foreach_all_gather_copy_out(
                result,
                params,
                SimpleNamespace(size=lambda: world_size),
                persistent,
            )

        source, collective_input = torch.arange(8.0), torch.empty(8)
        if case in self.ERRORS:
            with self.assertRaisesRegex(ValueError, self.ERRORS[case]):
                finalize(source, None)
            # FSDP checks every output before adopting any
            for param in params:
                self.assertEqual(param.all_gather_outputs, [])
            return
        persistent = finalize(source.clone(), None)
        outputs = [param.all_gather_outputs for param in params]
        self.assertEqual(torch.cat([output[0] for output in outputs]), source)
        (buffer,) = persistent.tensors
        storage = outputs[0][0].untyped_storage()
        self.assertEqual(storage._cdata, buffer.untyped_storage()._cdata)
        storage_nbytes = source.nbytes + (32 if case == "offset_buffer" else 0)
        self.assertEqual(persistent.nbytes, [storage_nbytes])
        for param in params:
            # The group owns the shared storage, not the parameter
            param.free_unsharded_param()
        self.assertEqual(storage.size(), storage_nbytes)
        # Reshard frees the group's buffer
        persistent.free()
        self.assertEqual(storage.size(), 0)
        if case in self.REFILL_ERRORS:
            with self.assertRaisesRegex(ValueError, self.REFILL_ERRORS[case]):
                finalize(source + 1, persistent)
            return
        self.assertIs(finalize(source + 1, persistent), persistent)
        for param, previous in zip(params, outputs):
            self.assertIs(param.all_gather_outputs, previous)
        self.assertEqual(storage.size(), storage_nbytes)
        self.assertEqual(torch.cat([output[0] for output in outputs]), source + 1)
        self.assertIs(persistent.tensors[0], buffer)


class TestAllGatherLayoutCopyOut(TestCase):
    def test_delegated_copy_out(self, device):
        # Mixed payload dtypes share a uint8 buffer, whose split sizes count bytes
        world_size, dims = 2, [1, 0]
        values = [torch.randn(2, 4, 6, device=device), torch.randn(4, 2, device=device)]
        values[1] = values[1].to(torch.bfloat16)
        shards = [value.chunk(world_size, dim) for value, dim in zip(values, dims)]
        chunks = [s[r].contiguous().view(-1) for r in range(world_size) for s in shards]
        params = [
            AllGatherParamMetadata(
                input_numels=[shard[0].numel()],
                input_dtypes=[value.dtype],
                outer_sizes=[math.prod(shard[0].shape[:dim])],
                outputs=[],
            )
            for shard, value, dim in zip(shards, values, dims)
        ]
        outputs = DefaultAllGatherLayout().finalize_outputs(
            AllGatherFinalizeMetadata(
                all_gather_output=torch.cat([c.view(torch.uint8) for c in chunks]),
                param_metadata=params,
                world_size=world_size,
                output_metadata=None,
                buffers=[],
            )
        )
        # Each output is its own buffer
        for buffer, (output,) in zip(outputs.buffers, outputs.tensors, strict=True):
            self.assertIs(buffer, output)
        for ts, value in zip(outputs.tensors, values):
            self.assertEqual(ts[0].view(value.shape), value)


class TestFullyShardAllGatherLayoutSetters(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    def test_layout_comm(self):
        model = nn.Linear(8, 8)
        fully_shard(model, mesh=init_device_mesh("cpu", (self.world_size,)))
        group = model._get_fsdp_state()._fsdp_param_group
        native = DefaultAllGatherLayout(all_gather_output_fn_with_native_copy)
        comm = _ParamContiguousAllGather()
        # Under the default layout, neither setter replaces what the other installed
        model.set_all_gather_layout(native)
        model.set_custom_all_gather(comm)
        self.assertIs(group._all_gather_layout, native)
        self.assertIs(group._all_gather_comm, comm)
        # Installed comms only work with the default layout: a custom layout, which
        # carries its own comm, is rejected while one is installed and then rejects
        # them, also from FSDP's comm setters
        layout = _ParamContiguousLayout("custom", _ParamContiguousAllGather())
        rejected = "cannot use _ParamContiguousAllGather"
        with self.assertRaisesRegex(ValueError, rejected):
            model.set_all_gather_layout(layout)
        self.assertIs(group._all_gather_layout, native)
        default_comm = DefaultAllGather()
        model.set_custom_all_gather(default_comm)
        model.set_all_gather_layout(layout)
        with self.assertRaisesRegex(ValueError, rejected):
            model.set_custom_all_gather(comm)
        with self.assertRaisesRegex(ValueError, "cannot use ProcessGroupAlloc"):
            model.set_allocate_memory_from_process_group_for_comm(True)
        with self.assertRaisesRegex(ValueError, "cannot use SymmMemAllGather"):
            model.set_symm_mem_for_comm()
        self.assertIs(group._all_gather_comm, default_comm)
        # The layout's comm keeps no per-call state, so another module's layout can
        # carry it too
        other = nn.Linear(8, 8)
        fully_shard(other, mesh=init_device_mesh("cpu", (self.world_size,)))
        other.set_all_gather_layout(_ParamContiguousLayout("custom", layout.comm))
        # 2.15's hook fails loudly
        with self.assertRaisesRegex(AttributeError, "set_all_gather_layout"):
            group._all_gather_output_fn = all_gather_output_fn_with_native_copy
        with self.assertRaisesRegex(AttributeError, "set_all_gather_layout"):
            group._all_gather_output_fn
        # A layout reaches every parameter group of a module
        mesh = init_device_mesh("cpu", (self.world_size, 1), mesh_dim_names=("a", "b"))
        bias_placement = ShardPlacementResult(Shard(0), FSDPMeshInfo(mesh["a"], 0))
        model = nn.Linear(8, 8)
        fully_shard(
            model,
            mesh=mesh["b"],
            shard_placement_fn=lambda p: bias_placement if p is model.bias else None,
        )
        model.set_all_gather_layout(native)
        groups = model._get_fsdp_state()._fsdp_param_groups
        self.assertEqual([group._all_gather_layout for group in groups], [native] * 2)

    def test_replace_rules(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        mesh = init_device_mesh("cpu", (self.world_size,))
        for module in (*model, model):
            fully_shard(module, mesh=mesh)
        groups = [module._get_fsdp_state()._fsdp_param_group for module in model]
        native = DefaultAllGatherLayout(all_gather_output_fn_with_native_copy)
        rank_major = _ParamContiguousLayout("rank_major")
        # Before the first unshard, layouts can be replaced freely; recurse=True
        # reaches every nested group while the root has no group of its own
        model.set_all_gather_layout(native)
        model.set_all_gather_layout(DefaultAllGatherLayout(), recurse=False)
        self.assertEqual([group._all_gather_layout for group in groups], [native] * 2)
        # Process-group allocation needs the default layout, even where a custom
        # layout falls back to rank-major output on every call
        model[0].set_allocate_memory_from_process_group_for_comm(True)
        with self.assertRaisesRegex(ValueError, "cannot use ProcessGroupAlloc"):
            model[0].set_all_gather_layout(rank_major, recurse=False)
        self.assertIs(groups[0]._all_gather_layout, native)
        model[0].set_allocate_memory_from_process_group_for_comm(False)
        model[0].set_all_gather_layout(rank_major, recurse=False)
        with self.assertRaisesRegex(ValueError, "cannot use ProcessGroupAlloc"):
            model[0].set_allocate_memory_from_process_group_for_comm(True)
        # Once any group unshards (even with a default/rank-major layout),
        # set_all_gather_layout rejects replacing it (and leaves other groups untouched),
        # both while unsharded and after reshard; comms can still be replaced anytime
        model[1].unshard()
        for layout in (rank_major, DefaultAllGatherLayout()):
            with self.assertRaisesRegex(RuntimeError, "before the first unshard"):
                model.set_all_gather_layout(layout)
            self.assertIs(groups[0]._all_gather_layout, rank_major)
            self.assertIs(groups[1]._all_gather_layout, native)
        comm = DefaultAllGather()
        model[1].set_custom_all_gather(comm)
        self.assertIs(groups[1]._all_gather_comm, comm)
        model[1].reshard()
        model[1].set_all_gather_layout(native, recurse=False)  # same layout is a no-op
        with self.assertRaisesRegex(RuntimeError, "before the first unshard"):
            model[1].set_all_gather_layout(rank_major, recurse=False)
        # A pending first unshard also blocks layout replacement, while the comm
        # can still be replaced
        handle = model[0].unshard(async_op=True)
        with self.assertRaisesRegex(RuntimeError, "before the first unshard"):
            model[0].set_all_gather_layout(native, recurse=False)
        model[0].set_custom_all_gather(comm)  # the pending all-gather keeps its comm
        self.assertIs(groups[0]._all_gather_comm, comm)
        handle.wait()
        model[0].reshard()
        with self.assertRaisesRegex(RuntimeError, "before the first unshard"):
            model[0].set_all_gather_layout(native, recurse=False)

        # FSDP adopts nothing from a rejected result, so after reset_iter_state()
        # another layout can follow
        class ShortLayout(AllGatherLayout):
            def prepare_output(self, metadata):
                return True

            def finalize_outputs(self, metadata):
                buffer = metadata.all_gather_output.clone()
                params, world_size = metadata.param_metadata, metadata.world_size
                views = _param_contiguous_views(buffer, params, world_size)
                return AllGatherOutputs(
                    tensors=[[v[:-1]] for (v,) in views], buffers=[buffer]
                )

        model = nn.Linear(8, 8)
        fully_shard(model, mesh=mesh)
        model.set_all_gather_layout(ShortLayout())
        inp = torch.randn(2, 8)
        with self.assertRaisesRegex(ValueError, "contiguous 1-D tensor"):
            model(inp)
        model.reset_iter_state()
        model.set_all_gather_layout(DefaultAllGatherLayout())
        model(inp).sum().backward()

        # A refill is rejected whether it refills the shared buffer or the
        # parameters' own outputs after a rank-major first unshard
        class RejectedRefill(_ParamContiguousLayout):
            def finalize_outputs(self, metadata):
                outputs = super().finalize_outputs(metadata)
                if metadata.buffers:  # returns an output other than the one refilled
                    outputs.tensors[0] = [outputs.tensors[0][0].clone()]
                return outputs

        for mode in ("custom", "alternate"):
            model = nn.Linear(8, 8)
            fully_shard(model, mesh=mesh, reshard_after_forward=True)
            layout = RejectedRefill(mode, _ParamContiguousAllGather())
            model.set_all_gather_layout(layout)
            model(inp)
            with self.assertRaisesRegex(ValueError, "did not refill"):
                model(inp)
            # reset_iter_state() frees the buffers re-allocated before the rejected refill
            model.reset_iter_state()
            buffers = model._get_fsdp_state()._fsdp_param_group._all_gather_buffers
            for buffer in buffers.tensors:
                self.assertEqual(buffer.untyped_storage().size(), 0)

        # A custom layout's output_fn runs when prepare_output falls back to rank-major
        fallback_calls = 0

        def counting_output_fn(all_gather_output, outputs, **kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            _default_all_gather_output_fn(all_gather_output, outputs, **kwargs)

        model = nn.Linear(8, 8)
        fully_shard(model, mesh=mesh)
        fallback_layout = _ParamContiguousLayout("rank_major")
        fallback_layout.output_fn = counting_output_fn
        model.set_all_gather_layout(fallback_layout)
        model(inp).sum().backward()
        self.assertGreater(fallback_calls, 0)

    def test_shared_buffer_extension(self):
        # Extension outputs share one FSDP-owned buffer, which an extension whose
        # inner tensor is its output must not resize or free, while FSDP still
        # frees an inner tensor of its own
        def pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
            return (self,), None

        def post_all_gather(self, outputs, metadata, param_dtype, *, out=None):
            return None if out is not None else (outputs[0], outputs)

        owned = []

        @torch.no_grad()
        def post_all_gather_copy(self, outputs, metadata, param_dtype, *, out=None):
            if out is None:
                cloned = outputs[0].clone()
                owned.append(cloned)
                return cloned, (cloned,)
            with torch.autograd._unsafe_preserve_version_counter(out):
                out.copy_(outputs[0])

        model = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False))
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model)
        fully_shard(model, mesh=init_device_mesh("cpu", (self.world_size,)))
        posts = (post_all_gather, post_all_gather_copy)
        for param, post in zip(model.parameters(), posts):
            local_tensor = param._local_tensor
            local_tensor.fsdp_pre_all_gather = pre_all_gather.__get__(local_tensor)
            local_tensor.fsdp_post_all_gather = post.__get__(local_tensor)
        layout = _ParamContiguousLayout("alternate", _ParamContiguousAllGather())
        layout.num_prepares = 1  # custom first, then fall back every other unshard
        model.set_all_gather_layout(layout)
        inp = torch.randn(2, 8)
        for _ in range(3):
            output = model(inp)
            self.assertEqual(output, ref_model(inp))
            output.sum().backward()
            buffers = model._get_fsdp_state()._fsdp_param_group._all_gather_buffers
            self.assertEqual(buffers.tensors[0].untyped_storage().size(), 0)
            self.assertEqual(owned[0].untyped_storage().size(), 0)

        # Early release after post-all-gather frees a shared buffer only when every
        # parameter sharing it requests early release
        for all_release in (False, True):
            model = nn.Sequential(
                nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)
            )
            for param in model.parameters():
                dist.broadcast(param.detach(), src=0)
            ref_model = copy.deepcopy(model)
            fully_shard(model, mesh=init_device_mesh("cpu", (self.world_size,)))
            group = model._get_fsdp_state()._fsdp_param_group
            for idx, param in enumerate(model.parameters()):
                local_tensor = param._local_tensor
                local_tensor.fsdp_pre_all_gather = pre_all_gather.__get__(local_tensor)
                if idx == 1 or all_release:
                    local_tensor.fsdp_post_all_gather = post_all_gather_copy.__get__(
                        local_tensor
                    )
                    local_tensor.fsdp_should_release_all_gather_outputs_after_post_all_gather = (
                        lambda self: True
                    ).__get__(local_tensor)
                else:
                    local_tensor.fsdp_post_all_gather = post_all_gather.__get__(
                        local_tensor
                    )
            model.set_all_gather_layout(
                _ParamContiguousLayout("custom", _ParamContiguousAllGather())
            )
            seen_sizes = []
            model[0].register_forward_pre_hook(
                lambda *_: seen_sizes.append(
                    group._all_gather_buffers.tensors[0].untyped_storage().size()
                )
            )
            for _ in range(2):
                output = model(inp)
                self.assertEqual(output, ref_model(inp))
                output.sum().backward()
            if all_release:
                self.assertEqual(seen_sizes, [0, 0])
            else:
                self.assertTrue(all(size > 0 for size in seen_sizes))

    def test_custom_layout_inference(self):
        # Outputs adopted under inference mode have no version counters to preserve
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model)
        mesh = init_device_mesh("cpu", (self.world_size,))
        fully_shard(model, mesh=mesh, reshard_after_forward=True)
        layout = _ParamContiguousLayout("custom", _ParamContiguousAllGather())
        model.set_all_gather_layout(layout)
        inp = torch.randn(2, 8)
        with torch.inference_mode():
            for _ in range(2):  # adopts, then refills
                self.assertEqual(model(inp), ref_model(inp))


_LAYOUT_PARITY_CASES = [
    *itertools.product(
        ["custom", "rank_major", "alternate"],
        [True, False, 2],
        [False, True],
        [False, True],
        [False],
    ),
    ("custom", True, False, False, True),
    ("custom", 2, True, True, True),
]


def _check_layout_training(test, device, mode, reshard, async_op, mixed, keep):
    torch.manual_seed(42)
    ref_model = nn.Sequential(*[MLP(16) for _ in range(3)]).to(device)
    mesh = init_device_mesh(torch.device(device).type, (test.world_size,))
    model = copy.deepcopy(ref_model)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if mixed else None)
    for module in (ref_model, model):
        for block in module:
            fully_shard(
                block, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=reshard
            )
        fully_shard(module, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=False)
        module._set_unshard_async_op(async_op)
        module.set_keep_unsharded_storage(keep)
    # One comm serves every block, whose all-gathers overlap, while each block has
    # its own layout, which keeps per-call state
    comm = _ParamContiguousAllGather()
    layouts = [_ParamContiguousLayout(mode, comm) for _ in model]
    for block, layout in zip(model, layouts):
        block.set_all_gather_layout(layout, recurse=False)
    groups = [block._get_fsdp_state()._fsdp_param_group for block in model]
    ref_optim = torch.optim.SGD(ref_model.parameters(), lr=1e-2)
    optim = torch.optim.SGD(model.parameters(), lr=1e-2)
    first_buffers = first_ptrs = None
    torch.manual_seed(42 + test.rank + 1)
    for _ in range(2):
        # Accumulate without reduce-scatter or reshard, then synchronize
        for sync in (False, True):
            inp = torch.randn(4, 16, device=device)
            losses = []
            for module in (ref_model, model):
                module.set_requires_gradient_sync(sync)
                module.set_reshard_after_backward(sync)
                losses.append(module(inp).float().square().sum())
                if module is model and mode == "custom":
                    # Resharding after forward, also to the post-forward mesh
                    # (reshard_after_forward=2), frees the buffers unless kept
                    for (buffer,) in (g._all_gather_buffers.tensors for g in groups):
                        size = 0 if reshard and not keep else buffer.nbytes
                        test.assertEqual(buffer.untyped_storage().size(), size)
                losses[-1].backward()
            test.assertEqual(losses[0], losses[1])
            if mode != "custom":
                for group in groups:
                    outputs = [
                        t for p in group.fsdp_params for t in p.all_gather_outputs
                    ]
                    for buf, out in zip(
                        group._all_gather_buffers.tensors, outputs, strict=True
                    ):
                        test.assertIs(buf, out)
                continue
            buffers = []
            for group in groups:
                # One FSDP-owned buffer backs all of the group's parameters
                (buffer,) = group._all_gather_buffers.tensors
                storage = buffer.untyped_storage()
                for param in group.fsdp_params:
                    output_storage = param.all_gather_outputs[0].untyped_storage()
                    test.assertEqual(output_storage._cdata, storage._cdata)
                resident = keep or not sync
                test.assertEqual(storage.size(), buffer.nbytes if resident else 0)
                buffers.append(buffer)
            if first_buffers is None:
                first_buffers = buffers
                first_ptrs = [buffer.data_ptr() for buffer in buffers]
            for buffer, first, ptr in zip(buffers, first_buffers, first_ptrs):
                test.assertIs(buffer, first)
                if keep:
                    test.assertEqual(buffer.data_ptr(), ptr)
        for p, q in zip(ref_model.parameters(), model.parameters()):
            test.assertEqual(p.grad.to_local(), q.grad.to_local())
        for optimizer in (ref_optim, optim):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for p, q in zip(ref_model.parameters(), model.parameters()):
            test.assertEqual(p.to_local(), q.to_local())
    test.assertEqual(comm.async_calls > 0, async_op)
    test.assertEqual(comm.param_contiguous_calls > 0, mode != "rank_major")
    test.assertEqual(comm.rank_major_calls > 0, mode != "custom")
    for block, layout in zip(model, layouts):
        if mode == "custom":
            test.assertGreater(layout.single_copy_refills, 0)
        block.set_all_gather_layout(layout, recurse=False)  # a no-op
        with test.assertRaisesRegex(RuntimeError, "before the first unshard"):
            block.set_all_gather_layout(DefaultAllGatherLayout())


class TestFullyShardLayoutParity(FSDPTestMultiThread):
    @property
    def world_size(self):
        return 4

    @parametrize("mode,reshard,async_op,mixed,keep", _LAYOUT_PARITY_CASES)
    def test_fsdp_owned_layout_training(
        self, device, mode, reshard, async_op, mixed, keep
    ):
        _check_layout_training(self, device, mode, reshard, async_op, mixed, keep)

    def test_delegating_layout_shard_dim1(self, device):
        # A custom layout that delegates its outputs to the default one gets the
        # parameters' outer sizes, which Shard(1) payloads need, also when a
        # group's first parameter is an extension without payloads
        test = self
        mesh = init_device_mesh(torch.device(device).type, (self.world_size,))
        torch.manual_seed(42)
        ref_model = nn.Sequential(MLP(16, device), MLP(16, device))
        model = copy.deepcopy(ref_model)

        class Delegating(AllGatherLayout):
            def prepare_output(self, metadata):
                test.assertEqual(metadata.input_outer_sizes, [1, 16, 1])
                return metadata.input_outer_sizes

            def finalize_outputs(self, metadata):
                return DefaultAllGatherLayout().finalize_outputs(metadata)

        def pre_all_gather(local_tensor, mesh):
            return (), None

        @torch.no_grad()
        def post_all_gather(local_tensor, outputs, metadata, param_dtype, *, out=None):
            weight = torch.ones(64, 16, device=device)
            if out is None:
                return weight, (weight,)
            with torch.autograd._unsafe_preserve_version_counter(out):
                out.copy_(weight)

        for module in (model, ref_model):
            for block in module:
                fully_shard(
                    block, mesh=mesh, shard_placement_fn=lambda p: Shard(p.ndim - 1)
                )
                local = block.in_proj.weight._local_tensor
                local.fsdp_pre_all_gather = pre_all_gather.__get__(local)
                local.fsdp_post_all_gather = post_all_gather.__get__(local)
            fully_shard(module, mesh=mesh)
        model.set_all_gather_layout(Delegating())
        for _ in range(2):
            inp = torch.randn(4, 16, device=device)
            for module in (model, ref_model):
                module(inp).sum().backward()
            for p, q in zip(model.parameters(), ref_model.parameters()):
                self.assertEqual(p.grad.to_local(), q.grad.to_local())


class TestFullyShardLayoutParityNCCL(FSDPTestContinuous):
    @property
    def world_size(self):
        return 4

    @skip_if_lt_x_gpu(4)
    @parametrize(
        "mode,reshard,async_op,mixed,keep",
        [
            ("custom", 2, True, True, True),
            ("custom", True, False, False, False),
            ("alternate", True, False, False, False),
        ],
    )
    def test_fsdp_owned_layout_training(
        self, device, mode, reshard, async_op, mixed, keep
    ):
        device = torch.device(device).type  # each rank's own device, not device 0
        _check_layout_training(self, device, mode, reshard, async_op, mixed, keep)


instantiate_device_type_tests(
    TestAllGatherLayoutCopyOut, globals(), only_for=("cpu", "cuda", "xpu")
)
instantiate_device_type_tests(
    TestFullyShardLayoutParity, globals(), only_for=("cpu", "cuda", "xpu")
)
instantiate_device_type_tests(
    TestFullyShardLayoutParityNCCL, globals(), only_for=("cuda", "xpu")
)


if __name__ == "__main__":
    run_tests()
