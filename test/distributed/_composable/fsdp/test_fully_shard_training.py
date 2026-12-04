# Owner(s): ["oncall: distributed"]

import contextlib
import copy
import functools
import gc
import itertools
import unittest
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._composable import checkpoint, replicate
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    _CHECKPOINT_PREFIX,
    apply_activation_checkpointing,
)
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    fully_shard,
    GradientReductionHandle,
    MixedPrecisionPolicy,
    OffloadPolicy,
    register_fsdp_forward_method,
    share_comm_ctx,
)
from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    _default_reduce_scatter_input_fn,
    foreach_all_gather,
    foreach_reduce,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    HSDPMeshInfo,
    ShardPlacementResult,
    TrainingState,
)
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp.experimental import reduce_scatter_input_fn_with_native_copy
from torch.distributed.tensor import distribute_tensor, DTensor, init_device_mesh, Shard
from torch.distributed.tensor.debug import CommDebugMode
from torch.testing._internal.common_cuda import with_tf32_off
from torch.testing._internal.common_distributed import (
    skip_if_lt_x_gpu,
    skip_if_rocm_ver_lessthan_multiprocess,
)
from torch.testing._internal.common_fsdp import (
    check_sharded_parity,
    compiled_fsdp_test,
    FSDPTest,
    FSDPTestContinuous,
    FSDPTestMultiThread,
    MLP,
    MLPStack,
    patch_all_gather,
    patch_foreach_all_gather,
    patch_foreach_reduce,
    patch_reduce_scatter,
)
from torch.testing._internal.common_utils import (
    device_sleep,
    get_cycles_per_ms,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfRocm,
    skipIfTorchInductor,
    TEST_CUDA_GRAPH,
    TEST_XPU,
    wrapSwapTensorsTest,
    xfailIf,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
    TransformerBlock,
)


c10d_ops = torch.ops.c10d
funcol = torch.ops.c10d_functional

from torch.testing._internal.common_fsdp import get_devtype


device_type = torch.device(get_devtype())


class _PersistentInputReduceScatter(ReduceScatter):
    def __init__(self):
        self.input_buffer = None
        self.next_allocation_is_input = True
        self.observed_caps = []
        self.get_cap = lambda: -1

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if self.next_allocation_is_input:
            self.next_allocation_is_input = False
            self.observed_caps.append(self.get_cap())
            if self.input_buffer is None:
                self.input_buffer = torch.empty(*size, dtype=dtype, device=device)
            return self.input_buffer
        self.next_allocation_is_input = True
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op,
        async_op: bool = False,
    ):
        device_sleep(
            device_type.type,
            int(50 * get_cycles_per_ms(device_type.type)),
        )
        return dist.reduce_scatter_tensor(
            output_tensor,
            input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


def _get_device_ids(rank: int) -> list[int] | None:
    return None if device_type.type == "cpu" else [rank]


class ChunkedHeadModel(nn.Module):
    # At module scope so ``compiled_fsdp_test(compile_compute_on_module=...)``
    # can reference the type at decoration time.
    def __init__(self, dim: int, vocab_size: int, tie: bool) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.body = nn.Linear(dim, dim, bias=False)
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        if tie:
            self.head.weight = self.embed.weight

    def forward(self, tokens: torch.Tensor, *, skip_head: bool = False) -> torch.Tensor:
        h = self.embed(tokens)
        h = self.body(h)
        h = self.norm(h)
        if skip_head:
            return h
        return self.head(h)


class TestFullyShardForwardInputs(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    def test_root_move_forward_input_to_device(self):
        device = torch.device(device_type.type, 0)

        class ParamlessModule(nn.Module):
            def forward(self, x: torch.Tensor, ys: tuple[torch.Tensor, ...]):
                # Check that FSDP moved the inputs to GPU, including recursing
                # into the tuple data structure
                # Skip device check for CPU since torch.device("cpu") and
                # torch.device("cpu", 0) are semantically equivalent but not equal
                if device.type != "cpu":
                    if not (x.device == device):
                        raise AssertionError(f"Expects {device} but got {x.device}")
                    if not (ys[0].device == device):
                        raise AssertionError(f"Expects {device} but got {ys[0].device}")
                    if not (ys[1].device == device):
                        raise AssertionError(f"Expects {device} but got {ys[1].device}")
                y = ys[0] + ys[1]
                return x + y + 1

        model = ParamlessModule().to(device)
        fully_shard(model).to(device)
        x = torch.randn((3,))
        ys = (torch.randn((3,)), torch.randn((3,)))
        self.assertEqual(x.device, torch.device("cpu"))
        self.assertEqual(ys[0].device, torch.device("cpu"))
        self.assertEqual(ys[1].device, torch.device("cpu"))
        model(x, ys)

    def test_root_no_forward_inputs(self):
        device = torch.device(device_type.type, 0)

        class ParameterOnlyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4, 4, device=device))

            def forward(self):
                return self.weight @ self.weight

        model = ParameterOnlyModule()
        fully_shard(model)
        out = model()
        self.assertEqual(out.shape, (4, 4))
        out.sum().backward()


class TestFullyShardRegisteredParams(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 4

    def test_param_registration_after_forward(self):
        """Tests the parameter registration after forward."""
        device = torch.device(device_type.type, 0)
        # Single FSDP group
        for reshard_after_forward in (True, False, 2, None):
            torch.manual_seed(42)
            model = MLP(3, device)
            # Since seed is per process, not per thread, we broadcast to ensure
            # the same parameters across ranks
            for param in model.parameters():
                dist.broadcast(param, src=0)
            ref_model = copy.deepcopy(model)
            fully_shard(model, reshard_after_forward=reshard_after_forward)  # root only
            inp = torch.randn((2, 3), device=device_type.type)
            self._assert_dtensor_params(model.parameters())
            self._assert_same_params(model.parameters(), ref_model.parameters())
            model(inp)
            if reshard_after_forward:
                self._assert_dtensor_params(model.parameters())
            else:
                self._assert_tensor_params(model.parameters())
            self._assert_same_params(model.parameters(), ref_model.parameters())
            model.reshard()  # however, we can manually reshard
            self._assert_dtensor_params(model.parameters())
            self._assert_same_params(model.parameters(), ref_model.parameters())

        # Multiple FSDP groups
        for reshard_after_forward in (True, False, 2, None):
            torch.manual_seed(42)
            model = nn.Sequential(MLP(3, device), MLP(3, device))
            for param in model.parameters():
                dist.broadcast(param, src=0)
            ref_model = copy.deepcopy(model)
            fully_shard(model[0].in_proj, reshard_after_forward=reshard_after_forward)
            fully_shard(model[0].out_proj, reshard_after_forward=reshard_after_forward)
            fully_shard(model, reshard_after_forward=reshard_after_forward)

            self._assert_dtensor_params(model.parameters())
            self._assert_same_params(model.parameters(), ref_model.parameters())
            model(inp)
            non_root_params = list(model[0].in_proj.parameters()) + list(
                model[0].out_proj.parameters()
            )
            root_params = list(set(model.parameters()) - set(non_root_params))
            if reshard_after_forward is None:
                self._assert_dtensor_params(non_root_params)
                self._assert_tensor_params(root_params)
            elif reshard_after_forward:
                self._assert_dtensor_params(non_root_params)
                self._assert_dtensor_params(root_params)
            else:
                self._assert_tensor_params(non_root_params)
                self._assert_tensor_params(root_params)
            self._assert_same_params(model.parameters(), ref_model.parameters())
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()  # however, we can manually reshard
            self._assert_dtensor_params(model.parameters())
            self._assert_same_params(model.parameters(), ref_model.parameters())

    @skip_if_lt_x_gpu(4, allow_cpu=True)
    def test_keep_unsharded_storage_with_post_forward_reshard(self):
        """Tests storage retention when resharding to a smaller mesh."""
        device = torch.device(device_type.type, 0)
        model = nn.Linear(8, 8, device=device)
        fully_shard(model, reshard_after_forward=2)
        model.set_keep_unsharded_storage(True)
        # Get unsharded storage pointers to compare against later
        model.unshard()
        param_group = model._get_fsdp_state()._fsdp_param_group
        self.assertIsNotNone(param_group)
        data_ptrs = [
            fsdp_param.unsharded_param.data_ptr()
            for fsdp_param in param_group.fsdp_params
        ]

        # Trigger a reshard, which should not free the unsharded storage
        with torch.inference_mode():
            model(torch.randn(2, 8, device=device))
        self.assertTrue(param_group.is_sharded_post_forward)
        model.unshard()
        # The unsharded storage pointers remain unchanged after resharding
        self.assertEqual(
            [
                fsdp_param.unsharded_param.data_ptr()
                for fsdp_param in param_group.fsdp_params
            ],
            data_ptrs,
        )

    def test_param_registration_after_backward(self):
        """Tests the parameter registration after backward."""
        device = torch.device(device_type.type, 0)
        # Single FSDP group
        for reshard_after_forward in (True, False, 2):
            model = MLP(8, device)
            fully_shard(model, reshard_after_forward=reshard_after_forward)  # root only
            inp = torch.randn((2, 8), device=device_type.type)
            self._assert_dtensor_params(model.parameters())
            model(inp).sum().backward()
            self._assert_dtensor_params(model.parameters())

        # Multiple FSDP groups
        for reshard_after_forward in (True, False, 2):
            model = MLP(8, device)
            fully_shard(model.in_proj, reshard_after_forward=reshard_after_forward)
            fully_shard(model.out_proj, reshard_after_forward=reshard_after_forward)
            fully_shard(model, reshard_after_forward=reshard_after_forward)
            self._assert_dtensor_params(model.parameters())
            model(inp).sum().backward()
            self._assert_dtensor_params(model.parameters())

    def test_modules_to_run_forward_empty_for_single_module(self):
        # ``_force_complete_incomplete_states`` guards on
        # ``_modules_to_run_forward`` being non-empty. Single-module
        # ``fully_shard(m)`` registers the raw pre/post hooks instead of
        # the group wrapper (see ``FSDPState.init``), so the set must
        # remain empty for its lifetime — otherwise force-complete would
        # spuriously fire on ungrouped states.
        device = torch.device(device_type.type, 0)
        model = MLP(8, device)
        fully_shard(model.in_proj)
        fully_shard(model.out_proj)
        fully_shard(model)
        for submod in (model, model.in_proj, model.out_proj):
            self.assertEqual(submod._get_fsdp_state()._modules_to_run_forward, set())
        inp = torch.randn((2, 8), device=device_type.type)
        model(inp).sum().backward()
        for submod in (model, model.in_proj, model.out_proj):
            self.assertEqual(submod._get_fsdp_state()._modules_to_run_forward, set())

    def _assert_tensor_params(self, params: Iterable[nn.Parameter]):
        # need to iterate over the list multiple times
        params = list(params)
        self.assertGreater(len(params), 0)
        for param in params:
            self.assertNotIsInstance(param, DTensor)
            self.assertIsInstance(param, torch.Tensor)

    def _assert_dtensor_params(self, params: Iterable[nn.Parameter]):
        params = list(params)
        self.assertGreater(len(params), 0)
        for param in params:
            self.assertIsInstance(param, DTensor)

    def _assert_same_params(
        self, params: Iterable[nn.Parameter], ref_params: Iterable[nn.Parameter]
    ):
        params, ref_params = list(params), list(ref_params)
        self.assertEqual(len(params), len(ref_params))
        for param, ref_param in zip(params, ref_params):
            if isinstance(param, DTensor):
                param = param.full_tensor()
            self.assertEqual(param.shape, ref_param.shape)
            self.assertEqual(param, ref_param)


class TestFullyShardAllGatherCopyInStream(FSDPTest):
    @property
    def world_size(self) -> int:
        return 2

    def _build_model(self) -> nn.Module:
        torch.manual_seed(42)
        model = nn.Sequential(MLP(8, device_type), MLP(8, device_type))
        for mlp in model:
            fully_shard(mlp)
        fully_shard(model)
        return model

    def _record_copy_in_streams(self, model: nn.Module) -> list[torch.Stream]:
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives

        streams: list[torch.Stream] = []
        orig = _fsdp_collectives._get_param_all_gather_inputs

        def recording(*args, **kwargs):
            streams.append(torch.get_device_module(device_type).current_stream())
            return orig(*args, **kwargs)

        with mock.patch.object(
            _fsdp_collectives, "_get_param_all_gather_inputs", recording
        ):
            model(torch.randn((2, 8), device=device_type.type)).sum().backward()
        self.assertGreater(len(streams), 0)
        return streams

    @skip_if_lt_x_gpu(2)
    def test_get_all_gather_copy_in_stream(self):
        model = self._build_model()
        for module in (model, model[0]):
            with self.assertRaisesRegex(RuntimeError, "lazy initialization"):
                module.get_all_gather_copy_in_stream()

        copy_in_streams = self._record_copy_in_streams(model)
        stream = model.get_all_gather_copy_in_stream()
        # Shared by every FSDP module under the root
        self.assertEqual(model[0].get_all_gather_copy_in_stream(), stream)
        self.assertEqual(model[1].get_all_gather_copy_in_stream(), stream)
        self.assertTrue(all(s == stream for s in copy_in_streams))

    @skip_if_lt_x_gpu(2)
    def test_get_all_gather_copy_in_stream_unshard_in_current_stream(self):
        model = self._build_model()
        model.set_unshard_in_current_stream(True)
        copy_in_streams = self._record_copy_in_streams(model)
        stream = model.get_all_gather_copy_in_stream()
        self.assertTrue(all(s != stream for s in copy_in_streams))


class TestFullyShardCastAfterInit(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    @wrapSwapTensorsTest(True)
    def test_to_float64_after_init(self):
        """Tests that the user can cast the module to float64 after init."""
        # NOTE: Test fp64 instead of a lower precision dtype like bf16 for
        # better numerics. The important part is changing the dtype.
        torch.manual_seed(42)
        mlp_dim, device, dtype = 4, device_type, torch.float64
        model = MLP(mlp_dim, device=device)
        for param in model.parameters():
            dist.broadcast(param, src=0)
        ref_model = copy.deepcopy(model).to(dtype)
        replicate(ref_model)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        for module in (model.in_proj, model.out_proj, model):
            fully_shard(module)
        model.to(dtype)
        for param in model.parameters():
            self.assertEqual(param.dtype, dtype)
            self.assertEqual(param.to_local().dtype, dtype)
            self.assertEqual(param._spec.tensor_meta.dtype, dtype)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=True)
        check_sharded_parity(self, ref_model, model)
        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn((2, mlp_dim), device=device_type.type, dtype=dtype)
        for iter_idx in range(10):
            losses: list[torch.Tensor] = []
            for _model in (ref_model, model):
                losses.append(_model(inp).sum())
                losses[-1].backward()
            self.assertEqual(losses[0], losses[1])
            check_sharded_parity(self, ref_model, model)
            for param in model.parameters():
                self.assertEqual(param.dtype, dtype)
                self.assertEqual(param.to_local().dtype, dtype)
                self.assertEqual(param._spec.tensor_meta.dtype, dtype)
                self.assertEqual(param.grad.dtype, dtype)
                self.assertEqual(param.grad.to_local().dtype, dtype)
                self.assertEqual(param.grad._spec.tensor_meta.dtype, dtype)
            for _optim in (ref_optim, optim):
                _optim.step()
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))

    def test_conversion_preserves_grad_dtype_policy(self):
        self.run_subtests(
            {"grad_dtype": [torch.float32, None]},
            self._test_conversion_preserves_grad_dtype_policy,
        )

    def _test_conversion_preserves_grad_dtype_policy(self, grad_dtype):
        model = nn.Sequential(*[nn.Linear(4, 4, bias=False) for _ in range(2)])
        model.to(device_type)
        for param in model.parameters():
            param.grad_dtype = grad_dtype
        fully_shard(list(model))
        fully_shard(model)
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        # An explicit grad_dtype, not the parameter dtype, owns the gradient dtype
        model.bfloat16()
        inp = torch.ones(2, 4, device=device_type, dtype=torch.bfloat16)
        model(inp).sum().backward()
        grads = [param.grad.to_local().clone() for param in model.parameters()]
        for device in ("cpu", device_type):
            model.to(device)
            for param, grad in zip(model.parameters(), grads):
                self.assertEqual(param.dtype, torch.bfloat16)
                self.assertEqual(param.grad_dtype, grad_dtype)
                self.assertEqual(param.grad.dtype, torch.float32)
                self.assertEqual(param.grad.device, param.device)
                self.assertEqual(param.grad.to_local().cpu(), grad.cpu())
        model(inp).sum().backward()
        for param in model.parameters():
            self.assertEqual(param.grad.dtype, torch.float32)

    def test_grad_dtype_set_after_fully_shard(self):
        model = nn.Linear(4, 4, bias=False, device=device_type, dtype=torch.bfloat16)
        fully_shard(model)
        # load_state_dict(assign=True) registers a parameter without
        # grad_dtype, which inherits the policy set before lazy init
        model.weight.grad_dtype = torch.float32
        model.load_state_dict(model.state_dict(), assign=True)
        self.assertEqual(model.weight.grad_dtype, torch.float32)
        inp = torch.ones(2, 4, device=device_type, dtype=torch.bfloat16)
        model(inp).sum().backward()
        self.assertEqual(model.weight.grad.dtype, torch.float32)


class TestFullyShard1DTrainingCore(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 8
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_parity_single_group_shard_dim0(self):
        """
        Tests train parity with DDP for a single FSDP group when sharding
        parameters on dim-0.
        """
        self.run_subtests(
            {
                "lin_shapes": [
                    [(16, 15), (15, 8)],
                    [(7, 15), (15, 3)],
                    [(16, 17), (17, 8)],
                ],
                "use_shard_placement_fn": [False],
                "reduce_scatter_input_fn": [
                    None,
                    reduce_scatter_input_fn_with_native_copy,
                ],
            },
            self._test_train_parity_single_group,
        )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_parity_single_group_shard_largest_dim(self):
        """
        Tests train parity with DDP for a single FSDP group when sharding
        parameters on their largest dim.
        """
        self.run_subtests(
            {
                # The (8, 17) and (1, 17) weights shard dim 1 unevenly, leaving
                # empty ranks at 8 ranks; the latter has outer size 1
                "lin_shapes": [
                    [(32, 16), (16, 8)],
                    [(16, 17), (17, 8)],
                    [(16, 17), (17, 1)],
                ],
                "use_shard_placement_fn": [True],
                # False tests Shard(1)-only weights; True adds Shard(0) biases.
                "bias": [False, True],
            },
            self._test_train_parity_single_group,
        )
        # The native reduce-scatter copy-in needs even nonzero-dim sharding
        self.run_subtests(
            {
                "lin_shapes": [[(32, 16), (16, 8)]],
                "use_shard_placement_fn": [True],
                "bias": [False, True],
                "reduce_scatter_input_fn": [reduce_scatter_input_fn_with_native_copy],
            },
            self._test_train_parity_single_group,
        )

    def _test_train_parity_single_group(
        self,
        lin_shapes: list[tuple[int, int]],
        use_shard_placement_fn: bool,
        bias: bool = True,
        reduce_scatter_input_fn: Callable | None = None,
    ):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(*lin_shapes[0], bias=bias),
            nn.ReLU(),
            nn.Linear(*lin_shapes[1], bias=bias),
        )
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(ref_model, device_ids=_get_device_ids(self.rank))
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)

        def _shard_placement_fn(param: nn.Parameter) -> Shard | None:
            return Shard(param.shape.index(max(param.shape)))

        shard_placement_fn = _shard_placement_fn if use_shard_placement_fn else None
        fully_shard(model, shard_placement_fn=shard_placement_fn)
        model.set_reduce_scatter_input_fn(reduce_scatter_input_fn)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        torch.manual_seed(42 + self.rank + 1)
        inp = (torch.randn((4, lin_shapes[0][0]), device=device_type.type),)
        for iter_idx in range(10):
            outputs: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                outputs.append(_model(*inp))
                outputs[-1].sum().backward()
                _optim.step()
            self.assertEqual(outputs[0], outputs[1])
            check_sharded_parity(self, ref_model, model)

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(
        not hasattr(torch.get_device_module(device_type), "_sleep"),
        "Sleep is not supported on this device",
    )
    @compiled_fsdp_test(compile_compute_on_module=Transformer)
    def test_train_parity_multi_group(self):
        """
        Tests train parity against DDP when using multiple parameter groups for
        communication (for communication and computation overlap plus memory
        reduction).
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True, False, 2],
                "test_device_type": [device_type.type],
                "offload_policy": [OffloadPolicy()],
                "delay_after_forward": [False, True],
                "delay_before_all_gather": [False, True],
                "delay_before_reduce_scatter": [False, True],
                "delay_before_optim": [False, True],
                "unshard_async_op": [False],
            },
            self._test_train_parity_multi_group,
        )

    @skipIfTorchInductor(msg="https://github.com/pytorch/pytorch/issues/148901")
    @skip_if_lt_x_gpu(2, allow_cpu=True)
    @unittest.skipIf(
        not hasattr(torch.get_device_module(device_type), "_sleep"),
        "Sleep is not supported on this device",
    )
    def test_train_parity_multi_group_cpu_offload_eager(self):
        """
        Tests train parity against DDP when using multiple parameter groups for
        communication and CPU offloading.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True],  # save CI time
                "offload_policy": [
                    CPUOffloadPolicy(pin_memory=True),
                    CPUOffloadPolicy(pin_memory=False),
                ],
                "test_device_type": [device_type.type],
                "delay_after_forward": [False, True],
                "delay_before_all_gather": [False, True],
                "delay_before_reduce_scatter": [False, True],
                "delay_before_optim": [False, True],
                "unshard_async_op": [False],
            },
            self._test_train_parity_multi_group,
        )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    @unittest.skipIf(
        not hasattr(torch.get_device_module(device_type), "_sleep"),
        "Sleep is not supported on this device",
    )
    @compiled_fsdp_test(compile_compute_on_module=Transformer)
    def test_train_parity_multi_group_unshard_async_op(self):
        """
        Tests train parity against DDP when using multiple parameter groups for
        communication and setting ``unshard_async_op=True``.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True],
                "test_device_type": [device_type.type],
                "offload_policy": [OffloadPolicy()],
                "delay_after_forward": [False, True],
                "delay_before_all_gather": [False, True],
                "delay_before_reduce_scatter": [False, True],
                "delay_before_optim": [False, True],
                "unshard_async_op": [True],
            },
            self._test_train_parity_multi_group,
        )

    @with_tf32_off
    def _test_train_parity_multi_group(
        self,
        reshard_after_forward: bool | int,
        offload_policy: OffloadPolicy,
        test_device_type: str,
        delay_after_forward: bool,
        delay_before_all_gather: bool,
        delay_before_reduce_scatter: bool,
        delay_before_optim: bool,
        unshard_async_op: bool,
    ):
        # Only test individual delays or all four delays to save test time
        if (
            delay_after_forward
            + delay_before_all_gather
            + delay_before_reduce_scatter
            + delay_before_optim
            in (2, 3)
        ):
            return
        # pin_memory requires an accelerator, skip on CPU
        if (
            device_type.type == "cpu"
            and isinstance(offload_policy, CPUOffloadPolicy)
            and offload_policy.pin_memory
        ):
            return
        if test_device_type not in ("cuda", "hpu", "xpu", "cpu"):
            raise AssertionError(f"Unexpected device type: {test_device_type}")
        torch.manual_seed(42)
        vocab_size = 1024
        model_args = ModelArgs(
            n_layers=3,
            n_heads=4,
            vocab_size=vocab_size,
            max_seq_len=64,
            dropout_p=0,
        )
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model)
        if test_device_type == device_type.type:
            replicate(
                ref_model.to(device_type),
                device_ids=_get_device_ids(self.rank),
            )
        else:
            gloo_pg = dist.new_group(backend="gloo")
            replicate(ref_model, process_group=gloo_pg)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        mesh = init_device_mesh(test_device_type, (self.world_size,))
        fully_shard_fn = functools.partial(
            fully_shard,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            offload_policy=offload_policy,
        )
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard_fn(module)
        fully_shard_fn(model)
        if unshard_async_op:
            model.set_unshard_in_current_stream(unshard_async_op)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        delay_in_ms = 100
        orig_all_gather = dist.all_gather_single
        orig_reduce_scatter = dist.reduce_scatter_single

        def delayed_all_gather(*args, **kwargs):
            device_sleep(
                device_type.type, int(delay_in_ms * get_cycles_per_ms(device_type.type))
            )
            return orig_all_gather(*args, **kwargs)

        def delayed_reduce_scatter(*args, **kwargs):
            device_sleep(
                device_type.type, int(delay_in_ms * get_cycles_per_ms(device_type.type))
            )
            return orig_reduce_scatter(*args, **kwargs)

        torch.manual_seed(42 + self.rank + 1)
        patch_all_gather_ctx = (
            patch_all_gather(delayed_all_gather)
            if delay_before_all_gather
            else contextlib.nullcontext()
        )
        patch_reduce_scatter_ctx = (
            patch_reduce_scatter(delayed_reduce_scatter)
            if delay_before_reduce_scatter
            else contextlib.nullcontext()
        )
        with patch_all_gather_ctx, patch_reduce_scatter_ctx:
            for iter_idx in range(10):
                inp = torch.randint(0, vocab_size, (3, 64), device=device_type)
                losses: list[torch.Tensor] = []
                for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                    _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                    losses.append(_model(inp).sum())
                    if _model is model and delay_after_forward:
                        device_sleep(
                            test_device_type,
                            int(delay_in_ms * get_cycles_per_ms(device_type.type)),
                        )
                    losses[-1].backward()
                    if _model is model and delay_before_optim:
                        device_sleep(
                            test_device_type,
                            int(delay_in_ms * get_cycles_per_ms(device_type.type)),
                        )
                    _optim.step()
                self.assertEqual(losses[0], losses[1])

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    @unittest.skipIf(
        not hasattr(torch.get_device_module(device_type), "_sleep"),
        "Sleep is not supported on this device",
    )
    def test_non_root_forward_backward(self):
        """
        Tests running forward/backward through the root and then through a
        non-root. The non-root needs to synchronize streams/queue the callback.
        """
        torch.manual_seed(42)
        lin_dim = 32
        model = nn.Sequential(*[MLP(lin_dim, torch.device("cpu")) for _ in range(3)])
        ref_model = copy.deepcopy(model).to(device_type)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        for mlp in model:
            fully_shard(mlp)
        fully_shard(model)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=True)
        torch.manual_seed(42 + self.rank)
        inp = torch.randn((8, lin_dim), device=device_type)

        ref_root_loss = ref_model(inp).sum()
        ref_root_loss.backward()
        for param in ref_model.parameters():
            dist.all_reduce(param.grad)
            param.grad.detach().div_(self.world_size)
        ref_optim.step()
        ref_optim.zero_grad()
        ref_nonroot_loss = ref_model[0](inp).sum()
        ref_nonroot_loss.backward()
        for param in ref_model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad)
                param.grad.detach().div_(self.world_size)
        ref_optim.step()

        root_loss = model(inp).sum()
        root_loss.backward()
        device_sleep(device_type.type, int(100 * get_cycles_per_ms(device_type.type)))
        optim.step()
        optim.zero_grad()
        nonroot_loss = model[0](inp).sum()
        nonroot_loss.backward()
        optim.step()

        self.assertEqual(ref_root_loss, root_loss)
        self.assertEqual(ref_nonroot_loss, nonroot_loss)
        self.assertEqual(ref_model(inp).sum(), model(inp).sum())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_multi_forward_module(self):
        """
        Tests parity with DDP when running a module that participates multiple
        times in forward.
        """
        self.run_subtests(
            {"reshard_after_forward": [True, False, 2]},
            self._test_multi_forward_module,
        )

    def _test_multi_forward_module(self, reshard_after_forward: bool | int):
        class MultiForwardModule(nn.Module):
            def __init__(self, device: torch.device):
                super().__init__()
                self.inner = nn.Linear(4, 4, device=device)
                self.outer = nn.Linear(4, 5, device=device)

            def forward(self, x):
                i = self.inner(x)
                j = self.inner(x)
                return self.outer(i + j)

        torch.manual_seed(42)
        model = MultiForwardModule(device=device_type.type)
        ref_model = copy.deepcopy(model)
        replicate(
            ref_model,
            device_ids=_get_device_ids(self.rank),
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        fully_shard(model.inner)
        fully_shard(model)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank)
        inp = torch.randn((32, 4), device=device_type.type)
        for iter_idx in range(10):
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                losses.append(_model(inp).sum())
                losses[-1].backward()
                _optim.step()
            self.assertEqual(losses[0], losses[1])

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_explicit_prefetching(self):
        torch.manual_seed(42)
        model_args = ModelArgs(n_layers=8, dropout_p=0.0)
        model = Transformer(model_args)
        ref_model = replicate(copy.deepcopy(model).to(device_type))
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        for layer in itertools.chain(model.layers, [model]):
            fully_shard(layer)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        num_to_forward_prefetch = num_to_backward_prefetch = 2
        for i, layer in enumerate(model.layers):
            if i >= len(model.layers) - num_to_forward_prefetch:
                break
            layers_to_prefetch = [
                model.layers[i + j] for j in range(1, num_to_forward_prefetch + 1)
            ]
            layer.set_modules_to_forward_prefetch(layers_to_prefetch)
        for i, layer in enumerate(model.layers):
            if i < num_to_backward_prefetch:
                continue
            layers_to_prefetch = [
                model.layers[i - j] for j in range(1, num_to_backward_prefetch + 1)
            ]
            layer.set_modules_to_backward_prefetch(layers_to_prefetch)

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 8), device=device_type.type)
        for _ in range(10):
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad()
                losses.append(_model(inp).sum())
                losses[-1].backward()
                _optim.step()
            self.assertEqual(losses[0], losses[1])

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(
        not hasattr(torch.get_device_module(device_type), "_sleep"),
        "Sleep is not supported on this device",
    )
    def test_post_optim_event(self):
        torch.manual_seed(42)
        model_args = ModelArgs(dropout_p=0.0)
        model = Transformer(model_args)
        ref_model = replicate(copy.deepcopy(model).to(device_type.type))
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        for layer in itertools.chain(model.layers, [model]):
            fully_shard(layer)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        def step_post_hook(
            fsdp_module: FSDPModule, opt: torch.optim.Optimizer, args, kwargs
        ) -> None:
            post_optim_event = (
                torch.get_device_module(device_type).current_stream().record_event()
            )
            fsdp_module.set_post_optim_event(post_optim_event)

        optim.register_step_post_hook(functools.partial(step_post_hook, model))

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 8), device=device_type.type)
        # Track all losses and check for equality at the end to avoid a CPU
        # sync point after each iteration
        ref_losses: list[torch.Tensor] = []
        losses: list[torch.Tensor] = []
        for _ in range(10):
            ref_optim.zero_grad()
            ref_losses.append(ref_model(inp).sum())
            ref_losses[-1].backward()
            ref_optim.step()
        for _ in range(10):
            optim.zero_grad()
            losses.append(model(inp).sum())
            losses[-1].backward()
            optim.step()
            # Sleep after the optimizer step to allow CPU to run ahead into the
            # next iteration's forward, exercising the post-optim stream sync
            device_sleep(
                device_type.type, int(25 * get_cycles_per_ms(device_type.type))
            )
        for ref_loss, loss in zip(ref_losses, losses):
            self.assertEqual(ref_loss, loss)


class TestFullyShard1DTrainingCompose(FSDPTest):
    @property
    def world_size(self) -> int:
        # Since these tests run with a larger transformer model, they may see
        # some numeric drift with >2 GPUs
        min_world_size = 2
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @staticmethod
    def _snapshot_grad(grad: torch.Tensor) -> torch.Tensor:
        # Used for per-chunk snapshots where ``param.grad`` accumulates across
        # chunks: each snapshot needs an independent copy.
        if isinstance(grad, DTensor):
            return grad.full_tensor()  # full_tensor() already returns a new tensor
        return grad.clone()

    @skip_if_lt_x_gpu(2)
    @compiled_fsdp_test(compile_compute_on_module=Transformer)
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/1661
    def test_train_parity_with_activation_checkpointing(self):
        """
        Tests train parity against DDP when composing with activation
        checkpointing.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True, False],
                "checkpoint_impl": ["composable", "utils", "wrapper"],
                "module_grouping": ["block", "mem_eff", "mem_eff_weight_tied"],
            },
            self._test_train_parity_with_activation_checkpointing,
        )

    def _test_train_parity_with_activation_checkpointing(
        self,
        reshard_after_forward: bool | int,
        checkpoint_impl: str,
        module_grouping: str,
    ):
        if checkpoint_impl not in ("composable", "utils", "wrapper"):
            raise AssertionError(f"Unexpected checkpoint_impl: {checkpoint_impl}")
        testing_compile = fully_shard != torch.distributed.fsdp.fully_shard
        if testing_compile and checkpoint_impl == "composable":
            return
        torch.manual_seed(42)
        vocab_size = 1024
        with torch.device(device_type):
            model_args = ModelArgs(
                n_layers=3,
                n_heads=4,
                vocab_size=vocab_size,
                max_seq_len=64,
                dropout_p=0,
                checkpoint_activations=(checkpoint_impl == "utils"),
                # For the mem-efficient module grouping, we separate the
                # embeddings from the output projection, which does not support
                # weight tying
                weight_tying=module_grouping != "mem_eff",
            )
            model = Transformer(model_args)
        ref_model = replicate(
            copy.deepcopy(model),
            device_ids=_get_device_ids(self.rank),
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)

        # Apply activation checkpointing
        prefixes_to_ignore = ()
        if checkpoint_impl == "wrapper":
            prefixes_to_ignore = (_CHECKPOINT_PREFIX,)
            apply_activation_checkpointing(
                model, check_fn=lambda m: isinstance(m, TransformerBlock)
            )
        elif checkpoint_impl == "composable":
            for module in model.modules():
                if isinstance(module, TransformerBlock):
                    checkpoint(module)

        # Apply FSDP
        fsdp_kwargs = {"reshard_after_forward": reshard_after_forward}
        if module_grouping == "mem_eff":
            if not (model_args.n_layers == 3):
                raise AssertionError(
                    f"Expected n_layers == 3, got {model_args.n_layers}"
                )
            fully_shard(model.layers[0], **fsdp_kwargs)
            fully_shard([model.layers[1], model.layers[2]], **fsdp_kwargs)
            fully_shard([model.tok_embeddings, model.pos_embeddings], **fsdp_kwargs)
            # Embedding weights are not needed for embedding backward
            model.tok_embeddings.set_unshard_in_backward(False)
            fully_shard([model.norm, model.output], **fsdp_kwargs)
        elif module_grouping == "mem_eff_weight_tied":
            fully_shard([model.tok_embeddings, model.output], **fsdp_kwargs)
            for layer in model.layers:
                fully_shard(layer, **fsdp_kwargs)
        elif module_grouping == "block":
            for layer in model.layers:
                fully_shard(layer, **fsdp_kwargs)
        else:
            raise NotImplementedError(f"Unknown module grouping: {module_grouping}")
        fully_shard(model, **fsdp_kwargs)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank)
        # Reuse the same input across iterations to avoid loss explosion from
        # trying to learn from random inputs
        inp = torch.randint(0, vocab_size, (3, 64), device=device_type.type)
        check_sharded_parity(
            self, ref_model, model, prefixes_to_ignore=prefixes_to_ignore
        )
        for iter_idx in range(10):
            losses: list[torch.Tensor] = []
            for _model in (ref_model, model):
                torch.manual_seed(iter_idx + 1)  # for dropout determinism
                losses.append(_model(inp).sum())
                losses[-1].backward()
            if not testing_compile:
                check_sharded_parity(
                    self, ref_model, model, prefixes_to_ignore=prefixes_to_ignore
                )
            self.assertEqual(losses[0], losses[1])
            for _optim in (ref_optim, optim):
                _optim.step()
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            if not testing_compile:
                check_sharded_parity(
                    self, ref_model, model, prefixes_to_ignore=prefixes_to_ignore
                )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_group_forward_then_standalone(self):
        """Chunked-loss pattern: model forward skips one module in a grouped
        ``fully_shard([norm, head])``, then that module is called standalone
        per-chunk. Validates ``_force_complete_incomplete_states`` +
        ``mp_policy`` casts across resharding / weight-tying / AC axes.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True, False],
                "weight_tying": [False, True],
                "mp_policy_mode": ["none", "bf16_everywhere", "bf16_inner_only"],
                "ac": [False],
            },
            self._test_partial_group_forward_then_standalone,
        )
        # Targeted coverage for axes dropped above; combined with the main
        # sweep these preserve AC + partial-forward and reshard-to-smaller-
        # mesh + partial-forward interactions without paying the full
        # cartesian product.
        self._test_partial_group_forward_then_standalone(
            reshard_after_forward=True,
            weight_tying=False,
            mp_policy_mode="none",
            ac=True,
        )
        self._test_partial_group_forward_then_standalone(
            reshard_after_forward=1,
            weight_tying=False,
            mp_policy_mode="none",
            ac=False,
        )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_group_releases_deferred_all_gather_after_backward(self):
        """Root backward releases state retained by a partial forward."""
        dim, vocab_size = 32, 128
        model = ChunkedHeadModel(dim, vocab_size, tie=False).to(device_type)
        fully_shard([model.norm, model.head])
        fully_shard(model)
        tokens = torch.randint(0, vocab_size, (2, 16), device=device_type.type)

        hidden = model(tokens, skip_head=True)
        chunk = hidden.detach().requires_grad_()
        model.head(chunk).sum().backward()
        comm_ctx = model.head._get_fsdp_state()._comm_ctx
        # The standalone head forward leaves this deferred state for the root
        # backward boundary to release.
        self.assertIsNotNone(comm_ctx.all_gather_state)

        # Pipeline schedules use non-final backwards while accumulating grads.
        model.set_is_last_backward(False)
        hidden.backward(chunk.grad)

        self.assertIsNone(comm_ctx.all_gather_state)

    def _test_partial_group_forward_then_standalone(
        self,
        reshard_after_forward: bool | int,
        weight_tying: bool,
        mp_policy_mode: str,
        ac: bool,
    ) -> None:
        dim, vocab_size, n_chunks = 32, 128, 4

        bf16_out = {"param_dtype": torch.float32, "output_dtype": torch.bfloat16}
        if mp_policy_mode == "bf16_everywhere":
            inner_mp = root_mp = MixedPrecisionPolicy(**bf16_out)
            expected_h_dtype = torch.bfloat16
        elif mp_policy_mode == "bf16_inner_only":
            # Root has no output_dtype so it cannot mask the inner
            # force-complete cast.
            inner_mp = MixedPrecisionPolicy(**bf16_out)
            root_mp = MixedPrecisionPolicy(param_dtype=torch.float32)
            expected_h_dtype = torch.bfloat16
        else:
            inner_mp = root_mp = MixedPrecisionPolicy()
            expected_h_dtype = torch.float32
        do_parity = mp_policy_mode == "none"
        # Skip grouped-vs-ungrouped parity when weight_tying forces embed +
        # head into one group with no ungrouped equivalent.
        do_grouping_parity = not weight_tying
        fsdp_kwargs: dict = {"reshard_after_forward": reshard_after_forward}

        def _run_chunked(model: nn.Module, h_dtype: torch.dtype):
            """Returns (total_loss, snapshot of head.weight.grad after the
            chunk loop but before h.backward); the snapshot isolates chunk-
            accumulation failures from h.backward propagation."""
            h = model(tokens, skip_head=True)
            self.assertEqual(h.dtype, h_dtype)
            chunks = torch.chunk(h.detach().to(torch.float32), n_chunks, dim=1)
            h_grads: list[torch.Tensor] = []
            total_loss = torch.tensor(0.0, device=h.device)
            per_chunk_head_grads: list[torch.Tensor] = []
            for chunk in chunks:
                chunk = chunk.contiguous().detach().requires_grad_(True)
                out = model.head(chunk)
                self.assertEqual(out.dtype, h_dtype)
                loss = out.sum()
                total_loss += loss.detach()
                loss.backward()
                h_grads.append(chunk.grad.detach())
                per_chunk_head_grads.append(self._snapshot_grad(model.head.weight.grad))
            # Each chunk must contribute a non-zero delta — catches chunks
            # 2+ silently dropped due to unregistered post_backward hooks.
            for i in range(1, len(per_chunk_head_grads)):
                delta = per_chunk_head_grads[i] - per_chunk_head_grads[i - 1]
                self.assertGreater(
                    delta.norm().item(),
                    0.0,
                    lambda msg: f"{msg}\nchunk {i} did not contribute to head.weight.grad",
                )
            h.backward(torch.cat(h_grads, dim=1).to(h.dtype))
            return total_loss, per_chunk_head_grads[-1]

        def _new_model() -> nn.Module:
            torch.manual_seed(42)
            m = ChunkedHeadModel(dim, vocab_size, weight_tying).to(device_type)
            with torch.no_grad():
                for p in m.parameters():
                    dist.broadcast(p, src=0)
            if ac:
                checkpoint(m.body)
            return m

        def _shard(m: nn.Module, grouped: bool) -> torch.optim.Optimizer:
            if grouped and weight_tying:
                fully_shard(m.body, mp_policy=root_mp, **fsdp_kwargs)
                fully_shard(
                    [m.embed, m.norm, m.head], mp_policy=inner_mp, **fsdp_kwargs
                )
            else:
                fully_shard(m.embed, mp_policy=root_mp, **fsdp_kwargs)
                fully_shard(m.body, mp_policy=root_mp, **fsdp_kwargs)
                if grouped:
                    fully_shard([m.norm, m.head], mp_policy=inner_mp, **fsdp_kwargs)
                else:
                    fully_shard(m.norm, mp_policy=inner_mp, **fsdp_kwargs)
                    fully_shard(m.head, mp_policy=inner_mp, **fsdp_kwargs)
            fully_shard(m, mp_policy=root_mp, **fsdp_kwargs)
            return torch.optim.Adam(m.parameters(), lr=1e-2)

        torch.manual_seed(42)
        tokens = torch.randint(0, vocab_size, (2, 16), device=device_type.type)

        # Reference: plain model (no FSDP, no mp_policy).
        ref_model = _new_model()
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        model = _new_model()
        optim = _shard(model, grouped=True)
        if do_grouping_parity:
            ungrouped_model = _new_model()
            ungrouped_optim = _shard(ungrouped_model, grouped=False)

        for iter_idx in range(10):
            fsdp_loss, fsdp_head_grad = _run_chunked(model, expected_h_dtype)

            if do_grouping_parity:
                ug_loss, ug_head_grad = _run_chunked(ungrouped_model, expected_h_dtype)
                ctx = f"grouped-vs-ungrouped iter {iter_idx}"
                self.assertEqual(
                    ug_loss, fsdp_loss, msg=lambda msg: f"{msg}\nLoss {ctx}"
                )
                self.assertEqual(
                    ug_head_grad,
                    fsdp_head_grad,
                    msg=lambda msg: f"{msg}\nhead.weight.grad {ctx}",
                )
                for (name, ug_p), (_, fsdp_p) in zip(
                    ungrouped_model.named_parameters(), model.named_parameters()
                ):
                    self.assertEqual(
                        ug_p.grad.to_local(),
                        fsdp_p.grad.to_local(),
                        msg=lambda msg: f"{msg}\nGrad mismatch for {name} ({ctx})",
                    )

            if do_parity:
                ref_loss, ref_head_grad = _run_chunked(ref_model, torch.float32)
                for p in ref_model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad)
                        p.grad.div_(self.world_size)
                dist.all_reduce(ref_head_grad)
                ref_head_grad.div_(self.world_size)
                ctx = f"iter {iter_idx}"
                self.assertEqual(
                    fsdp_head_grad,
                    ref_head_grad,
                    msg=lambda msg: f"{msg}\nhead.weight.grad {ctx}",
                )
                self.assertEqual(
                    ref_loss, fsdp_loss, msg=lambda msg: f"{msg}\nLoss {ctx}"
                )
                check_sharded_parity(self, ref_model, model)
                ref_optim.step()
                ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))

            optim.step()
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            if do_grouping_parity:
                ungrouped_optim.step()
                ungrouped_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                for (name, ug_p), (_, fsdp_p) in zip(
                    ungrouped_model.named_parameters(), model.named_parameters()
                ):
                    self.assertEqual(
                        ug_p.to_local(),
                        fsdp_p.to_local(),
                        msg=lambda msg: f"{msg}\nParam mismatch grouped-vs-ungrouped for {name} at iter {iter_idx}",
                    )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_grouped_module_cast_forward_inputs(self):
        """``cast_forward_inputs`` applies to every module in a grouped
        ``fully_shard([a, b])``. Trigger: fp32 intermediate between ``a``
        and ``b`` would raise a dtype mismatch without the cast on ``b``.
        """
        dim = 32

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(dim, dim, bias=False)
                self.b = nn.Linear(dim, dim, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Intentional fp32 intermediate: if cast_forward_inputs does
                # not fire on self.b, bf16 weight @ fp32 input would error.
                return self.b(self.a(x).float())

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, cast_forward_inputs=True
        )
        torch.manual_seed(42)
        model = Model().to(device_type)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p, src=0)
        fully_shard([model.a, model.b], mp_policy=mp_policy)
        fully_shard(model, mp_policy=mp_policy)

        x = torch.randn(2, dim, device=device_type.type, dtype=torch.float32)
        out = model(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        out.sum().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, lambda msg: f"{msg}\ngrad None for {name}")

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_group_forward_grad_accum_chunked(self):
        """Chunked-loss + grad accumulation via set_requires_gradient_sync /
        set_is_last_backward: grouped [norm, head] and ungrouped variants
        produce identical accumulated grads."""
        self.run_subtests(
            {"reshard_after_forward": [True, False]},
            self._test_partial_group_forward_grad_accum_chunked,
        )

    def _test_partial_group_forward_grad_accum_chunked(
        self, reshard_after_forward: bool
    ) -> None:
        dim, vocab_size, n_chunks, n_microbatches = 32, 128, 2, 3
        kwargs = {"reshard_after_forward": reshard_after_forward}

        def _setup(grouped: bool) -> nn.Module:
            torch.manual_seed(42)
            m = ChunkedHeadModel(dim, vocab_size, tie=False).to(device_type)
            with torch.no_grad():
                for p in m.parameters():
                    dist.broadcast(p, src=0)
            fully_shard(m.embed, **kwargs)
            fully_shard(m.body, **kwargs)
            if grouped:
                fully_shard([m.norm, m.head], **kwargs)
            else:
                fully_shard(m.norm, **kwargs)
                fully_shard(m.head, **kwargs)
            fully_shard(m, **kwargs)
            return m

        ref_model, model = _setup(grouped=False), _setup(grouped=True)
        tokens_list = [
            torch.randint(0, vocab_size, (2, 16), device=device_type.type)
            for _ in range(n_microbatches)
        ]
        for m in (ref_model, model):
            for i, tokens in enumerate(tokens_list):
                is_last = i == n_microbatches - 1
                m.set_requires_gradient_sync(is_last)
                m.set_is_last_backward(is_last)
                h = m(tokens, skip_head=True)
                h_grads: list[torch.Tensor] = []
                for chunk in torch.chunk(h.detach(), n_chunks, dim=1):
                    chunk = chunk.contiguous().detach().requires_grad_(True)
                    m.head(chunk).sum().backward()
                    h_grads.append(chunk.grad.detach())
                h.backward(torch.cat(h_grads, dim=1))

        for (name, ref_p), (_, fsdp_p) in zip(
            ref_model.named_parameters(), model.named_parameters()
        ):
            self.assertEqual(
                ref_p.grad.to_local(),
                fsdp_p.grad.to_local(),
                msg=lambda msg: f"{msg}\ngrad mismatch for {name} after grad-accum + chunks",
            )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_group_reshard_toggle(self):
        """Reshard-flag toggle pattern used by torchtitan's ``ChunkedCELoss``:
        disable reshard_after_forward/backward for the chunk loop, then
        restore + call ``head.reshard()`` explicitly. Exercises force-complete
        with reshard-off, per-chunk post_backward with reshard-off, and
        explicit group reshard after the loop.
        """
        # initial_reshard=False: real torchtitan chunked-loss path (group
        # stays unsharded through main forward + chunks).
        # initial_reshard=True: force-complete reshards in model post-forward,
        # then the toggle kicks in for the loop.
        self.run_subtests(
            {
                "weight_tying": [False, True],
                "initial_reshard": [False, True],
            },
            self._test_partial_group_reshard_toggle,
        )

    def _test_partial_group_reshard_toggle(
        self, weight_tying: bool, initial_reshard: bool
    ) -> None:
        dim, vocab_size, n_chunks = 32, 128, 4
        torch.manual_seed(42)
        model = ChunkedHeadModel(dim, vocab_size, weight_tying).to(device_type)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p, src=0)
        if weight_tying:
            fully_shard(model.body)
            fully_shard(
                [model.embed, model.norm, model.head],
                reshard_after_forward=initial_reshard,
            )
        else:
            fully_shard(model.embed)
            fully_shard(model.body)
            fully_shard([model.norm, model.head], reshard_after_forward=initial_reshard)
        fully_shard(model)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        tokens = torch.randint(0, vocab_size, (2, 16), device=device_type.type)
        param_group = model.head._get_fsdp_state()._fsdp_param_group
        self.assertIsNotNone(param_group)

        for iter_idx in range(5):
            h = model(tokens, skip_head=True)
            model.head.set_reshard_after_forward(False)
            model.head.set_reshard_after_backward(False)
            h_grads: list[torch.Tensor] = []
            for chunk in torch.chunk(h.detach(), n_chunks, dim=1):
                chunk = chunk.contiguous().detach().requires_grad_(True)
                model.head(chunk).sum().backward()
                h_grads.append(chunk.grad.detach())
                # If the group resharded mid-loop, the next chunk's
                # pre_forward would re-all-gather — defeats the toggle.
                self.assertTrue(
                    param_group.is_unsharded,
                    lambda msg: f"{msg}\nhead group resharded mid-chunk at iter {iter_idx}",
                )
            # Restore + explicit reshard (matches ChunkedCELoss exit).
            model.head.set_reshard_after_forward(True)
            model.head.set_reshard_after_backward(True)
            model.head.reshard()
            self.assertFalse(
                param_group.is_unsharded,
                lambda msg: f"{msg}\nhead.reshard() did not reshard at iter {iter_idx}",
            )
            h.backward(torch.cat(h_grads, dim=1).to(h.dtype))
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, lambda msg: f"{msg}\ngrad None for {name}")
            optim.step()
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_reset_iter_state_after_exception(self):
        """``reset_iter_state`` recovers after a mid-partial-forward exception
        (the case this PR's state-machine cleanup was designed for): the next
        forward-backward completes cleanly."""
        dim, vocab_size = 32, 128

        class _Raiser(nn.Module):
            def __init__(self, wrapped: nn.Module) -> None:
                super().__init__()
                self.wrapped = wrapped
                self.armed = False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.armed:
                    raise RuntimeError("boom")
                return self.wrapped(x)

        torch.manual_seed(42)
        model = ChunkedHeadModel(dim, vocab_size, tie=False).to(device_type)
        model.body = _Raiser(model.body)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p, src=0)
        fully_shard([model.norm, model.head])
        fully_shard(model)
        tokens = torch.randint(0, vocab_size, (2, 16), device=device_type.type)

        model.body.armed = True
        with self.assertRaises(RuntimeError):
            model(tokens, skip_head=True)
        model.body.armed = False

        comm_ctx = model._get_fsdp_state()._comm_ctx
        self.assertIsNotNone(comm_ctx.all_gather_state)
        model.reset_iter_state()
        self.assertIsNone(comm_ctx.all_gather_state)

        # Proves the reset is real: the next iteration completes cleanly.
        model(tokens).sum().backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(
                param.grad, lambda msg: f"{msg}\ngrad None for {name} after reset"
            )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_double_forward_with_nested_fsdp_and_checkpoint(self):
        """
        Tests that calling model.forward() twice before backward() works correctly
        when using nested FSDP with activation checkpointing.
        This pattern is common in DPO training.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True, False],
                "checkpoint_impl": ["composable", "utils"],
            },
            self._test_double_forward_with_nested_fsdp_and_checkpoint,
        )

    def _test_double_forward_with_nested_fsdp_and_checkpoint(
        self,
        reshard_after_forward: bool,
        checkpoint_impl: str,
    ):
        torch.manual_seed(42)
        vocab_size = 1024
        with torch.device(device_type):
            model_args = ModelArgs(
                n_layers=3,
                n_heads=4,
                vocab_size=vocab_size,
                max_seq_len=64,
                dropout_p=0,
                checkpoint_activations=(checkpoint_impl == "utils"),
            )
            model = Transformer(model_args)

        if checkpoint_impl == "composable":
            for module in model.modules():
                if isinstance(module, TransformerBlock):
                    checkpoint(module)

        for layer in model.layers:
            fully_shard(layer.attention, reshard_after_forward=reshard_after_forward)
            fully_shard(layer.feed_forward, reshard_after_forward=reshard_after_forward)
            fully_shard(layer, reshard_after_forward=reshard_after_forward)
        fully_shard(model, reshard_after_forward=reshard_after_forward)

        torch.manual_seed(42 + self.rank)
        inp1 = torch.randint(0, vocab_size, (2, 32), device=device_type.type)
        inp2 = torch.randint(0, vocab_size, (2, 32), device=device_type.type)

        # DPO pattern
        out1 = model(inp1)
        out2 = model(inp2)

        # DPO-style loss that combines both outputs
        loss = (out1.sum() - out2.sum()).pow(2)
        loss.backward()

        for param in model.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_double_partial_forward_then_backward(self):
        """Two back-to-back ``model(x, skip_head=True)`` calls before
        backward: both partial forwards must re-register their post_backward
        autograd node. ``_force_complete_incomplete_states`` resets the
        inner group's ``_training_state`` to IDLE so the second forward
        sees ``entering_forward_pass=True`` and registers normally; without
        that reset, backward would hang on a missing reduce-scatter.
        """
        dim, vocab_size = 32, 128

        torch.manual_seed(42)
        model = ChunkedHeadModel(dim, vocab_size, tie=False).to(device_type)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p, src=0)
        fully_shard([model.norm, model.head])
        fully_shard(model)

        tokens1 = torch.randint(0, vocab_size, (2, 16), device=device_type.type)
        tokens2 = torch.randint(0, vocab_size, (2, 16), device=device_type.type)

        h1 = model(tokens1, skip_head=True)
        h2 = model(tokens2, skip_head=True)
        (h1.sum() + h2.sum()).backward()

        # Test completing (no hang) already proves the second forward's
        # post_backward was registered and its reduce-scatter fired.
        # Also verify the grads we expect are populated; head is unused
        # in both forwards so its grad stays None.
        for name in ("embed.weight", "norm.weight"):
            param = dict(model.named_parameters())[name]
            self.assertIsNotNone(
                param.grad, lambda msg: f"{msg}\ngrad is None for {name}"
            )
            local = (
                param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
            )
            self.assertTrue(
                torch.isfinite(local).all().item(),
                lambda msg: f"{msg}\nnon-finite grad for {name}",
            )
        self.assertIsNone(
            model.head.weight.grad,
            "head.weight.grad should be None (head unused in partial forward)",
        )


class TestFullyShardShardPlacementFnMultiProcess(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 8
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_parity_shard_placement_fn_shard_largest_dim(self):
        torch.manual_seed(42)
        model_args = ModelArgs(n_layers=3, dropout_p=0.0)
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model).to(device_type)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)

        def shard_placement_fn(param: nn.Parameter) -> Shard | None:
            return Shard(param.shape.index(max(param.shape)))

        for layer in model.layers:
            fully_shard(layer, shard_placement_fn=shard_placement_fn)
        fully_shard(model, shard_placement_fn=shard_placement_fn)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            full_param = param.full_tensor()
            self.assertEqual(full_param, ref_param)

        torch.manual_seed(42 + self.rank)
        inp = torch.randint(0, model_args.vocab_size, (2, 16), device=device_type.type)
        for _ in range(5):
            ref_loss = ref_model(inp).sum()
            loss = model(inp).sum()
            self.assertEqual(ref_loss, loss)

            ref_loss.backward()
            loss.backward()
            for param in ref_model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

            ref_optim.step()
            optim.step()
            ref_optim.zero_grad()
            optim.zero_grad()

        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
            full_param = param.full_tensor()
            self.assertEqual(full_param, ref_param)


class TestFullyShardShardPlacementFnMultiThread(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 4

    def test_shard_placement_fn_contiguous_params_grads(self):
        dim = 4
        model = MLP(dim=dim)

        def shard_placement_fn(param: nn.Parameter) -> Shard | None:
            if param.ndim > 1:
                return Shard(1)
            return Shard(0)

        fully_shard(model.in_proj, shard_placement_fn=shard_placement_fn)
        fully_shard(model.out_proj, shard_placement_fn=shard_placement_fn)
        fully_shard(model, shard_placement_fn=shard_placement_fn)

        def assert_contiguous_params(module: nn.Module, args: Any):
            for param in module.parameters():
                self.assertTrue(param.is_contiguous())

        model.in_proj.register_forward_pre_hook(assert_contiguous_params)
        model.out_proj.register_forward_pre_hook(assert_contiguous_params)

        for param in model.parameters():
            self.assertTrue(param.is_contiguous())
            self.assertTrue(param.to_local().is_contiguous())

        inp = torch.randn((2, dim), device=device_type.type)
        model(inp).sum().backward()

        for param in model.parameters():
            self.assertTrue(param.is_contiguous())
            self.assertTrue(param.to_local().is_contiguous())
            self.assertTrue(param.grad.is_contiguous())
            self.assertTrue(param.grad.to_local().is_contiguous())

    def test_uneven_shard_dim1_bf16_all_gather(self):
        # The columns of the (9, 13) weight split 4, 4, 4, 1 and those of the
        # (4, 9) weight 3, 3, 3, 0: full shards take the bf16 foreach-copy fast
        # path into the all-gather, while the others are padded first
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(13, 9, bias=False), nn.Linear(9, 4, bias=False)
        ).to(device_type)
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model).to(torch.bfloat16)
        fully_shard(
            model,
            shard_placement_fn=lambda param: Shard(1),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
        )
        inp = torch.randn((2, 13), device=device_type.type)
        self.assertEqual(model(inp), ref_model(inp.to(torch.bfloat16)))

    def test_train_parity_uneven_shard_dim1(self):
        meshes = [
            init_device_mesh(device_type.type, (self.world_size,)),
            init_device_mesh(
                device_type.type,
                (2, self.world_size // 2),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            ),
        ]
        self.run_subtests(
            {"mesh": meshes, "reshard_after_forward": [True, False, 2]},
            self._test_train_parity_uneven_shard_dim1,
        )

    def _test_train_parity_uneven_shard_dim1(
        self, mesh: DeviceMesh, reshard_after_forward: bool | int
    ):
        class FeedForward(nn.Module):
            # Stacked gate and up projections, sharded on F like w2. Scaled like
            # nn.Linear, so activations stay O(1) and fp32 reduction-order
            # differences stay within tolerance.
            def __init__(self, dim: int, hidden_dim: int):
                super().__init__()
                self.w13 = nn.Parameter(torch.randn(2, hidden_dim, dim) / dim**0.5)
                self.w2 = nn.Parameter(torch.randn(dim, hidden_dim) / hidden_dim**0.5)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                gate, up = torch.einsum("bd,nfd->nbf", x, self.w13)
                return (nn.functional.silu(gate) * up) @ self.w2.t()

        # F = 2s - 3 and F = s + 1 over s shard ranks leave a short and an empty
        # rank on every mesh: 2, 2, 1, 0 rows over 4 ranks, and 1, 0 and 2, 1
        # over 2
        shard_size = mesh.shape[-1]
        torch.manual_seed(42)
        model = nn.Sequential(
            FeedForward(8, 2 * shard_size - 3), FeedForward(8, shard_size + 1)
        ).to(device_type)
        for param in model.parameters():
            dist.broadcast(param.detach(), src=0)
        ref_model = copy.deepcopy(model)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2, fused=True)
        fully_shard_fn = functools.partial(
            fully_shard,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            shard_placement_fn=lambda param: Shard(1),
        )
        for layer in model:
            fully_shard_fn(layer)
        fully_shard_fn(model)
        # Unlike foreach, fused requires each gradient to have its parameter's
        # strides, including on empty shards
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2, fused=True)

        num_microbatches = 2
        for _ in range(3):
            for microbatch_idx in range(num_microbatches):
                # HSDP accumulates reduce-scatter outputs until the all-reduce
                model.set_requires_all_reduce(microbatch_idx == num_microbatches - 1)
                inp = torch.randn((4, 8), device=device_type.type)
                ref_loss = ref_model(inp).sum()
                loss = model(inp).sum()
                self.assertEqual(loss, ref_loss)
                ref_loss.backward()
                loss.backward()
            for param in ref_model.parameters():
                dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            check_sharded_parity(self, ref_model, model)
            # Checked here since fused AdamW checks them only on CUDA
            for param in model.parameters():
                self.assertEqual(
                    param.grad.to_local().stride(), param.to_local().stride()
                )
            ref_optim.step()
            optim.step()
            ref_optim.zero_grad()
            optim.zero_grad()

    def test_uneven_shard_dim1_load_state_dict_assign(self):
        # distribute_tensor leaves rank 3's empty (4, 0) shard of a (4, 5) weight
        # with the strides of the tensor it views, so FSDP gives it the
        # contiguous strides of its gradient, as fused optimizers require
        model = nn.Linear(5, 4, bias=False, device=device_type)
        fully_shard(model, shard_placement_fn=lambda param: Shard(1))
        weight = torch.randn((4, 5), device=device_type.type)
        dist.broadcast(weight, src=0)
        sharded_weight = distribute_tensor(
            weight, model.weight.device_mesh, model.weight.placements
        )
        model.load_state_dict({"weight": sharded_weight}, assign=True)
        model(torch.randn((2, 5), device=device_type.type)).sum().backward()
        self.assertEqual(
            model.weight.to_local().stride(), model.weight.grad.to_local().stride()
        )
        self.assertEqual(model.weight.full_tensor(), weight)


class TestFullyShardSharedParams(FSDPTestContinuous):
    world_size = (
        4
        if device_type.type == "cpu"
        else min(4, torch.get_device_module(device_type).device_count())
    )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_parity_with_shared_params(self):
        self.run_subtests(
            {
                "reshard_after_forward": [False, True],
                "use_activation_checkpointing": [False, True],
            },
            self._test_train_shared_params,
        )

    def _test_train_shared_params(
        self,
        reshard_after_forward: bool,
        use_activation_checkpointing: bool,
    ):
        torch.manual_seed(42)
        model_args = ModelArgs(n_layers=3, dropout_p=0.0, weight_tying=True)
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(
            ref_model,
            device_ids=_get_device_ids(self.rank),
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                if use_activation_checkpointing:
                    checkpoint(module)
                fully_shard(module, reshard_after_forward=reshard_after_forward)
        fully_shard(model, reshard_after_forward=reshard_after_forward)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank + 1)
        for iter_idx in range(10):
            inp = torch.randint(
                0, model_args.vocab_size, (2, 16), device=device_type.type
            )
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                losses.append(_model(inp).sum())
                losses[-1].backward()
                _optim.step()
            self.assertEqual(losses[0], losses[1])

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_shared_params_uneven_shard(self):
        """
        Test that FSDP2 correctly handles tied weights with uneven sharding
        when tied modules are placed in the same FSDP group.
        """
        self.run_subtests(
            {"reshard_after_forward": [True, False]},
            self._test_train_shared_params_uneven_shard,
        )

    def _test_train_shared_params_uneven_shard(
        self,
        reshard_after_forward: bool,
    ):
        hidden_size = 16
        # vocab_size not divisible by world_size to trigger uneven sharding
        vocab_size = self.world_size * 4 + 1

        class TiedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.tok_embeddings = nn.Embedding(vocab_size, hidden_size)
                self.output = nn.Linear(hidden_size, vocab_size, bias=False)
                self.output.weight = self.tok_embeddings.weight

            def forward(self, ids):
                return self.output(self.tok_embeddings(ids))

        torch.manual_seed(42)
        model = TiedModel()
        # Shared params must be in the same FSDP group
        fully_shard(
            [model.tok_embeddings, model.output],
            reshard_after_forward=reshard_after_forward,
        )
        fully_shard(model, reshard_after_forward=reshard_after_forward)

        model.tok_embeddings.unshard()
        initial_weight = model.tok_embeddings.weight.detach().clone()
        model.tok_embeddings.reshard()

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

        torch.manual_seed(42 + self.rank)
        for _ in range(10):
            ids = torch.randint(0, vocab_size, (2, 8), device=device_type.type)
            logits = model(ids)
            loss = nn.functional.cross_entropy(
                logits.view(-1, vocab_size).float(), ids.view(-1)
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        model.tok_embeddings.unshard()
        final_weight = model.tok_embeddings.weight
        # Every row should be updated after training, including on the last
        # rank whose shard requires padding for uneven sharding.
        for row in range(vocab_size):
            self.assertFalse(
                torch.equal(initial_weight[row], final_weight[row]),
                lambda msg: f"{msg}\nRow {row} was not updated after training",
            )
        model.tok_embeddings.reshard()

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_shared_params_separate_fsdp_groups_error(self):
        """
        Test that applying fully_shard to modules with shared parameters
        in separate calls raises an error at lazy init (first forward).
        """
        hidden_size = 16
        vocab_size = 17

        class TiedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.tok_embeddings = nn.Embedding(vocab_size, hidden_size)
                self.output = nn.Linear(hidden_size, vocab_size, bias=False)
                self.output.weight = self.tok_embeddings.weight

            def forward(self, ids):
                return self.output(self.tok_embeddings(ids))

        model = TiedModel()
        fully_shard(model.tok_embeddings)
        fully_shard(model.output)
        fully_shard(model)
        ids = torch.randint(0, vocab_size, (2, 8), device=device_type.type)
        with self.assertRaisesRegex(ValueError, "already managed by another"):
            model(ids)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_layer_by_layer_shard_no_false_positive(self):
        """
        Test that layer-by-layer materialize+shard+GC does not trigger a
        false-positive duplicate parameter error from id() reuse.
        """
        dim = 16
        n_blocks = 8

        class SimpleBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(dim)
                self.linear = nn.Linear(dim, dim, bias=False)

            def forward(self, x):
                return self.linear(self.norm(x))

        class LayerByLayerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList()

            def forward(self, x):
                for block in self.blocks:
                    x = block(x)
                return x

        model = LayerByLayerModel().to(device_type)
        for _ in range(n_blocks):
            block = SimpleBlock().to(device_type)
            model.blocks.append(block)
            fully_shard(block)
            gc.collect()

        fully_shard(model)

        x = torch.randn(2, 4, dim, device=device_type.type)
        out = model(x)
        out.sum().backward()


class TestFullyShardGradientAccumulation(FSDPTestContinuous):
    world_size = (
        4
        if device_type.type == "cpu"
        else min(4, torch.get_device_module(device_type).device_count())
    )

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization(self):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model[0], reshard_after_forward=False)
        fully_shard(model[1], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)

        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(3)]
        model.set_manual_backward_finalization(True)
        model.set_reshard_after_backward(False)
        # Defer all gradient reduction until finalization.
        with CommDebugMode() as comm_mode:
            model.set_requires_gradient_sync(False)
            for index, input_tensor in enumerate(inputs):
                # Manual finalization owns completion even when this is the
                # last backward.
                model.set_is_last_backward(index == len(inputs) - 1)
                model(input_tensor).sum().backward()
            model.set_requires_gradient_sync(True)
            model.set_reshard_after_backward(True)
            model.finalize_backward()

        comm_counts = comm_mode.get_comm_counts()
        self.assertEqual(comm_counts[c10d_ops._allgather_base_], 2)
        self.assertEqual(comm_counts[c10d_ops._reduce_scatter_base_], 2)

        for input_tensor in inputs:
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsInstance(param, DTensor)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

        # Manual finalization also works without gradient accumulation and
        # preserves unsharded parameters when resharding is disabled.
        model.zero_grad(set_to_none=True)
        model.set_reshard_after_backward(False)
        with CommDebugMode() as comm_mode:
            model(inputs[0]).sum().backward()
            self.assertEqual(
                comm_mode.get_comm_counts()[c10d_ops._reduce_scatter_base_], 1
            )
            model.finalize_backward()
        comm_counts = comm_mode.get_comm_counts()
        self.assertEqual(comm_counts[c10d_ops._reduce_scatter_base_], 2)
        state = model._get_fsdp_state()
        for fsdp_state in state._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                self.assertTrue(group.is_unsharded)

        # The already-reduced group takes the reshard-only finalization path.
        model.zero_grad(set_to_none=True)
        model(inputs[0]).sum().backward()
        model.set_reshard_after_backward(True)
        model.finalize_backward()
        for fsdp_state in state._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                self.assertFalse(group.is_unsharded)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_respects_gradient_sync(self):
        torch.manual_seed(42)
        model = nn.Linear(8, 8, bias=False).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model, reshard_after_forward=False)
        model.set_manual_backward_finalization(True)

        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(2)]
        with CommDebugMode() as comm_mode:
            model.set_requires_gradient_sync(False)
            model(inputs[0]).sum().backward()
            model.finalize_backward()
        self.assertEqual(comm_mode.get_comm_counts()[c10d_ops._reduce_scatter_base_], 0)
        model.set_requires_gradient_sync(True)
        model(inputs[1]).sum().backward()
        model.finalize_backward()

        for input_tensor in inputs:
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_requires_root(self):
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        fully_shard(model[0])
        fully_shard(model[1])
        fully_shard(model)
        model[0].set_manual_backward_finalization(True)
        with self.assertRaisesRegex(RuntimeError, "must be called on the root"):
            model(torch.randn(4, 8, device=device_type.type))

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_call_order(self):
        model = nn.Linear(8, 8, bias=False).to(device_type)
        fully_shard(model, reshard_after_forward=False)
        model.set_manual_backward_finalization(True)
        errors = []
        model.finalize_backward()

        def finalize_in_backward(grad):
            try:
                model.finalize_backward()
            except RuntimeError as error:
                errors.append(str(error))
            return grad

        output = model(torch.randn(4, 8, device=device_type.type))
        output.register_hook(finalize_in_backward)
        output.sum().backward()
        self.assertEqual(len(errors), 1)
        self.assertIn("must be called after backward completes", errors[0])
        model.finalize_backward()
        model.finalize_backward()

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_async_validation_recovery(self):
        model = fully_shard(
            nn.Linear(8, 8, bias=False).to(device_type),
            reshard_after_forward=False,
        )
        input_tensor = torch.randn(4, 8, device=device_type.type)
        model(input_tensor).sum().backward()

        with self.assertRaisesRegex(RuntimeError, "requires manual"):
            model.finalize_backward(async_op=True)
        state = model._get_fsdp_state()
        self.assertIsNone(state._comm_ctx.active_gradient_reduction)

        model.zero_grad(set_to_none=True)
        model.set_manual_backward_finalization(True)
        errors = []

        def finalize_in_backward(grad):
            try:
                model.finalize_backward(async_op=True)
            except RuntimeError as error:
                errors.append(str(error))
            return grad

        output = model(input_tensor)
        output.register_hook(finalize_in_backward)
        output.sum().backward()
        self.assertEqual(len(errors), 1)
        self.assertIn("must be called after backward completes", errors[0])
        self.assertIsNone(state._comm_ctx.active_gradient_reduction)
        model.finalize_backward(async_op=True).wait()

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    @parametrize("initial_mode", [False, True])
    def test_manual_backward_finalization_mode_is_fixed(self, initial_mode):
        model = nn.Linear(8, 8, bias=False).to(device_type)
        fully_shard(model, reshard_after_forward=False)
        model.set_manual_backward_finalization(initial_mode)
        errors = []

        def change_mode(grad):
            try:
                model.set_manual_backward_finalization(not initial_mode)
            except RuntimeError as error:
                errors.append(str(error))
            return grad

        loss = model(torch.randn(4, 8, device=device_type.type)).sum()
        loss.register_hook(change_mode)
        loss.backward()
        self.assertEqual(len(errors), 1)
        self.assertIn("cannot change mode during backward", errors[0])
        if initial_mode:
            with self.assertRaisesRegex(RuntimeError, "after backward starts"):
                model.set_manual_backward_finalization(False)
            model.finalize_backward()
        state = model._get_fsdp_state()
        self.assertEqual(state._comm_ctx.reduce_scatter_states, [])
        self.assertIsNone(state._state_ctx.manual_backward_finalization_active)
        model.set_manual_backward_finalization(not initial_mode)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_partial_group(self):
        dim, vocab_size, num_chunks = 32, 128, 2
        torch.manual_seed(42)
        model = ChunkedHeadModel(dim, vocab_size, tie=False).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model.embed, reshard_after_forward=False)
        fully_shard(model.body, reshard_after_forward=False)
        fully_shard([model.norm, model.head], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)

        torch.manual_seed(42 + self.rank)
        tokens = torch.randint(0, vocab_size, (2, 16), device=device_type.type)
        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(False)
        model.set_reshard_after_backward(False)
        hidden = model(tokens, skip_head=True)
        for chunk in torch.chunk(hidden.detach(), num_chunks, dim=1):
            model.head(chunk).sum().backward()
        hidden.sum().backward()
        model.set_requires_gradient_sync(True)
        model.set_reshard_after_backward(True)
        model.finalize_backward()

        ref_hidden = ref_model(tokens, skip_head=True)
        for chunk in torch.chunk(ref_hidden.detach(), num_chunks, dim=1):
            ref_model.head(chunk).sum().backward()
        ref_hidden.sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            if ref_param.grad is None:
                self.assertIsNone(param.grad)
                continue
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_with_reshard_after_backward(self):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model[0])
        fully_shard(model[1])
        fully_shard(model)

        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(2)]
        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(False)
        for input_tensor in inputs:
            model(input_tensor).sum().backward()
        model.set_requires_gradient_sync(True)
        model.finalize_backward()
        state = model._get_fsdp_state()
        for fsdp_state in state._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                self.assertFalse(group.is_unsharded)

        for input_tensor in inputs:
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(2)
    def test_manual_backward_finalization_mixed_precision_accumulation(self):
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        for target_model in (model, ref_model):
            fully_shard(
                target_model[0],
                reshard_after_forward=False,
                mp_policy=mp_policy,
            )
            fully_shard(
                target_model[1],
                reshard_after_forward=False,
                mp_policy=mp_policy,
            )
            fully_shard(
                target_model,
                reshard_after_forward=False,
                mp_policy=mp_policy,
            )

        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(3)]
        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(False)
        for input_tensor in inputs:
            model(input_tensor).sum().backward()
        state = model._get_fsdp_state()
        for fsdp_state in state._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                for fsdp_param in group.fsdp_params:
                    accumulated_grad = fsdp_param.unsharded_accumulated_grad
                    self.assertIsNotNone(accumulated_grad)
                    self.assertEqual(
                        accumulated_grad.dtype,
                        torch.float32,
                    )
        model.set_requires_gradient_sync(True)
        model.finalize_backward()

        for index, input_tensor in enumerate(inputs):
            ref_model.set_requires_gradient_sync(index == len(inputs) - 1)
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            self.assertIsNotNone(ref_param.grad)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_async_before_first_forward(self):
        model = fully_shard(nn.Linear(8, 8, bias=False).to(device_type))

        handle = model.finalize_backward(async_op=True)
        self.assertIsInstance(handle, GradientReductionHandle)
        handle.wait()
        handle.wait()

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_async(self):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model[0], reshard_after_forward=False)
        fully_shard(model[1], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)

        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(3)]
        model.set_manual_backward_finalization(True)
        model.set_reshard_after_backward(False)
        model.set_requires_gradient_sync(False)
        for input_tensor in inputs:
            model(input_tensor).sum().backward()

        model.set_requires_gradient_sync(True)
        model.set_reshard_after_backward(True)
        handle = model.finalize_backward(async_op=True)
        self.assertIsInstance(handle, GradientReductionHandle)
        state = model._get_fsdp_state()
        self.assertTrue(state._state_ctx.gradient_reduction_pending)
        self.assertEqual(len(state._comm_ctx.reduce_scatter_states), 1)
        with self.assertRaisesRegex(RuntimeError, "before finalizing"):
            model.finalize_backward(async_op=True)
        with self.assertRaisesRegex(RuntimeError, "before forward"):
            model(inputs[0])
        self.assertEqual(state._training_state, TrainingState.IDLE)
        self.assertIsNone(state._state_ctx.iter_forward_root)

        handle.wait()
        handle.wait()
        self.assertFalse(state._state_ctx.gradient_reduction_pending)
        self.assertEqual(len(state._comm_ctx.reduce_scatter_states), 0)

        for input_tensor in inputs:
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsInstance(param, DTensor)
            self.assertIsNotNone(param.grad)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(device_type.type != "cuda", "CUDA stream test requires CUDA")
    def test_manual_backward_finalization_async_cross_stream(self):
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        fully_shard(model[0], reshard_after_forward=False)
        fully_shard(model[1], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)

        model.set_manual_backward_finalization(True)
        device_module = torch.get_device_module(device_type)
        current_stream = device_module.current_stream()
        backward_stream = device_module.Stream()
        backward_stream.wait_stream(current_stream)
        with device_module.stream(backward_stream):
            model(torch.randn(4, 8, device=device_type.type)).sum().backward()

        state = model._get_fsdp_state()
        self.assertGreater(len(state._comm_ctx.reduce_scatter_states), 0)
        self.assertTrue(
            all(
                reduction.allocation_stream == backward_stream
                for reduction in state._comm_ctx.reduce_scatter_states
            )
        )
        finalize_stream = device_module.Stream()
        finalize_stream.wait_stream(backward_stream)
        with device_module.stream(finalize_stream):
            handle = model.finalize_backward(async_op=True)

        wait_stream = device_module.Stream()
        with device_module.stream(wait_stream):
            handle.wait()
            grad_norm = torch.linalg.vector_norm(
                torch.stack(
                    [param.grad.to_local().norm() for param in model.parameters()]
                )
            )
        wait_stream.synchronize()
        self.assertTrue(torch.isfinite(grad_norm))

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_invalidates_handle_on_reset(self):
        model = fully_shard(
            nn.Linear(8, 8, bias=False).to(device_type),
            reshard_after_forward=False,
        )
        model.set_manual_backward_finalization(True)

        def start_reduction():
            model.set_requires_gradient_sync(False)
            model(torch.randn(4, 8, device=device_type.type)).sum().backward()
            model.set_requires_gradient_sync(True)
            return model.finalize_backward(async_op=True)

        stale_handle = start_reduction()
        model.reset_iter_state()
        model.zero_grad(set_to_none=True)
        active_handle = start_reduction()

        with self.assertRaisesRegex(RuntimeError, "handle was invalidated"):
            stale_handle.wait()
        with self.assertRaisesRegex(RuntimeError, "handle was invalidated"):
            stale_handle.wait()
        state = model._get_fsdp_state()
        self.assertTrue(state._state_ctx.gradient_reduction_pending)
        active_handle.wait()
        self.assertFalse(state._state_ctx.gradient_reduction_pending)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_manual_backward_finalization_rejects_shared_context_overlap(self):
        models = [
            fully_shard(
                nn.Linear(8, 8, bias=False).to(device_type),
                reshard_after_forward=False,
            )
            for _ in range(2)
        ]
        for model in models:
            model._get_fsdp_state()._lazy_init()
            model.set_manual_backward_finalization(True)
        share_comm_ctx(models)

        models[0].set_requires_gradient_sync(False)
        models[0](torch.randn(4, 8, device=device_type.type)).sum().backward()
        models[0].set_requires_gradient_sync(True)
        handle = models[0].finalize_backward(async_op=True)

        with self.assertRaisesRegex(RuntimeError, "sharing this communication context"):
            models[1].finalize_backward(async_op=True)
        with self.assertRaisesRegex(RuntimeError, "owned by another FSDP root"):
            models[1].reset_iter_state()
        owner_state = models[0]._get_fsdp_state()
        self.assertTrue(owner_state._state_ctx.gradient_reduction_pending)
        handle.wait()

    @skip_if_lt_x_gpu(2)
    def test_manual_backward_finalization_persistent_reduce_scatter_input(self):
        self.run_subtests(
            {"async_op": [False, True]},
            self._test_manual_backward_finalization_persistent_reduce_scatter_input,
        )

    def _test_manual_backward_finalization_persistent_reduce_scatter_input(
        self, async_op: bool
    ) -> None:
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model[0], reshard_after_forward=False)
        fully_shard(model[1], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)
        comm = _PersistentInputReduceScatter()
        model[0].set_custom_reduce_scatter(comm)
        model[1].set_custom_reduce_scatter(comm)

        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(False)
        torch.manual_seed(42 + self.rank)
        inputs = [torch.randn(4, 8, device=device_type.type) for _ in range(2)]
        for input_tensor in inputs:
            model(input_tensor).sum().backward()
        model.set_requires_gradient_sync(True)
        state = model._get_fsdp_state()
        comm.get_cap = lambda: state._comm_ctx.reduce_scatter_max_input_buffers

        handle = model.finalize_backward(async_op=async_op)
        if handle is not None:
            handle.wait()

        self.assertEqual(comm.observed_caps, [1, 1])
        for input_tensor in inputs:
            ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsInstance(param, DTensor)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(device_type.type != "cuda", "CUDA stream test requires CUDA")
    def test_manual_backward_finalization_recycles_across_streams(self):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model[0], reshard_after_forward=False)
        fully_shard(model[1], reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)
        comm = _PersistentInputReduceScatter()
        model[0].set_custom_reduce_scatter(comm)
        model[1].set_custom_reduce_scatter(comm)
        model.set_manual_backward_finalization(True)
        model.set_reshard_after_backward(False)
        model[0].set_requires_gradient_sync(False)

        input_tensor = torch.randn(4, 8, device=device_type.type)
        device_module = torch.get_device_module(device_type)
        backward_stream = device_module.Stream()
        backward_stream.wait_stream(device_module.current_stream())
        with device_module.stream(backward_stream):
            model(input_tensor).sum().backward()

        state = model._get_fsdp_state()
        self.assertEqual(len(state._comm_ctx.reduce_scatter_states), 1)
        self.assertEqual(
            state._comm_ctx.reduce_scatter_states[0].allocation_stream,
            backward_stream,
        )
        model[0].set_requires_gradient_sync(True)
        model.set_reshard_after_backward(True)
        finalize_stream = device_module.Stream()
        finalize_stream.wait_stream(backward_stream)
        with device_module.stream(finalize_stream):
            handle = model.finalize_backward(async_op=True)

        with device_module.stream(device_module.Stream()):
            handle.wait()
        device_module.synchronize()

        ref_model(input_tensor).sum().backward()
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertIsInstance(param, DTensor)
            self.assertEqual(ref_param.grad, param.grad.full_tensor())

    @skip_if_lt_x_gpu(4, allow_cpu=True)
    def test_manual_backward_finalization_rejects_partial_all_reduce(self):
        mesh = init_device_mesh(
            device_type.type,
            (2, 2),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        model = nn.Linear(8, 8, bias=False).to(device_type)
        fully_shard(model, mesh=mesh)
        model.set_manual_backward_finalization(True)
        model.set_requires_all_reduce(False)
        input_tensor = torch.randn(4, 8, device=device_type.type, requires_grad=True)
        model(input_tensor).sum().backward()
        with self.assertRaisesRegex(
            RuntimeError,
            "does not support partial gradient reductions",
        ):
            model.finalize_backward()
        model.reset_iter_state()

        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(False)
        model(torch.randn(4, 8, device=device_type.type)).sum().backward()
        model.set_requires_gradient_sync(True)
        model.set_requires_all_reduce(False)
        with self.assertRaisesRegex(
            RuntimeError,
            "manual backward finalization requires all-reduce",
        ):
            model.finalize_backward()
        model.reset_iter_state()

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_gradient_accumulation(self):
        """
        Tests gradient accumulation with/without gradient reduction and
        with/without resharding after backward.
        """
        meshes = [
            init_device_mesh(device_type.type, (self.world_size,))
        ]  # always test FSDP
        if self.world_size == 4:  # test HSDP too if enough GPUs
            shard_size, replicate_size = 2, 2
            meshes.append(
                init_device_mesh(
                    device_type.type,
                    (replicate_size, shard_size),
                    mesh_dim_names=("dp_replicate", "dp_shard"),
                )
            )
        self.run_subtests(
            {
                "mesh": meshes,
                "reshard_after_forward": [True, False, 2],
                # "all": disable reduce-scatter for all modules
                # "root_only": disable reduce-scatter for root's linear only
                # "some_mlps": disable reduce-scatter for some MLPs
                "mode": ["all", "root_only", "some_mlps"],
                "reshard_after_backward": [False, True],
                "offload_policy": [OffloadPolicy(), CPUOffloadPolicy()],
                # For HSDP only:
                # `True`: reduce-scatter only (no all-reduce) each microbatch
                # until the last microbatch
                # `False`: neither reduce-scatter nor all-reduce each
                # microbatch until the last microbatch
                "reduce_scatter_only": [False, True],
            },
            self._test_gradient_accumulation,
        )

    def _test_gradient_accumulation(
        self,
        mesh: DeviceMesh,
        reshard_after_forward: bool | int,
        mode: str,
        reshard_after_backward: bool,
        offload_policy: OffloadPolicy,
        reduce_scatter_only: bool,  # for HSDP
    ):
        if (
            (
                not reshard_after_backward
                and (reshard_after_forward is not False or mode == "some_mlps")
            )
            or (
                isinstance(offload_policy, CPUOffloadPolicy)
                and reshard_after_forward is not True
            )
            or (mesh.ndim != 2 and reduce_scatter_only)
        ):
            return  # skip since not common or applicable
        # pin_memory requires an accelerator, skip on CPU
        if (
            device_type.type == "cpu"
            and isinstance(offload_policy, CPUOffloadPolicy)
            and offload_policy.pin_memory
        ):
            return

        torch.manual_seed(42)
        batch_size, lin_dim, num_mlps, num_microbatches = (2, 32, 3, 3)
        if mode == "some_mlps":
            num_mlps_to_disable_reduce_scatter = 2
        modules = [nn.Linear(lin_dim, lin_dim)]
        modules.extend(MLP(lin_dim) for _ in range(num_mlps))
        model = nn.Sequential(*modules)
        ref_model = copy.deepcopy(model).to(device_type)
        fully_shard_fn = functools.partial(
            fully_shard,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            offload_policy=offload_policy,
        )
        for mlp in model[1:]:
            fully_shard_fn(mlp)
        fully_shard_fn(model)  # root gets the 1st linear
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        def set_grad_sync_flag(
            module: nn.Module, is_last_microbatch: bool, recurse: bool = True
        ):
            if reduce_scatter_only:
                module.set_requires_all_reduce(is_last_microbatch, recurse=recurse)
            else:
                module.set_requires_gradient_sync(is_last_microbatch, recurse=recurse)

        def set_backward_flags(_model: nn.Module, is_last_microbatch: bool):
            if mode == "all":
                set_grad_sync_flag(_model, is_last_microbatch)
                if not reshard_after_backward:
                    _model.set_reshard_after_backward(is_last_microbatch)
            elif mode == "some_mlps":
                for mlp in model[1 : 1 + num_mlps_to_disable_reduce_scatter]:
                    set_grad_sync_flag(mlp, is_last_microbatch)
                    if not reshard_after_backward:
                        mlp.set_reshard_after_backward(is_last_microbatch)
            elif mode == "root_only":
                set_grad_sync_flag(model, is_last_microbatch, recurse=False)
                if not reshard_after_backward:
                    model.set_reshard_after_backward(is_last_microbatch, recurse=False)

        torch.manual_seed(42 + self.rank + 1)
        for iter_idx in range(5):
            comm_count_list = []

            for microbatch_idx in range(num_microbatches):
                is_last_microbatch = microbatch_idx == num_microbatches - 1
                set_backward_flags(model, is_last_microbatch)
                inp = torch.randn(batch_size, lin_dim, device=device_type.type)
                losses: list[torch.Tensor] = []
                for _model in (ref_model, model):
                    with CommDebugMode() as comm_mode:
                        losses.append(_model(inp).sum())
                        losses[-1].backward()
                    comm_count_list.append(comm_mode.get_comm_counts())
                self.assertEqual(losses[0], losses[1])

            comm_counts = defaultdict(int)
            for comm_count_dict in comm_count_list:
                for collective, count in comm_count_dict.items():
                    comm_counts[collective] += count

            all_gather_count = comm_counts[c10d_ops._allgather_base_]
            reduce_scatter_count = comm_counts[c10d_ops._reduce_scatter_base_]
            all_reduce_count = comm_counts[c10d_ops.allreduce_]

            # Expect one reduce-scatter per MLP plus one for the root's linear
            # on the last microbatch
            expected_reduce_scatter_count = num_mlps + 1
            if mode == "some_mlps":
                # Expect additional reduce-scatters for non-disabled MLPs and
                # the root's linear
                expected_reduce_scatter_count += (
                    num_mlps - num_mlps_to_disable_reduce_scatter + 1
                ) * (num_microbatches - 1)
            elif mode == "root_only":
                # Expect additional reduce-scatters for all MLPs
                expected_reduce_scatter_count += (num_mlps) * (num_microbatches - 1)
            expected_all_reduce_count = (
                expected_reduce_scatter_count if mesh.ndim == 2 else 0
            )
            if reduce_scatter_only:
                # Specially for HSDP if only reduce-scattering but not
                # all-reducing until the last microbatch, expect one
                # reduce-scatter per MLP plus for the root per microbatch
                expected_reduce_scatter_count = (num_mlps + 1) * num_microbatches
            self.assertEqual(reduce_scatter_count, expected_reduce_scatter_count)
            self.assertEqual(all_reduce_count, expected_all_reduce_count)

            # Expect one all-gather per MLP plus one for the root's linear in
            # the first microbatch's forward
            expected_all_gather_count = num_mlps + 1
            if reshard_after_forward is not False:  # `True` or `2`
                expected_all_gather_count += num_mlps + 1
                # Multiply by the number of microbatches since these
                # all-gathers run every microbatch
                expected_all_gather_count *= num_microbatches
            elif reshard_after_backward:  # `reshard_after_forward=False`
                expected_all_gather_count *= num_microbatches
            elif mode == "all":  # `reshard_after_forward/backward=False`
                # Only reshard parameters after the last microbatch's backward,
                # so there should not be any more all-gathers
                pass
            elif mode == "root_only":  # `reshard_after_forward/backward=False`
                # The MLPs should still contribute all-gathers in each
                # microbatch forward
                expected_all_gather_count += num_mlps * (num_microbatches - 1)
            self.assertEqual(all_gather_count, expected_all_gather_count)

            for param in ref_model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            check_sharded_parity(self, ref_model, model)
            for _optim in (optim, ref_optim):
                _optim.step()
                # When `set_to_none=False`, we are exercising mixing
                # gradient accumulation with and without communication
                _optim.zero_grad(set_to_none=(iter_idx % 2))

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_1f1b_microbatching(self):
        self.run_subtests(
            {
                "use_explicit_unshard": [False, True],
                "reshard_after_backward": [False, True],
            },
            self._test_1f1b_microbatching,
        )

    def _test_1f1b_microbatching(
        self, use_explicit_unshard: bool, reshard_after_backward: bool
    ):
        torch.manual_seed(42)
        model_args = ModelArgs(dropout_p=0.0)
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model).to(device_type)
        ref_optim = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module, reshard_after_forward=False)
        fully_shard(model, reshard_after_forward=False)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        num_microbatches = 3
        local_batch_size = 2
        torch.manual_seed(42 + self.rank + 1)
        inps = [
            torch.randint(
                0,
                model_args.vocab_size,
                (local_batch_size, 16),
                device=device_type.type,
            )
            for _ in range(num_microbatches)
        ]

        # Before pipelining, we may prefer to issue all all-gathers ahead of
        # time to increase overlap opportunity at no difference in parameter
        # memory usage since we do not reshard after forward
        if use_explicit_unshard:
            for module in model.modules():
                if isinstance(module, FSDPModule):
                    module.unshard(async_op=True)

        # Emulate the 1f1b pipeline schedule and only reduce gradients on the
        # last microbatch
        losses: list[torch.Tensor] = []
        ref_losses: list[torch.Tensor] = []
        for inp_idx, inp in enumerate(inps):
            is_last_microbatch = inp_idx == num_microbatches - 1
            model.set_requires_gradient_sync(is_last_microbatch)
            model.set_is_last_backward(is_last_microbatch)
            if not reshard_after_backward:
                model.set_reshard_after_backward(is_last_microbatch)
            losses.append(model(inp).sum())
            losses[-1].backward()
            ref_losses.append(ref_model(inp).sum())
            ref_losses[-1].backward()
        for param in ref_model.parameters():
            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

        for loss, ref_loss in zip(losses, ref_losses):
            self.assertEqual(loss, ref_loss)
        optim.step()
        ref_optim.step()
        check_sharded_parity(self, ref_model, model)


class TestFullyShardNDTraining(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 8
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    def init_global_mesh(self) -> DeviceMesh:
        # Prefer to test with >=8 GPUs, but for 2 GPUs, use 2-way TP
        dp_size = 2 if self.world_size > 2 else 1
        pp_size = 2 if self.world_size > 4 else 1
        return init_device_mesh(
            device_type.type,
            (pp_size, dp_size, self.world_size // (dp_size * pp_size)),
            mesh_dim_names=("pp", "dp", "tp"),
        )

    @skip_if_lt_x_gpu(4, allow_cpu=True)
    @skip_if_rocm_ver_lessthan_multiprocess((10, 1))
    def test_2d_mlp_with_nd_mesh(self):
        global_mesh = self.init_global_mesh()
        self.run_subtests(
            {
                "reshard_after_forward": [False, True],
                "use_activation_checkpointing": [False, True],
                "mlp_dim": [3, 5, 16, 17],
                "foreach": [False],
            },
            functools.partial(self._test_2d_mlp_with_nd_mesh, global_mesh),
        )

    def _test_2d_mlp_with_nd_mesh(
        self,
        global_mesh: DeviceMesh,
        reshard_after_forward: bool,
        use_activation_checkpointing: bool,
        mlp_dim: int,
        foreach: bool,
    ):
        _, dp_mesh, tp_mesh = (
            global_mesh["pp"],
            global_mesh["dp"],
            global_mesh["tp"],
        )
        dp_pg = dp_mesh.get_group()  # used for `replicate()`

        torch.manual_seed(42)
        model = MLPStack(mlp_dim)
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(
            ref_model,
            device_ids=_get_device_ids(self.rank),
            process_group=dp_pg,
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2, foreach=foreach)
        model.parallelize(
            tp_mesh,
            dp_mesh,
            use_activation_checkpointing,
            reshard_after_forward=reshard_after_forward,
        )
        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=foreach)

        torch.manual_seed(42 + dp_pg.rank() + 1)
        device = device_type
        for iter_idx in range(10):
            inp = torch.randn((8, mlp_dim), device=device)
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                losses.append(_model(inp).sum())
                losses[-1].backward()
                _optim.step()
            self.assertEqual(losses[0], losses[1])

        for _, p in model.named_parameters():
            self.assertIsInstance(p, DTensor)
            self.assertEqual(p.device_mesh.ndim, 2)
            self.assertEqual(len(p.placements), 2)
            self.assertEqual(p.device_mesh.mesh_dim_names, ("dp", "tp"))

    @skip_if_lt_x_gpu(8)
    @parametrize("tp_degree", [1, 2])
    @parametrize("dp_replicate", [1, 2])
    def test_shard_placement_fn_tp_ep(self, tp_degree: int, dp_replicate: int):
        # Every new mesh adds NCCL communicators that hold /dev/shm until the
        # processes exit, and the meshes depend only on tp_degree and
        # dp_replicate, so build them once rather than once per subtest, and
        # give each configuration its own test (and so its own processes).
        self._parallel_meshes = {}
        self.run_subtests(
            {
                "tp_degree": [tp_degree],
                "dp_replicate": [dp_replicate],
                "reshard_non_layer_modules": [False, True, 2],
            },
            self._test_shard_placement_fn_tp_ep,
        )

    def _init_parallel_meshes(self, tp_degree, dp_replicate, ep_degree):
        """Build the TP, DP, EP, and EFSDP meshes and mesh infos.

        Returns (tp_mesh, dp_mesh, ep_mesh, efsdp_mesh, dp_mesh_info,
        efsdp_mesh_info) or None if the configuration is not valid.
        """
        dp_size = self.world_size // tp_degree
        dp_shard_size = dp_size // dp_replicate
        if dp_shard_size < ep_degree:
            return None
        efsdp_size = dp_shard_size // ep_degree

        # Build tp_mesh and dp_mesh
        if dp_replicate > 1 and tp_degree > 1:
            world_mesh = init_device_mesh(
                device_type.type,
                (dp_replicate, dp_shard_size, tp_degree),
                mesh_dim_names=("dp_replicate", "dp_shard", "tp"),
            )
            tp_mesh = world_mesh["tp"]
            dp_mesh = world_mesh["dp_replicate", "dp_shard"]
        elif dp_replicate > 1:
            dp_mesh = init_device_mesh(
                device_type.type,
                (dp_replicate, dp_shard_size),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            )
            tp_mesh = None
        elif tp_degree > 1:
            world_mesh = init_device_mesh(
                device_type.type,
                (dp_size, tp_degree),
                mesh_dim_names=("dp", "tp"),
            )
            tp_mesh = world_mesh["tp"]
            dp_mesh = world_mesh["dp"]
        else:
            world_mesh = init_device_mesh(
                device_type.type,
                (self.world_size,),
                mesh_dim_names=("world",),
            )
            tp_mesh = None
            dp_mesh = world_mesh._unflatten(0, (self.world_size,), ("fsdp",))["fsdp"]

        # Build ep/efsdp meshes and FSDP mesh infos
        if dp_replicate > 1:
            dp_shard_mesh = dp_mesh["dp_shard"]
            sparse_mesh = dp_shard_mesh._unflatten(
                0, (efsdp_size, ep_degree), ("efsdp", "ep")
            )
            full_sparse = dp_mesh._unflatten(
                1, (efsdp_size, ep_degree), ("efsdp", "ep")
            )
            expert_hsdp_mesh = full_sparse["dp_replicate", "efsdp"]
            efsdp_mesh_info = HSDPMeshInfo(
                mesh=expert_hsdp_mesh, shard_mesh_dim=1, replicate_mesh_dim=0
            )
            dp_mesh_info = HSDPMeshInfo(
                mesh=dp_mesh, shard_mesh_dim=1, replicate_mesh_dim=0
            )
        else:
            sparse_mesh = dp_mesh._unflatten(
                0, (efsdp_size, ep_degree), ("efsdp", "ep")
            )
            efsdp_mesh_info = FSDPMeshInfo(mesh=sparse_mesh["efsdp"], shard_mesh_dim=0)
            dp_mesh_info = FSDPMeshInfo(mesh=dp_mesh, shard_mesh_dim=0)

        ep_mesh = sparse_mesh["ep"]
        efsdp_mesh = sparse_mesh["efsdp"]

        return (
            tp_mesh,
            dp_mesh,
            ep_mesh,
            efsdp_mesh,
            dp_mesh_info,
            efsdp_mesh_info,
        )

    def _test_shard_placement_fn_tp_ep(
        self, tp_degree, dp_replicate, reshard_non_layer_modules
    ):
        ep_degree = 2
        key = (tp_degree, dp_replicate, ep_degree)
        if key not in self._parallel_meshes:
            self._parallel_meshes[key] = self._init_parallel_meshes(*key)
        result = self._parallel_meshes[key]
        if result is None:
            return
        (
            tp_mesh,
            dp_mesh,
            ep_mesh,
            efsdp_mesh,
            dp_mesh_info,
            efsdp_mesh_info,
        ) = result
        # reshard_root as int must be a factor of every group's
        # shard mesh size; skip configs where it is not.
        if isinstance(reshard_non_layer_modules, int) and not isinstance(
            reshard_non_layer_modules, bool
        ):
            for mi in (dp_mesh_info, efsdp_mesh_info):
                if mi.shard_mesh_size % reshard_non_layer_modules != 0:
                    return
        model_args = ModelArgs(
            n_layers=2,
            vocab_size=256,
            max_seq_len=32,
            dim=64,
            n_heads=4,
            dropout_p=0.0,
            num_experts=8,
        )
        torch.manual_seed(42)
        model = Transformer(model_args)
        ref_model = copy.deepcopy(model).to(device_type)
        Transformer.parallelize(
            model, tp_mesh=tp_mesh, use_seq_parallel=False, ep_mesh=ep_mesh
        )
        for block in model.layers:
            expert_params = set(block.expert_layer.experts.parameters())

            def _shard_placement_fn(
                param,
                _expert_params=expert_params,
            ):
                if param in _expert_params:
                    return ShardPlacementResult(
                        placement=Shard(0),
                        mesh_info=efsdp_mesh_info,
                    )
                return ShardPlacementResult(
                    placement=Shard(0),
                    mesh_info=dp_mesh_info,
                )

            # Blocks always have DTensor expert params (from EP), so int
            # reshard is not supported; do not pass reshard_after_forward.
            fully_shard(
                block,
                mesh=dp_mesh,
                shard_placement_fn=_shard_placement_fn,
            )
        # Group tok_embeddings, norm, and output together since
        # output.weight is tied to tok_embeddings.weight
        # These modules have no DTensor params when tp_degree == 1.
        # With TP, root params are DTensors and int reshard is unsupported.
        if tp_mesh is not None:
            reshard_non_layer_modules = True
        fully_shard(
            [model.tok_embeddings, model.norm, model.output],
            mesh=dp_mesh,
            reshard_after_forward=reshard_non_layer_modules,
        )
        fully_shard(
            model, mesh=dp_mesh, reshard_after_forward=reshard_non_layer_modules
        )
        for (name, param), (_, ref_param) in zip(
            model.named_parameters(), ref_model.named_parameters()
        ):
            full_param = param.full_tensor()
            self.assertEqual(full_param, ref_param)
        ref_expert_params = {
            p for b in ref_model.layers for p in b.expert_layer.experts.parameters()
        }
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        torch.manual_seed(42 + self.rank // tp_degree)
        inp = torch.randint(
            0,
            model_args.vocab_size,
            (2, model_args.max_seq_len),
            device=device_type.type,
        )
        dp_replicate_group = (
            dp_mesh["dp_replicate"].get_group() if dp_replicate > 1 else None
        )
        for iter_idx in range(5):
            ref_loss = ref_model(inp).sum()
            loss = model(inp).sum()
            ref_loss.backward()
            loss.backward()
            for param in ref_model.parameters():
                if param.grad is None:
                    continue
                if param in ref_expert_params:
                    dist.all_reduce(
                        param.grad, op=dist.ReduceOp.SUM, group=ep_mesh.get_group()
                    )
                    dist.all_reduce(
                        param.grad, op=dist.ReduceOp.AVG, group=efsdp_mesh.get_group()
                    )
                    if dp_replicate_group is not None:
                        dist.all_reduce(
                            param.grad,
                            op=dist.ReduceOp.AVG,
                            group=dp_replicate_group,
                        )
                else:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
            ref_optim.step()
            optim.step()
            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            self.assertEqual(ref_loss, loss)


class TestFullyShardHSDP3DTraining(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 8
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    def init_global_mesh(self) -> DeviceMesh:
        return init_device_mesh(
            device_type.type,
            (2, 2, 2),
            mesh_dim_names=("dp_replicate", "dp_shard", "tp"),
        )

    @skip_if_lt_x_gpu(8, allow_cpu=True)
    def test_3d_mlp_with_nd_mesh(self):
        global_mesh = self.init_global_mesh()
        self.run_subtests(
            {
                "reshard_after_forward": [False, True],
                "use_activation_checkpointing": [False, True],
                "mlp_dim": [3, 5, 16, 17],
                "foreach": [False],
            },
            functools.partial(self._test_3d_mlp_with_nd_mesh, global_mesh),
        )

    def _test_3d_mlp_with_nd_mesh(
        self,
        global_mesh: DeviceMesh,
        reshard_after_forward: bool,
        use_activation_checkpointing: bool,
        mlp_dim: int,
        foreach: bool,
    ):
        dp_mesh, tp_mesh = global_mesh["dp_replicate", "dp_shard"], global_mesh["tp"]
        dp_pg = dp_mesh._flatten().get_group()  # used for `replicate()`

        torch.manual_seed(42)
        model = MLPStack(mlp_dim)
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(
            ref_model,
            device_ids=_get_device_ids(self.rank),
            process_group=dp_pg,
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2, foreach=foreach)
        model.parallelize(
            tp_mesh,
            dp_mesh,
            use_activation_checkpointing,
            reshard_after_forward=reshard_after_forward,
        )
        # Checking parameters match orig model is critical to validate .full_tensor correctly replicates the
        # strided-sharded layers.
        for ref_p, p in zip(ref_model.parameters(), model.parameters()):
            self.assertIsInstance(p, DTensor)
            self.assertEqual(ref_p, p.full_tensor())

        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=foreach)

        torch.manual_seed(42 + dp_pg.rank() + 1)
        device = device_type
        for iter_idx in range(10):
            inp = torch.randn((8, mlp_dim), device=device)
            losses: list[torch.Tensor] = []
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
                losses.append(_model(inp).sum())
                losses[-1].backward()
                _optim.step()
            self.assertEqual(losses[0], losses[1])

        for _, p in model.named_parameters():
            self.assertIsInstance(p, DTensor)
            self.assertEqual(p.device_mesh.ndim, 3)
            self.assertEqual(len(p.placements), 3)
            self.assertEqual(
                p.device_mesh.mesh_dim_names, ("dp_replicate", "dp_shard", "tp")
            )


class TestFullyShardHSDPTraining(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 4
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_train_parity_hsdp(self):
        shard_size = 2 if self.world_size > 2 else 1
        replicate_size = self.world_size // shard_size
        global_mesh = init_device_mesh(
            device_type.type,
            (replicate_size, shard_size),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        self.run_subtests(
            {
                "reshard_after_forward": [False, True],
                "use_activation_checkpointing": [False, True],
                "mlp_dim": [3, 16, 17],
                "sync_gradients_at_last_batch": [True, False],
                "offload_policy": [
                    CPUOffloadPolicy(pin_memory=True),
                    CPUOffloadPolicy(pin_memory=False),
                ],
            },
            functools.partial(self._test_train_parity_hsdp, global_mesh),
        )

    def _test_train_parity_hsdp(
        self,
        global_mesh: DeviceMesh,
        reshard_after_forward: bool,
        use_activation_checkpointing: bool,
        mlp_dim: int,
        sync_gradients_at_last_batch: bool,
        offload_policy: CPUOffloadPolicy,
    ):
        # pin_memory requires an accelerator, skip on CPU
        if device_type.type == "cpu" and offload_policy.pin_memory:
            return
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.LayerNorm(mlp_dim, bias=False),
            MLP(mlp_dim, dim_multiplier=3),
            MLP(mlp_dim),
            MLP(mlp_dim, dim_multiplier=3),
        )
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(
            ref_model,
            device_ids=_get_device_ids(self.rank),
        )
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        for mlp in model:
            if use_activation_checkpointing:
                checkpoint(mlp)
            fully_shard(
                mlp,
                mesh=global_mesh,
                reshard_after_forward=reshard_after_forward,
                offload_policy=offload_policy,
            )
        fully_shard(
            model,
            mesh=global_mesh,
            reshard_after_forward=reshard_after_forward,
            offload_policy=offload_policy,
        )
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        check_sharded_parity(self, ref_model, model)
        torch.manual_seed(42 + self.rank + 1)
        device = device_type
        num_microbatches = 3
        for iter_idx in range(5):
            for microbatch_idx in range(num_microbatches):
                is_last_microbatch = microbatch_idx == num_microbatches - 1
                if sync_gradients_at_last_batch:
                    model.set_requires_gradient_sync(is_last_microbatch)
                inp = torch.randn((8, mlp_dim), device=device)
                losses: list[torch.Tensor] = []
                for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                    losses.append(_model(inp).sum())
                    losses[-1].backward()
                self.assertEqual(losses[0], losses[1])
            check_sharded_parity(self, ref_model, model)
            for _model, _optim in ((ref_model, ref_optim), (model, optim)):
                _optim.step()
                _optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            check_sharded_parity(self, ref_model, model)


class TestFullyShardCustomForwardMethod(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 2
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_register_fsdp_forward_method(self):
        """Based on https://github.com/pytorch/pytorch/issues/109385"""

        class VisionTransformer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_proj = nn.Conv2d(3, 1024, kernel_size=14, stride=14)

            def forward_features(self, imgs: torch.Tensor) -> torch.Tensor:
                return self.patch_proj(imgs).flatten(2).transpose(1, 2)

            def forward(self, imgs: torch.Tensor) -> torch.Tensor:
                return self.forward_features(imgs).sum(dim=1)

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vit, self.projector = VisionTransformer(), nn.Linear(1024, 256)

            def forward(self, imgs: torch.Tensor) -> torch.Tensor:
                # Run `vit.forward_features`, which is not `forward`!
                patch_embeddings = self.vit.forward_features(imgs)
                return self.projector(patch_embeddings)

        torch.manual_seed(42)
        model = Model()
        ref_model = copy.deepcopy(model).to(device_type)
        fully_shard(model.vit)
        fully_shard(model.projector)
        fully_shard(model)
        register_fsdp_forward_method(model.vit, "forward_features")

        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn(4, 3, 224, 224, device=device_type.type)
        ref_loss = ref_model(inp).sum()
        loss = model(inp).sum()
        self.assertEqual(ref_loss, loss)
        ref_loss.backward()
        loss.backward()
        for param in ref_model.parameters():
            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
        check_sharded_parity(self, ref_model, model)


class TestFullyShardShareCommContext(FSDPTest):
    @property
    def world_size(self) -> int:
        min_world_size = 2
        if device_type.type == "cpu":
            return min_world_size
        return min(min_world_size, torch.get_device_module(device_type).device_count())

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_share_comm_context(self):
        torch.manual_seed(42)
        n_layers = 3
        lin_dim = 16
        model = nn.Sequential(
            *[MLP(lin_dim, torch.device("cpu")) for _ in range(n_layers)]
        )
        ref_model = copy.deepcopy(model).to(device_type)
        for layer in model:
            fully_shard(layer)
            layer._get_fsdp_state()._lazy_init()
        share_comm_ctx(list(model))
        shared_comm_ctx = model[0]._get_fsdp_state()._comm_ctx

        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn(4, 3, lin_dim, device=device_type.type)
        ref_loss = ref_model(inp).sum()

        all_gather_streams = set()
        reduce_scatter_streams = set()

        from torch.distributed.fsdp._fully_shard._fsdp_api import (
            AllGather,
            AllReduce,
            ReduceScatter,
        )
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            DefaultAllReduce,
        )
        from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

        orig_foreach_all_gather = foreach_all_gather

        def foreach_all_gather_with_assert(
            fsdp_params: list[FSDPParam],
            group: dist.ProcessGroup,
            async_op: bool,
            all_gather_copy_in_stream: torch.Stream,
            all_gather_stream: torch.Stream,
            device: torch.device,
            all_gather_comm: AllGather,
        ):
            nonlocal all_gather_streams
            all_gather_streams.add(all_gather_stream)
            return orig_foreach_all_gather(
                fsdp_params,
                group,
                async_op,
                all_gather_copy_in_stream,
                all_gather_stream,
                device,
                all_gather_comm,
            )

        orig_foreach_reduce = foreach_reduce

        @torch.no_grad()
        def foreach_reduce_with_assert(
            fsdp_params: list[FSDPParam],
            unsharded_grads: list[torch.Tensor],
            reduce_scatter_group: dist.ProcessGroup,
            reduce_scatter_stream: torch.Stream,
            reduce_scatter_comm: ReduceScatter,
            reduce_dtype: torch.dtype,
            device: torch.device,
            gradient_divide_factor: float | None,
            all_reduce_group: dist.ProcessGroup | None,  # not `None` iff HSDP
            all_reduce_stream: torch.Stream,
            all_reduce_grads: bool,
            partial_reduce_output: torch.Tensor | None,  # only used for HSDP
            all_reduce_hook: Callable[[torch.Tensor], None] | None,
            force_sum_reduction_for_comms: bool = False,
            *,
            prepare_reduce_scatter_inputs: Callable = _default_reduce_scatter_input_fn,
            all_reduce_comm: AllReduce = DefaultAllReduce(),
        ):
            nonlocal reduce_scatter_streams
            reduce_scatter_streams.add(reduce_scatter_stream)
            return orig_foreach_reduce(
                fsdp_params,
                unsharded_grads,
                reduce_scatter_group,
                reduce_scatter_stream,
                reduce_scatter_comm,
                reduce_dtype,
                device,
                gradient_divide_factor,
                all_reduce_group,
                all_reduce_stream,
                all_reduce_grads,
                partial_reduce_output,
                all_reduce_hook,
                force_sum_reduction_for_comms,
                prepare_reduce_scatter_inputs=prepare_reduce_scatter_inputs,
                all_reduce_comm=all_reduce_comm,
            )

        with (
            patch_foreach_all_gather(foreach_all_gather_with_assert),
            patch_foreach_reduce(foreach_reduce_with_assert),
        ):
            loss = model(inp).sum()
            self.assertEqual(ref_loss, loss)
            ref_loss.backward()
            loss.backward()
            for param in ref_model.parameters():
                dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)
        self.assertEqual(len(all_gather_streams), 1)
        self.assertEqual(len(reduce_scatter_streams), 1)
        self.assertEqual(len(shared_comm_ctx._last_post_reduce_events), 0)
        check_sharded_parity(self, ref_model, model)


class TestFullyShardInference(FSDPTest):
    @property
    def world_size(self) -> int:
        return 2

    def test_inference(self):
        torch.manual_seed(42)
        model = nn.Linear(8, 4, bias=False, device=device_type)
        ref_model = copy.deepcopy(model)
        fully_shard(model, shard_placement_fn=lambda _: Shard(1))
        with torch.inference_mode():
            inp = torch.ones((2, 8), device=device_type)
            self.assertEqual(model(inp), ref_model(inp))


class TestFullyShardWorldSize1(FSDPTest):
    @property
    def world_size(self) -> int:
        return 1

    def test_train_parity_single_worldsize1(self):
        """
        Tests train parity with DDP for a single FSDP group
        when sharding parameters on dim-0.
        """
        self.run_subtests(
            {
                "lin_shapes": [
                    [(16, 15), (15, 8)],
                    [(7, 15), (15, 3)],
                    [(16, 17), (17, 8)],
                ],
                "use_shard_placement_fn": [False],
            },
            self._test_train_parity_single_group,
        )

    def _test_train_parity_single_group(
        self, lin_shapes: list[tuple[int, int]], use_shard_placement_fn: bool
    ):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(*lin_shapes[0]), nn.ReLU(), nn.Linear(*lin_shapes[1])
        )
        ref_model = copy.deepcopy(model).to(device_type)
        replicate(ref_model, device_ids=_get_device_ids(self.rank))
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)

        def _shard_placement_fn(param: nn.Parameter) -> Shard | None:
            return Shard(param.shape.index(max(param.shape)))

        shard_placement_fn = _shard_placement_fn if use_shard_placement_fn else None
        fully_shard(model, shard_placement_fn=shard_placement_fn)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        torch.manual_seed(42 + self.rank + 1)
        inp = (torch.randn((4, lin_shapes[0][0]), device=device_type.type),)

        for iter_idx in range(10):
            losses: list[torch.Tensor] = []

            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            losses.append(ref_model(*inp).sum())
            losses[-1].backward()
            ref_optim.step()

            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            comm_mode = CommDebugMode()
            with comm_mode:
                losses.append(model(*inp).sum())
                losses[-1].backward()

            self.assertEqual(comm_mode.get_total_counts(), 0)
            optim.step()

            self.assertEqual(losses[0], losses[1])


class TestFullyShardCudaGraph(FSDPTest):
    @property
    def world_size(self) -> int:
        return 2

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/173761")
    @skip_if_lt_x_gpu(2, allow_cpu=True)
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    def test_two_layer_fully_shard_cudagraph(self):
        if device_type.type == "cuda":
            torch.cuda.set_device(self.rank)
        device = torch.device(device_type.type, self.rank)
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device)
        for param in model.parameters():
            dist.broadcast(param, src=0)
        fully_shard(model[0])
        fully_shard(model[1])
        fully_shard(model)

        stream = torch.cuda.Stream()

        # warmup
        with torch.cuda.stream(stream):
            input_tensor = torch.randn(4, 8, device=device)
            output = model(input_tensor)
            output.sum().backward()
            model.zero_grad(set_to_none=True)
            del output

        # stream capture to graph
        static_input = input_tensor.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_output = model(static_input)
            static_output.sum().backward()
            static_output_grads = [
                param.grad.detach().clone() for param in model.parameters()
            ]

        # equivalence check
        with torch.cuda.stream(stream):
            for _ in range(2):
                replay_input = torch.randn(4, 8, device=device)
                ref_output = model(replay_input)
                ref_output.sum().backward()
                ref_grads = [
                    param.grad.detach().clone() for param in model.parameters()
                ]

                static_input.copy_(replay_input)
                graph.replay()
                self.assertTrue(torch.equal(static_output, ref_output))
                for graph_grad, ref_grad in zip(static_output_grads, ref_grads):
                    self.assertTrue(torch.equal(graph_grad, ref_grad))
                model.zero_grad(set_to_none=True)

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/173761")
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(device_type.type != "cuda", "CUDA graph test requires CUDA")
    def test_manual_backward_finalization_cudagraph(self):
        self.run_subtests(
            {"async_op": [False, True]},
            self._test_manual_backward_finalization_cudagraph,
        )

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/173761")
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(
        not TEST_CUDA_GRAPH, "CUDA >= 11.0 or ROCM >= 5.3 required for graphs"
    )
    @unittest.skipIf(device_type.type != "cuda", "CUDA graph test requires CUDA")
    def test_pending_backward_prefetch_cleanup_cudagraph(self):
        torch.cuda.set_device(self.rank)
        device = torch.device("cuda", self.rank)
        fake_pg = dist.new_group(backend="fake")
        mesh = DeviceMesh.from_group(fake_pg, "cuda")
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device)
        fully_shard(model[0], mesh=mesh)
        fully_shard(model[1], mesh=mesh)
        fully_shard(model, mesh=mesh)
        static_inputs = [torch.randn(4, 8, device=device) for _ in range(2)]

        def run_accumulation() -> None:
            model.set_is_last_backward(False)
            model.set_reshard_after_backward(False)
            model.set_requires_gradient_sync(False)
            model(static_inputs[0]).sum().backward()
            model.set_is_last_backward(True)
            model.set_reshard_after_backward(True)
            model.set_requires_gradient_sync(True)
            model(static_inputs[1]).sum().backward()

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run_accumulation()
            model.zero_grad(set_to_none=True)

        pending_all_gather_cleanups = 0
        orig_finalize_backward = FSDPParamGroup.finalize_backward

        def finalize_backward(param_group: FSDPParamGroup) -> None:
            nonlocal pending_all_gather_cleanups
            result = param_group._all_gather_result
            if result is not None and result.all_gather_event is not None:
                pending_all_gather_cleanups += 1
            orig_finalize_backward(param_group)

        graph = torch.cuda.CUDAGraph()
        with mock.patch.object(FSDPParamGroup, "finalize_backward", finalize_backward):
            with torch.cuda.graph(graph, stream=stream):
                run_accumulation()
        self.assertGreater(pending_all_gather_cleanups, 0)
        graph.replay()
        torch.cuda.synchronize()

    def _test_manual_backward_finalization_cudagraph(self, async_op: bool) -> None:
        torch.cuda.set_device(self.rank)
        device = torch.device("cuda", self.rank)
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(8, 8, bias=False),
            nn.Linear(8, 8, bias=False),
        ).to(device)
        for param in model.parameters():
            dist.broadcast(param, src=0)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        fully_shard(model[0], reshard_after_forward=False, mp_policy=mp_policy)
        fully_shard(model[1], reshard_after_forward=False, mp_policy=mp_policy)
        fully_shard(model, reshard_after_forward=False, mp_policy=mp_policy)

        static_inputs = [torch.randn(4, 8, device=device) for _ in range(3)]

        def run_accumulation() -> tuple[torch.Tensor, ...]:
            model.set_requires_gradient_sync(False)
            model.set_reshard_after_backward(False)
            for input_tensor in static_inputs:
                model(input_tensor).sum().backward()
            model.set_requires_gradient_sync(True)
            model.set_reshard_after_backward(True)
            handle = model.finalize_backward(async_op=async_op)
            if handle is not None:
                handle.wait()
            return tuple(param.grad.detach().clone() for param in model.parameters())

        model.set_manual_backward_finalization(True)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run_accumulation()
            model.zero_grad(set_to_none=True)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            graph_grads = run_accumulation()

        with torch.cuda.stream(stream):
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                for input_tensor in static_inputs:
                    input_tensor.copy_(torch.randn_like(input_tensor))
                ref_grads = run_accumulation()
                graph.replay()
                for graph_grad, ref_grad in zip(graph_grads, ref_grads):
                    self.assertEqual(graph_grad, ref_grad)


class TestFullyShardModuleMethods(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 4

    def test_standalone_grouped_forward_auto_completes(self):
        mesh = init_device_mesh("cpu", (self.world_size,))
        model = ChunkedHeadModel(8, 16, tie=False)
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
        ref_model = copy.deepcopy(model)
        fully_shard([model.norm, model.head], mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh)
        head_state = model.head._get_fsdp_state()
        with torch.no_grad():
            hidden = model(torch.randint(16, (2, 4)), skip_head=True)
            pf_len_before = len(head_state._comm_ctx.post_forward_order)
            group_indices_before = [
                list(group._post_forward_indices)
                for group in head_state._fsdp_param_groups
            ]
            model.head(hidden)
            model.head(hidden)
        with torch.inference_mode():
            model.head(hidden)
        # Standalone no_grad / inference_mode grouped forward closes immediately
        # without leaving FORWARD, iter_forward_root, or new post_forward_order
        # entries dangling; reshard_after_forward=False keeps params unsharded
        # until reshard().
        self.assertNotIsInstance(model.head.weight, DTensor)
        self.assertFalse(head_state._modules_to_run_forward)
        self.assertEqual(head_state._training_state, TrainingState.IDLE)
        for group, before_indices in zip(
            head_state._fsdp_param_groups, group_indices_before
        ):
            self.assertEqual(group._training_state, TrainingState.IDLE)
            self.assertEqual(group._post_forward_indices, before_indices)
        self.assertEqual(len(head_state._comm_ctx.post_forward_order), pf_len_before)
        self.assertIsNone(head_state._state_ctx.iter_forward_root)
        self.assertIsNone(head_state._comm_ctx.all_gather_state)

        # Exception mid-standalone no_grad forward still auto-closes cleanly
        # via always_call=True post-hook (output=None).
        def boom(_x):
            raise RuntimeError("eval boom")

        with (
            mock.patch.object(model.head, "forward", boom),
            self.assertRaisesRegex(RuntimeError, "eval boom"),
            torch.no_grad(),
        ):
            model.head(hidden)
        self.assertIsNone(head_state._state_ctx.iter_forward_root)
        self.assertFalse(head_state._modules_to_run_forward)
        self.assertEqual(head_state._training_state, TrainingState.IDLE)
        model.head.reshard()
        self.assertIsInstance(model.head.weight, DTensor)
        self.assertIsInstance(model.norm.weight, DTensor)
        # Subsequent unshard and full forward+backward work cleanly.
        model.head.unshard()
        self.assertNotIsInstance(model.head.weight, DTensor)
        model.head.reshard()
        tokens = torch.arange(8).view(2, 4) + self.rank
        model(tokens).sum().backward()
        ref_model(tokens).sum().backward()
        for (_, param), ref_param in zip(
            model.named_parameters(), ref_model.parameters()
        ):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    def test_reshard_mid_root_forward_preserves_iter_forward_root(self):
        # Explicit reshard() on the root during its own forward must reshard
        # unconditionally (even with reshard_after_forward=False on root) and
        # must not wipe iter_forward_root or skip _force_complete_incomplete_states.
        mesh = init_device_mesh("cpu", (self.world_size,))
        saw_sharded_mid_forward = False

        class _ReshardMidForwardModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(8, 8)
                self.norm = nn.LayerNorm(8)
                self.head = nn.Linear(8, 16)

            def forward(self, x):
                nonlocal saw_sharded_mid_forward
                h = self.proj(x)
                if isinstance(self, FSDPModule):
                    self.reshard()
                    saw_sharded_mid_forward = isinstance(self.proj.weight, DTensor)
                return self.norm(h)

        model = _ReshardMidForwardModel()
        fully_shard([model.norm, model.head], mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh)
        with torch.no_grad():
            model(torch.randn(4, 8))
        self.assertTrue(saw_sharded_mid_forward)
        head_state = model.head._get_fsdp_state()
        self.assertIsNone(head_state._state_ctx.iter_forward_root)
        self.assertFalse(head_state._modules_to_run_forward)
        self.assertEqual(head_state._training_state, TrainingState.IDLE)
        self.assertIsInstance(model.head.weight, DTensor)
        # Verify mid-forward reshard() followed by backward re-gathers proj and
        # produces exact grads, for both default root (RAF=False) and integer RAF=2.
        for root_raf in (False, 2):
            ref_model = _ReshardMidForwardModel()
            with torch.no_grad():
                for p in ref_model.parameters():
                    dist.broadcast(p, src=0)
            grad_model = copy.deepcopy(ref_model)
            fully_shard(
                [grad_model.norm, grad_model.head],
                mesh=mesh,
                reshard_after_forward=True,
            )
            fully_shard(grad_model, mesh=mesh, reshard_after_forward=root_raf)
            x = torch.randn(4, 8) + self.rank
            grad_model(x).sum().backward()
            ref_model(x).sum().backward()
            for (_, param), ref_param in zip(
                grad_model.named_parameters(), ref_model.parameters()
            ):
                if ref_param.grad is None:
                    self.assertIsNone(param.grad)
                    continue
                dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
                self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    def test_with_grad_standalone_grouped_backward_preserves_outer_state(self):
        # With-grad standalone grouped forward stays on the partial path so
        # per-chunk backwards do not fire the root post-backward callback,
        # reshard untouched decoder layers, or wipe post_forward_order.
        mesh = init_device_mesh("cpu", (self.world_size,))
        model = ChunkedHeadModel(8, 16, tie=False)
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
        ref_model = copy.deepcopy(model)
        fully_shard(model.body, mesh=mesh, reshard_after_forward=False)
        fully_shard([model.norm, model.head], mesh=mesh, reshard_after_forward=False)
        fully_shard(model, mesh=mesh)
        tokens = torch.arange(8).view(2, 4) + self.rank
        hidden = model(tokens, skip_head=True)
        body_group = model.body._get_fsdp_state()._fsdp_param_group
        comm_ctx = model.head._get_fsdp_state()._comm_ctx
        pf_len_before = len(comm_ctx.post_forward_order)
        self.assertGreater(pf_len_before, 0)
        self.assertTrue(body_group.is_unsharded)
        chunk = hidden.detach().requires_grad_()
        model.head(chunk).sum().backward()
        # Outer decoder stays unsharded and post_forward_order stays intact.
        self.assertTrue(body_group.is_unsharded)
        self.assertEqual(len(comm_ctx.post_forward_order), pf_len_before)
        hidden.backward(chunk.grad)
        ref_model(tokens).sum().backward()
        for (_, param), ref_param in zip(
            model.named_parameters(), ref_model.parameters()
        ):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    def test_grouped_reentrant_activation_checkpointing(self):
        # Reentrant AC recomputation runs with iter_forward_root=None and
        # is_bw()=True; grouped forward must not prematurely auto-close.
        mesh = init_device_mesh("cpu", (self.world_size,))

        class _ReentrantACGroupedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin1 = nn.Linear(8, 8)
                self.lin2 = nn.Linear(8, 8)

            def forward(self, x):
                return torch.utils.checkpoint.checkpoint(
                    lambda t: self.lin2(self.lin1(t).relu()),
                    x,
                    use_reentrant=True,
                )

        model = _ReentrantACGroupedModel()
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
        ref_model = copy.deepcopy(model)
        fully_shard([model.lin1, model.lin2], mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh)
        x = torch.randn(4, 8, requires_grad=True)
        model(x).sum().backward()
        ref_model(x).sum().backward()
        for (_, param), ref_param in zip(
            model.named_parameters(), ref_model.parameters()
        ):
            dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
            self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    def test_reentrant_ac_preserves_backward_prefetch(self):
        # CheckpointFunction.forward runs under no_grad while iter_forward_root
        # entered with grad enabled; post_forward_order and implicit backward
        # prefetch must stay intact across all checkpointed blocks.
        mesh = init_device_mesh("cpu", (self.world_size,))

        class _CheckpointedStack(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

            def forward(self, x):
                for blk in self.blocks:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=True)
                return x

        model = _CheckpointedStack()
        for blk in model.blocks:
            fully_shard(blk, mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh)
        x = torch.randn(4, 8, requires_grad=True)
        out = model(x)
        comm_ctx = model._get_fsdp_state()._comm_ctx
        self.assertEqual(len(comm_ctx.post_forward_order), 4)
        prefetch_calls = 0
        for blk in model.blocks:
            group = blk._get_fsdp_state()._fsdp_param_group
            orig_prefetch = group._prefetch_unshard

            def make_counter(orig):
                def counted_prefetch(target, pass_type):
                    nonlocal prefetch_calls
                    if pass_type == "backward":
                        prefetch_calls += 1
                    return orig(target, pass_type)

                return counted_prefetch

            group._prefetch_unshard = make_counter(orig_prefetch)
        out.sum().backward()
        self.assertEqual(prefetch_calls, 3)

    def test_with_grad_then_no_grad_standalone_grouped_forward(self):
        # A no_grad standalone call on a group that still has an open with-grad
        # partial call must not auto-close and free unsharded weights needed by
        # the pending autograd graph (or clear FORWARD state under RAF=False).
        mesh = init_device_mesh("cpu", (self.world_size,))
        for raf in (True, False):
            model = ChunkedHeadModel(8, 16, tie=False)
            with torch.no_grad():
                for param in model.parameters():
                    dist.broadcast(param, src=0)
            ref_model = copy.deepcopy(model)
            fully_shard([model.norm, model.head], mesh=mesh, reshard_after_forward=raf)
            fully_shard(model, mesh=mesh)
            tokens = torch.arange(8).view(2, 4) + self.rank
            hidden = model(tokens, skip_head=True)
            chunk = hidden.detach().requires_grad_()
            logits = model.head(chunk)
            with torch.no_grad():
                model.head(chunk.detach())
            head_state = model.head._get_fsdp_state()
            self.assertTrue(head_state._modules_to_run_forward)
            self.assertEqual(head_state._training_state, TrainingState.FORWARD)
            self.assertNotIsInstance(model.head.weight, DTensor)
            logits.sum().backward()
            hidden.backward(chunk.grad)
            ref_model(tokens).sum().backward()
            for (_, param), ref_param in zip(
                model.named_parameters(), ref_model.parameters()
            ):
                dist.all_reduce(ref_param.grad, op=dist.ReduceOp.AVG)
                self.assertEqual(param.grad.full_tensor(), ref_param.grad)

    def test_partial_backward_overrides_guards_and_composability(self):
        from torch.distributed._composable.replicate_with_fsdp import replicate

        mesh = init_device_mesh("cpu", (self.world_size,))
        model = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([model.norm, model.head], mesh=mesh, reshard_after_forward=True)
        fully_shard(model, mesh=mesh)
        tokens = torch.arange(8)

        # set_partial_backward(True) before root forward (lazy init) raises;
        # set_partial_backward(False) before lazy init is an idempotent no-op.
        model.head.set_partial_backward(False)
        with self.assertRaisesRegex(RuntimeError, "needs the root forward"):
            model.head.set_partial_backward(True)

        hidden = model(tokens)
        head_group = model.head._get_fsdp_state()._fsdp_param_group

        # Strict acquire raises on duplicate enable; release is idempotent.
        model.head.set_manual_reshard(True)
        with self.assertRaisesRegex(
            RuntimeError, "set_manual_reshard\\(True\\) is already enabled"
        ):
            model.head.set_manual_reshard(True)
        model.head.set_manual_reshard(False)
        model.head.set_manual_reshard(False)

        model.head.set_defer_gradient_reduction(True)
        with self.assertRaisesRegex(
            RuntimeError, "set_defer_gradient_reduction\\(True\\) is already enabled"
        ):
            model.head.set_defer_gradient_reduction(True)
        model.head.set_defer_gradient_reduction(False)
        model.head.set_defer_gradient_reduction(False)

        model.head.set_partial_backward(True)
        with self.assertRaisesRegex(
            RuntimeError, "set_partial_backward\\(True\\) is already enabled"
        ):
            model.head.set_partial_backward(True)
        with self.assertRaisesRegex(
            RuntimeError, "set_partial_backward\\(True\\) is already enabled"
        ):
            model.body.set_partial_backward(True)
        with self.assertRaisesRegex(
            RuntimeError, "must be called on the module that enabled it"
        ):
            model.body.set_partial_backward(False)
        model.head.set_partial_backward(False)
        model.head.set_partial_backward(False)

        # finalize_backward (both async_op=False and True) rejects any active override.
        model.set_manual_backward_finalization(True)
        for async_op in (False, True):
            model.head.set_partial_backward(True)
            with self.assertRaisesRegex(
                RuntimeError, "cannot run while set_partial_backward\\(True\\)"
            ):
                model.finalize_backward(async_op=async_op)
            model.head.set_partial_backward(False)

            model.head.set_defer_gradient_reduction(True)
            with self.assertRaisesRegex(
                RuntimeError,
                "cannot run while set_defer_gradient_reduction\\(True\\)",
            ):
                model.finalize_backward(async_op=async_op)
            model.head.set_defer_gradient_reduction(False)

            model.head.set_manual_reshard(True)
            with self.assertRaisesRegex(
                RuntimeError, "cannot run while set_manual_reshard\\(True\\)"
            ):
                model.finalize_backward(async_op=async_op)
            model.head.set_manual_reshard(False)
        model.set_manual_backward_finalization(False)

        # set_partial_backward(True/False) inside an active backward hook raises,
        # while releasing in a finally block after backward unwinds succeeds.
        def _toggle_in_bw(grad):
            with self.assertRaisesRegex(RuntimeError, "outside backward"):
                model.head.set_partial_backward(False)
            with self.assertRaisesRegex(RuntimeError, "outside backward"):
                model.head.set_partial_backward(True)
            return grad

        probe = hidden.detach().requires_grad_()
        probe.register_hook(_toggle_in_bw)
        (probe * 2).sum().backward()

        # Un-detached backward reaching an FSDP module outside scope raises.
        model.head.set_manual_reshard(True)
        model.head.set_defer_gradient_reduction(True)
        model.head.set_partial_backward(True)
        try:
            model.head.unshard()
            with self.assertRaisesRegex(
                RuntimeError, "Backward inside set_partial_backward\\(True\\) reached"
            ):
                model.head(hidden).sum().backward()
        finally:
            model.head.set_partial_backward(False)
            model.head.set_defer_gradient_reduction(False)
            model.head.set_manual_reshard(False)
        model.reset_iter_state()

        # Automatic backward finalization rejects leftover defer_gradient_reduction
        # or manual_reshard instead of silently corrupting gradients or weights.
        for leftover in ("defer", "manual_reshard"):
            frozen_check = _ChunkedLossModel(tie=False, frozen=True)
            fully_shard(frozen_check.body, mesh=mesh, reshard_after_forward=True)
            fully_shard([frozen_check.norm, frozen_check.head], mesh=mesh)
            fully_shard(frozen_check, mesh=mesh)
            fh = frozen_check(tokens)
            frozen_check.head.set_manual_reshard(True)
            frozen_check.head.set_defer_gradient_reduction(True)
            frozen_check.head.set_partial_backward(True)
            frozen_check.head.unshard()
            # Release only partial_backward (and the other override), leaving one active.
            frozen_check.head.set_partial_backward(False)
            if leftover == "defer":
                frozen_check.head.set_manual_reshard(False)
                expected_msg = "cannot run while set_defer_gradient_reduction\\(True\\)"
            else:
                frozen_check.head.set_defer_gradient_reduction(False)
                expected_msg = "cannot run while set_manual_reshard\\(True\\)"
            with self.assertRaisesRegex(RuntimeError, expected_msg):
                frozen_check.head(fh.detach()).sum().backward()
            self.assertFalse(
                frozen_check.head._get_fsdp_state()._state_ctx.post_backward_final_callback_queued
            )
            # Continuing without reset_iter_state() must raise on the next root forward
            # instead of silently doubling gradients on the following step.
            frozen_check.head.set_defer_gradient_reduction(False)
            frozen_check.head.set_manual_reshard(False)
            with self.assertRaisesRegex(
                RuntimeError,
                "started a new forward after automatic backward finalization failed",
            ):
                frozen_check(tokens)
            frozen_check.reset_iter_state()

        # P1-2: Full backward through root failing validation leaves root in
        # PRE_BACKWARD; next root forward without reset_iter_state() must still
        # raise (not hit the AC PRE_BACKWARD early return), then recover cleanly.
        root_fail = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(root_fail.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([root_fail.norm, root_fail.head], mesh=mesh)
        fully_shard(root_fail, mesh=mesh)
        rf_hidden = root_fail(tokens)
        root_fail.head.set_defer_gradient_reduction(True)
        with self.assertRaisesRegex(
            RuntimeError, "cannot run while set_defer_gradient_reduction\\(True\\)"
        ):
            root_fail.head(rf_hidden).sum().backward()
        root_fail.head.set_defer_gradient_reduction(False)
        with self.assertRaisesRegex(
            RuntimeError,
            "started a new forward after automatic backward finalization failed",
        ):
            root_fail(tokens)
        root_fail.reset_iter_state()
        root_fail.head(root_fail(tokens)).sum().backward()

        # P1-1: Grouped unit [head, aux] never run during root forward (so not
        # re-entered during outer backward) still flushes its deferred gradients
        # during automatic backward finalization.
        class _GroupedHeadAux(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Linear(16, 16)
                self.head = nn.Linear(16, 32, bias=False)
                self.aux = nn.Linear(16, 16, bias=False)

            def forward(self, x):
                return self.body(x)

        g_mod = _GroupedHeadAux()
        with torch.no_grad():
            for p in g_mod.parameters():
                dist.broadcast(p, src=0)
        g_ref = copy.deepcopy(g_mod)
        fully_shard(g_mod.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([g_mod.head, g_mod.aux], mesh=mesh, reshard_after_forward=True)
        fully_shard(g_mod, mesh=mesh)
        x_in = torch.randn(8, 16)
        g_hidden = g_mod(x_in)
        g_mod.head.set_manual_reshard(True)
        g_mod.head.set_defer_gradient_reduction(True)
        g_mod.head.set_partial_backward(True)
        try:
            g_mod.head.unshard()
            c0 = g_hidden[:4].detach().requires_grad_()
            c1 = g_hidden[4:].detach().requires_grad_()
            g_mod.head(c0).sum().backward()
            g_mod.head(c1).sum().backward()
        finally:
            g_mod.head.set_partial_backward(False)
            g_mod.head.set_defer_gradient_reduction(False)
            g_mod.head.set_manual_reshard(False)
        g_hidden.backward(torch.cat([c0.grad, c1.grad]))
        g_head_group = g_mod.head._get_fsdp_state()._fsdp_param_group
        self.assertFalse(g_head_group._post_backward_pending)
        self.assertIsInstance(g_mod.head.weight, DTensor)
        self.assertIsInstance(g_mod.head.weight.grad, DTensor)
        g_ref.head(g_ref(x_in)).sum().backward()
        dist.all_reduce(g_ref.head.weight.grad, op=dist.ReduceOp.AVG)
        self.assertEqual(g_mod.head.weight.grad.full_tensor(), g_ref.head.weight.grad)

        # Calling a grouped submodule before the root's first forward raises
        # RuntimeError (not AttributeError on uninitialized post_forward_order).
        uninit_grouped = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(uninit_grouped.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([uninit_grouped.norm, uninit_grouped.head], mesh=mesh)
        fully_shard(uninit_grouped, mesh=mesh)
        with self.assertRaisesRegex(RuntimeError, "requires a single root module"):
            uninit_grouped.head(torch.randn(4, 16))

        # Mid-forward and mid-backward exceptions inside partial_backward recover
        # cleanly via reset_iter_state(), which clears all 3 overrides and lets
        # the next full step succeed.
        hidden = model(tokens)
        model.head.set_manual_reshard(True)
        model.head.set_defer_gradient_reduction(True)
        model.head.set_partial_backward(True)
        model.head.unshard()

        def _boom_fwd(x):
            raise RuntimeError("mid-forward boom")

        with (
            mock.patch.object(model.head, "forward", _boom_fwd),
            self.assertRaisesRegex(RuntimeError, "mid-forward boom"),
        ):
            model.head(hidden.detach())
        model.reset_iter_state()
        self.assertFalse(head_group._manual_reshard)
        self.assertFalse(head_group._defer_gradient_reduction)
        self.assertIsNone(
            model.head._get_fsdp_state()._state_ctx.partial_backward_states
        )

        # Mid-backward exception recovers cleanly via reset_iter_state() and
        # subsequent forward+backward completes cleanly.
        hidden = model(tokens)
        model.head.set_manual_reshard(True)
        model.head.set_defer_gradient_reduction(True)
        model.head.set_partial_backward(True)
        model.head.unshard()
        c = hidden.detach().requires_grad_()
        out = model.head(c)

        def _boom_bw(grad):
            raise RuntimeError("mid-backward boom")

        out.register_hook(_boom_bw)
        with self.assertRaisesRegex(RuntimeError, "mid-backward boom"):
            out.sum().backward()
        model.reset_iter_state()
        h_next = model(tokens)
        h_next.sum().backward()
        self.assertIsNotNone(model.body.weight.grad)
        model.zero_grad(set_to_none=True)

        # Explicit forward/backward prefetch to outside-scope modules issues 0
        # all-gathers and leaves outer post_forward_order & _post_forward_indices
        # untouched.
        sep_model = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(sep_model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard(sep_model.norm, mesh=mesh, reshard_after_forward=True)
        fully_shard(sep_model.head, mesh=mesh, reshard_after_forward=True)
        fully_shard(sep_model, mesh=mesh)
        sep_model.head.set_modules_to_forward_prefetch([sep_model.body])
        sep_model.head.set_modules_to_backward_prefetch([sep_model.body])
        sep_hidden = sep_model(tokens)
        sep_comm = sep_model.head._get_fsdp_state()._comm_ctx
        sep_pf_before = list(sep_comm.post_forward_order)
        norm_group = sep_model.norm._get_fsdp_state()._fsdp_param_group
        body_group = sep_model.body._get_fsdp_state()._fsdp_param_group
        norm_indices_before = list(norm_group._post_forward_indices)
        sep_model.head.set_manual_reshard(True)
        sep_model.head.set_defer_gradient_reduction(True)
        sep_model.head.set_partial_backward(True)
        try:
            sep_model.head.unshard()
            c = sep_hidden.detach().requires_grad_()
            with mock.patch.object(
                body_group, "unshard", wraps=body_group.unshard
            ) as mock_body_unshard:
                sep_model.head(c).sum().backward()
            self.assertEqual(mock_body_unshard.call_count, 0)
            self.assertEqual(sep_comm.post_forward_order, sep_pf_before)
            self.assertEqual(norm_group._post_forward_indices, norm_indices_before)
            self.assertIsNone(body_group._all_gather_result)
            self.assertIsNone(norm_group._all_gather_result)
            # Explicit reshard() still works inside set_manual_reshard(True).
            sep_model.head.reshard()
            self.assertIsInstance(sep_model.head.weight, DTensor)
        finally:
            sep_model.head.set_partial_backward(False)
            sep_model.head.set_defer_gradient_reduction(False)
            sep_model.head.set_manual_reshard(False)
        sep_model.reset_iter_state()

        # Parent-module partial_backward scope exercises implicit _backward_prefetch
        # filtering: sub.head prefetches in-scope sub.norm, while sub.norm skips
        # prefetching outside-scope body.
        class _ParentScopedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Linear(8, 8)
                self.sub = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))

            def forward(self, x):
                return self.sub(self.body(x))

        parent_mod = _ParentScopedModel()
        fully_shard(parent_mod.body, mesh=mesh, reshard_after_forward=True)
        fully_shard(parent_mod.sub[0], mesh=mesh, reshard_after_forward=True)
        fully_shard(parent_mod.sub[1], mesh=mesh, reshard_after_forward=True)
        fully_shard(parent_mod.sub, mesh=mesh, reshard_after_forward=True)
        fully_shard(parent_mod, mesh=mesh)
        x = torch.randn(4, 8, requires_grad=True)
        _ = parent_mod(x)
        sub0_group = parent_mod.sub[0]._get_fsdp_state()._fsdp_param_group
        sub1_group = parent_mod.sub[1]._get_fsdp_state()._fsdp_param_group
        p_body_group = parent_mod.body._get_fsdp_state()._fsdp_param_group
        sub0_indices_before = list(sub0_group._post_forward_indices)
        sub1_indices_before = list(sub1_group._post_forward_indices)
        self.assertGreater(len(sub0_indices_before), 0)
        self.assertGreater(len(sub1_indices_before), 0)
        parent_mod.sub.set_manual_reshard(True)
        parent_mod.sub.set_defer_gradient_reduction(True)
        parent_mod.sub.set_partial_backward(True)
        try:
            parent_mod.sub[0].unshard()
            parent_mod.sub[1].unshard()
            with mock.patch.object(
                p_body_group, "unshard", wraps=p_body_group.unshard
            ) as mock_p_body_unshard:
                c = torch.randn(4, 8, requires_grad=True)
                parent_mod.sub(c).sum().backward()
            # Outside-scope body was not prefetched and neither sub[0] nor sub[1]
            # popped outer _post_forward_indices.
            self.assertEqual(mock_p_body_unshard.call_count, 0)
            self.assertIsNone(p_body_group._all_gather_result)
            self.assertEqual(sub0_group._post_forward_indices, sub0_indices_before)
            self.assertEqual(sub1_group._post_forward_indices, sub1_indices_before)
        finally:
            parent_mod.sub.set_partial_backward(False)
            parent_mod.sub.set_defer_gradient_reduction(False)
            parent_mod.sub.set_manual_reshard(False)
        parent_mod.reset_iter_state()

        # Frozen decoder forgetting to disable set_partial_backward before its
        # final backward raises on the next root forward, and stays armed on
        # retry until reset_iter_state() is called.
        frozen_model = _ChunkedLossModel(tie=False, frozen=True)
        fully_shard(frozen_model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([frozen_model.norm, frozen_model.head], mesh=mesh)
        fully_shard(frozen_model, mesh=mesh)
        f_hidden = frozen_model(tokens)
        # Frozen-output post_forward_order guard: frozen body & norm produced
        # grad-free outputs, so post_forward_order stays empty.
        f_comm = frozen_model.head._get_fsdp_state()._comm_ctx
        self.assertEqual(f_comm.post_forward_order, [])
        frozen_model.head.set_manual_reshard(True)
        frozen_model.head.set_defer_gradient_reduction(True)
        frozen_model.head.set_partial_backward(True)
        try:
            frozen_model.head.unshard()
            frozen_model.head(f_hidden.detach()).sum().backward()
        finally:
            frozen_model.head.set_partial_backward(False)
            frozen_model.head.set_defer_gradient_reduction(False)
            frozen_model.head.set_manual_reshard(False)
        for _ in range(2):
            with self.assertRaisesRegex(
                RuntimeError,
                "started a new forward after a forward/backward under set_partial_backward",
            ):
                frozen_model(tokens)
        # Same guard must fire even when the next step starts with
        # is_last_backward=False (deferred gradient accumulation).
        frozen_model.set_is_last_backward(False)
        with self.assertRaisesRegex(
            RuntimeError,
            "started a new forward after a forward/backward under set_partial_backward",
        ):
            frozen_model(tokens)
        frozen_model.set_is_last_backward(True)
        frozen_model.reset_iter_state()
        frozen_model(tokens)

        # Trainable grouped [norm, head] (RAF=False) aborting mid-chunk after
        # chunk 0 ran under set_partial_backward(True): skipping reset_iter_state()
        # must raise on the next root forward instead of silently mixing grads.
        abort_model = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(abort_model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([abort_model.norm, abort_model.head], mesh=mesh)
        fully_shard(abort_model, mesh=mesh)
        a_hidden = abort_model(tokens)
        abort_model.head.set_manual_reshard(True)
        abort_model.head.set_defer_gradient_reduction(True)
        abort_model.head.set_partial_backward(True)
        try:
            abort_model.head.unshard()
            c0 = a_hidden[:4].detach().requires_grad_()
            abort_model.head(c0).sum().backward()
            # Simulate OOM/exception on chunk 1: exit finally without outer backward.
        finally:
            abort_model.head.set_partial_backward(False)
            abort_model.head.set_defer_gradient_reduction(False)
            abort_model.head.set_manual_reshard(False)
        with self.assertRaisesRegex(
            RuntimeError,
            "started a new forward after a forward/backward under set_partial_backward",
        ):
            abort_model(tokens)
        abort_model.reset_iter_state()

        # Unscoped auxiliary backward on a grouped module with detached input
        # while an outer forward is pending must not trigger early full
        # finalization or wipe post_forward_order.
        aux_model = _ChunkedLossModel(tie=False, frozen=False)
        fully_shard(aux_model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard([aux_model.norm, aux_model.head], mesh=mesh)
        fully_shard(aux_model, mesh=mesh)
        aux_hidden = aux_model(tokens)
        aux_comm = aux_model.head._get_fsdp_state()._comm_ctx
        aux_pf_before = list(aux_comm.post_forward_order)
        self.assertGreater(len(aux_pf_before), 0)
        aux_model.head(aux_hidden.detach()).sum().backward()
        self.assertEqual(aux_comm.post_forward_order, aux_pf_before)
        aux_hidden.sum().backward()

        # Standalone grouped sequence head(norm(c)) with detached c (no new APIs)
        # stays on 2 AG (norm+head per chunk) + 1 RS per chunk and leaves
        # iter_forward_root None.
        seq_model = _ChunkedLossModel(tie=False, frozen=False)
        with torch.no_grad():
            for p in seq_model.parameters():
                dist.broadcast(p, src=0)
        seq_ref = copy.deepcopy(seq_model)
        fully_shard(seq_model.body, mesh=mesh, reshard_after_forward=True)
        fully_shard(
            [seq_model.norm, seq_model.head], mesh=mesh, reshard_after_forward=True
        )
        fully_shard(seq_model, mesh=mesh)
        # Initialize lazy state via a root forward, then run standalone head(norm(c)).
        seq_model(tokens).sum().backward()
        seq_model.zero_grad(set_to_none=True)
        seq_group = seq_model.head._get_fsdp_state()._fsdp_param_group
        with (
            mock.patch.object(
                seq_group,
                "_all_gather_comm",
                mock.MagicMock(wraps=seq_group._all_gather_comm),
            ) as seq_ag,
            mock.patch.object(
                seq_group,
                "_reduce_scatter_comm",
                mock.MagicMock(wraps=seq_group._reduce_scatter_comm),
            ) as seq_rs,
        ):
            for idx in range(4):
                torch.manual_seed(100 * self.rank + idx)
                c = torch.randn(4, 16)  # detached frozen input
                seq_model.head(seq_model.norm(c)).sum().backward()
                seq_ref.head(seq_ref.norm(c)).sum().backward()
        self.assertEqual(seq_ag.call_count, 8)
        self.assertEqual(seq_rs.call_count, 4)
        self.assertIsNone(seq_model.head._get_fsdp_state()._state_ctx.iter_forward_root)
        for (_, p), (_, rp) in zip(
            seq_model.head.named_parameters(), seq_ref.head.named_parameters()
        ):
            dist.all_reduce(rp.grad, op=dist.ReduceOp.AVG)
            self.assertEqual(p.grad.full_tensor(), rp.grad)

        # ReplicateModule (DDPMeshInfo): set_defer_gradient_reduction defers
        # all-reduce across chunks and produces exact accumulated grads;
        # set_manual_reshard is a clean no-op.
        rep_mod = nn.Linear(8, 8)
        with torch.no_grad():
            for p in rep_mod.parameters():
                dist.broadcast(p, src=0)
        rep_ref = copy.deepcopy(rep_mod)
        replicate(rep_mod, mesh=mesh)
        rep_group = rep_mod._get_fsdp_state()._fsdp_param_group
        # Initialize lazy state via a no-grad forward before partial_backward.
        with torch.no_grad():
            rep_mod(torch.zeros(4, 8))
        rep_mod.set_manual_reshard(True)
        with self.assertRaisesRegex(
            RuntimeError, "set_manual_reshard\\(True\\) is already enabled"
        ):
            rep_mod.set_manual_reshard(True)
        rep_mod.set_manual_reshard(False)
        rep_mod.set_defer_gradient_reduction(True)
        rep_mod.set_partial_backward(True)
        with mock.patch.object(
            rep_group,
            "_all_reduce_comm",
            mock.MagicMock(wraps=rep_group._all_reduce_comm),
        ) as mock_ar:
            for idx in range(3):
                torch.manual_seed(200 * self.rank + idx)
                inp = torch.randn(4, 8)
                out = rep_mod(inp)
                if idx == 2:
                    rep_mod.set_partial_backward(False)
                    rep_mod.set_defer_gradient_reduction(False)
                out.sum().backward()
                rep_ref(inp).sum().backward()
        self.assertEqual(mock_ar.call_count, 1)
        for (_, p), (_, rp) in zip(
            rep_mod.named_parameters(), rep_ref.named_parameters()
        ):
            dist.all_reduce(rp.grad, op=dist.ReduceOp.AVG)
            self.assertEqual(p.grad.full_tensor(), rp.grad)


class _ChunkedLossModel(nn.Module):
    """A decoder whose output projection a chunked loss runs on its own. A
    frozen decoder detaches after the embedding, so no outer backward follows
    the chunked loss, while a tied head still trains the embedding."""

    def __init__(self, *, tie: bool, frozen: bool) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.body = nn.Linear(16, 16)
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 32, bias=False)
        if tie:
            self.head.weight = self.embed.weight
        self.frozen = frozen
        if frozen:
            self.body.requires_grad_(False)
            self.norm.requires_grad_(False)
            if not tie:
                self.embed.requires_grad_(False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(tokens)
        if self.frozen:
            hidden = hidden.detach()
        return self.norm(self.body(hidden))


def _chunked_head_loss(
    model: _ChunkedLossModel,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    fail_at_chunk: int | None = None,
    *,
    num_outputs: int = 1,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Runs the head and its backward chunk by chunk under ``set_manual_reshard`` /
    ``set_defer_gradient_reduction`` / ``set_partial_backward``."""
    outer_backward_follows = hidden.requires_grad
    run_backward = torch.is_grad_enabled()
    chunks = list(zip(hidden.detach().chunk(4), labels.chunk(4)))
    total_loss, hidden_grads = hidden.new_zeros(()), []

    def _release() -> None:
        model.head.set_partial_backward(False)
        model.head.set_defer_gradient_reduction(False)
        model.head.set_manual_reshard(False)

    try:
        model.head.set_manual_reshard(True)
        if run_backward:
            model.head.set_defer_gradient_reduction(True)
            model.head.set_partial_backward(True)
        model.head.unshard()
        for index, (chunk, label) in enumerate(chunks):
            if index == fail_at_chunk:
                raise RuntimeError("chunk failure")
            chunk = chunk.detach().requires_grad_(outer_backward_follows)
            if num_outputs == 1:
                loss = nn.functional.cross_entropy(
                    model.head(chunk), label, reduction="sum"
                )
            else:
                logits_a = model.head(chunk)
                logits_b = model.head(chunk * 0.5)
                loss = nn.functional.cross_entropy(
                    logits_a, label, reduction="sum"
                ) + 0.25 * nn.functional.cross_entropy(logits_b, label, reduction="sum")
            total_loss += loss.detach()
            if run_backward:
                if index == len(chunks) - 1 and not outer_backward_follows:
                    _release()
                loss.backward()
                if outer_backward_follows:
                    hidden_grads.append(chunk.grad)
    finally:
        _release()
    if not run_backward:
        model.head.reshard()
    return total_loss, torch.cat(hidden_grads) if hidden_grads else None


class TestFullyShardPartialBackward(FSDPTestContinuous):
    @property
    def world_size(self) -> int:
        return min(4, torch.get_device_module(device_type).device_count())

    def _init_models(
        self,
        mesh,
        layout: str,
        *,
        frozen: bool,
        reshard_after_forward: bool = False,
        mp_policy: MixedPrecisionPolicy | None = None,
    ):
        torch.manual_seed(42)
        tie = layout == "tied"
        model = _ChunkedLossModel(tie=tie, frozen=frozen).to(device_type)
        ref_model = copy.deepcopy(model)
        mp_kw = {"mp_policy": mp_policy} if mp_policy is not None else {}
        fully_shard(model.body, mesh=mesh, reshard_after_forward=True, **mp_kw)
        if layout == "separate":
            fully_shard(
                model.norm,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                **mp_kw,
            )
            fully_shard(
                model.head,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                **mp_kw,
            )
        elif layout == "grouped":
            fully_shard(
                [model.norm, model.head],
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                **mp_kw,
            )
        else:
            fully_shard(
                [model.embed, model.norm, model.head],
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                **mp_kw,
            )
        fully_shard(model, mesh=mesh, **mp_kw)
        return model, ref_model

    def _check_grads(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        *,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> None:
        for (name, param), (_, ref_param) in zip(
            model.named_parameters(), ref_model.named_parameters()
        ):
            if not param.requires_grad:
                self.assertIsNone(param.grad, name)
                continue
            self.assertIsNotNone(param.grad, name)
            expected = ref_param.grad.detach().clone()
            dist.all_reduce(expected, op=dist.ReduceOp.AVG)
            self.assertEqual(
                param.grad.full_tensor(),
                expected,
                rtol=rtol,
                atol=atol,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )

    @skip_if_lt_x_gpu(4, allow_cpu=True)
    def test_partial_backward_parity(self):
        self.run_subtests(
            {
                "layout": ["separate", "grouped", "tied"],
                "outer_backward_follows": [True, False],
                "deferred": [False, True],
                "replicate": [False, True],
            },
            self._test_partial_backward_parity,
        )

    def _test_partial_backward_parity(
        self,
        layout: str,
        outer_backward_follows: bool,
        deferred: bool,
        replicate: bool,
    ):
        mesh = (
            init_device_mesh(
                device_type.type,
                (2, self.world_size // 2),
                mesh_dim_names=("rep", "shard"),
            )
            if replicate
            else init_device_mesh(device_type.type, (self.world_size,))
        )
        model, ref_model = self._init_models(
            mesh, layout, frozen=not outer_backward_follows
        )
        num_microbatches = 3
        for microbatch in range(num_microbatches):
            is_last = microbatch == num_microbatches - 1
            if deferred:
                model.set_requires_gradient_sync(is_last)
                model.set_reshard_after_backward(is_last)
                model.set_is_last_backward(is_last)
            elif replicate:
                model.set_requires_all_reduce(is_last)
            torch.manual_seed(10 * self.rank + microbatch)
            tokens = torch.randint(32, (16,), device=device_type.type)
            labels = torch.randint(32, (16,), device=device_type.type)
            hidden = model(tokens)
            rs_count = 0
            orig_rs = dist.reduce_scatter_single

            def _count_rs(*args, **kwargs):
                nonlocal rs_count
                rs_count += 1
                return orig_rs(*args, **kwargs)

            with mock.patch.object(dist, "reduce_scatter_single", _count_rs):
                loss, hidden_grad = _chunked_head_loss(model, hidden, labels)
            if outer_backward_follows:
                self.assertEqual(rs_count, 0)
                hidden.backward(hidden_grad)
            elif deferred and not is_last:
                self.assertEqual(rs_count, 0)
            else:
                self.assertEqual(rs_count, 1)
            ref_loss = nn.functional.cross_entropy(
                ref_model.head(ref_model(tokens)), labels, reduction="sum"
            )
            ref_loss.backward()
            self.assertEqual(loss, ref_loss)
        self._check_grads(model, ref_model)
        # Eval under no_grad uses set_manual_reshard + reshard() with <=1 AG.
        with torch.no_grad():
            tokens = torch.randint(32, (16,), device=device_type.type)
            labels = torch.randint(32, (16,), device=device_type.type)
            hidden = model(tokens)
            ag_count = 0
            orig_ag = dist.all_gather_single

            def _count_ag(*args, **kwargs):
                nonlocal ag_count
                ag_count += 1
                return orig_ag(*args, **kwargs)

            with mock.patch.object(dist, "all_gather_single", _count_ag):
                eval_loss, eval_grad = _chunked_head_loss(model, hidden, labels)
            self.assertIsNone(eval_grad)
            self.assertLessEqual(ag_count, 1)
            self.assertIsInstance(model.head.weight, DTensor)
            ref_eval_loss = nn.functional.cross_entropy(
                ref_model.head(ref_model(tokens)), labels, reduction="sum"
            )
            self.assertEqual(eval_loss, ref_eval_loss)

    @skip_if_lt_x_gpu(4, allow_cpu=True)
    def test_partial_backward_exception(self):
        mesh = init_device_mesh(device_type.type, (self.world_size,))
        model, ref_model = self._init_models(mesh, "grouped", frozen=False)
        tokens = torch.randint(32, (16,), device=device_type.type)
        labels = torch.randint(32, (16,), device=device_type.type)
        model.set_requires_gradient_sync(True)
        hidden = model(tokens)
        with (
            mock.patch.object(dist, "reduce_scatter_single") as reduce_scatter,
            self.assertRaisesRegex(RuntimeError, "chunk failure"),
        ):
            _chunked_head_loss(model, hidden, labels, fail_at_chunk=2)
        reduce_scatter.assert_not_called()
        head_group = model.head._get_fsdp_state()._fsdp_param_group
        self.assertFalse(head_group._manual_reshard)
        self.assertFalse(head_group._defer_gradient_reduction)
        self.assertIsNone(
            model.head._get_fsdp_state()._state_ctx.partial_backward_states
        )
        del hidden
        model.reset_iter_state()
        model.zero_grad(set_to_none=True)
        hidden = model(tokens)
        loss, hidden_grad = _chunked_head_loss(model, hidden, labels)
        hidden.backward(hidden_grad)
        ref_loss = nn.functional.cross_entropy(
            ref_model.head(ref_model(tokens)), labels, reduction="sum"
        )
        ref_loss.backward()
        self.assertEqual(loss, ref_loss)
        self._check_grads(model, ref_model)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_backward_mp_policy_and_sibling_grad_dtype(self):
        mesh = init_device_mesh(device_type.type, (self.world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        model, _ = self._init_models(mesh, "grouped", frozen=False, mp_policy=mp_policy)
        baseline, _ = self._init_models(
            mesh, "grouped", frozen=False, mp_policy=mp_policy
        )
        for microbatch in range(2):
            is_last = microbatch == 1
            for m in (model, baseline):
                m.set_requires_gradient_sync(is_last)
                m.set_reshard_after_backward(is_last)
                m.set_is_last_backward(is_last)
            torch.manual_seed(10 * self.rank + microbatch)
            tokens = torch.randint(32, (16,), device=device_type.type)
            labels = torch.randint(32, (16,), device=device_type.type)
            hidden = model(tokens)
            norm_grad_dtype_before = model.norm.weight.grad_dtype
            chunks = [c.detach().requires_grad_() for c in hidden.chunk(2)]
            label_chunks = labels.chunk(2)
            try:
                model.head.set_manual_reshard(True)
                model.head.set_defer_gradient_reduction(True)
                model.head.set_partial_backward(True)
                model.head.unshard()
                for idx, (chunk, lbl) in enumerate(zip(chunks, label_chunks)):
                    out = model.head(chunk)
                    if microbatch == 0 and idx == 0:
                        self.assertEqual(model.head.weight.grad_dtype, torch.float32)
                    self.assertEqual(
                        model.norm.weight.grad_dtype, norm_grad_dtype_before
                    )
                    nn.functional.cross_entropy(out, lbl, reduction="sum").backward()
                    self.assertEqual(model.head.weight.grad.dtype, torch.float32)
                    self.assertEqual(
                        model.norm.weight.grad_dtype, norm_grad_dtype_before
                    )
            finally:
                model.head.set_partial_backward(False)
                model.head.set_defer_gradient_reduction(False)
                model.head.set_manual_reshard(False)
            hidden.backward(torch.cat([c.grad for c in chunks]))
            b_hidden = baseline(tokens)
            nn.functional.cross_entropy(
                baseline.head(b_hidden), labels, reduction="sum"
            ).backward()
        for (name, p), (_, bp) in zip(
            model.named_parameters(), baseline.named_parameters()
        ):
            self.assertEqual(p.grad.dtype, torch.float32)
            self.assertEqual(
                p.grad.full_tensor(),
                bp.grad.full_tensor(),
                rtol=5e-2,
                atol=5e-2,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )
        # Non-deferred (sync=True): root forward sets norm.weight.grad_dtype=None;
        # set_defer_gradient_reduction(True) on head leaves norm's grad_dtype=None.
        model.zero_grad(set_to_none=True)
        model.set_requires_gradient_sync(True)
        model.set_reshard_after_backward(True)
        model.set_is_last_backward(True)
        hidden = model(tokens)
        self.assertIsNone(model.norm.weight.grad_dtype)
        try:
            model.head.set_manual_reshard(True)
            model.head.set_defer_gradient_reduction(True)
            model.head.set_partial_backward(True)
            model.head.unshard()
            c0 = hidden.detach().requires_grad_()
            model.head(c0).sum().backward()
            self.assertEqual(model.head.weight.grad.dtype, torch.float32)
            self.assertIsNone(model.norm.weight.grad_dtype)
        finally:
            model.head.set_partial_backward(False)
            model.head.set_defer_gradient_reduction(False)
            model.head.set_manual_reshard(False)
        hidden.backward(c0.grad)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_backward_skips_regather_when_reshard_after_forward(self):
        mesh = init_device_mesh(device_type.type, (self.world_size,))
        raf_configs: list[tuple[str, bool | int]] = [
            ("separate", True),
            ("grouped", True),
            ("tied", True),
        ]
        if self.world_size >= 4:
            raf_configs.append(("separate", 2))
            raf_configs.append(("grouped", 2))
        for layout, raf in raf_configs:
            model, ref_model = self._init_models(
                mesh, layout, frozen=False, reshard_after_forward=raf
            )
            head_group = model.head._get_fsdp_state()._fsdp_param_group
            pf_mesh_before = head_group.post_forward_mesh_info
            for microbatch in range(2):
                torch.manual_seed(10 * self.rank + microbatch)
                tokens = torch.randint(32, (16,), device=device_type.type)
                labels = torch.randint(32, (16,), device=device_type.type)
                hidden = model(tokens)
                all_gather_single = dist.all_gather_single
                chunk_all_gathers = 0

                def count_chunk_ag(*args, **kwargs):
                    nonlocal chunk_all_gathers
                    chunk_all_gathers += 1
                    return all_gather_single(*args, **kwargs)

                with mock.patch.object(dist, "all_gather_single", count_chunk_ag):
                    loss, hidden_grad = _chunked_head_loss(model, hidden, labels)
                # 1 AG to unshard head before chunk 0, 0 all-gathers across chunks 1..3.
                self.assertEqual(chunk_all_gathers, 1)
                self.assertNotIsInstance(model.head.weight, DTensor)
                self.assertIs(head_group.post_forward_mesh_info, pf_mesh_before)
                bwd_all_gathers = 0

                def count_all_gather(*args, **kwargs):
                    nonlocal bwd_all_gathers
                    bwd_all_gathers += 1
                    return all_gather_single(*args, **kwargs)

                with mock.patch.object(dist, "all_gather_single", count_all_gather):
                    hidden.backward(hidden_grad)
                self.assertEqual(bwd_all_gathers, 2 if layout == "separate" else 1)
                self.assertIsInstance(model.head.weight, DTensor)
                ref_loss = nn.functional.cross_entropy(
                    ref_model.head(ref_model(tokens)), labels, reduction="sum"
                )
                ref_loss.backward()
                self.assertEqual(loss, ref_loss)
            self._check_grads(model, ref_model)
            # Eval under RAF=True with set_manual_reshard also does exact AG count.
            if layout == "separate" and raf is True:
                eval_ags = 0

                def count_eval_ag(*args, **kwargs):
                    nonlocal eval_ags
                    eval_ags += 1
                    return all_gather_single(*args, **kwargs)

                with torch.no_grad():
                    ev_hidden = model(tokens)
                    with mock.patch.object(dist, "all_gather_single", count_eval_ag):
                        _chunked_head_loss(model, ev_hidden, labels)
                self.assertEqual(eval_ags, 1)
                self.assertIsInstance(model.head.weight, DTensor)

    @skip_if_lt_x_gpu(2, allow_cpu=True)
    def test_partial_backward_pp_manual_finalization_and_mtp(self):
        mesh = init_device_mesh(device_type.type, (self.world_size,))
        model, ref_model = self._init_models(mesh, "grouped", frozen=True)
        model.set_manual_backward_finalization(True)
        model.set_requires_gradient_sync(True)  # leftover True on mb 0
        model.set_reshard_after_backward(False)
        rs_count = 0
        orig_rs = dist.reduce_scatter_single

        def _count_rs(*args, **kwargs):
            nonlocal rs_count
            rs_count += 1
            return orig_rs(*args, **kwargs)

        with mock.patch.object(dist, "reduce_scatter_single", _count_rs):
            for microbatch in range(2):
                if microbatch > 0:
                    model.set_requires_gradient_sync(False)
                torch.manual_seed(10 * self.rank + microbatch)
                tokens = torch.randint(32, (16,), device=device_type.type)
                labels = torch.randint(32, (16,), device=device_type.type)
                hidden = model(tokens)
                loss, _ = _chunked_head_loss(model, hidden, labels, num_outputs=2)
                ref_h = ref_model(tokens)
                ref_loss = nn.functional.cross_entropy(
                    ref_model.head(ref_h), labels, reduction="sum"
                ) + 0.25 * nn.functional.cross_entropy(
                    ref_model.head(ref_h * 0.5), labels, reduction="sum"
                )
                ref_loss.backward()
                self.assertEqual(loss, ref_loss)
            self.assertEqual(rs_count, 0)
            model.set_requires_gradient_sync(True)
            model.set_reshard_after_backward(True)
            model.finalize_backward()
        self.assertEqual(rs_count, 1)
        self.assertIsInstance(model.head.weight, DTensor)
        self._check_grads(model, ref_model)


instantiate_parametrized_tests(TestFullyShardGradientAccumulation)
instantiate_parametrized_tests(TestFullyShardNDTraining)

if __name__ == "__main__":
    run_tests()
