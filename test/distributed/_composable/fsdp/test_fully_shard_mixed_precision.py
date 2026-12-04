# Owner(s): ["oncall: distributed"]

import contextlib
import copy
import dataclasses
import functools
import unittest
from typing import Any, NamedTuple
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard import _fsdp_collectives
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    _get_gradient_divide_factors,
    foreach_reduce_scatter_copy_in,
)
from torch.distributed.fsdp.experimental import reduce_scatter_input_fn_with_native_copy
from torch.distributed.pipelining._backward import (
    stage_backward_input,
    stage_backward_weight,
)
from torch.distributed.tensor import distribute_tensor, DTensor, Replicate, Shard
from torch.testing._internal.common_distributed import (
    requires_nccl_version,
    SaveForwardInputsModel,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_fsdp import (
    check_sharded_parity,
    DISTRIBUTED_BACKEND,
    FSDPTestContinuous,
    FSDPTestMultiThread,
    get_devtype,
    MLP,
    patch_reduce_scatter,
    reduce_scatter_with_assert,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    run_tests,
    skipIfRocmVersionLessThan,
    TEST_CUDA,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint


device_type = torch.device(get_devtype())


def record_copy_in_dtypes(grad_dtypes: list[tuple[torch.dtype, ...]]):
    def copy_in(grads, buffer, world_size):
        grad_dtypes.append(tuple(grad.dtype for grad in grads))
        foreach_reduce_scatter_copy_in(grads, buffer, world_size)

    return patch(
        "torch.distributed.fsdp._fully_shard._fsdp_collectives."
        "foreach_reduce_scatter_copy_in",
        copy_in,
    )


def add_all_gather_extension(param: nn.Parameter) -> None:
    # A plain all-gather through FSDP's extension hooks, attached to the shard
    def fsdp_pre_all_gather(
        local_tensor, mesh, outer_size, outer_stride, module, mp_policy
    ):
        return (local_tensor.to(mp_policy.param_dtype),), None

    @torch.no_grad()
    def fsdp_post_all_gather(
        local_tensor, all_gather_outputs, metadata, param_dtype, *, out=None
    ):
        (tensor,) = all_gather_outputs
        if out is None:
            return tensor, (tensor,)

    local_tensor = param._local_tensor
    local_tensor.fsdp_pre_all_gather = fsdp_pre_all_gather.__get__(local_tensor)
    local_tensor.fsdp_post_all_gather = fsdp_post_all_gather.__get__(local_tensor)


class TestMixedPrecisionPolicy(TestCase):
    def test_param_dtype_override_fn(self):
        default_param = nn.Parameter(torch.ones(1))
        override_param = nn.Parameter(torch.ones(1))

        def param_dtype_override_fn(param: nn.Parameter) -> torch.dtype | None:
            return torch.float32 if param is override_param else None

        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            param_dtype_override_fn=param_dtype_override_fn,
        )
        self.assertEqual(
            policy._resolve_for_param(default_param),
            MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
            ),
        )
        self.assertEqual(
            policy._resolve_for_param(override_param),
            MixedPrecisionPolicy(
                param_dtype=torch.float32, reduce_dtype=torch.bfloat16
            ),
        )

        def invalid_dtype_fn(_: nn.Parameter) -> Any:
            return "invalid"

        invalid_policy = MixedPrecisionPolicy(param_dtype_override_fn=invalid_dtype_fn)
        with self.assertRaisesRegex(ValueError, "must return a torch.dtype or None"):
            invalid_policy._resolve_for_param(default_param)

    def test_param_dtype_override_fn_is_keyword_only(self):
        self.assertEqual(
            MixedPrecisionPolicy.__match_args__,
            ("param_dtype", "reduce_dtype", "output_dtype", "cast_forward_inputs"),
        )


class KDAStyleTransformer(Transformer):
    def __init__(self):
        args = ModelArgs(
            n_layers=1,
            vocab_size=16,
            dim=16,
            n_heads=4,
            dropout_p=0.0,
            weight_tying=False,
        )
        super().__init__(args)
        for layer in self.layers:
            layer.attention_norm = nn.RMSNorm(args.dim)
            layer.ffn_norm = nn.RMSNorm(args.dim)
        self.norm = nn.RMSNorm(args.dim)
        self.A_log = nn.Parameter(torch.zeros(args.n_heads))
        self.dt_bias = nn.Parameter(torch.zeros(args.n_heads, args.dim // args.n_heads))
        self.output_norm = nn.RMSNorm(args.dim // args.n_heads)
        self.forward_dtypes: dict[str, torch.dtype] | None = None
        self.forward_input_dtype: torch.dtype | None = None

    def forward(self, tokens: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        self.forward_dtypes = {
            name: param.dtype for name, param in self.named_parameters()
        }
        self.forward_input_dtype = residual.dtype
        output = (super().forward(tokens).to(torch.bfloat16) + residual).unflatten(
            -1, self.dt_bias.shape
        )
        decay = torch.sigmoid(self.dt_bias - self.A_log.exp().unsqueeze(1))
        return (self.output_norm(output) * decay).flatten(-2).clone()


class TestFullyShardMixedPrecisionTraining(FSDPTestContinuous):
    world_size = min(4, torch.get_device_module(device_type).device_count())

    def _init_models_and_optims(
        self,
        reshard_after_forward: bool | int,
        param_dtype: torch.dtype | None,
        reduce_dtype: torch.dtype | None,
        use_shard_placement_fn,
    ):
        torch.manual_seed(42)
        model = nn.Sequential(*[MLP(16, torch.device("cpu")) for _ in range(3)])
        ref_model = copy.deepcopy(model).to(device_type)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)

        def _shard_placement_fn(param: nn.Parameter) -> Shard | None:
            largest_dim = -1
            largest_dim_size = -1
            for dim, dim_size in enumerate(param.shape):
                if dim_size > largest_dim_size:
                    largest_dim = dim
                    largest_dim_size = dim_size
            if not (largest_dim >= 0):
                raise AssertionError(
                    f"Expected largest_dim >= 0, got {largest_dim} for {param.shape}"
                )
            return Shard(largest_dim)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        shard_placement_fn = _shard_placement_fn if use_shard_placement_fn else None
        fully_shard_fn = functools.partial(
            fully_shard,
            reshard_after_forward=reshard_after_forward,
            mp_policy=mp_policy,
            shard_placement_fn=shard_placement_fn,
        )
        for mlp in model:
            fully_shard_fn(mlp)
        fully_shard_fn(model)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=True)
        return ref_model, ref_optim, model, optim

    def _get_use_shard_placement_fn_vals_for_bf16_reduce(self):
        use_shard_placement_fn_vals = [False]
        if self.world_size == 2:
            # For world size >2, gradient elements get reduced in different
            # orders for the baseline vs. dim-1 sharding, leading to numeric
            # differences for bf16 reduction, so only test world size 2.
            use_shard_placement_fn_vals.append(True)
        return use_shard_placement_fn_vals

    @skipIfRocmVersionLessThan((7, 0))
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(DISTRIBUTED_BACKEND != "nccl", "Requires NCCL backend")
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_compute_dtype(self):
        use_shard_placement_fn_vals = (
            self._get_use_shard_placement_fn_vals_for_bf16_reduce()
        )
        self.run_subtests(
            {
                "param_dtype": [torch.bfloat16, torch.float16],
                "reshard_after_forward": [False, True, 2],
                "use_shard_placement_fn": use_shard_placement_fn_vals,
            },
            self._test_compute_dtype,
        )

    def _test_compute_dtype(
        self,
        param_dtype: torch.dtype,
        reshard_after_forward: bool | int,
        use_shard_placement_fn: bool,
    ):
        ref_model, ref_optim, model, optim = self._init_models_and_optims(
            reshard_after_forward,
            param_dtype=param_dtype,
            reduce_dtype=None,
            use_shard_placement_fn=use_shard_placement_fn,
        )
        ref_model_bf16 = copy.deepcopy(ref_model).to(param_dtype)
        orig_dtype = next(ref_model.parameters()).dtype
        for param in ref_model_bf16.parameters():
            param.grad_dtype = orig_dtype
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, orig_dtype)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        predivide_factor, postdivide_factor, _, _ = _get_gradient_divide_factors(
            self.process_group, all_reduce_group=None, reduce_dtype=orig_dtype
        )

        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn((4, 16), device=device_type.type, dtype=param_dtype)
        copy_in_dtypes = []
        for iter_idx in range(10):
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            fsdp_loss = model(inp).sum()
            with (
                patch_reduce_scatter(reduce_scatter),
                record_copy_in_dtypes(copy_in_dtypes),
            ):
                fsdp_loss.backward()
            optim.step()

            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            ref_loss = ref_model_bf16(inp.to(param_dtype)).sum()
            ref_loss.backward()
            for param in ref_model_bf16.parameters():
                # Use reduce-scatter -> all-gather as all-reduce because for
                # world size >=4, NCCL all-reduce shows numeric differences
                # compared with NCCL reduce-scatter
                if predivide_factor is not None and predivide_factor > 1:
                    param.grad.div_(predivide_factor)
                elif predivide_factor is None:
                    param.grad.div_(self.world_size)
                output = torch.zeros_like(torch.chunk(param.grad, self.world_size)[0])
                dist.reduce_scatter_single(output, param.grad)
                dist.all_gather_single(param.grad, output)
                if postdivide_factor is not None and postdivide_factor > 1:
                    param.grad.div_(postdivide_factor)
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_fp32.grad = param_bf16.grad.to(param_fp32.dtype)
                param_bf16.grad = None
            ref_optim.step()  # fp32 optimizer step
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_bf16.detach().copy_(param_fp32)

            self.assertEqual(fsdp_loss, ref_loss)
            check_sharded_parity(self, ref_model, model)
        # The fp32 upcast of fresh gradients is deferred to the copy-in
        copied_dtypes = {dtype for dtypes in copy_in_dtypes for dtype in dtypes}
        self.assertEqual(copied_dtypes, {param_dtype})

    @skipIfRocmVersionLessThan((7, 0))
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(DISTRIBUTED_BACKEND != "nccl", "Requires NCCL backend")
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_reduce_dtype(self):
        self.run_subtests(
            {
                "reshard_after_forward": [False, True, 2],
                "use_shard_placement_fn": [False, True],
                "native_copy": [False, True],
            },
            self._test_reduce_dtype_fp32_reduce,
        )
        use_shard_placement_fn_vals = (
            self._get_use_shard_placement_fn_vals_for_bf16_reduce()
        )
        self.run_subtests(
            {
                "reshard_after_forward": [False, True, 2],
                "use_shard_placement_fn": use_shard_placement_fn_vals,
            },
            self._test_reduce_dtype_bf16_reduce,
        )

    def _test_reduce_dtype_fp32_reduce(
        self,
        reshard_after_forward: bool | int,
        use_shard_placement_fn: bool,
        native_copy: bool,
    ):
        param_dtype, reduce_dtype = torch.bfloat16, torch.float32
        ref_model, ref_optim, model, optim = self._init_models_and_optims(
            reshard_after_forward,
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            use_shard_placement_fn=use_shard_placement_fn,
        )
        if native_copy:
            # Fresh bf16 gradients are widened into the fp32 buffer by the copy-in
            model.set_reduce_scatter_input_fn(reduce_scatter_input_fn_with_native_copy)
        ref_model_bf16 = copy.deepcopy(ref_model).to(param_dtype)
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, reduce_dtype)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn((4, 16), device=device_type.type, dtype=param_dtype)
        for iter_idx in range(10):
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            fsdp_loss = model(inp).sum()
            with patch_reduce_scatter(reduce_scatter):
                fsdp_loss.backward()
            optim.step()

            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            ref_loss = ref_model_bf16(inp.to(param_dtype)).sum()
            ref_loss.backward()
            for param in ref_model_bf16.parameters():
                param.grad.data = param.grad.to(torch.float32)
                dist.all_reduce(param.grad)  # fp32 reduction
                param.grad.div_(self.world_size)
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_fp32.grad = param_bf16.grad
                param_bf16.grad = None
            ref_optim.step()  # fp32 optimizer step
            for param_fp32, param_bf16 in zip(
                ref_model.parameters(), ref_model_bf16.parameters()
            ):
                param_bf16.detach().copy_(param_fp32)

            self.assertEqual(fsdp_loss, ref_loss)
            check_sharded_parity(self, ref_model, model)

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(DISTRIBUTED_BACKEND != "nccl", "Requires NCCL backend")
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_per_param_mixed_precision(self):
        torch.manual_seed(42)
        model = KDAStyleTransformer().to(device_type)
        ref_model = copy.deepcopy(model)
        ref_compute_model = copy.deepcopy(model)
        reduce_dtype = torch.float32

        fp32_params = {model.A_log, model.dt_bias}
        fp32_params.update(
            module.weight
            for module in model.modules()
            if isinstance(module, nn.RMSNorm)
        )
        expected_dtypes = {
            name: torch.float32 if param in fp32_params else torch.bfloat16
            for name, param in model.named_parameters()
        }
        for module in ref_compute_model.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                module.to(torch.bfloat16)
        for param in ref_compute_model.parameters():
            param.grad_dtype = reduce_dtype

        def param_dtype_override_fn(param: nn.Parameter) -> torch.dtype | None:
            return torch.float32 if param in fp32_params else None

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=reduce_dtype,
            cast_forward_inputs=True,
            param_dtype_override_fn=param_dtype_override_fn,
        )
        fully_shard(model, mp_policy=mp_policy)
        optim = torch.optim.SGD(model.parameters(), lr=1e-2)
        ref_optim = torch.optim.SGD(ref_model.parameters(), lr=1e-2)

        reduce_dtypes: list[torch.dtype] = []
        orig_reduce_scatter = dist.reduce_scatter_single

        def record_dtype(output: torch.Tensor):
            reduce_dtypes.append(output.dtype)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, record_dtype
        )
        tokens = (torch.arange(16, device=device_type) + self.rank).remainder(16)
        tokens = tokens.view(2, 8)
        residual = torch.randn(2, 8, 16, device=device_type)
        ref_residual = residual.to(torch.bfloat16)

        output = model(tokens, residual)
        self.assertEqual(model.forward_input_dtype, torch.bfloat16)
        self.assertEqual(model.forward_dtypes, expected_dtypes)
        with patch_reduce_scatter(reduce_scatter):
            output.sum().backward()

        ref_output = ref_compute_model(tokens, ref_residual)
        self.assertEqual(output, ref_output)
        ref_output.sum().backward()
        predivide, postdivide, _, _ = _get_gradient_divide_factors(
            self.process_group, all_reduce_group=None, reduce_dtype=reduce_dtype
        )
        for ref_param, compute_param in zip(
            ref_model.parameters(), ref_compute_model.parameters(), strict=True
        ):
            self.assertIsNotNone(compute_param.grad)
            grad = compute_param.grad
            if predivide is not None and predivide > 1:
                grad.div_(predivide)
            elif predivide is None:
                grad.div_(self.world_size)
            reduced_grad = torch.empty_like(torch.chunk(grad, self.world_size)[0])
            dist.reduce_scatter_single(reduced_grad, grad)
            dist.all_gather_single(grad, reduced_grad)
            if postdivide is not None and postdivide > 1:
                grad.div_(postdivide)
            ref_param.grad = grad.float()

        self.assertEqual(reduce_dtypes, [reduce_dtype])
        optim.step()
        ref_optim.step()
        check_sharded_parity(self, ref_model, model)

    @skipIfRocmVersionLessThan((7, 0))
    @skip_if_lt_x_gpu(2)
    def test_reduce_dtype_after_frozen_first_forward(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
                self.non_float = nn.Parameter(
                    torch.ones(16, dtype=torch.int64), requires_grad=False
                )

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                return self.layers(inp)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        model = Model().to(device_type)
        fully_shard(model, mp_policy=mp_policy)
        model.requires_grad_(False)

        inp = torch.randn((4, 16), device=device_type.type)
        with torch.no_grad():
            model(inp)

        fsdp_param_group = fully_shard.state(model)._fsdp_param_group
        if fsdp_param_group is None:
            raise AssertionError("Expected root FSDP parameter group")
        self.assertEqual(fsdp_param_group._reduce_dtype, torch.float32)

        model.layers.requires_grad_(True)
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, torch.float32)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        copy_in_dtypes = []
        with (
            patch_reduce_scatter(reduce_scatter),
            record_copy_in_dtypes(copy_in_dtypes),
        ):
            model(inp).sum().backward()
        # Parameters unfrozen after lazy init also defer their upcast
        self.assertEqual(copy_in_dtypes, [(torch.bfloat16,) * 4])
        for param in model.parameters():
            if param.grad is not None:
                self.assertEqual(param.grad.dtype, torch.float32)

    def _test_reduce_dtype_bf16_reduce(
        self, reshard_after_forward: bool | int, use_shard_placement_fn: bool
    ):
        param_dtype, reduce_dtype = torch.float32, torch.bfloat16
        ref_model, ref_optim, model, optim = self._init_models_and_optims(
            reshard_after_forward,
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            use_shard_placement_fn=use_shard_placement_fn,
        )
        group = dist.distributed_c10d._get_default_group()
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, reduce_dtype)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        torch.manual_seed(42 + self.rank + 1)
        inp = torch.randn((4, 16), device=device_type.type, dtype=param_dtype)
        for iter_idx in range(10):
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            fsdp_loss = model(inp).sum()
            with patch_reduce_scatter(reduce_scatter):
                fsdp_loss.backward()
            optim.step()

            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            ref_loss = ref_model(inp).sum()
            ref_loss.backward()
            for param in ref_model.parameters():
                param_grad = param.grad.to(reduce_dtype)
                # Use reduce-scatter -> all-gather to implement all-reduce
                # since for world size >2, bf16 all-reduce and reduce-scatter
                # have numeric differences
                sharded_grad = funcol.reduce_scatter_single(
                    param_grad, scatter_dim=0, reduceOp="avg", group=group
                )  # bf16 reduction
                param.grad = funcol.all_gather_single(
                    sharded_grad, gather_dim=0, group=group
                ).to(param.dtype)  # upcast to fp32
            ref_optim.step()  # fp32 optimizer step

            self.assertEqual(fsdp_loss, ref_loss)
            check_sharded_parity(self, ref_model, model)

    @skip_if_lt_x_gpu(2)
    def test_grad_acc_with_reduce_dtype(self):
        """
        Tests that gradient accumulation without reduce-scatter when using
        bf16 compute and fp32 reduction accumulates the unsharded gradients in
        fp32, with either the default or an explicit reduction dtype.
        """
        self.run_subtests(
            {
                "reshard_after_forward": [True, False],
                "reduce_dtype": [None, torch.float32],
            },
            self._test_grad_acc_with_reduce_dtype,
        )

    def _test_grad_acc_with_reduce_dtype(
        self, reshard_after_forward: bool, reduce_dtype: torch.dtype | None
    ):
        torch.manual_seed(42)
        param_dtype = torch.bfloat16
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        model = nn.Sequential(*[MLP(16, torch.device("cpu")) for _ in range(3)])
        # To emulate the mixed precision implementation where forward/backward
        # compute use bf16 and optimizer uses fp32, we maintain both an fp32
        # and a bf16 copy of the reference model
        ref_model = copy.deepcopy(model).to(device_type)
        ref_model_compute = copy.deepcopy(ref_model).to(param_dtype)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        for mlp in model:
            fully_shard(
                mlp, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy
            )
        fully_shard(
            model, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy
        )
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, torch.float32)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        torch.manual_seed(42 + self.rank + 1)
        device = device_type
        # Train on the same input to avoid loss explosion
        num_microbatches = 4
        inp = torch.randn((2 * num_microbatches, 16), device=device, dtype=param_dtype)
        for iter_idx in range(10):
            microbatch_inps = torch.chunk(inp, 4)
            for microbatch_idx in range(num_microbatches):
                is_last_microbatch = microbatch_idx == num_microbatches - 1
                model.set_requires_gradient_sync(is_last_microbatch)
                model.set_reshard_after_backward(
                    is_last_microbatch or reshard_after_forward
                )
                losses: list[torch.Tensor] = []
                for _model in (ref_model_compute, model):
                    losses.append(
                        _model(microbatch_inps[microbatch_idx].detach()).sum()
                    )
                    self.assertEqual(losses[-1].dtype, param_dtype)
                    with patch_reduce_scatter(reduce_scatter):
                        losses[-1].backward()
                self.assertEqual(losses[0], losses[1])
                # Manually accumulate gradients into the base reference model
                # from the compute reference model in fp32
                for ref_param, ref_param_compute in zip(
                    ref_model.parameters(), ref_model_compute.parameters()
                ):
                    self.assertTrue(ref_param_compute.grad is not None)
                    self.assertEqual(ref_param.dtype, torch.float32)
                    if ref_param.grad is not None:
                        ref_param.grad += ref_param_compute.grad
                    else:
                        ref_param.grad = ref_param_compute.grad.to(ref_param.dtype)
                    ref_param_compute.grad = None
                # Manually reduce gradients for the reference model on the last
                # microbatch to implement data parallelism
                if is_last_microbatch:
                    for ref_param in ref_model.parameters():
                        self.assertTrue(ref_param.grad is not None)
                        dist.all_reduce(ref_param.grad)
                        ref_param.grad /= self.world_size
            check_sharded_parity(self, ref_model, model)
            ref_optim.step()
            optim.step()
            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            # Manually copy parameters from the base reference model to the
            # compute reference model to run the optimizer step for the latter
            for ref_param, ref_param_compute in zip(
                ref_model.parameters(), ref_model_compute.parameters()
            ):
                ref_param_compute.detach().copy_(ref_param)

    def _reduce_1d_partial_grads(
        self, module: nn.Module, group: dist.ProcessGroup | None = None
    ) -> None:
        # The reference model is replicated and sees the full global batch, so
        # its gradients are already the global sum. Dividing by world_size
        # simulates the average that FSDP's all-reduce produces.
        group = group or dist.distributed_c10d._get_default_group()
        for param in module.parameters():
            if param.grad is not None:
                param.grad.div_(group.size())

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_deferred_upcast_keeps_fp32_grad(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, device=device_type))
                # Not representable in bf16
                scale = torch.full((8,), 1 + 2**-10, device=device_type)
                self.register_buffer("scale", scale)

            def forward(self):
                # The fp32 buffer makes the bf16 weight's gradient fp32
                return (self.weight * self.scale).sum()

        model = Model()
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        model().backward()
        self.assertEqual(model.weight.grad.full_tensor(), model.scale)

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_accumulation_skips_upcast(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, device=device_type))

            def forward(self, inp):
                return (self.weight * inp).sum()

        model = Model()
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        model.unshard()
        unsharded_weight = model.weight
        model.reshard()
        grad_dtypes = []
        unsharded_weight.register_hook(lambda grad: grad_dtypes.append(grad.dtype))
        # 256 + 1 is 256 in bf16
        for value, sync in ((256.0, False), (1.0, False), (-256.0, True)):
            model.set_requires_gradient_sync(sync)
            inp = torch.full((8,), value, device=device_type)
            model(inp).backward()
            self.assertEqual(unsharded_weight.grad_dtype, torch.float32)
        # Only the gradient that starts accumulation is cast; AccumulateGrad
        # adds the later ones to it in place
        self.assertEqual(grad_dtypes, [torch.float32, torch.bfloat16, torch.bfloat16])
        self.assertEqual(model.weight.grad.full_tensor(), torch.ones_like(inp))

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_upcasts_before_tp_all_reduce(self):
        mesh = init_device_mesh(
            device_type.type, (self.world_size // 2, 2), mesh_dim_names=("dp", "tp")
        )
        tp_mesh = mesh["tp"]

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.ones(8, device=device_type)
                self.weight = nn.Parameter(
                    distribute_tensor(weight, tp_mesh, [Replicate()])
                )

            def forward(self, inp):
                return (self.weight * inp).sum()

        model = Model()
        fully_shard(
            model,
            mesh=mesh["dp"],
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            ),
        )
        # The weight's gradient is Partial over TP, and 256 + 1 is 256 in bf16
        value = 256.0 if tp_mesh.get_local_rank() == 0 else 1.0
        local_inp = torch.full((1, 8), value, device=device_type, dtype=torch.bfloat16)
        model(DTensor.from_local(local_inp, tp_mesh, [Shard(0)])).backward()
        self.assertEqual(
            model.weight.grad.full_tensor(), torch.full((8,), 257.0, device=device_type)
        )

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_restored_after_deferred_upcast(self):
        model = nn.Linear(8, 8, bias=False, device=device_type)
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        inp = torch.ones(2, 8, device=device_type)
        # The output hooks run after pre-forward defers the upcast
        out = model(inp)
        out.register_hook(lambda grad: model.set_requires_gradient_sync(False))
        out.sum().backward()
        model.unshard()
        self.assertEqual(model.weight.grad.dtype, torch.float32)
        self.assertEqual(model.weight.grad_dtype, torch.float32)
        model.reshard()

        def abort_backward(grad: torch.Tensor):
            raise RuntimeError("abort backward")

        model.set_requires_gradient_sync(True)
        out = model(inp)
        out.register_hook(abort_backward)
        with self.assertRaisesRegex(RuntimeError, "abort backward"):
            out.sum().backward()
        model.reset_iter_state()
        model.unshard()
        self.assertEqual(model.weight.grad_dtype, torch.float32)

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_chosen_in_forward(self):
        model = nn.Linear(8, 8, bias=False, device=device_type)
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        model.unshard()
        weight = model.weight
        model.reshard()
        fwd_dtypes, bwd_dtypes = [], []
        model.register_forward_hook(lambda *_: fwd_dtypes.append(weight.grad_dtype))
        weight.register_hook(lambda _: bwd_dtypes.append(weight.grad_dtype))
        inp = torch.ones(2, 8, device=device_type)
        # The backward keeps its forward's choice even if gradient sync changes
        # in between, so a compiled backward can use the forward's grad_dtype
        for forward_sync, backward_sync in ((True, True), (False, True), (True, False)):
            model.set_requires_gradient_sync(forward_sync)
            out = model(inp)
            model.set_requires_gradient_sync(backward_sync)
            out.sum().backward()
        expected = [None, torch.float32, None]
        self.assertEqual(fwd_dtypes, expected)
        self.assertEqual(bwd_dtypes, expected)
        # Outside a forward and its backward, autograd upcasts
        self.assertEqual(weight.grad_dtype, torch.float32)
        self.assertEqual(weight.grad.dtype, torch.float32)

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_outside_forward_and_backward(self):
        model = nn.Linear(8, 8, bias=False, device=device_type)
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        with torch.no_grad():
            model(torch.ones(1, 8, device=device_type))
        # Gradients computed from the unsharded weight without its module's
        # forward get autograd's upcast, so they accumulate in fp32
        model.unshard()
        weight = model.weight
        self.assertEqual(weight.grad_dtype, torch.float32)
        # 256 + 1 is 256 in bf16
        for value in (256.0, 1.0):
            inp = torch.full((1, 8), value, device=device_type, dtype=torch.bfloat16)
            (inp @ weight.t()).sum().backward()
        self.assertEqual(weight.grad, torch.full((8, 8), 257.0, device=device_type))
        model.reshard()

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_zero_bubble_weight_passes(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(8, 8, bias=False)

            def forward(self, x):
                return x + self.lin(x)

        torch.manual_seed(42)
        model = nn.Sequential(Block(), Block()).to(device_type)
        ref_model = copy.deepcopy(model).bfloat16()
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
        for block in model:
            fully_shard(block, mp_policy=mp_policy, reshard_after_forward=False)
        fully_shard(model, mp_policy=mp_policy, reshard_after_forward=False)
        model.set_manual_backward_finalization(True)
        # Microbatches of very different magnitudes only sum exactly in fp32
        inps = [
            (torch.randn(4, 8, device=device_type) * 10.0**i).requires_grad_()
            for i in range(4)
        ]
        outs = [model(inp) for inp in inps]
        # As on a zero-bubble schedule's last stage: the input passes run FSDP's
        # hooks, then the weight passes deposit gradients outside them
        model.set_requires_gradient_sync(False)
        model.set_reshard_after_backward(False)
        losses = [out.float().pow(2).sum() for out in outs]
        param_groups = [
            stage_backward_input([loss], None, [inp], model.parameters())[1]
            for loss, inp in zip(losses, inps)
        ]
        for groups in param_groups:
            stage_backward_weight(model.parameters(), groups)
            self.assertEqual(model[0].lin.weight.grad.dtype, torch.float32)
        ref_grad = torch.zeros(8, 8, device=device_type)
        for inp in inps:
            ref_model.zero_grad()
            ref_model(inp.detach().bfloat16()).float().pow(2).sum().backward()
            ref_grad += ref_model[0].lin.weight.grad
        self.assertEqual(model[0].lin.weight.grad, ref_grad)
        model.set_requires_gradient_sync(True)
        model.set_reshard_after_backward(True)
        model.finalize_backward()

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_fixed_for_all_gather_extensions(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, device=device_type))

            def forward(self, inp):
                return (self.weight * inp).sum()

        model = Model()
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        add_all_gather_extension(model.weight)
        model.unshard()
        weight = model.weight
        model.reshard()
        fwd_dtypes, grad_dtypes = [], []
        model.register_forward_hook(lambda *_: fwd_dtypes.append(weight.grad_dtype))
        weight.register_hook(lambda grad: grad_dtypes.append(grad.dtype))
        # 256 + 1 is 256 in bf16
        for value, sync in ((256.0, False), (1.0, False), (-256.0, True)):
            model.set_requires_gradient_sync(sync)
            model(torch.full((8,), value, device=device_type)).backward()
        # Not deferred, so autograd upcasts every gradient
        self.assertEqual(fwd_dtypes, [torch.float32] * 3)
        self.assertEqual(grad_dtypes, [torch.float32] * 3)
        grad = model.weight.grad.full_tensor()
        self.assertEqual(grad, torch.ones(8, device=device_type))

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_seen_by_all_gather_extension_compute(self):
        seen = []

        class GradDtypeMul(torch.autograd.Function):
            # Picks its weight gradient's dtype in forward, like torchtitan's
            # MXFP8 linear
            @staticmethod
            def forward(ctx, inp, weight):
                ctx.save_for_backward(inp)
                ctx.grad_dtype = weight.grad_dtype or weight.dtype
                seen.append(weight.grad_dtype)
                return (weight * inp).sum()

            @staticmethod
            def backward(ctx, grad_out):
                (inp,) = ctx.saved_tensors
                return None, (grad_out.float() * inp.float()).to(ctx.grad_dtype)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, device=device_type))

            def forward(self, inp):
                return GradDtypeMul.apply(inp, self.weight)

        model = Model()
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))
        add_all_gather_extension(model.weight)
        # (1 + 2^-7)^2 is not representable in bf16
        value = 1 + 2**-7
        inp = torch.full((8,), value, device=device_type)
        out = model(inp)
        out.backward(torch.full_like(out, value))
        self.assertEqual(seen, [torch.float32])
        grad = model.weight.grad.full_tensor()
        self.assertEqual(grad, inp.square(), atol=0, rtol=0)

    @skip_if_lt_x_gpu(2)
    def test_grad_pending_all_reduce_buffer(self):
        device = device_type.type

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.params = nn.ParameterList(
                    [
                        nn.Parameter(
                            torch.ones(
                                2 * i + 3, 8, device=device, dtype=torch.bfloat16
                            )
                        )
                        for i in range(4)
                    ]
                )

            def forward(self, inp, active):
                return sum((self.params[i] * inp).sum() * (i + 1) for i in active)

        model = Model()
        ref_model = copy.deepcopy(model)
        for param in (*model.params, *ref_model.params):
            param.grad_dtype = None
        mesh = init_device_mesh(
            device, (2, self.world_size // 2), mesh_dim_names=("replicate", "shard")
        )
        fully_shard(model, mesh=mesh, reshard_after_forward=False)
        group = model._get_fsdp_state()._fsdp_param_groups[0]
        # Reuse a layout, insert a parameter before the pending entries, omit
        # fresh gradients for a pending parameter, then change dtype and layout.
        # The last step has only bf16 gradients, so the pending fp32 reduction
        # must keep the reduce dtype at fp32 to preserve the 2**-10 offsets.
        active_sets = ((1,), (1,), (0, 1), (1,), (0, 1), (2,), (3,))
        expected_grads = {}
        for step, active in enumerate(active_sets):
            fp32_step = step in (4, 5)
            inp_dtype = torch.float32 if fp32_step else torch.bfloat16
            inp = torch.arange(8, device=device, dtype=inp_dtype) / 32
            inp += self.rank / 32 + step / 16 + fp32_step * 2**-10
            ref_model.zero_grad(set_to_none=True)
            ref_model(inp, active).backward()
            for i in active:
                grad = ref_model.params[i].grad.float()
                expected_grads[i] = (
                    expected_grads[i] + grad if i in expected_grads else grad
                )

            sync = step == len(active_sets) - 1
            model.set_requires_all_reduce(sync)
            previous_output = group._partial_reduce_output
            model(inp, active).backward()
            output = group._partial_reduce_output
            if sync:
                self.assertIsNone(output)
                self.assertEqual(
                    len(group._partial_reduce_output_layout), len(model.params)
                )
                continue
            self.assertIsNotNone(output)
            self.assertEqual(output.dtype, inp_dtype)
            if step in (1, 3):
                self.assertIs(output, previous_output)
            else:
                self.assertIsNot(output, previous_output)
            for param in model.params:
                self.assertIsNone(param.grad)
            if step == len(active_sets) - 2:
                # zero_grad clears the unsharded gradients but not the partial
                model.set_requires_gradient_sync(False)
                model(inp, active).backward()
                model.unshard()
                model.zero_grad()
                model.reshard()
                model.set_requires_gradient_sync(True)
                self.assertIs(group._partial_reduce_output, output)

        for i, param in enumerate(model.params):
            expected = expected_grads[i]
            dist.all_reduce(expected)
            expected /= self.world_size
            self.assertEqual(param.grad.dtype, torch.float32)
            self.assertEqual(param.grad.full_tensor(), expected)

        # Reset discards the sharded and unsharded gradients, and the group's
        # pending buffer and cached layout
        model.set_requires_all_reduce(False)
        inp = torch.ones(8, device=device, dtype=torch.bfloat16)
        model(inp, (2,)).backward()
        self.assertIsNotNone(group._partial_reduce_output)
        model.set_requires_gradient_sync(False)
        model(inp, (3,)).backward()
        model.reset_iter_state()
        self.assertIsNone(group._partial_reduce_output)
        self.assertEqual(group._partial_reduce_output_layout, {})
        model.set_requires_gradient_sync(True)
        model(inp, (3,)).backward()
        for param in model.params[:3]:
            self.assertIsNone(param.grad)
        self.assertEqual(
            model.params[3].grad.full_tensor(),
            torch.full_like(ref_model.params[3], 4, dtype=model.params[3].grad.dtype),
        )

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_unused_last_microbatch(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(8, 8, bias=False)
                self.second = nn.Linear(8, 8, bias=False)

            def forward(self, inp, use_second):
                out = self.first(inp)
                if use_second:
                    out = out + self.second(inp)
                return out

        model = Model().to(device_type)
        for param in model.parameters():
            param.grad_dtype = torch.bfloat16
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        for module in (model.first, model.second, model):
            fully_shard(module, mp_policy=mp_policy)
        inp = torch.arange(16, device=device_type, dtype=torch.bfloat16).reshape(2, 8)
        inp = inp / 16 + self.rank / 8
        model.set_requires_gradient_sync(False)
        model(inp, True).sum().backward()
        for param in model.parameters():
            self.assertIsNone(param.grad)
            self.assertEqual(param.grad_dtype, torch.bfloat16)
        for module in (model.first, model.second):
            module.unshard()
            self.assertEqual(module.weight.grad.dtype, torch.float32)
            module.reshard()

        model.set_requires_gradient_sync(True)
        model(inp * 2, False).sum().backward()
        expected_grad = inp.float().sum(dim=0).expand(8, -1).clone()
        dist.all_reduce(expected_grad, op=dist.ReduceOp.AVG)
        for param, factor in zip(model.parameters(), (3, 1)):
            self.assertIsInstance(param.grad, DTensor)
            self.assertEqual(param.grad_dtype, torch.bfloat16)
            self.assertEqual(param.grad.dtype, torch.bfloat16)
            self.assertEqual(param.grad.placements, param.placements)
            expected_local_grad = (expected_grad * factor).chunk(self.world_size)[
                self.rank
            ]
            self.assertEqual(
                param.grad.to_local(),
                expected_local_grad.to(torch.bfloat16),
            )

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_zero_grad_after_forward(self):
        model = nn.Linear(8, 8, device=device_type, dtype=torch.bfloat16)
        for param in model.parameters():
            param.grad_dtype = torch.float32
        fully_shard(model, mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.float32))
        model.set_requires_gradient_sync(False)
        inp = torch.arange(16, device=device_type, dtype=torch.bfloat16).reshape(2, 8)
        inp = inp / 16 + self.rank / 8
        for _ in range(2):
            model(inp).sum().backward()

        loss = model(inp).sum()
        model.unshard()
        model.zero_grad()
        loss.backward()
        expected_grads = (
            inp.float().sum(dim=0).expand(8, -1),
            torch.full((8,), 2.0, device=device_type),
        )
        for param in model.parameters():
            self.assertIsNone(param.grad)
        model.unshard()
        for param, expected_grad in zip(model.parameters(), expected_grads):
            self.assertEqual(param.grad.dtype, torch.float32)
            self.assertEqual(param.grad, expected_grad)
        model.reshard()

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_unused_parameters(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(1, 3)
                self.second = nn.Linear(1, 3)

            def forward(self, inp, use_first):
                return self.first(inp) if use_first else self.second(inp)

        model = Model().to(device_type, torch.bfloat16)
        for linear in (model.first, model.second):
            linear.weight.grad_dtype = torch.float32
        fully_shard(model)
        model.set_reduce_scatter_unused_params(True)
        # Only rank 0 uses the first module, so every rank reduces both
        # computed and zero gradients
        inp = torch.full(
            (1, 1), self.rank + 1, device=device_type, dtype=torch.bfloat16
        )
        copy_in_dtypes = []
        with (
            patch.object(
                dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
            ) as reduce_scatter,
            record_copy_in_dtypes(copy_in_dtypes),
        ):
            model(inp, use_first=self.rank == 0).sum().backward()
        # The weights defer their fp32 upcast to the reduce-scatter copy-in
        rs_input = reduce_scatter.call_args.kwargs["input"]
        self.assertEqual(rs_input.dtype, torch.float32)
        self.assertEqual(copy_in_dtypes, [(torch.bfloat16,) * 4])
        second_sum = self.world_size * (self.world_size + 1) // 2 - 1
        for param, dtype, total in zip(
            model.parameters(),
            (torch.float32, torch.bfloat16) * 2,
            (1, 1, second_sum, self.world_size - 1),
        ):
            self.assertEqual(param.grad.dtype, dtype)
            actual = param.grad.full_tensor()
            self.assertEqual(actual, torch.full_like(actual, total / self.world_size))
        # Each gradient dtype is one allocation
        grad_storages = {
            param.grad.to_local().untyped_storage().data_ptr()
            for param in model.parameters()
        }
        self.assertEqual(len(grad_storages), 2)

    @skip_if_lt_x_gpu(2)
    def test_grad_dtype_mixed_group_frees_reduce_output(self):
        for fp32_param_name in ("bias", "weight"):
            model = nn.Linear(16, 16, device=device_type, dtype=torch.bfloat16)
            getattr(model, fp32_param_name).grad_dtype = torch.float32
            fully_shard(model)
            model(
                torch.ones(2, 16, device=device_type, dtype=torch.bfloat16)
            ).sum().backward()
            for param in model.parameters():
                actual = param.grad.full_tensor()
                self.assertEqual(actual, torch.full_like(actual, 2.0))
            # The group reduces in fp32 and casts the bf16 gradient into its
            # own buffer. The fp32 bias gradient is copied out so it does not
            # keep the weight's fp32 region alive; the larger fp32 weight
            # gradient keeps viewing the reduce-scatter output instead.
            local_grad = getattr(model, fp32_param_name).grad.to_local()
            storage_nbytes = local_grad.untyped_storage().nbytes()
            if fp32_param_name == "bias":
                self.assertEqual(storage_nbytes, local_grad.nbytes)
            else:
                self.assertGreater(storage_nbytes, local_grad.nbytes)

    @skip_if_lt_x_gpu(2)
    def test_native_copy_in_mixed_grad_dtypes(self):
        # Mixes the Linear's deferred bf16 Shard(1) gradient with the fp32
        # norm's. The default copy-in reorders the former; the native one doesn't.
        copy_ins: list[tuple[list[torch.dtype], list[int] | None]] = []

        class RecordCopyIns(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func == torch.ops.fsdp.chunk_cat_mixed_dtype.default:
                    dtypes = [grad.dtype for grad in args[0]]
                    copy_ins.append((dtypes, kwargs.get("num_leading_dims")))
                return func(*args, **kwargs)

        def placement_fn(param: nn.Parameter) -> Shard:
            return Shard(param.ndim - 1)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            param_dtype_override_fn=lambda p: torch.float32 if p.ndim == 1 else None,
        )
        torch.manual_seed(42 + self.rank)
        inp = torch.randn(4, 16, device=device_type)
        models = []
        for input_fn in (None, reduce_scatter_input_fn_with_native_copy):
            torch.manual_seed(42)
            model = nn.Sequential(
                nn.Linear(16, 16, bias=False, device=device_type),
                nn.RMSNorm(16, device=device_type),
            )
            fully_shard(model, mp_policy=mp_policy, shard_placement_fn=placement_fn)
            model.set_reduce_scatter_input_fn(input_fn)
            loss = model(inp).sum()
            with RecordCopyIns():
                loss.backward()
            models.append(model)
        dtypes = [torch.bfloat16, torch.float32]
        self.assertEqual(copy_ins, [(dtypes, None), (dtypes, [1, 0])])
        ref_model, model = models
        for ref_param, param in zip(ref_model.parameters(), model.parameters()):
            self.assertEqual(param.grad.full_tensor(), ref_param.grad.full_tensor())

    @skip_if_lt_x_gpu(2)
    def test_structured_input_output(self):
        """
        Tests numeric parity between FSDP and a reference model when using
        structured (dataclass, nested dataclass, NamedTuple) activations
        between FSDP-wrapped modules, with and without mixed precision.
        """
        self.run_subtests(
            {
                "container_type": ["dataclass", "nested_dataclass", "namedtuple"],
                "mp_config": [
                    (None, None),  # fp32
                    (torch.bfloat16, torch.bfloat16),  # bf16 compute + reduce
                    (torch.bfloat16, torch.float32),  # bf16 compute, fp32 reduce
                ],
            },
            self._test_structured_input_output,
        )

    def _test_structured_input_output(
        self,
        container_type: str,
        mp_config: tuple[torch.dtype | None, torch.dtype | None],
    ):
        param_dtype, reduce_dtype = mp_config

        @dataclasses.dataclass
        class DC:
            x: torch.Tensor
            y: torch.Tensor

        @dataclasses.dataclass
        class Inner:
            x: torch.Tensor
            y: torch.Tensor

        @dataclasses.dataclass
        class Outer:
            inner: Inner
            z: torch.Tensor

        class TensorPair(NamedTuple):
            x: torch.Tensor
            y: torch.Tensor

        class ContainerModule(nn.Module):
            """Applies a linear layer to each tensor in the container."""

            def __init__(self, ctype: str, dim: int):
                super().__init__()
                self.ctype = ctype
                self._layer = nn.Linear(dim, dim)

            def forward(self, inp: Any) -> Any:
                if self.ctype == "dataclass":
                    return DC(x=self._layer(inp.x), y=self._layer(inp.y))
                elif self.ctype == "nested_dataclass":
                    return Outer(
                        inner=Inner(
                            x=self._layer(inp.inner.x),
                            y=self._layer(inp.inner.y),
                        ),
                        z=self._layer(inp.z),
                    )
                else:  # namedtuple
                    return TensorPair(x=self._layer(inp.x), y=self._layer(inp.y))

        class ToContainer(nn.Module):
            """Converts a plain tensor into a structured container."""

            def __init__(self, ctype: str):
                super().__init__()
                self.ctype = ctype

            def forward(self, x: torch.Tensor) -> Any:
                # clone() so each field has an independent autograd path
                if self.ctype == "dataclass":
                    return DC(x=x, y=x.clone())
                elif self.ctype == "nested_dataclass":
                    return Outer(inner=Inner(x=x, y=x.clone()), z=x.clone())
                else:  # namedtuple
                    return TensorPair(x=x, y=x.clone())

        class FromContainer(nn.Module):
            """Extracts and sums tensors from a structured container."""

            def __init__(self, ctype: str):
                super().__init__()
                self.ctype = ctype

            def forward(self, inp: Any) -> torch.Tensor:
                if self.ctype == "nested_dataclass":
                    return inp.inner.x + inp.inner.y + inp.z
                else:
                    return inp.x + inp.y

        torch.manual_seed(42)
        dim = 16
        local_batch_size = 2
        global_batch_size = self.world_size * local_batch_size

        model = nn.Sequential(
            ToContainer(container_type),
            ContainerModule(container_type, dim),
            ContainerModule(container_type, dim),
            FromContainer(container_type),
        )
        ref_model = copy.deepcopy(model).to(device_type)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=reduce_dtype
        )
        for module in model:
            fully_shard(module, mp_policy=mp_policy)
        fully_shard(model, mp_policy=mp_policy)

        if param_dtype is not None:
            # Maintain a bf16 copy for compute, fp32 copy for optimizer
            ref_model_compute = copy.deepcopy(ref_model).to(param_dtype)
        ref_optim = torch.optim.Adam(ref_model.parameters(), lr=1e-2)
        optim = torch.optim.Adam(model.parameters(), lr=1e-2)

        torch.manual_seed(1)  # same on all ranks
        for iter_idx in range(10):
            global_inp = torch.rand((global_batch_size, dim), device=device_type.type)
            local_inp = global_inp[
                self.rank * local_batch_size : (self.rank + 1) * local_batch_size
            ].detach()

            # FSDP forward/backward
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            fsdp_loss = model(local_inp).sum()
            fsdp_loss.backward()
            optim.step()

            # Ref forward/backward
            ref_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            if param_dtype is not None:
                ref_loss = ref_model_compute(global_inp.to(param_dtype)).sum()
                ref_loss.backward()
                # Simulate gradient reduction matching FSDP's behavior
                if reduce_dtype is not None and reduce_dtype != param_dtype:
                    # Cast grads to reduce_dtype, all-reduce, divide
                    for p in ref_model_compute.parameters():
                        p.grad.data = p.grad.to(reduce_dtype)
                        dist.all_reduce(p.grad)
                        p.grad.div_(self.world_size)
                else:
                    self._reduce_1d_partial_grads(ref_model_compute)
                for p_fp32, p_compute in zip(
                    ref_model.parameters(), ref_model_compute.parameters()
                ):
                    p_fp32.grad = p_compute.grad.to(p_fp32.dtype)
                    p_compute.grad = None
                ref_optim.step()
                for p_fp32, p_compute in zip(
                    ref_model.parameters(), ref_model_compute.parameters()
                ):
                    p_compute.detach().copy_(p_fp32)
            else:
                ref_loss = ref_model(global_inp).sum()
                ref_loss.backward()
                self._reduce_1d_partial_grads(ref_model)
                ref_optim.step()

            dist.all_reduce(fsdp_loss)  # partial -> replicated
            self.assertEqual(fsdp_loss, ref_loss)
            # bf16 gradient accumulation introduces drift beyond default
            # fp32 tolerances, so only check full param/grad parity for fp32.
            if param_dtype is None:
                check_sharded_parity(self, ref_model, model)

    @skip_if_lt_x_gpu(2)
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_no_warmup_jvp_reshard_after_forward_false(self):
        dtype = torch.bfloat16
        mesh = init_device_mesh(
            device_type.type,
            (self.world_size,),
            mesh_dim_names=("fsdp",),
        )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=dtype,
            reduce_dtype=torch.float32,
            cast_forward_inputs=True,
        )

        with torch.device("meta"):
            enc = nn.Linear(128, 256, bias=False)
            dec = nn.Linear(256, 320, bias=False)

        for module in (enc, dec):
            fully_shard(
                module,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=False,
            )

        gen = torch.Generator(device_type.type)
        for idx, module in enumerate((enc, dec)):
            module.to_empty(device=device_type.type)
            with torch.no_grad():
                module.weight.normal_(
                    std=module.in_features**-0.5,
                    generator=gen.manual_seed(42 + idx),
                )

        x = torch.randn(
            (128,),
            device=device_type.type,
            dtype=dtype,
            generator=gen.manual_seed(0),
        )
        primal = torch.randn(
            (320,),
            device=device_type.type,
            dtype=dtype,
            generator=gen.manual_seed(1),
            requires_grad=True,
        )
        tangent = torch.randn(
            (320,),
            device=device_type.type,
            dtype=dtype,
            generator=gen.manual_seed(2),
        )
        e = enc(x)

        def fn(unused: torch.Tensor) -> torch.Tensor:
            return dec(e)

        output, tangent_output = torch.func.jvp(fn, (primal,), (tangent,))

        self.assertEqual(output.shape, (320,))
        self.assertEqual(output.dtype, dtype)
        self.assertEqual(tangent_output, torch.zeros_like(output))


class TestFullyShardMixedPrecisionCasts(FSDPTestMultiThread):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(1)
    def test_float16_on_one_submodule(self):
        x = torch.zeros(2, 100, device=device_type)

        # Subtest 1: use fp16 on the second child submodule -- does not require
        # any additional casting logic
        forward_inputs: dict[str, nn.Module] = {}
        model = SaveForwardInputsModel(
            forward_inputs,
            cast_forward_inputs=False,
        ).to(device_type)
        fully_shard(model.c2, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float16))
        fully_shard(model)
        model(x).sum().backward()
        self.assertEqual(forward_inputs[model].dtype, torch.float32)
        self.assertEqual(forward_inputs[model.c1].dtype, torch.float32)
        self.assertEqual(forward_inputs[model.c2].dtype, torch.float16)

        # Subtest 2: use fp16 on the second child module, where the user module
        # owns the cast
        forward_inputs: dict[nn.Module, torch.Tensor] = {}
        model = SaveForwardInputsModel(
            forward_inputs=forward_inputs, cast_forward_inputs=True
        ).to(device_type)
        fully_shard(
            model.c2,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.float16, cast_forward_inputs=False
            ),
        )
        fully_shard(model)
        model(x).sum().backward()
        self.assertEqual(forward_inputs[model].dtype, torch.float32)
        self.assertEqual(forward_inputs[model.c1].dtype, torch.float32)
        self.assertEqual(forward_inputs[model.c2].dtype, torch.float32)

        # Subtest 3: use fp16 on the first child module and specify its output
        # dtype so that the second child module does not need to cast
        forward_inputs: dict[nn.Module, torch.Tensor] = {}
        model = SaveForwardInputsModel(
            forward_inputs=forward_inputs, cast_forward_inputs=False
        ).to(device_type)
        fully_shard(
            model.c1,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.float16, output_dtype=torch.float32
            ),
        )
        fully_shard(model)
        model(x).sum().backward()
        self.assertEqual(forward_inputs[model].dtype, torch.float32)
        self.assertEqual(forward_inputs[model.c1].dtype, torch.float16)
        self.assertEqual(forward_inputs[model.c2].dtype, torch.float32)

    @skip_if_lt_x_gpu(1)
    def test_submodules_with_external_inputs(self):
        self.run_subtests(
            {"enable_submodule_cast": [False, True]},
            self._test_submodules_with_external_inputs,
        )

    def _test_submodules_with_external_inputs(self, enable_submodule_cast: bool):
        class ToyModule(nn.Module):
            def __init__(self, forward_inputs: dict[str, torch.Tensor]) -> None:
                super().__init__()
                self.l = nn.Linear(100, 100)
                self.forward_inputs = forward_inputs

            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                self.forward_inputs["l2_input_x"] = x
                self.forward_inputs["l2_input_y"] = y
                return self.l(x)

        class ToyModel(nn.Module):
            def __init__(self, forward_inputs: dict[str, torch.Tensor]) -> None:
                super().__init__()
                self.l1 = nn.Linear(100, 100)
                self.l2 = ToyModule(forward_inputs)
                self.forward_inputs = forward_inputs

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.forward_inputs["model_input_x"] = x
                y = torch.ones(
                    2, 100, device=device_type.type, dtype=torch.float32
                )  # external input
                return self.l2(self.l1(x), y)

        forward_inputs: dict[str, torch.Tensor] = {}
        model = ToyModel(forward_inputs).to(device_type)
        x = torch.zeros(2, 100, device=device_type.type, dtype=torch.float32)
        fully_shard(
            model.l2,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.float16, cast_forward_inputs=enable_submodule_cast
            ),
        )
        fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.float16))
        model(x).sum().backward()

        # If we enable `model.l2` to cast (as default), then `l2_input_y` gets
        # cast to fp16, and if we disable, then it says as fp32.
        self.assertEqual(forward_inputs["model_input_x"].dtype, torch.float16)
        self.assertEqual(forward_inputs["l2_input_x"].dtype, torch.float16)
        self.assertEqual(
            forward_inputs["l2_input_y"].dtype,
            torch.float16 if enable_submodule_cast else torch.float32,
        )

    @skip_if_lt_x_gpu(1)
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_checkpoint_recompute_casts_forward_inputs(self):
        self._test_checkpoint_recompute_casts(
            recompute_cast="input",
        )

    @skip_if_lt_x_gpu(1)
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_checkpoint_recompute_casts_outputs(self):
        self._test_checkpoint_recompute_casts(
            recompute_cast="output",
        )

    def _test_checkpoint_recompute_casts(self, recompute_cast: str):
        class RecordingLinear(nn.Linear):
            def __init__(self) -> None:
                super().__init__(1, 1)
                self.input_dtypes: list[torch.dtype] = []

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.input_dtypes.append(x.dtype)
                return super().forward(x)

        class Model(nn.Module):
            def __init__(self, checkpoint_input_dtype: torch.dtype) -> None:
                super().__init__()
                self.linear1 = RecordingLinear()
                self.checkpoint_input_dtype = checkpoint_input_dtype
                self.linear1_output_dtypes: list[torch.dtype] = []

            def checkpointed_linear1(self, x: torch.Tensor) -> torch.Tensor:
                x = self.linear1(x)
                self.linear1_output_dtypes.append(x.dtype)
                return x

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x.to(dtype=self.checkpoint_input_dtype)
                x = checkpoint(
                    self.checkpointed_linear1,
                    x,
                    use_reentrant=False,
                    early_stop=False,
                )
                return x.float().sum()

        if recompute_cast == "input":
            checkpoint_input_dtype = torch.float32
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )
        elif recompute_cast == "output":
            checkpoint_input_dtype = torch.bfloat16
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                output_dtype=torch.float32,
                cast_forward_inputs=False,
            )
        else:
            raise AssertionError(f"Unknown recompute_cast: {recompute_cast}")

        torch.manual_seed(42)
        model = Model(checkpoint_input_dtype).to(device_type)
        fully_shard(model.linear1, mp_policy=mp_policy)
        fully_shard(model, mp_policy=mp_policy)

        inp = torch.randn(8, 1, device=device_type.type)
        model(inp).backward()
        if recompute_cast == "input":
            self.assertEqual(
                model.linear1.input_dtypes,
                [torch.bfloat16, torch.bfloat16],
            )
        else:
            self.assertEqual(
                model.linear1_output_dtypes,
                [torch.float32, torch.float32],
            )

    @skip_if_lt_x_gpu(1)
    @unittest.skipIf(DISTRIBUTED_BACKEND != "nccl", "Requires NCCL backend")
    @requires_nccl_version((2, 10), "Need NCCL 2.10+ for bf16 collectives")
    def test_norm_modules_bf16(self):
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
        self._test_norm_modules(mp_policy)

    @skip_if_lt_x_gpu(1)
    def test_norm_modules_fp16(self):
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.float16)
        self._test_norm_modules(mp_policy)

    def _test_norm_modules(self, mp_policy: MixedPrecisionPolicy):
        def inner(model: nn.Module, x: torch.Tensor):
            # Run forward and backward to check for no type mismatch errors
            z = model(x)
            self.assertEqual(z.dtype, mp_policy.param_dtype)
            z.sum().backward()

        # Layer norm
        model = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32), nn.Linear(32, 32))
        for module in (model[0], model[1], model[2], model):
            fully_shard(module, mp_policy=mp_policy)
        inner(model, torch.randn((4, 32)))

        # Batch norm 1D
        model = nn.Sequential(nn.Linear(32, 32), nn.BatchNorm1d(32), nn.Linear(32, 32))
        for module in (model[0], model[1], model[2], model):
            fully_shard(module, mp_policy=mp_policy)
        inner(model, torch.randn((4, 32)))

        # Batch norm 2D: CUDA and XPU raise a dtype mismatch error in backward
        # from buffer dtype mismatch; other hardware types do not. Preserve the
        # original semantics for CUDA/XPU and default all other devices to the
        # no-error path.
        model = nn.Sequential(nn.Conv2d(1, 5, 3), nn.BatchNorm2d(5), nn.Conv2d(5, 4, 3))
        for module in (model[0], model[1], model[2], model):
            fully_shard(module, mp_policy=mp_policy)
        if TEST_CUDA or TEST_XPU:
            with self.assertRaisesRegex(
                RuntimeError,
                "Expected running_mean to have type",
            ):
                inner(model, torch.randn((3, 1, 9, 9)))
        else:
            inner(model, torch.randn((3, 1, 9, 9)))

        # Batch norm 2D: cast buffers down to lower precision
        model = nn.Sequential(nn.Conv2d(1, 5, 3), nn.BatchNorm2d(5), nn.Conv2d(5, 4, 3))
        for module in (model[0], model[1], model[2], model):
            fully_shard(module, mp_policy=mp_policy)
        # Casting batch norm buffers to the lower precision allows backward
        model[1].running_mean = model[1].running_mean.to(mp_policy.param_dtype)
        model[1].running_var = model[1].running_var.to(mp_policy.param_dtype)
        inner(model, torch.randn((3, 1, 9, 9)))

        # Batch norm 2D: use special mixed precision policy
        model = nn.Sequential(nn.Conv2d(1, 5, 3), nn.BatchNorm2d(5), nn.Conv2d(5, 4, 3))
        bn_mp_policy = MixedPrecisionPolicy(output_dtype=mp_policy.param_dtype)
        fully_shard(model[1], mp_policy=bn_mp_policy)
        for module in (model[0], model[2], model):
            fully_shard(module, mp_policy=mp_policy)
        inner(model, torch.randn((3, 1, 9, 9)))

    @skip_if_lt_x_gpu(1)
    def test_clamp_reduce_dtype(self):
        # Initialize the model directly in bf16
        init_dtype = torch.bfloat16
        model = nn.Sequential(
            nn.Linear(32, 32, dtype=init_dtype),
            nn.Linear(32, 32, dtype=init_dtype),
        ).to(device_type.type)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        # Check that we did not clamp the reduce dtype
        self.assertEqual(mp_policy.reduce_dtype, torch.bfloat16)
        for module in model:
            fully_shard((module), mp_policy=mp_policy)
        fully_shard(model, mp_policy=mp_policy)

        # Check that the reduce-scatter runs in bf16 even after we change the
        # model from bf16 to fp32
        model.to(torch.float32)
        orig_reduce_scatter = dist.reduce_scatter_single

        def assert_fn(output: torch.Tensor):
            self.assertEqual(output.dtype, torch.bfloat16)

        reduce_scatter = functools.partial(
            reduce_scatter_with_assert, self, orig_reduce_scatter, assert_fn
        )
        with patch_reduce_scatter(reduce_scatter):
            inp = torch.randn((4, 32), device=device_type.type)
            loss = model(inp).sum()
            loss.backward()

    @skip_if_lt_x_gpu(1)
    def test_reduce_scatter_unused_params_rejects_grad_dtype_none(self):
        model = nn.Linear(2, 2, device=device_type)
        model.weight.grad_dtype = None
        model.weight.requires_grad_(False)
        fully_shard(model)
        model.set_reduce_scatter_unused_params(True)
        inp = torch.ones(1, 2, device=device_type)
        # Frozen parameters never need zero gradients
        model(inp).sum().backward()
        self.assertIsNone(model.weight.grad)
        # Unfreezing after lazy init is still caught on every rank
        model.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "grad_dtype=None requires"):
            model(inp).sum().backward()


class TestFullyShardGradStream(FSDPTestContinuous):
    @property
    def world_size(self) -> int:
        return min(4, torch.get_device_module(device_type).device_count())

    @staticmethod
    @contextlib.contextmanager
    def _expandable_segments(enabled: bool = True):
        prev = torch._C._accelerator_getAllocatorSettings()
        setting = "expandable_segments:True" if enabled else "expandable_segments:False"
        torch._C._accelerator_setAllocatorSettings(setting)
        torch.cuda.empty_cache()
        try:
            yield
        finally:
            restore = prev if prev else "expandable_segments:False"
            torch._C._accelerator_setAllocatorSettings(restore)
            torch.cuda.empty_cache()

    @staticmethod
    def _grad_block_streams(
        params: list[nn.Parameter],
    ) -> tuple[dict[str, int], int]:
        """Return {param_idx_key: segment_stream_id} for each param grad found
        in the CUDA caching-allocator snapshot, plus total param count."""
        torch.cuda.synchronize()
        snapshot = torch.cuda.memory._snapshot()
        ptr_to_idx = {}
        for idx, p in enumerate(params):
            if p.grad is not None:
                local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                ptr_to_idx[local.data_ptr()] = idx
        found: dict[int, int] = {}
        for seg in snapshot["segments"]:
            seg_stream = seg["stream"]
            addr = seg["address"]
            for block in seg["blocks"]:
                size = block["size"]
                if block["state"] == "active_allocated":
                    for ptr, idx in ptr_to_idx.items():
                        if addr <= ptr < addr + size:
                            found[idx] = seg_stream
                addr += size
        return found, len(ptr_to_idx)

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_persistent_sharded_grads_on_current_stream(self):
        mesh_kinds = ["fsdp", "hsdp"] if self.world_size >= 4 else ["fsdp"]
        with self._expandable_segments(True):
            self.run_subtests(
                {
                    "mesh_kind": mesh_kinds,
                    "mode": ["cast", "no_cast", "mixed_copy_uncast"],
                    "reshard_after_forward": [True, False],
                },
                self._test_persistent_sharded_grads_on_current_stream,
            )

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_default_allocator_skips_current_stream_preallocation(self):
        with self._expandable_segments(False):
            torch.manual_seed(0)
            mesh = init_device_mesh(device_type.type, (self.world_size,))
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
            )
            model = nn.Sequential(MLP(64), MLP(64)).to(
                device=device_type, dtype=torch.float32
            )
            for mlp in model:
                fully_shard(mlp, mesh=mesh, mp_policy=mp_policy)
            fully_shard(model, mesh=mesh, mp_policy=mp_policy)
            inp = torch.randn(4, 64, device=device_type, dtype=torch.float32)
            model(inp).sum().backward()
            comm_ctx = model._get_fsdp_state()._comm_ctx
            rs_stream_id = comm_ctx.reduce_scatter_stream.cuda_stream
            found, total = self._grad_block_streams(list(model.parameters()))
            self.assertEqual(len(found), total)
            self.assertEqual(set(found.values()), {rs_stream_id})

    def _test_persistent_sharded_grads_on_current_stream(
        self, mesh_kind: str, mode: str, reshard_after_forward: bool
    ):
        torch.manual_seed(0)
        if mesh_kind == "hsdp":
            mesh = init_device_mesh(
                device_type.type,
                (2, self.world_size // 2),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            )
        else:
            mesh = init_device_mesh(device_type.type, (self.world_size,))

        base_model = nn.Sequential(MLP(64), MLP(64), MLP(64)).to(
            device=device_type, dtype=torch.float32
        )
        if mode == "cast":
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
            )
        elif mode == "no_cast":
            mp_policy = MixedPrecisionPolicy()
        else:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )

        def build_model():
            m = copy.deepcopy(base_model)
            if mode == "mixed_copy_uncast":
                for mlp in m:
                    for name, p in mlp.named_parameters():
                        if name != "out_proj.bias":
                            p.grad_dtype = torch.bfloat16
            for mlp in m:
                fully_shard(
                    mlp,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    reshard_after_forward=reshard_after_forward,
                )
            fully_shard(
                m,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=reshard_after_forward,
            )
            return m

        model = build_model()
        # Adam's lerp_ requires matching param and grad dtypes, so mixed_copy_uncast
        # (fp32 params with bf16 grads) steps with SGD(foreach=False).
        optim = (
            torch.optim.SGD(model.parameters(), lr=1e-2, foreach=False)
            if mode == "mixed_copy_uncast"
            else torch.optim.Adam(model.parameters(), lr=1e-2, foreach=True)
        )
        current_stream_id = torch.cuda.current_stream().cuda_stream
        params = list(model.parameters())

        orig_alloc = _fsdp_collectives._allocate_sharded_grad_outputs
        copy_uncast_preallocs = 0

        def counting_alloc(runs, copy_uncast, reduce_dtype, device):
            nonlocal copy_uncast_preallocs
            out = orig_alloc(runs, copy_uncast, reduce_dtype, device)
            copy_uncast_preallocs += sum(
                o is not None and o.dtype == reduce_dtype for o in out
            )
            return out

        with patch.object(
            _fsdp_collectives, "_allocate_sharded_grad_outputs", counting_alloc
        ):
            for step in range(4):
                set_to_none = step % 2 == 0
                optim.zero_grad(set_to_none=set_to_none)
                torch.manual_seed(100 + step + self.rank)
                inp = torch.randn(4, 64, device=device_type, dtype=torch.float32)
                model(inp).sum().backward()
                if set_to_none:
                    found, total = self._grad_block_streams(params)
                    self.assertEqual(len(found), total)
                    self.assertEqual(set(found.values()), {current_stream_id})
                if mode == "mixed_copy_uncast":
                    grad_dtypes = {p.grad.dtype for p in params}
                    self.assertEqual(grad_dtypes, {torch.bfloat16, torch.float32})
                optim.step()

        # 2 set_to_none=True steps * 3 MLP FSDP units = 6 copy_uncast outputs
        expected_copy_uncast = 6 if mode == "mixed_copy_uncast" else 0
        self.assertEqual(copy_uncast_preallocs, expected_copy_uncast)

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_hooked_params_stay_on_post_reduce_stream(self):
        with self._expandable_segments(True):
            self._test_hooked_params_stay_on_post_reduce_stream()

    def _test_hooked_params_stay_on_post_reduce_stream(self):
        torch.manual_seed(0)
        mesh = init_device_mesh(device_type.type, (self.world_size,))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        base_model = nn.Sequential(MLP(64), MLP(64)).to(
            device=device_type, dtype=torch.float32
        )

        def build_model():
            m = copy.deepcopy(base_model)
            for mlp in m:
                fully_shard(mlp, mesh=mesh, mp_policy=mp_policy)
            fully_shard(m, mesh=mesh, mp_policy=mp_policy)
            return m

        model = build_model()
        ref_model = build_model()

        # Register optimizer-in-backward hooks only on model[0] (and ref_model[0]).
        # Microbatch 0 keeps .grad alive so we can verify stream placement;
        # microbatch 1 steps and drops .grad = None under delayed reduce-scatter.
        step_on_hook = [False]
        hooks_fired = [0]

        def register_hooks(m, count_hooks: bool):
            optims = {
                p: torch.optim.Adam([p], lr=1e-2, foreach=False)
                for p in m[0].parameters()
            }

            def hook(p):
                if step_on_hook[0]:
                    optims[p].step()
                    p.grad = None
                    if count_hooks:
                        hooks_fired[0] += 1

            for p in m[0].parameters():
                p.register_post_accumulate_grad_hook(hook)

        register_hooks(model, count_hooks=True)
        register_hooks(ref_model, count_hooks=False)

        torch.manual_seed(42 + self.rank)
        inp0 = torch.randn(4, 64, device=device_type, dtype=torch.float32)
        inp1 = torch.randn(4, 64, device=device_type, dtype=torch.float32)

        # Microbatch 0: check stream placement (hooked -> RS stream, non-hooked -> CS).
        model(inp0).sum().backward()
        ref_model(inp0).sum().backward()

        current_stream_id = torch.cuda.current_stream().cuda_stream
        comm_ctx = model._get_fsdp_state()._comm_ctx
        rs_stream_id = comm_ctx.reduce_scatter_stream.cuda_stream

        hooked_found, hooked_total = self._grad_block_streams(
            list(model[0].parameters())
        )
        unhooked_found, unhooked_total = self._grad_block_streams(
            list(model[1].parameters())
        )
        self.assertEqual(len(hooked_found), hooked_total)
        self.assertEqual(set(hooked_found.values()), {rs_stream_id})
        self.assertEqual(len(unhooked_found), unhooked_total)
        self.assertEqual(set(unhooked_found.values()), {current_stream_id})

        # Microbatch 1: delay reduce-scatter to widen any cross-stream race window
        # and verify hooks fire, produce bit-exact parity, and do NOT push
        # reduce_scatter_event out to post_reduce_event (since microbatch 0's
        # hooked .grad was allocated on post_reduce_stream, not current_stream).
        step_on_hook[0] = True
        orig_rs = dist.reduce_scatter_single
        orig_foreach_reduce = (
            torch.distributed.fsdp._fully_shard._fsdp_param_group.foreach_reduce
        )
        normal_rs_event_matches_post: list[bool] = []

        def slow_rs(*args, **kwargs):
            torch.cuda._sleep(int(50 * get_cycles_per_ms()))
            return orig_rs(*args, **kwargs)

        def recording_foreach_reduce(out_list):
            def wrapper(*args, **kwargs):
                res = orig_foreach_reduce(*args, **kwargs)
                # res = (rs_input, rs_event, post_stream, post_event, ...)
                out_list.append(res[1] is res[3])
                return res

            return wrapper

        with (
            patch.object(dist, "reduce_scatter_single", slow_rs),
            patch.object(
                torch.distributed.fsdp._fully_shard._fsdp_param_group,
                "foreach_reduce",
                recording_foreach_reduce(normal_rs_event_matches_post),
            ),
        ):
            model(inp1).sum().backward()
        ref_model(inp1).sum().backward()

        self.assertEqual(normal_rs_event_matches_post, [False, False])
        self.assertEqual(hooks_fired[0], len(list(model[0].parameters())))
        for p in model[0].parameters():
            self.assertIsNone(p.grad)
        for p, ref_p in zip(model.parameters(), ref_model.parameters()):
            self.assertEqual(p.to_local(), ref_p.to_local(), atol=0, rtol=0)
            if p.grad is not None:
                self.assertEqual(
                    p.grad.to_local(), ref_p.grad.to_local(), atol=0, rtol=0
                )

        # Corner case: late-registered hook on an existing CS-allocated .grad
        # (from step 0 with set_to_none=False) must still stay race-free by
        # extending reduce_scatter_event to post_reduce_event for that group.
        late_model = build_model()
        late_ref = build_model()
        late_model(inp0).sum().backward()
        late_ref(inp0).sum().backward()
        # Verify step 0 placed model[0].grad on CS before hooks exist.
        late_found, late_total = self._grad_block_streams(
            list(late_model[0].parameters())
        )
        self.assertEqual(len(late_found), late_total)
        self.assertEqual(set(late_found.values()), {current_stream_id})

        # Now register hooks that drop .grad on the accumulating step.
        step_on_hook[0] = True
        hooks_fired[0] = 0
        register_hooks(late_model, count_hooks=True)
        register_hooks(late_ref, count_hooks=False)
        late_rs_event_matches_post: list[bool] = []
        with (
            patch.object(dist, "reduce_scatter_single", slow_rs),
            patch.object(
                torch.distributed.fsdp._fully_shard._fsdp_param_group,
                "foreach_reduce",
                recording_foreach_reduce(late_rs_event_matches_post),
            ),
        ):
            late_model(inp1).sum().backward()
        late_ref(inp1).sum().backward()
        # Neither model[1] nor model[0] delays reduce_scatter_event to
        # post_reduce_event: late-hook CS grads use the separate post-reduce
        # keepalive rather than extending reduce_scatter_states.
        self.assertEqual(late_rs_event_matches_post, [False, False])
        self.assertEqual(hooks_fired[0], len(list(late_model[0].parameters())))
        for p in late_model[0].parameters():
            self.assertIsNone(p.grad)
        for p, ref_p in zip(late_model.parameters(), late_ref.parameters()):
            self.assertEqual(p.to_local(), ref_p.to_local(), atol=0, rtol=0)

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_cross_group_hook_grad_drop_safe(self):
        # Regression test: a later group's post-accumulate-grad hook drops an
        # earlier (unhooked) group's CS-allocated .grad while its HSDP AR is
        # still in flight, followed by a CS allocation of the same size.
        # The per-group post-reduce keepalive must prevent CS from reusing the
        # block before AR finishes.
        with self._expandable_segments(True):
            torch.manual_seed(0)
            mesh = init_device_mesh(
                device_type.type,
                (self.world_size, 1),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            )
            dim = 1024
            model = nn.Sequential(*[nn.Linear(dim, dim) for _ in range(4)]).to(
                device=device_type, dtype=torch.float32
            )
            for layer in model:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh)

            victim = list(model[2].parameters())
            probe: dict[str, Any] = {}

            def hook(p):
                if "done" in probe or "armed" not in probe:
                    return
                probe["done"] = True
                local = victim[0].grad.to_local()
                st = local.untyped_storage()
                probe["victim_ptr"] = st.data_ptr()
                nbytes = st.nbytes()
                del local, st
                for q in victim:
                    q.grad = None
                with torch.cuda.stream(torch.cuda.default_stream()):
                    xs = [
                        torch.full((nbytes // 4,), 7.0 + self.rank, device=device_type)
                        for _ in range(4)
                    ]
                hit = [x for x in xs if x.data_ptr() == probe["victim_ptr"]]
                probe["xs"] = xs
                probe["x"] = hit[0] if hit else xs[0]
                probe["reused"] = bool(hit)

            model[1].weight.register_post_accumulate_grad_hook(hook)
            inp = torch.randn(32, dim, device=device_type)
            model(inp).sum().backward()
            for q in model.parameters():
                q.grad = None
            torch.cuda.synchronize()

            orig_ar = dist.all_reduce

            def slow_ar(*args, **kwargs):
                torch.cuda._sleep(int(200 * get_cycles_per_ms()))
                return orig_ar(*args, **kwargs)

            probe["armed"] = True
            with patch.object(dist, "all_reduce", slow_ar):
                model(inp).sum().backward()
            torch.cuda.synchronize()
            self.assertFalse(probe["reused"])
            self.assertEqual(
                int((probe["x"] != 7.0 + self.rank).sum().item()),
                0,
            )

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_late_registered_hook_grad_drop_safe(self):
        # Regression test: step 0 creates a CS-allocated .grad without hooks;
        # step 1 registers a hook on model[1] that drops .grad during
        # accumulation under slow HSDP AR, followed immediately by a CS
        # allocation in model[0]'s backward pre-hook. Without the post-reduce
        # keepalive, the AR stream's += clobbers the newly allocated CS tensor.
        with self._expandable_segments(True):
            torch.manual_seed(0)
            mesh = init_device_mesh(
                device_type.type,
                (self.world_size, 1),
                mesh_dim_names=("dp_replicate", "dp_shard"),
            )
            dim = 1024
            model = nn.Sequential(*[nn.Linear(dim, dim) for _ in range(3)]).to(
                device=device_type, dtype=torch.float32
            )
            for layer in model:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh)
            inp = torch.randn(32, dim, device=device_type)
            model(inp).sum().backward()
            torch.cuda.synchronize()

            probe: dict[str, Any] = {}
            target = model[1].weight

            def hook(p):
                if p is not target or "done" in probe:
                    p.grad = None
                    return
                probe["done"] = True
                st = p.grad.to_local().untyped_storage()
                probe["ptr"] = st.data_ptr()
                probe["nbytes"] = st.nbytes()
                del st
                p.grad = None

            def alloc_on_cs(module, grad_output):
                if "done" in probe and "x" not in probe:
                    xs = [
                        torch.full(
                            (probe["nbytes"] // 4,),
                            7.0 + self.rank,
                            device=device_type,
                        )
                        for _ in range(4)
                    ]
                    hit = [x for x in xs if x.data_ptr() == probe["ptr"]]
                    probe["xs"] = xs
                    probe["x"] = hit[0] if hit else xs[0]
                    probe["reused"] = bool(hit)

            model[0].register_full_backward_pre_hook(alloc_on_cs)
            for p in model[1].parameters():
                p.register_post_accumulate_grad_hook(hook)

            orig_ar = dist.all_reduce

            def slow_ar(*args, **kwargs):
                torch.cuda._sleep(int(200 * get_cycles_per_ms()))
                return orig_ar(*args, **kwargs)

            with patch.object(dist, "all_reduce", slow_ar):
                model(inp).sum().backward()
            torch.cuda.synchronize()
            self.assertFalse(probe["reused"])
            self.assertEqual(
                int((probe["x"] != 7.0 + self.rank).sum().item()),
                0,
            )

    @skip_if_lt_x_gpu(4)
    @unittest.skipIf(not TEST_CUDA, "CUDA caching-allocator stream test is CUDA-only")
    def test_hsdp_no_all_reduce_microbatch_skips_preallocation(self):
        with self._expandable_segments(True):
            self._test_hsdp_no_all_reduce_microbatch_skips_preallocation()

    def _test_hsdp_no_all_reduce_microbatch_skips_preallocation(self):
        torch.manual_seed(0)
        mesh = init_device_mesh(
            device_type.type,
            (2, self.world_size // 2),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        model = nn.Sequential(MLP(64), MLP(64)).to(
            device=device_type, dtype=torch.float32
        )
        for mlp in model:
            fully_shard(mlp, mesh=mesh, mp_policy=mp_policy)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)

        orig_alloc = _fsdp_collectives._allocate_sharded_grad_outputs
        calls = 0

        def counting_alloc(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_alloc(*args, **kwargs)

        inp0 = torch.randn(4, 64, device=device_type, dtype=torch.float32)
        inp1 = torch.randn(4, 64, device=device_type, dtype=torch.float32)
        with patch.object(
            _fsdp_collectives, "_allocate_sharded_grad_outputs", counting_alloc
        ):
            model.set_requires_all_reduce(False)
            model(inp0).sum().backward()
            self.assertEqual(calls, 0)

            model.set_requires_all_reduce(True)
            model(inp1).sum().backward()
            self.assertEqual(calls, 2)

        current_stream_id = torch.cuda.current_stream().cuda_stream
        found, total = self._grad_block_streams(list(model.parameters()))
        self.assertEqual(len(found), total)
        self.assertEqual(set(found.values()), {current_stream_id})


if __name__ == "__main__":
    run_tests()
