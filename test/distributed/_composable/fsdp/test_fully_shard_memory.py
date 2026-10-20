# Owner(s): ["oncall: distributed"]

import contextlib
import functools
import gc
import math
import unittest
import weakref
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    fully_shard,
    MixedPrecisionPolicy,
    OffloadPolicy,
)
from torch.distributed.fsdp._fully_shard import _fsdp_collectives
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter
from torch.distributed.tensor import DTensor, init_device_mesh, Shard
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import FSDPTestContinuous
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    HardwareClassification,
    run_tests,
    TEST_CUDA,
    TEST_HPU,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
    TransformerBlock,
)


class TestFullyShardMemory(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return min(2, torch.get_device_module(self.device_type).device_count())

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(TEST_HPU, " 'empty_cache' is not supported on hpu")
    def test_fully_shard_training_memory(self, device):
        self.run_subtests(
            {
                "reshard_after_forward": [True, False],
                "use_cpu_offload": [True, False],
                "run_optim_in_backward": [True, False],
            },
            self._test_fully_shard_training_memory,
        )

    def _test_fully_shard_training_memory(
        self,
        reshard_after_forward: bool,
        use_cpu_offload: bool,
        run_optim_in_backward: bool,
    ):
        if (
            # CPU offloading is typically for memory savings, so we expect
            # users to want to reshard after forward
            (not reshard_after_forward and use_cpu_offload)
            # Optimizer in backward frees sharded gradient GPU memory early for
            # memory savings, so we expect users to want to reshard after
            # forward; plus, it has no real effect with CPU offloading
            or (
                run_optim_in_backward and (not reshard_after_forward or use_cpu_offload)
            )
        ):
            return  # skip since not a common use case
        if self.world_size != 2:
            raise AssertionError(
                f"Requires world size of 2 since some values are hard coded: {self.world_size}"
            )
        torch.manual_seed(42)
        gc.collect()
        torch.get_device_module(self.device_type).empty_cache()
        torch.get_device_module(self.device_type).reset_peak_memory_stats()
        # Pre-run a linear forward (gemm and bias) and backward (gemm) to
        # allocate the cuBLAS workspaces before measuring the memory usage
        # since the workspace size can differ between hardwares
        lin = torch.nn.Linear(768, 768, device=self.device_type)
        # NOTE: before https://github.com/pytorch/pytorch/pull/163955,
        # the input shape was (1, 768), so that the forward gemm used
        # cublaslt, and the backward used cublas.
        # With the aforementioned PR, and with shape (1, 768),
        # the cublas path is used both in forward and in backward,
        # altering peak memory usage not accounting for cublaslt.
        # Here we change the input shape to (2, 768), and that swaps
        # the cublas/cublaslt selection in the forward/backward,
        # but that does not affect the peak memory usage stored in `base_mem_mb`.
        # Reasons for the flip:
        # before PR: no Lt in addmm when mat2 has nrows/ncols <= 1,
        # after PR: no Lt in addmm when either mat1 or mat2 have nrows/ncols <= 1,
        # since the input preparation can swap matrices based on output
        # row-/col-majorness.
        inp = torch.randn(2, 768, device=self.device_type)
        lin(inp).sum().backward()
        torch.get_device_module(self.device_type).empty_cache()
        base_mem_mb = self._get_peak_active_memory_mb()
        vocab_size = 32
        model_args = ModelArgs(
            vocab_size=vocab_size, n_layers=3, dim=768, n_heads=12, weight_tying=False
        )
        model = Transformer(model_args)
        model_unsharded_numel = sum(p.numel() for p in model.parameters())
        model_sharded_numel = (model_unsharded_numel + 1) // 2
        max_unsharded_numel = sum(
            p.numel() for p in model.layers[0].parameters()
        )  # i.e. block unsharded numel
        non_block_numel = round(
            sum(p.numel() for p in model.tok_embeddings.parameters())
            + sum(p.numel() for p in model.pos_embeddings.parameters())
            + sum(p.numel() for p in model.norm.parameters())
            + sum(p.numel() for p in model.output.parameters())
        )
        fully_shard_fn = functools.partial(
            fully_shard,
            reshard_after_forward=reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if use_cpu_offload else OffloadPolicy(),
        )
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard_fn(module)
        fully_shard_fn(model)
        # Do not use foreach since intermediates increase peak memory
        optim_kwargs = {"lr": 1e-2, "foreach": False}
        if run_optim_in_backward:
            self._register_optim_in_backward(model, **optim_kwargs)
        else:
            optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=False)

        # Init: Each module is moved to GPU before sharding parameters
        peak_mem_mb = self._get_peak_active_memory_mb()
        curr_mem_mb = self._get_curr_active_memory_mb()
        # Allow for some buffer for the peak memory since original parameters
        # are not freed until a `fully_shard` call returns
        buffer_mb = 4
        if use_cpu_offload:
            # Parameters are offloaded after sharding
            init_mem_mb = (1.5 * max_unsharded_numel) * 4 / 1e6
        else:
            init_mem_mb = (model_sharded_numel + max_unsharded_numel) * 4 / 1e6
        self.assertLessEqual(peak_mem_mb - base_mem_mb, init_mem_mb + buffer_mb)
        self.assertLessEqual(curr_mem_mb - base_mem_mb, init_mem_mb)

        # Use a small input to minimize activation memory usage
        inp = torch.randint(0, vocab_size, (1, 4), device=self.device_type)

        # Forward:
        loss = model(inp)
        mem_mb = self._get_peak_active_memory_mb()
        # Allow for some buffer for fragmentation/activations (where this
        # number is kept much smaller than the actual memory usage, which is on
        # the order of 100-200+ MB)
        buffer_mb = 16
        # The default workspace for hipblaslt is larger than for cublas/cublaslt
        # which requires a slight increase to this buffer value.
        buffer_mb = 16 if torch.version.cuda else 18
        if reshard_after_forward:
            # 3x max unsharded block parameters (current all-gather + copy-out
            # and next all-gather), non-block parameters, and other
            expected_mem_mb = (
                3 * max_unsharded_numel + non_block_numel
            ) * 4 / 1e6 + buffer_mb
            if not use_cpu_offload:
                # Sharded parameters
                expected_mem_mb += model_sharded_numel * 4 / 1e6
        else:
            if use_cpu_offload:
                raise AssertionError("Expected use_cpu_offload to be False")
            # Sharded parameters, unsharded parameters, 1x max unsharded block parameters
            # (copy-out) and other (peak at end of forward)
            expected_mem_mb = (
                model_sharded_numel + model_unsharded_numel + max_unsharded_numel
            ) * 4 / 1e6 + buffer_mb
        self.assertLessEqual(mem_mb - base_mem_mb, expected_mem_mb)

        # Backward:
        loss.sum().backward()
        mem_mb = self._get_peak_active_memory_mb()
        if reshard_after_forward:
            # 2x max unsharded block parameters (all-gather + copy-out), 2x max
            # unsharded block gradients (gradients, reduce-scatter input),
            # non-block parameters, and other
            # NOTE: Reduce-scatter output is counted as part of the 1x sharded
            # gradients below since the gradients view into the output
            expected_mem_mb = (
                4 * max_unsharded_numel + non_block_numel
            ) * 4 / 1e6 + buffer_mb
            if not use_cpu_offload:
                if run_optim_in_backward:
                    # 1x sharded parameters
                    expected_mem_mb += model_sharded_numel * 4 / 1e-6
                    # 1x sharded block gradients
                    expected_mem_mb += max_unsharded_numel // self.world_size * 4 / 1e-6
                else:
                    # 2x sharded parameters/gradients
                    expected_mem_mb += 2 * model_sharded_numel * 4 / 1e6
        else:
            if use_cpu_offload:
                raise AssertionError("Expected use_cpu_offload to be False")
            # Sharded parameters, unsharded parameters, 1.5x max unsharded
            # block parameters (reduce-scatter input/output), and other (peak
            # at beginning of backward)
            expected_mem_mb = (
                model_sharded_numel + model_unsharded_numel + 1.5 * max_unsharded_numel
            ) * 4 / 1e6 + buffer_mb
        self.assertLessEqual(mem_mb - base_mem_mb, expected_mem_mb)
        del loss
        torch.get_device_module(self.device_type).reset_peak_memory_stats()

        # Optimizer step: unsharded parameters/gradients freed
        if not run_optim_in_backward:
            optim.step()
        mem_mb = self._get_peak_active_memory_mb()
        expected_mem_mb = buffer_mb
        if not use_cpu_offload:
            # 1x sharded parameters, 2x sharded optimizer states
            expected_mem_mb += (3 * model_sharded_numel) * 4 / 1e6
            if not run_optim_in_backward:
                # 1x sharded gradients
                expected_mem_mb += model_sharded_numel * 4 / 1e6
        self.assertLessEqual(mem_mb - base_mem_mb, expected_mem_mb)

        # Zero grad: sharded gradients freed
        if not run_optim_in_backward:
            optim.zero_grad()
        torch.get_device_module(
            self.device_type
        ).reset_peak_memory_stats()  # reset after freeing
        mem_mb = self._get_peak_active_memory_mb()
        expected_mem_mb = 0
        if not use_cpu_offload:
            # 1x sharded parameters
            expected_mem_mb += model_sharded_numel * 4 / 1e6 + buffer_mb
            # 2x sharded optimizer states
            expected_mem_mb += (2 * model_sharded_numel) * 4 / 1e6 + buffer_mb
        self.assertLessEqual(mem_mb - base_mem_mb, expected_mem_mb)

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_training_memory_no_gc(self, device):
        """Memory should not grow across training steps when GC is disabled.

        Regression test: reference cycles in FSDP's autograd integration can
        hold GPU tensors alive when Python's cyclic GC is disabled. This
        catches leaks like the one introduced in #173415.
        """
        torch.manual_seed(42)
        gc.disable()
        try:
            vocab_size = 512
            model_args = ModelArgs(
                vocab_size=vocab_size,
                n_layers=3,
                dim=1024,
                n_heads=8,
                weight_tying=False,
            )
            model = Transformer(model_args)
            for module in model.modules():
                if isinstance(module, TransformerBlock):
                    fully_shard(module.attention)
                    fully_shard(module.feed_forward)
                    fully_shard(module)
            fully_shard(model)
            optim = torch.optim.Adam(model.parameters(), lr=1e-2, foreach=False)
            inp = torch.randint(0, vocab_size, (2, 16), device=self.device_type)

            # Warm-up step to stabilize memory (cuBLAS workspaces, etc.)
            loss = model(inp)
            loss.sum().backward()
            optim.step()
            optim.zero_grad()
            gc.collect()  # one-time collection after warm-up
            torch.get_device_module(self.device_type).synchronize()
            mem_after_warmup = self._get_curr_active_memory_mb()

            num_steps = 4
            for _ in range(num_steps):
                loss = model(inp)
                loss.sum().backward()
                optim.step()
                optim.zero_grad()

            torch.get_device_module(self.device_type).synchronize()
            mem_after_steps = self._get_curr_active_memory_mb()
            # Allow a small buffer (2 MB) for non-determinism, but no
            # per-step growth should occur.
            self.assertLessEqual(
                mem_after_steps - mem_after_warmup,
                2,
                lambda msg: f"{msg}\nMemory grew by {mem_after_steps - mem_after_warmup} MB over "
                f"{num_steps} steps with gc disabled, indicating a reference "
                f"cycle leak in FSDP's autograd graph",
            )
        finally:
            gc.enable()

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_del_memory(self, device):
        base_mem_mb = self._get_peak_active_memory_mb()
        vocab_size = 32
        model_args = ModelArgs(
            vocab_size=vocab_size, n_layers=3, dim=768, n_heads=12, weight_tying=False
        )
        model = Transformer(model_args)
        # Initializing the model on CPU should not change the GPU memory usage
        post_model_init_mem_mb = self._get_peak_active_memory_mb()
        self.assertEqual(base_mem_mb, post_model_init_mem_mb)

        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module)
        fully_shard(model)
        unsharded_numel = sum(p.numel() for p in model.parameters())
        sharded_numel = unsharded_numel // self.world_size
        buffer_mb = 4
        mem_mb = self._get_curr_active_memory_mb()
        expected_mb = sharded_numel * 4 / 1e6 + buffer_mb
        self.assertLessEqual(mem_mb - base_mem_mb, expected_mb)

        # Deleting the model should free all of the FSDP-managed GPU memory
        del model
        # Manually call garbage collection since there are ref cycles in FSDP
        gc.collect()
        mem_mb = self._get_curr_active_memory_mb()
        self.assertEqual(mem_mb, base_mem_mb)

    @skip_if_lt_x_gpu(2)
    def test_unsharded_grads_freed_after_copy_in(self, device):
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives

        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 32)).to(self.device_type)
        fully_shard(model)
        copy_in = _fsdp_collectives.foreach_reduce_scatter_copy_in
        cast_and_view = _fsdp_collectives._cast_and_view_sharded_grads
        grad_refs: list[weakref.ref] = []
        num_alive_grads: list[int] = []

        def recording_copy_in(grads, *args):
            grad_refs[:] = [weakref.ref(grad) for grad in grads]
            copy_in(grads, *args)

        def counting_cast_and_view(*args, **kwargs):
            num_alive_grads.append(sum(ref() is not None for ref in grad_refs))
            return cast_and_view(*args, **kwargs)

        with (
            mock.patch.object(
                _fsdp_collectives, "foreach_reduce_scatter_copy_in", recording_copy_in
            ),
            mock.patch.object(
                _fsdp_collectives,
                "_cast_and_view_sharded_grads",
                counting_cast_and_view,
            ),
        ):
            model(torch.randn(4, 16, device=self.device_type)).sum().backward()
        # Clearing foreach_reduce's list after the copy-in must free the
        # unsharded gradients before the reduce allocates its outputs
        self.assertEqual(num_alive_grads, [0])

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "Uses the CUDA memory snapshot")
    def test_sharded_grads_on_current_stream(self, device):
        meshes = {
            "fsdp": init_device_mesh(self.device_type, (2,)),
            "hsdp_1x2": init_device_mesh(
                self.device_type, (1, 2), mesh_dim_names=("replicate", "shard")
            ),
            "hsdp_2x1": init_device_mesh(
                self.device_type, (2, 1), mesh_dim_names=("replicate", "shard")
            ),
        }
        # bf16 reduction casts into fp32 gradients; fp32 gradients view the
        # reduce-scatter output
        self.run_subtests(
            {
                "reduce_dtype": [torch.float32, torch.bfloat16],
                "mesh_name": list(meshes),
                "all_padded_group": [False, True],
                "all_reduce_hook": [False, True],
                "partial_reduce": [False, True],
                "reduce_buffers_in_current_stream": [False, True],
            },
            functools.partial(self._test_sharded_grads_on_current_stream, meshes),
        )

    def _test_sharded_grads_on_current_stream(
        self,
        meshes,
        reduce_dtype: torch.dtype,
        mesh_name: str,
        all_padded_group: bool,
        all_reduce_hook: bool,
        partial_reduce: bool,
        reduce_buffers_in_current_stream: bool,
    ):
        if partial_reduce and mesh_name == "fsdp":
            return
        # With 2 shards, Shard(1) gives rank 0 eight of the 15 columns and rank
        # 1 seven, padded to eight. So on rank 1, both models have a group that
        # mixes padded and unpadded gradients, and with all_padded_group, the
        # last group pads all of its gradients.
        if all_padded_group:
            model = nn.Sequential(
                nn.Linear(15, 16), nn.Linear(16, 15), nn.Linear(15, 8, bias=False)
            )
        else:
            model = nn.Sequential(nn.Linear(15, 16), nn.Linear(16, 32))
        model.to(self.device_type)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=reduce_dtype
        )
        fsdp_kwargs = {
            "mesh": meshes[mesh_name],
            "mp_policy": mp_policy,
            "shard_placement_fn": lambda param: Shard(1)
            if param.ndim == 2 and param.shape[1] == 15
            else Shard(0),
        }
        for layer in model:
            fully_shard(layer, **fsdp_kwargs)
        fully_shard(model, **fsdp_kwargs)
        model.set_reduce_buffers_in_current_stream(reduce_buffers_in_current_stream)
        if all_reduce_hook:
            for layer in model:
                layer.set_all_reduce_hook(lambda tensor: None)
        # Free segments of earlier subtests, whose streams may be reused
        gc.collect()
        torch.cuda.empty_cache()
        # The second backward accumulates into the gradients of the first, so
        # its reduce outputs and casts are temporaries. With partial_reduce, the
        # first backward skips the all-reduce and keeps the partial reduce
        # output instead, so the second backward creates the gradients.
        for requires_all_reduce in (not partial_reduce, True):
            model.set_requires_all_reduce(requires_all_reduce)
            model(torch.randn(4, 15, device=self.device_type)).sum().backward()
            if not requires_all_reduce:
                # No state holds the partial reduce output, so it stays off
                # the current stream
                current_stream = torch.cuda.current_stream().cuda_stream
                for group in (
                    g
                    for module in (*model, model)
                    for g in module._get_fsdp_state()._fsdp_param_groups
                ):
                    self.assertIsNotNone(group._partial_reduce_output)
                    ptr = group._partial_reduce_output.data_ptr()
                    (segment,) = (
                        s
                        for s in torch.cuda.memory_snapshot()
                        if 0 <= ptr - s["address"] < s["total_size"]
                    )
                    self.assertNotEqual(segment["stream"], current_stream)
        # With the option, the gradients come from current-stream blocks, so
        # they can reuse memory freed there, e.g. activations. Without it, they
        # stay on FSDP's streams.
        segments = torch.cuda.memory_snapshot()
        current_stream = torch.cuda.current_stream().cuda_stream
        for fsdp_param in (
            fsdp_param
            for module in (*model, model)
            for param_group in module._get_fsdp_state()._fsdp_param_groups
            for fsdp_param in param_group.fsdp_params
        ):
            ptr = fsdp_param.sharded_param.grad.to_local().data_ptr()
            (segment,) = (
                s for s in segments if 0 <= ptr - s["address"] < s["total_size"]
            )
            on_current_stream = segment["stream"] == current_stream
            self.assertEqual(on_current_stream, reduce_buffers_in_current_stream)
            self.assertEqual(
                fsdp_param.sharded_grad_on_current_stream, on_current_stream
            )
        if not reduce_buffers_in_current_stream:
            return
        # Without an all-reduce or all-reduce hook, the temporaries are also
        # on the current stream, so nothing is allocated on the reduce-scatter
        # stream. A cast buffer whose gradients all need padding stays there,
        # which happens only on rank 1.
        if (
            mesh_name == "fsdp"
            and not all_reduce_hook
            and not (
                all_padded_group and reduce_dtype == torch.bfloat16 and self.rank == 1
            )
        ):
            rs_stream = model._get_fsdp_state()._comm_ctx.reduce_scatter_stream
            self.assertFalse(
                any(s["stream"] == rs_stream.cuda_stream for s in segments)
            )
        # In a backward with a post-accumulate-grad hook, FSDP holds the
        # gradients that the option allocated until the current stream waits
        # for the reduction, which manual finalization defers
        grad_ptrs = {
            fsdp_param.sharded_param.grad.to_local().untyped_storage().data_ptr()
            for module in (*model, model)
            for param_group in module._get_fsdp_state()._fsdp_param_groups
            for fsdp_param in param_group.fsdp_params
        }
        handle = model[0].weight.register_post_accumulate_grad_hook(lambda _: None)
        model.set_manual_backward_finalization(True)
        model(torch.randn(4, 15, device=self.device_type)).sum().backward()
        state_ctx = model._get_fsdp_state()._state_ctx
        held_ptrs = {grad.untyped_storage().data_ptr() for grad in state_ctx.held_grads}
        self.assertEqual(held_ptrs, grad_ptrs)
        model.finalize_backward()
        self.assertEqual(state_ctx.held_grads, [])
        handle.remove()

    def _get_peak_active_memory_mb(self) -> int:
        mem_stats = torch.get_device_module(self.device_type).memory_stats()
        # HPU uses different memory stat keys.
        if not TEST_HPU:
            return round(mem_stats["active_bytes.all.peak"] / 1e6)
        return round(mem_stats["MaxInUse"] / 1e6)

    def _get_curr_active_memory_mb(self) -> int:
        mem_stats = torch.get_device_module(self.device_type).memory_stats()
        # HPU uses different memory stat keys.
        if not TEST_HPU:
            return round(mem_stats["active_bytes.all.current"] / 1e6)
        return round(mem_stats["InUse"] / 1e6)

    def _register_optim_in_backward(
        self, model: torch.nn.Module, **optim_kwargs
    ) -> None:
        param_to_optim = {}
        for param in model.parameters():
            param_to_optim[param] = torch.optim.AdamW([param], **optim_kwargs)

        def optim_hook(param: torch.nn.Parameter) -> None:
            param_to_optim[param].step()
            param_to_optim[param].zero_grad()

        for param in model.parameters():
            param.register_post_accumulate_grad_hook(optim_hook)

    # This test is CUDA-specific because it relies on torch.cuda._sleep.
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "Uses torch.cuda._sleep")
    def test_grad_freed_by_hook_with_reduce_buffers_in_current_stream(self, device):
        """Post-accumulate-grad hooks free gradients while a slow reduce-scatter
        still has to use them. With free_own_grad, each hook frees its own
        gradient, which a backward without hooks allocated. With
        optimizer_step, a hook on one group runs an optimizer step and
        zero_grad over the whole model, which frees the gradients of the other
        groups. With ignored_param, a hook on a parameter that FSDP ignores
        frees the gradients of a group. The current stream must not reuse that
        memory before the reduction and the hook finish."""
        meshes = {
            "fsdp": init_device_mesh(self.device_type, (2,)),
            "hsdp_1x2": init_device_mesh(
                self.device_type, (1, 2), mesh_dim_names=("replicate", "shard")
            ),
        }
        self.run_subtests(
            {
                "mesh_name": list(meshes),
                "hook_kind": ["free_own_grad", "optimizer_step", "ignored_param"],
            },
            lambda mesh_name, hook_kind: self._test_grad_freed_by_hook(
                meshes[mesh_name], hook_kind
            ),
        )

    def _test_grad_freed_by_hook(self, mesh, hook_kind: str):
        dim = 2048
        sleep_cycles = int(100 * get_cycles_per_ms())
        # (data_ptr, nbytes) of the storages that the hooks free
        freed_storages: list[tuple[int, int]] = []
        # Freed storages in current-stream segments
        current_stream_storages: list[int] = []
        reusable_storages: list[int] = []
        kept: list[torch.Tensor] = []

        class OverwriteFreedMemory(torch.autograd.Function):
            # Stands in for the next layer's backward: checks that the current
            # stream cannot reuse a freed gradient block yet, then allocates on
            # the current stream and writes the memory
            @staticmethod
            def forward(ctx, x):
                return x.clone()

            @staticmethod
            def backward(ctx, grad):
                current_stream = torch.cuda.current_stream().cuda_stream
                segments = torch.cuda.memory_snapshot()
                for ptr, nbytes in freed_storages:
                    for segment in segments:
                        offset = ptr - segment["address"]
                        if (
                            not 0 <= offset < segment["total_size"]
                            or segment["stream"] != current_stream
                        ):
                            continue
                        current_stream_storages.append(ptr)
                        (block,) = (
                            b
                            for b in segment["blocks"]
                            if 0 <= ptr - b["address"] < b["size"]
                        )
                        if block["state"] != "active_allocated":
                            reusable_storages.append(ptr)
                    kept.append(torch.full((nbytes // 4,), 777.0, device=grad.device))
                freed_storages.clear()
                return grad

        class OverwriteModule(nn.Module):
            def forward(self, x):
                return OverwriteFreedMemory.apply(x)

        class SlowReduceScatter(DefaultReduceScatter):
            def __call__(self, *args, **kwargs):
                torch.cuda._sleep(sleep_cycles)
                return super().__call__(*args, **kwargs)

        class Scale(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x):
                return x * self.weight

        def free_grads(params) -> None:
            for param in params:
                if param.grad is not None:
                    storage = param.grad.to_local().untyped_storage()
                    freed_storages.append((storage.data_ptr(), storage.nbytes()))
                    param.grad = None

        def run(reduce_buffers_in_current_stream: bool) -> dict[str, torch.Tensor]:
            # Free the blocks of the previous run, which could take the
            # overwrite allocations
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(0)
            layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))
            modules = [layers[0], OverwriteModule(), layers[1], OverwriteModule()]
            ignored_params = set()
            if hook_kind == "ignored_param":
                # In backward, layers[2] reduces before the hook of
                # scale.weight runs, and the overwrite comes after it
                scale = Scale()
                modules.append(scale)
                ignored_params.add(scale.weight)
            model = nn.Sequential(*modules, layers[2]).to(self.device_type)
            for layer in layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(model, mesh=mesh, ignored_params=ignored_params)
            model.set_reduce_buffers_in_current_stream(reduce_buffers_in_current_stream)
            for module in (*layers, model):
                module.set_custom_reduce_scatter(SlowReduceScatter())
            torch.manual_seed(1 + self.rank)
            inputs = [torch.randn(32, dim, device=self.device_type) for _ in range(2)]
            tensors: dict[str, torch.Tensor] = {}
            if hook_kind == "free_own_grad":
                # The first backward has no hooks, so it allocates the
                # gradients that the hooks of the second backward free
                model(inputs[0]).sum().backward()
                torch.cuda.synchronize()

                def make_hook(name):
                    def hook(param):
                        tensors[f"{name}.grad"] = param.grad.to_local().clone()
                        free_grads([param])

                    return hook

                for name, param in model.named_parameters():
                    param.register_post_accumulate_grad_hook(make_hook(name))
            elif hook_kind == "ignored_param":
                model(inputs[0]).sum().backward()
                torch.cuda.synchronize()
                scale.weight.register_post_accumulate_grad_hook(
                    lambda _: free_grads(layers[2].parameters())
                )
            else:
                # layers[2] reduces before the hook of layers[1].weight frees its
                # gradients, and layers[0] after it
                optim = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)

                def hook(_):
                    optim.step()
                    free_grads(model.parameters())

                layers[1].weight.register_post_accumulate_grad_hook(hook)
                model(inputs[0]).sum().backward()
            model(inputs[1]).sum().backward()
            torch.cuda.synchronize()
            freed_storages.clear()
            kept.clear()
            for name, param in model.named_parameters():
                if not isinstance(param, DTensor):  # ignored parameter
                    continue
                tensors[name] = param.to_local().clone()
                if param.grad is not None:
                    tensors[f"{name}.grad"] = param.grad.to_local().clone()
            return tensors

        expected = run(reduce_buffers_in_current_stream=False)
        current_stream_storages.clear()
        actual = run(reduce_buffers_in_current_stream=True)
        if hook_kind != "optimizer_step":
            # The hooks free gradients that a backward without hooks
            # allocated on the current stream. With optimizer_step, the hook
            # exists in both backwards, so no gradient is on the current stream.
            self.assertGreater(len(current_stream_storages), 0)
        self.assertEqual(reusable_storages, [])
        self.assertEqual(actual.keys(), expected.keys())
        for name, tensor in expected.items():
            self.assertEqual(actual[name], tensor, msg=f"{name} differs")

    # This test is CUDA-specific because it relies on torch.cuda._sleep.
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "Uses torch.cuda._sleep")
    def test_hook_exception_with_reduce_buffers_in_current_stream(self, device):
        """An all-reduce hook or a post-accumulate-grad hook queues a slow
        write to a current-stream buffer on its stream and raises. The buffer
        is the reduce output, or a gradient that a backward without hooks
        allocated. After reset_iter_state, a new allocation that reuses the
        buffer must not be overwritten."""
        self.run_subtests(
            {"hook_kind": ["all_reduce_hook", "post_accumulate_grad_hook"]},
            self._test_hook_exception,
        )

    def _test_hook_exception(self, hook_kind: str):
        dim = 2048
        sleep_cycles = int(100 * get_cycles_per_ms())
        gc.collect()
        torch.cuda.empty_cache()
        model = nn.Sequential(*(nn.Linear(dim, dim) for _ in range(2)))
        model.to(self.device_type)
        for layer in model:
            fully_shard(layer)
        fully_shard(model)
        model.set_reduce_buffers_in_current_stream(True)
        inp = torch.randn(32, dim, device=self.device_type)
        # Load the kernels below now: loading a kernel module on first use can
        # synchronize the device and hide the race
        torch.full((1,), 777.0, device=self.device_type).add_(1)
        # (data_ptr, nbytes) of the buffer that the hook writes
        storages: list[tuple[int, int]] = []

        def write_and_raise(tensor: torch.Tensor) -> None:
            storage = tensor.untyped_storage()
            storages.append((storage.data_ptr(), storage.nbytes()))
            torch.cuda._sleep(sleep_cycles)
            tensor.add_(1)
            raise RuntimeError("hook failed")

        if hook_kind == "all_reduce_hook":
            model[1].set_all_reduce_hook(write_and_raise)
        else:
            model(inp).sum().backward()
            model[1].weight.register_post_accumulate_grad_hook(
                lambda param: write_and_raise(param.grad.to_local())
            )
        with self.assertRaisesRegex(RuntimeError, "hook failed"):
            model(inp).sum().backward()
        model.reset_iter_state()
        ((ptr, nbytes),) = storages
        # Blocks that earlier tests in this worker left free may come first in
        # best-fit order, and the buffer may have merged with a free neighbor,
        # so allocate until one overlaps the buffer. Once the free cached
        # memory is used up, the buffer was not released to the current stream.
        free_bytes = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        overwrites = []
        while not any(
            t.data_ptr() < ptr + nbytes and ptr < t.data_ptr() + t.nbytes
            for t in overwrites
        ):
            self.assertLess(len(overwrites) * nbytes, free_bytes)
            overwrites.append(torch.full((nbytes // 4,), 777.0, device=self.device_type))
        torch.cuda.synchronize()
        for tensor in overwrites:
            self.assertEqual(tensor, torch.full_like(tensor, 777.0))

    # This test is CUDA-specific because it relies on torch.cuda._sleep.
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "Uses torch.cuda._sleep")
    def test_slow_reduction_with_reduce_buffers_in_current_stream(self, device):
        """The reduce-scatters and the accumulations into the gradients are
        slow, and the current stream fills new allocations while they run. The
        buffers that the option allocates on the current stream must stay held
        until the comm streams finish with them:
        - accumulate: bf16 reduce into existing fp32 gradients over 4
          microbatches. The cast copies are temporaries that the accumulation
          reads.
        - async_wait_side_stream: HSDP with finalize_backward(async_op=True)
          and wait() on a side stream, after which the current stream
          allocates.
        Gradients and parameters must match the option off, and no fill may be
        overwritten."""
        self.run_subtests(
            {"case": ["accumulate", "async_wait_side_stream"]},
            self._test_slow_reduction,
        )

    def _test_slow_reduction(self, case: str):
        dim = 1024
        sleep_cycles = int(10 * get_cycles_per_ms())
        is_async = case == "async_wait_side_stream"
        if is_async:
            mesh = init_device_mesh(
                self.device_type, (1, 2), mesh_dim_names=("replicate", "shard")
            )
        else:
            mesh = init_device_mesh(self.device_type, (2,))
        num_microbatches = 1 if is_async else 4
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        fills: list[torch.Tensor] = []

        def fill_current_stream() -> None:
            # Sizes of one group's gradient buffers and their halves
            for numel in (dim * dim, dim * (dim + 1)):
                for fill_numel in (numel, numel // 2, numel // 4):
                    fills.append(torch.full((fill_numel,), 777.0, device=self.device_type))

        class Fill(torch.autograd.Function):
            # Stands in for the next layer's backward
            @staticmethod
            def forward(ctx, x):
                return x.view_as(x)

            @staticmethod
            def backward(ctx, grad):
                fill_current_stream()
                return grad

        class FillModule(nn.Module):
            def forward(self, x):
                return Fill.apply(x)

        class SlowReduceScatter(DefaultReduceScatter):
            def __call__(self, *args, **kwargs):
                torch.cuda._sleep(sleep_cycles)
                return super().__call__(*args, **kwargs)

        accumulate_sharded_grad = _fsdp_collectives._accumulate_sharded_grad

        def slow_accumulate_sharded_grad(*args, **kwargs):
            torch.cuda._sleep(sleep_cycles)
            return accumulate_sharded_grad(*args, **kwargs)

        def run(reduce_buffers_in_current_stream: bool) -> dict[str, torch.Tensor]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(0)
            layers = nn.ModuleList(
                [nn.Linear(dim, dim), nn.Linear(dim, dim + 1), nn.Linear(dim + 1, dim)]
            )
            model = nn.Sequential(
                layers[0], FillModule(), layers[1], FillModule(), layers[2]
            ).to(self.device_type)
            for module in (*layers, model):
                fully_shard(module, mesh=mesh, mp_policy=mp_policy)
                module.set_custom_reduce_scatter(SlowReduceScatter())
            model.set_reduce_buffers_in_current_stream(reduce_buffers_in_current_stream)
            model.set_manual_backward_finalization(is_async)
            optim = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
            torch.manual_seed(1 + self.rank)
            inputs = [
                torch.randn(256, dim, device=self.device_type)
                for _ in range(num_microbatches)
            ]
            tensors: dict[str, torch.Tensor] = {}
            for step in range(3):
                for inp in inputs:
                    model(inp).float().pow(2).mean().backward()
                if is_async:
                    handle = model.finalize_backward(async_op=True)
                    side_stream = torch.cuda.Stream()
                    side_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side_stream):
                        handle.wait()
                    fill_current_stream()
                    torch.cuda.current_stream().wait_stream(side_stream)
                torch.cuda.synchronize()
                for name, param in model.named_parameters():
                    tensors[f"step{step}.{name}.grad"] = param.grad.to_local().clone()
                optim.step()
                # Keep the gradients so the next step accumulates into them
                optim.zero_grad(set_to_none=False)
            for name, param in model.named_parameters():
                tensors[name] = param.to_local().clone()
            return tensors

        with mock.patch.object(
            _fsdp_collectives,
            "_accumulate_sharded_grad",
            slow_accumulate_sharded_grad,
        ):
            expected = run(reduce_buffers_in_current_stream=False)
            actual = run(reduce_buffers_in_current_stream=True)
        torch.cuda.synchronize()
        for fill in fills:
            self.assertEqual(fill, torch.full_like(fill, 777.0))
        for name, tensor in expected.items():
            self.assertEqual(actual[name], tensor, msg=f"{name} differs")


class TestFullyShardHSDPSyncCorrectness(FSDPTestContinuous):
    """Sync-correctness guards for HSDP+AR buffer lifetime.

    These tests exercise cases where the AR output buffer could be reclaimed
    too early by the caching allocator — specifically when `reduce_dtype !=
    orig_dtype`, so the dtype cast at `_fsdp_collectives.py:_to_dtype_if_needed`
    materializes a new tensor and makes the original AR buffer refless inside
    `foreach_reduce`.
    """

    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self) -> int:
        return min(4, torch.get_device_module(self.device_type).device_count())

    # This test is CUDA-specific because it relies on torch.cuda._sleep.
    @skip_if_lt_x_gpu(4)
    @unittest.skipIf(not TEST_CUDA, "HSDP sync correctness test is CUDA-only")
    def test_ar_buffer_lifetime_mixed_dtype(self, device):
        """Regression guard for PR #140044 (`[FSDP2] Fix CUDA sync for bf16
        HSDP AR, fp32 params`).

        Mechanism: under HSDP+AR when `reduce_dtype != orig_dtype`, the cast
        at `_to_dtype_if_needed(reduce_output, orig_dtype)` materializes a
        new tensor and leaves the original (bf16 / fp16) AR output buffer
        reachable only through `all_reduce_input` inside `foreach_reduce`.
        PR #140044's `_all_reduce_state` holds that ref across layers — which
        keeps the buffer off the caching allocator's free list. Without it,
        the allocator deterministically reuses the same physical block for
        every layer's reduce-scatter output; under slow AR, each layer's RS
        overwrites the shared block before the previous layer's AR has
        finished reading it, so all layers' sharded grads collapse to the
        last-executed layer's value.

        The test surfaces the race by injecting `torch.cuda._sleep` before
        `dist.all_reduce`, keeping the AR kernel active for ~50 ms on the
        AR stream. Sharded grads are compared against a fast-AR reference.

        Parametrized over dtype-mismatch configs so the guard covers the
        whole surface area of the bug (not just PR #140044's canonical
        bf16+fp32 setup).

        Passes on current code (PR #140044's `_all_reduce_state` / PR #179443's
        `comm_ctx.all_reduce_state`). Fails if cross-layer ref tracking is
        removed. See design doc in
        `agent_space/fsdp2_early_release_ar_buffer.md` and PR #180900.
        """
        mesh = init_device_mesh(
            self.device_type,
            (2, 2),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        self.run_subtests(
            {
                "mp_dtype": [torch.bfloat16, torch.float16],
                "use_custom_all_reduce": [False, True],
            },
            functools.partial(self._test_ar_buffer_lifetime_mixed_dtype, mesh),
        )

    def _test_ar_buffer_lifetime_mixed_dtype(
        self, mesh, mp_dtype: torch.dtype, use_custom_all_reduce: bool
    ):
        torch.manual_seed(0)
        # reduce_dtype = mp_dtype, orig_dtype = fp32 -> cast fires.
        mp = MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=mp_dtype)

        dim = 512
        model = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
        ).to(self.device_type, dtype=torch.float32)
        for layer in model:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)

        torch.manual_seed(42)
        inp = torch.randn(4, dim, device=self.device_type, dtype=torch.float32)

        def run_one(slow_ar: bool):
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None

            orig_all_reduce = dist.all_reduce

            def slow_all_reduce(*args, **kwargs):
                torch.get_device_module(self.device_type)._sleep(
                    int(50 * get_cycles_per_ms())
                )
                return orig_all_reduce(*args, **kwargs)

            if use_custom_all_reduce:
                custom_comm = mock.MagicMock(
                    side_effect=lambda tensor, group, op: slow_all_reduce(
                        tensor, group=group, op=op
                    )
                )
                for layer in model:
                    if isinstance(layer, nn.Linear):
                        layer.set_custom_all_reduce(custom_comm if slow_ar else None)

            patch_ctx = (
                mock.patch.object(dist, "all_reduce", slow_all_reduce)
                if slow_ar and not use_custom_all_reduce
                else contextlib.nullcontext()
            )
            with patch_ctx:
                out = model(inp)
                loss = out.sum()
                loss.backward()
            if use_custom_all_reduce and slow_ar:
                self.assertEqual(custom_comm.call_count, 3)

            return {
                name: (
                    p.grad.to_local().float().sum().item()
                    if hasattr(p.grad, "to_local")
                    else p.grad.float().sum().item()
                )
                for name, p in model.named_parameters()
                if p.grad is not None
            }

        ref = run_one(slow_ar=False)
        # Repeat the slow-AR run to flush out non-deterministic allocator
        # scheduling: the race depends on the allocator picking the freed
        # block for the next layer's RS, which may not fire on every call.
        for _ in range(3):
            slow = run_one(slow_ar=True)
            for name, ref_sum in ref.items():
                slow_sum = slow[name]
                # When the reduce-dtype RS-output block is shared across
                # layers (no `_all_reduce_state` ref holding it alive), slow
                # AR lets later-layer RSes overwrite the block before
                # earlier layers' AR completes → every layer's grad
                # collapses to the last-executed layer's value. Reference
                # values across the three layers differ by orders of
                # magnitude; any collapse shows up as a large mismatch here.
                self.assertFalse(
                    math.isnan(slow_sum),
                    lambda msg: f"{msg}\nNaN in slow-AR grad for {name}",
                )
                self.assertAlmostEqual(
                    slow_sum,
                    ref_sum,
                    delta=max(abs(ref_sum) * 1e-3, 1e-3),
                    msg=(
                        lambda msg: f"{msg}\nHSDP AR buffer lifetime regression ({mp_dtype}): "
                        f"grad sum for {name} differs under slow AR. "
                        f"reference={ref_sum:.4f}, slow={slow_sum:.4f}. "
                        f"All layers collapsing to the same value indicates "
                        f"the RS-output buffer is being reused across layers "
                        f"(see PR #140044, PR #180900)."
                    ),
                )

    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "HSDP sync correctness test is CUDA-only")
    def test_partial_repack_after_slow_all_reduce(self, device):
        # No input requires grad, so both post-backwards run in the final
        # callback. layer's finalize_backward releases its fp32 all-reduce
        # buffer (its bf16 sharded grads are casts), then aux repacks its
        # pending partial because aux.second first gets a gradient. The repack
        # must not reuse that buffer while the slowed all-reduce still uses it.
        class TwoLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(32, 32, bias=False)
                self.second = nn.Linear(32, 32, bias=False)

            def forward(self, inp, use_second=True):
                output = self.first(inp)
                return output + self.second(inp) if use_second else output

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = TwoLinear()
                self.aux = TwoLinear()

            def forward(self, inp, use_layer):
                output = self.aux(inp, use_second=use_layer)
                return output + self.layer(inp) if use_layer else output

        model = Model().to(self.device_type, torch.bfloat16)
        mesh = init_device_mesh(
            self.device_type,
            (2, self.world_size // 2),
            mesh_dim_names=("replicate", "shard"),
        )
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
        for module in (model.layer, model.aux, model):
            fully_shard(module, mesh=mesh, mp_policy=mp_policy)
        orig_all_reduce = dist.all_reduce

        def slow_all_reduce(*args, **kwargs):
            torch.cuda._sleep(int(50 * get_cycles_per_ms()))
            return orig_all_reduce(*args, **kwargs)

        with mock.patch.object(dist, "all_reduce", slow_all_reduce):
            for use_layer, value in ((False, 2.0), (True, 3.0)):
                model.set_requires_all_reduce(use_layer)
                inp = torch.full((1, 32), value, device=self.device_type).bfloat16()
                model(inp, use_layer).sum().backward()
        for module, expected in ((model.layer, (3, 3)), (model.aux, (5, 3))):
            for param, value in zip(module.parameters(), expected):
                actual = param.grad.full_tensor()
                self.assertEqual(actual, torch.full_like(actual, value))


class TestFullyShardAllReduceHookSyncCorrectness(FSDPTestContinuous):
    hw_classification = HardwareClassification.CUDA

    @property
    def world_size(self) -> int:
        return min(2, torch.get_device_module(self.device_type).device_count())

    # This test is CUDA-specific because it relies on torch.cuda._sleep.
    @skip_if_lt_x_gpu(2)
    @unittest.skipIf(not TEST_CUDA, "all-reduce hook sync test is CUDA-only")
    def test_all_reduce_hook_buffer_lifetime_mixed_dtype(self, device):
        # Without native HSDP, the all-reduce hook and the cast to orig_dtype
        # read the RS output on the hook stream. If nothing holds it past the
        # cast, the next RS (for the first linear) can reuse its block before
        # the slow hook finishes, and the last linear's grad reads that data.
        torch.manual_seed(0)
        dim = 512
        model = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
        ).to(self.device_type)
        # bf16 reduce with fp32 params, so the cast drops the last RS output ref
        mp = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
        )
        linears = [layer for layer in model if isinstance(layer, nn.Linear)]
        for linear in linears:
            fully_shard(linear, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
        torch.manual_seed(42 + self.rank)
        inp = torch.randn(4, dim, device=self.device_type)

        model(inp).sum().backward()
        ref_grads = [param.grad.to_local().clone() for param in model.parameters()]
        model.zero_grad()

        sleep_cycles = int(50 * get_cycles_per_ms())

        def slow_hook(output: torch.Tensor) -> None:
            torch.get_device_module(self.device_type)._sleep(sleep_cycles)

        for linear in linears:
            linear.set_all_reduce_hook(slow_hook)
        model(inp).sum().backward()
        for param, ref_grad in zip(model.parameters(), ref_grads):
            self.assertEqual(param.grad.to_local(), ref_grad)


instantiate_device_type_tests(
    TestFullyShardMemory,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestFullyShardHSDPSyncCorrectness,
    globals(),
    only_for=["cuda"],
)

instantiate_device_type_tests(
    TestFullyShardAllReduceHookSyncCorrectness,
    globals(),
    only_for=["cuda"],
)


if __name__ == "__main__":
    run_tests()
