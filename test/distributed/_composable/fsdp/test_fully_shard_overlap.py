# Owner(s): ["oncall: distributed"]

import contextlib
import copy
import functools
import unittest
from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    FSDPMeshInfo,
    ShardPlacementResult,
)
from torch.distributed.tensor import init_device_mesh, Shard
from torch.distributed.tensor.experimental import implicit_replication
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    skip_if_lt_x_gpu,
    skip_if_rocm_arch_multiprocess,
)
from torch.testing._internal.common_fsdp import (
    FSDPTestContinuous,
    patch_all_gather,
    patch_reduce_scatter,
)
from torch.testing._internal.common_utils import (
    get_cycles_per_ms,
    HardwareClassification,
    IS_LINUX,
    MI200_ARCH,
    run_tests,
    skipIfRocmVersionAtLeast,
    TEST_XPU,
    xfailIf,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
)


def _current_device(device: str) -> torch.device:
    # Use the current device for this rank, ignoring the injected primary index.
    return torch.device(torch.device(device).type)


def _time_fn(device: torch.device, fn: Callable):
    device_module = torch.get_device_module(device)
    start_event = device_module.Event(enable_timing=True)
    end_event = device_module.Event(enable_timing=True)
    dist.barrier()
    device_module.synchronize()
    start_event.record()
    fn()
    end_event.record()
    device_module.synchronize()
    return start_event.elapsed_time(end_event)


class TestFullyShardOverlap(FSDPTestContinuous):
    """
    NOTE: Testing stream overlap in PyTorch CI is tricky.

    One approach is to use CUDA sleeps to emulate kernels in each stream;
    however, ``torch.cuda._sleep`` requires inputs in units of cycles. The
    ``get_cycles_per_ms`` function to convert from ms to cycles is computed
    once and cached thereafter, which means that if there is variation later,
    the cached value may not be accurate. This leads to flakiness in CI.

    To address this, we relax the tests as simple sanity checks that the
    overlapped times are less than a non-overlapped baseline, but we do not
    test that the overlapped time is less than a precisely calculated time.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return min(2, torch.accelerator.device_count())

    # ROCm 10.1 removed the high-priority HW queues, leaving 4. Once earlier tests
    # in this class have created streams in the same FSDPTestContinuous worker,
    # the compute and comm streams can share a HW queue and lose the overlap.
    # The test passes when run alone or with GPU_MAX_HW_QUEUES=8.
    @skipIfRocmVersionAtLeast((10, 1))
    @skip_if_lt_x_gpu(2)
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/4463
    def test_fully_shard_training_overlap(self, device):
        device = _current_device(device)
        if not hasattr(torch.get_device_module(device), "_sleep"):
            self.skipTest("Sleep is not supported on this device")
        torch.manual_seed(42)

        # Use non-trivial comm. time but still shorter than compute time
        dim, num_linears, compute_sleep_ms, comm_sleep_ms = (4, 3, 25, 10)
        model = nn.Sequential(
            *[LinearWithSleep(dim, compute_sleep_ms) for _ in range(num_linears)]
        )
        ref_model = copy.deepcopy(model).to(device)
        for lin in model:
            if len(list(lin.parameters())) != 1:
                raise AssertionError("Expects only one weight")
            fully_shard(lin, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)

        orig_all_gather_into_tensor = dist.all_gather_single
        orig_reduce_scatter_tensor = dist.reduce_scatter_single
        comm_stream = torch.get_device_module(device).Stream()

        def delay_collective():
            # Share a stream so that all-gather and reduce-scatter block each
            # other like in `ProcessGroupNCCL`
            comm_stream.wait_stream(torch.get_device_module(device).current_stream())
            with torch.get_device_module(device).stream(comm_stream):
                torch.get_device_module(device)._sleep(
                    int(comm_sleep_ms * get_cycles_per_ms(device.type))
                )
            torch.get_device_module(device).current_stream().wait_stream(comm_stream)

        def delayed_all_gather(*args, **kwargs):
            delay_collective()
            return orig_all_gather_into_tensor(*args, **kwargs)

        def delayed_reduce_scatter(*args, **kwargs):
            delay_collective()
            return orig_reduce_scatter_tensor(*args, **kwargs)

        inp = torch.randn((2, dim), device=device.type)
        loss = model(inp).sum()  # warmup CUDA and allocator
        loss.backward()

        def ref_fwd():
            with patch_all_gather(delayed_all_gather):
                # Run dummy all-gathers per weight (which is one FSDP group)
                for lin in ref_model:
                    dummy_ag_output = torch.empty_like(lin.weight)
                    dummy_ag_input = torch.chunk(dummy_ag_output, self.world_size)[
                        self.rank
                    ]
                    dist.all_gather_single(dummy_ag_output, dummy_ag_input)
                return ref_model(inp)

        def fwd():
            with patch_all_gather(delayed_all_gather):
                model(inp)

        ref_fwd_time = _time_fn(device, ref_fwd)
        fwd_time = _time_fn(device, fwd)
        # Forward: only 1st all-gather is exposed
        # NOTE: Do not enforce the expected forward time due to flakiness in CI
        # expected_fwd_time = comm_sleep_ms + num_linears * compute_sleep_ms + buffer_ms
        self.assertLessEqual(fwd_time, ref_fwd_time)

        def ref_fwd_bwd():
            with patch_all_gather(delayed_all_gather):
                # Run dummy all-gathers per weight (which is one FSDP group)
                for lin in ref_model:
                    dummy_ag_output = torch.empty_like(lin.weight)
                    dummy_ag_input = torch.chunk(dummy_ag_output, self.world_size)[
                        self.rank
                    ]
                    dist.all_gather_single(dummy_ag_output, dummy_ag_input)
                loss = ref_model(inp).sum()
                # Run dummy all-gathers per weight again since we are
                # resharding after forward
                for lin in ref_model:
                    dummy_ag_output = torch.empty_like(lin.weight)
                    dummy_ag_input = torch.chunk(dummy_ag_output, self.world_size)[
                        self.rank
                    ]
                    dist.all_gather_single(dummy_ag_output, dummy_ag_input)
                loss.backward()
                # Run dummy reduce-scatters per weight
                for lin in ref_model:
                    dummy_rs_input = torch.empty_like(lin.weight)
                    dummy_rs_output = torch.chunk(dummy_rs_input, self.world_size)[
                        self.rank
                    ]
                    dist.reduce_scatter_single(dummy_rs_output, dummy_rs_input)

        def fwd_bwd():
            with (
                patch_all_gather(delayed_all_gather),
                patch_reduce_scatter(delayed_reduce_scatter),
            ):
                loss = model(inp).sum()
                loss.backward()

        ref_fwd_bwd_time = _time_fn(device, ref_fwd_bwd)
        fwd_bwd_time = _time_fn(device, fwd_bwd)
        # Backward: only 1st all-gather and last reduce-scatter are exposed;
        # double the backward compute since computing two gradients per layer
        # NOTE: Do not enforce the expected forward-backward time due to
        # flakiness in CI
        # expected_bwd_time = (
        #     comm_sleep_ms * 2 + num_linears * 2 * compute_sleep_ms + buffer_ms * 2
        # )
        self.assertLessEqual(fwd_bwd_time, ref_fwd_bwd_time)

    @skip_if_lt_x_gpu(2)
    def test_fully_shard_backward_comm_overlap(self, device):
        """Exercise backward with reduce-scatter sharing the shard process
        group and with reduce-scatter opted in to a dedicated process group via
        set_separate_reduce_scatter_group.

        Uses real compute (large matmuls) and real collectives (large
        parameter tensors) instead of CUDA sleeps.

        ref_bwd: RS forced back onto the shard PG (single communicator),
        serializing it with all-gather.

        fsdp_bwd: RS on its own communicator (the opt-in), enabling overlap.
        """
        device = _current_device(device)
        torch.manual_seed(42)

        # No timing is asserted below, so keep layers small to exercise both
        # shared-PG and separate-RS-PG backward paths quickly.
        dim, num_linears, batch = 256, 3, 4
        model = nn.Sequential(
            *[nn.Linear(dim, dim, bias=False) for _ in range(num_linears)]
        )
        for lin in model:
            fully_shard(lin, reshard_after_forward=True)
        fully_shard(model, reshard_after_forward=True)
        # Opt in: give reduce-scatter its own process group (the change under test)
        model.set_separate_reduce_scatter_group()

        optim = torch.optim.SGD(model.parameters(), lr=1e-2)
        inp = torch.randn((batch, dim), device=device.type)
        loss = model(inp).sum()
        loss.backward()
        with implicit_replication():
            optim.step()
        optim.zero_grad()  # warmup

        # Collect FSDP param groups to toggle PG config
        fsdp_param_groups = []
        for module in model.modules():
            state = fully_shard.state(module)
            if state is not None:
                fsdp_param_groups.extend(state._fsdp_param_groups)

        # The opt-in created a dedicated RS group per mesh (distinct from shard)
        for pg in fsdp_param_groups:
            self.assertIsNotNone(pg.mesh_info.reduce_scatter_process_group)
            self.assertIsNot(
                pg.mesh_info.reduce_scatter_process_group,
                pg.mesh_info.shard_process_group,
            )

        # ref_bwd: force RS to use the same PG as AG (serialized)
        saved_rs_pgs = []
        for pg in fsdp_param_groups:
            saved_rs_pgs.append(pg.mesh_info.reduce_scatter_process_group)
            pg.mesh_info.reduce_scatter_process_group = pg.mesh_info.shard_process_group

        def ref_bwd():
            loss = model(inp).sum()
            loss.backward()
            with implicit_replication():
                optim.step()
            optim.zero_grad()

        _time_fn(device, ref_bwd)

        # Restore separate PGs for fsdp_bwd
        for pg, saved_pg in zip(fsdp_param_groups, saved_rs_pgs):
            pg.mesh_info.reduce_scatter_process_group = saved_pg

        def fsdp_bwd():
            loss = model(inp).sum()
            loss.backward()
            with implicit_replication():
                optim.step()
            optim.zero_grad()

        # Exercise both shared-PG and separate-RS-PG backward paths. We do not
        # assert timing here since real collective overlap is hardware/backend
        # sensitive.
        _time_fn(device, fsdp_bwd)

    @skip_if_lt_x_gpu(2)
    def test_set_separate_reduce_scatter_group(self, device):
        """Reduce-scatter shares the shard PG by default; enabling gives it a
        dedicated PG (one communicator shared across same-rank-set meshes), and
        disabling resets to the shared PG."""
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).to(
            _current_device(device)
        )
        for lin in model:
            fully_shard(lin)
        fully_shard(model)
        param_groups = []
        for module in model.modules():
            state = fully_shard.state(module)
            if state is not None:
                param_groups.extend(state._fsdp_param_groups)

        def _assert_shares_all_gather():
            for pg in param_groups:
                self.assertIsNone(pg.mesh_info.reduce_scatter_process_group)
                self.assertIs(
                    pg._reduce_scatter_process_group,
                    pg.mesh_info.shard_process_group,
                )

        # Default shares the all-gather (shard) PG
        _assert_shares_all_gather()

        # Enable: one dedicated PG shared across same-rank-set meshes (dedup),
        # distinct from the shard PG
        model.set_separate_reduce_scatter_group()
        rs_pgs = {id(pg.mesh_info.reduce_scatter_process_group) for pg in param_groups}
        self.assertEqual(len(rs_pgs), 1)  # one communicator for the single rank set
        for pg in param_groups:
            self.assertIsNotNone(pg.mesh_info.reduce_scatter_process_group)
            self.assertIs(
                pg._reduce_scatter_process_group,
                pg.mesh_info.reduce_scatter_process_group,
            )
            self.assertIsNot(
                pg._reduce_scatter_process_group, pg.mesh_info.shard_process_group
            )

        # Disable: reset back to sharing the shard PG
        model.set_separate_reduce_scatter_group(False)
        _assert_shares_all_gather()

    @unittest.skipIf(IS_LINUX, "https://github.com/pytorch/pytorch/issues/131081")
    @skip_if_lt_x_gpu(2)
    def test_fully_shard_post_optim_event_overlap(self, device):
        device = _current_device(device)
        if not hasattr(torch.get_device_module(device), "_sleep"):
            self.skipTest("Sleep is not supported on this device")
        torch.manual_seed(42)

        # Use non-trivial comm. time but still shorter than compute time
        dim, compute_sleep_ms, comm_sleep_ms = (4, 25, 10)
        # Define the model to have a high-compute linear followed by a
        # low-compute linear, where only the low-compute linear uses FSDP
        model = nn.Sequential(
            LinearWithSleep(dim, compute_sleep_ms), nn.Linear(dim, dim)
        ).to(device)
        fully_shard(model[1], reshard_after_forward=False)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

        orig_all_gather_into_tensor = dist.all_gather_single

        def delayed_all_gather(*args, **kwargs):
            torch.get_device_module(device)._sleep(
                int(comm_sleep_ms * get_cycles_per_ms(device.type))
            )
            return orig_all_gather_into_tensor(*args, **kwargs)

        inp = torch.randn((2, dim), device=device)

        def run_train_steps(num_iters: int, use_post_optim_event: bool):
            for _ in range(num_iters):
                optim.zero_grad()
                with patch_all_gather(delayed_all_gather):
                    loss = model(inp).sum()
                loss.backward()
                with implicit_replication():
                    optim.step()
                if use_post_optim_event:
                    post_optim_event = (
                        torch.get_device_module(device).current_stream().record_event()
                    )
                    model[1].set_post_optim_event(post_optim_event)

        run_train_steps(1, False)  # warmup CUDA and allocator
        num_iters = 5
        baseline_time = _time_fn(
            device, functools.partial(run_train_steps, num_iters, False)
        )
        test_time = _time_fn(
            device, functools.partial(run_train_steps, num_iters, True)
        )

        buffer_ms = 4  # CPU delays and copies
        # Baseline: FSDP all-gather is exposed since the FSDP module waits for
        # the current stream and hence the high-compute linear
        self.assertLessEqual(
            baseline_time,
            num_iters * (3 * compute_sleep_ms + comm_sleep_ms + buffer_ms),
        )
        # Test: FSDP all-gather is overlapped with the high-compute linear
        # since the FSDP module only waits for the post-optim event (except on
        # the 1st iteration when no event has been recorded)
        expected_test_time = (
            num_iters * (3 * compute_sleep_ms + buffer_ms) + comm_sleep_ms
        )
        self.assertLessEqual(test_time, expected_test_time)
        # Since `get_cycles_per_ms` uses lru cache, there may be some variance
        # between the initially determined cycles vs. the current cycles per
        # ms, so we relax the baseline check to just that it is greater than
        # the test time rather than the expected test time
        self.assertGreater(baseline_time, test_time)


class Matmul(torch.autograd.Function):
    # Use CUDA sleeps to emulate compute time
    @staticmethod
    def forward(ctx, input: torch.Tensor, weight: torch.Tensor, sleep_ms: int):
        ctx.save_for_backward(input, weight)
        ctx.sleep_ms = sleep_ms
        torch.get_device_module(input.device)._sleep(
            int(sleep_ms * get_cycles_per_ms(input.device.type))
        )
        return input @ weight

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (input, weight) = ctx.saved_tensors
        torch.get_device_module(input.device)._sleep(
            int(2 * ctx.sleep_ms * get_cycles_per_ms(input.device.type))
        )
        grad_input = grad_output @ weight.T
        grad_weight = input.T @ grad_output
        return grad_input, grad_weight, None


class LinearWithSleep(nn.Module):
    def __init__(self, dim: int, sleep_ms: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn((dim, dim)))
        self.sleep_ms = sleep_ms

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.relu(Matmul.apply(x, self.weight, self.sleep_ms))


class TestFullyShardPerParamMeshOverlap(FSDPTestContinuous):
    hw_classification = HardwareClassification.ACCELERATOR

    @property
    def world_size(self) -> int:
        return min(4, torch.accelerator.device_count())

    @staticmethod
    @contextlib.contextmanager
    def _delayed_foreach_reduce(device: torch.device, sleep_ms: int):
        """Inject a CUDA sleep after each reduce-scatter / all-reduce.

        Each process group gets its own delay stream so that delays for
        different groups run concurrently (just like real NCCL ops on
        separate communicators).  The event returned to FSDP is replaced
        with a delayed event on this per-group stream.

        This amplifies the difference between per-group and shared RS
        state:
        - Per-group RS state: the compute stream waits only on its own
          group's delayed event, so dp and efsdp delays overlap.
        - Shared RS state: the compute stream waits on *all* groups'
          delayed events, serializing the dp and efsdp delays.
        """
        import torch.distributed.fsdp._fully_shard._fsdp_param_group as _pg_mod

        device_module = torch.get_device_module(device)
        orig = _pg_mod.foreach_reduce
        # One delay stream per process group so that sleeps for different
        # groups (e.g. dp vs efsdp reduce-scatter) execute in parallel,
        # mirroring how real NCCL ops on separate communicators overlap.
        delay_streams: dict[dist.ProcessGroup, torch.Stream] = {}

        def wrapped(
            fsdp_params,
            unsharded_grads,
            reduce_scatter_group,
            reduce_scatter_stream,
            *args,
            **kwargs,
        ):
            result = orig(
                fsdp_params,
                unsharded_grads,
                reduce_scatter_group,
                reduce_scatter_stream,
                *args,
                **kwargs,
            )
            rs_input, rs_event, post_reduce_stream, *rest = result
            if reduce_scatter_group not in delay_streams:
                delay_streams[reduce_scatter_group] = device_module.Stream()
            ds = delay_streams[reduce_scatter_group]
            ds.wait_event(rs_event)
            with device_module.stream(ds):
                device_module._sleep(int(sleep_ms * get_cycles_per_ms(device.type)))
                delayed_event = ds.record_event()
            return (rs_input, delayed_event, post_reduce_stream, *rest)

        dist.barrier()
        _pg_mod.foreach_reduce = wrapped
        try:
            yield
        finally:
            dist.barrier()
            _pg_mod.foreach_reduce = orig

    # Hangs on MI200: RCCL deadlocks when three communicators make
    # progress concurrently (https://github.com/ROCm/rccl/issues/2191).
    # ROCm 10.1 removes high priority queue, which reduces the total number of queues
    # from 8 (4 high + 4 normal) to 4 (4 normal), causing some streams can't overlap
    @skipIfRocmVersionAtLeast((10, 1))
    @skip_if_rocm_arch_multiprocess(MI200_ARCH)
    @skip_if_lt_x_gpu(4)
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/4463
    def test_fully_shard_per_param_mesh_training_overlap(self, device):
        self._test_per_param_mesh_overlap(device, simulate_no_grad_input=False)

    # Hangs on MI200: RCCL deadlocks when three communicators make
    # progress concurrently (https://github.com/ROCm/rccl/issues/2191).
    # ROCm 10.1 removes high priority queue, which reduces the total number of queues
    # from 8 (4 high + 4 normal) to 4 (4 normal), causing some streams can't overlap
    @skipIfRocmVersionAtLeast((10, 1))
    @skip_if_rocm_arch_multiprocess(MI200_ARCH)
    @skip_if_lt_x_gpu(4)
    @xfailIf(TEST_XPU)  # https://github.com/intel/torch-xpu-ops/issues/4463
    def test_fully_shard_per_param_mesh_no_grad_input_overlap(self, device):
        self._test_per_param_mesh_overlap(device, simulate_no_grad_input=True)

    def _test_per_param_mesh_overlap(self, device, simulate_no_grad_input: bool):
        """Verify per-param-group reduce-scatter state avoids cross-group
        serialization in per-param-mesh FSDP with expert parallelism.

        When ``simulate_no_grad_input`` is True, block inputs are detached so
        that autograd's RegisterPostBackwardFunction nodes are never inserted,
        exercising the safety-net path in _root_post_backward_final_callback.
        """
        import types

        from torch.distributed._composable.replicate_with_fsdp import replicate

        device = _current_device(device)
        if not hasattr(torch.get_device_module(device), "_sleep"):
            self.skipTest("Sleep is not supported on this device")
        ep_degree = 2
        efsdp_size = self.world_size // ep_degree
        comm_sleep_ms = 25
        world_mesh = init_device_mesh(
            device.type,
            (self.world_size,),
            mesh_dim_names=("world",),
        )
        dp_mesh = world_mesh._unflatten(0, (self.world_size,), ("fsdp",))["fsdp"]
        sparse_mesh = dp_mesh._unflatten(0, (efsdp_size, ep_degree), ("efsdp", "ep"))
        ep_mesh = sparse_mesh["ep"]
        dp_mesh_info = FSDPMeshInfo(mesh=dp_mesh, shard_mesh_dim=0)
        efsdp_mesh_info = FSDPMeshInfo(mesh=sparse_mesh["efsdp"], shard_mesh_dim=0)
        model_args = ModelArgs(
            n_layers=10,
            vocab_size=1024,
            max_seq_len=64,
            dim=256,
            n_heads=16,
            dropout_p=0.0,
            num_experts=2,
        )
        inp = torch.randint(
            0,
            model_args.vocab_size,
            (2, model_args.max_seq_len),
            device=device.type,
        )

        def _build_fsdp_model():
            torch.manual_seed(42)
            model = Transformer(model_args)
            Transformer.parallelize(
                model, tp_mesh=None, use_seq_parallel=False, ep_mesh=ep_mesh
            )
            for block in model.layers:
                expert_params = set(block.expert_layer.experts.parameters())

                def _shard_placement_fn(param, _expert_params=expert_params):
                    if param in _expert_params:
                        return ShardPlacementResult(
                            placement=Shard(0), mesh_info=efsdp_mesh_info
                        )
                    return ShardPlacementResult(
                        placement=Shard(0), mesh_info=dp_mesh_info
                    )

                fully_shard(block, mesh=dp_mesh, shard_placement_fn=_shard_placement_fn)
            fully_shard(
                [model.tok_embeddings, model.norm, model.output],
                mesh=dp_mesh,
                reshard_after_forward=True,
            )
            fully_shard(model, mesh=dp_mesh, reshard_after_forward=True)
            blocks = model.layers
            for i in range(len(blocks) - 1):
                blocks[i].set_modules_to_forward_prefetch([blocks[i + 1]])
            for i in range(1, len(blocks)):
                blocks[i].set_modules_to_backward_prefetch([blocks[i - 1]])
            return model

        def _build_replicate_model():
            torch.manual_seed(42)
            model = Transformer(model_args)
            Transformer.parallelize(
                model, tp_mesh=None, use_seq_parallel=False, ep_mesh=ep_mesh
            )
            for block in model.layers:
                expert_params = set(block.expert_layer.experts.parameters())
                replicate(block, mesh=dp_mesh, ignored_params=expert_params)
            replicate([model.tok_embeddings, model.norm, model.output], mesh=dp_mesh)
            replicate(model, mesh=dp_mesh)
            return model

        # Warm up both models without sleep, then measure under
        # _delayed_foreach_reduce so the delay applies uniformly to
        # foreach_reduce (all-reduce for replicate, reduce-scatter for FSDP).
        # --- replicate + EP (baseline) ---
        rep_model = _build_replicate_model()

        def rep_fwd_bwd():
            rep_model(inp).sum().backward()  # noqa: F821

        for _ in range(2):
            rep_fwd_bwd()
            rep_model.zero_grad(set_to_none=True)
        with self._delayed_foreach_reduce(device, comm_sleep_ms):
            rep_time = _time_fn(device, rep_fwd_bwd)
        rep_model.zero_grad(set_to_none=True)
        del rep_model
        # --- FSDP + EP ---
        fsdp_model = _build_fsdp_model()

        if simulate_no_grad_input:
            # Detach inputs to each block so that autograd's
            # RegisterPostBackwardFunction nodes are never inserted,
            # forcing the safety-net path in
            # _root_post_backward_final_callback.
            def _no_grad_input_forward(self, tokens):
                h = self.tok_embeddings(tokens)
                h = h + self.pos_embeddings(
                    torch.arange(tokens.size(1), device=tokens.device)
                )
                for layer in self.layers:
                    h = h + layer(h.detach())
                h = self.norm(h)
                return self.output(h).float()

            fsdp_model.forward = types.MethodType(_no_grad_input_forward, fsdp_model)

        def fsdp_fwd_bwd():
            fsdp_model(inp).sum().backward()

        for _ in range(2):
            fsdp_fwd_bwd()
            fsdp_model.zero_grad(set_to_none=True)
        with self._delayed_foreach_reduce(device, comm_sleep_ms):
            fsdp_time = _time_fn(device, fsdp_fwd_bwd)
        fsdp_model.zero_grad(set_to_none=True)
        # replicate: 1 all-reduce/block → ~N+2 serialized waits.
        # FSDP: 2 reduce-scatters/block (dp + efsdp).
        #   Per-group RS state: dp reduce-scatter overlaps with efsdp's
        #     wait → ~N+2 waits ≈ replicate (ratio ≈ 1.0).
        #   Shared RS state: both reduce-scatters serialize → ~2N+2
        #     waits → ratio ≈ (2N+2)/(N+2) → 1.83 for N=10.
        self.assertLess(
            fsdp_time / rep_time,
            1.5,
            lambda msg: f"{msg}\nFSDP/replicate ratio {fsdp_time / rep_time:.2f} >= 1.5; "
            f"per-group RS state may not be preventing cross-group stalls",
        )


instantiate_device_type_tests(
    TestFullyShardOverlap,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
instantiate_device_type_tests(
    TestFullyShardPerParamMeshOverlap,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)


if __name__ == "__main__":
    run_tests()
