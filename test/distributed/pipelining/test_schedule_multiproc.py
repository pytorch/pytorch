# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]
import copy
import logging
import os
import weakref
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
from unittest import mock

from model_registry import (
    ConditionalGradStack,
    FlexAttentionTransformer,
    ModelWithKwargs,
    MultiMLP,
    MultiMLPKwargs,
    MultiMLPWithDw,
)
from schedule_registry import (
    ScheduleUnbalanced,
    ScheduleVShaped,
    ScheduleWithReorderedB,
    ScheduleWithW,
)

import torch
import torch.distributed as dist
import torch.distributed.config as dist_config
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.pipelining import (
    _ScheduleForwardOnly,
    pipeline,
    PipelineStage,
    PipelineStageInfo,
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleInterleavedZeroBubble,
    ScheduleLoopedBFS,
    ScheduleZBVZeroBubble,
)
from torch.distributed.pipelining.microbatch import split_args_kwargs_into_chunks
from torch.distributed.pipelining.schedules import (
    _Action,
    _PipelineContext,
    _PipelineScheduleRuntime,
    _wait_batch_p2p,
    FORWARD,
    OVERLAP_F_B,
    PipelineScheduleMulti,
    UNSHARD,
)
from torch.distributed.pipelining.stage import _PipelineStageBase
from torch.nn.attention.flex_attention import BlockMask, create_block_mask
from torch.nn.modules.loss import MSELoss
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    requires_accelerator_dist_backend,
    requires_nccl,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    check_leaked_tensors,
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skip_but_pass_in_sandcastle_if,
    TEST_MULTIACCELERATOR,
)


logger = logging.getLogger(__name__)

d_hid = 512
batch_size = 64
none_grad_d_hid = 32
none_grad_microbatches = 8
torch.manual_seed(0)
device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"
backend = dist.get_default_backend_for_device(device_type)


@dataclass
class PipelineTestConfig:
    world_size: int
    device: torch.device
    rank: int


def setup_models_and_data(
    config: PipelineTestConfig, n_layers=None, model_class=MultiMLP
):
    """Setup models, input data, target data, and loss function."""
    if n_layers is None:
        n_layers = config.world_size

    full_mod = model_class(d_hid, n_layers=n_layers)
    full_mod.to(config.device)
    ref_mod = copy.deepcopy(full_mod)

    x = torch.randn(batch_size, d_hid, device=config.device)
    with torch.no_grad():
        y = ref_mod(x)
        target = y + torch.randn(batch_size, d_hid, device=config.device)

    loss_fn = torch.nn.MSELoss(reduction="sum")
    return full_mod, ref_mod, x, target, loss_fn


def create_single_stage_pipeline(
    config: PipelineTestConfig, mod, x, chunks, use_tracer=True
):
    """Create a single-stage pipeline using either tracer or manual stage creation."""
    if use_tracer:
        x_mb = x.chunk(chunks)[0]
        split_spec = mod.split_spec if hasattr(mod, "split_spec") else None
        pipe = pipeline(mod, mb_args=(x_mb,), split_spec=split_spec)
        stage = pipe.build_stage(config.rank, config.device)
        stage_module = pipe.get_stage_module(config.rank)
        return stage, stage_module, [stage_module]
    else:
        # Manual stage creation
        submod_name = f"layers.{config.rank}"
        stage_module = mod.get_submodule(submod_name)
        stage = PipelineStage(
            stage_module, config.rank, config.world_size, config.device
        )
        return stage, stage_module, [stage_module]


def create_multi_stage_pipeline(
    config: PipelineTestConfig, mod, stages_per_rank, n_stages, stage_indices=None
):
    """Create multiple pipeline stages for interleaved schedules."""
    if stage_indices is None:
        stage_indices = [
            config.rank + i * config.world_size for i in range(stages_per_rank)
        ]

    submod_names = [f"layers.{i}" for i in stage_indices]
    stage_modules = [mod.get_submodule(submod_name) for submod_name in submod_names]
    stages = [
        PipelineStage(stage_module, stage_idx, n_stages, config.device)
        for stage_module, stage_idx in zip(stage_modules, stage_indices, strict=True)
    ]
    return stages, stage_modules, submod_names


def run_reference_model(ref_mod, x, target, loss_fn, num_iterations=2, **kwargs):
    """Run reference model for specified iterations and return final output and loss."""
    ref_out = None
    ref_loss = None

    for _ in range(num_iterations):
        ref_mod.zero_grad()
        ref_out = ref_mod(x, **kwargs)
        ref_loss = loss_fn(ref_out, target)
        ref_loss.backward()

    return ref_out, ref_loss


def check_gradients(
    config: PipelineTestConfig,
    stage_modules,
    ref_mod,
    submod_names=None,
    rtol=1e-5,
    atol=4e-5,
):
    """Check that gradients match between pipeline stages and reference model using flexible comparison."""

    def grad_check(grad1, grad2, param_name, rtol, atol, tolerance=0.05):
        if grad1 is None and grad2 is None:
            return
        if grad1 is None or grad2 is None:
            raise AssertionError(
                f"One gradient is None for {param_name}: {grad1} vs {grad2}"
            )
        try:
            torch.testing.assert_close(grad1, grad2, rtol=rtol, atol=atol)
        except AssertionError:
            print(
                f"Numerical issues detected for {param_name}: param grad {grad1} vs ref grad {grad2}"
            )
            raise

    if submod_names is None:
        # Single stage case - need to detect tracer vs manual pipeline
        stage_modules = [stage_modules]

        # Try to detect if this is a tracer-based pipeline by checking if parameter exists in ref_mod
        sample_param_name = next(iter(stage_modules[0].named_parameters()))[0]
        try:
            # Try to get parameter directly from reference model (tracer-based)
            ref_mod.get_parameter(sample_param_name)
            is_tracer_based = True
        except AttributeError:
            # Parameter doesn't exist at root level, must be manual pipeline
            is_tracer_based = False

        if is_tracer_based:
            # Tracer-based pipeline: parameter names are full paths from root model
            for name, p in stage_modules[0].named_parameters():
                ref_p = ref_mod.get_parameter(name)
                grad_check(p.grad, ref_p.grad, name, rtol, atol)
        else:
            # Manual pipeline: parameter names are local to the submodule
            submod_name = f"layers.{config.rank}"
            ref_submod = ref_mod.get_submodule(submod_name)
            for name, p in stage_modules[0].named_parameters():
                ref_p = ref_submod.get_parameter(name)
                grad_check(p.grad, ref_p.grad, f"{submod_name}.{name}", rtol, atol)
    else:
        # Multi-stage case - always use submodule approach
        for stage_module, submod_name in zip(stage_modules, submod_names):
            ref_submod = ref_mod.get_submodule(submod_name)
            for name, p in stage_module.named_parameters():
                ref_p = ref_submod.get_parameter(name)
                grad_check(p.grad, ref_p.grad, f"{submod_name}.{name}", rtol, atol)


def zero_gradients(stage_modules):
    """Zero gradients for all stage modules."""
    if not isinstance(stage_modules, list):
        stage_modules = [stage_modules]
    for stage_module in stage_modules:
        stage_module.zero_grad()


def none_grad_loss(output, target):
    return torch.nn.functional.mse_loss(output[0], target, reduction="sum")


def make_none_grad_flags(pattern: str, device: torch.device) -> torch.Tensor:
    values = [False] + [True] * (none_grad_microbatches - 1)
    if pattern == "first_true_then_false":
        values = [True] + [False] * (none_grad_microbatches - 1)
    chunk = batch_size // none_grad_microbatches
    return torch.cat(
        [
            torch.full((chunk, 1), value, dtype=torch.bool, device=device)
            for value in values
        ]
    )


def assert_recv_buffers_drained(test_case, stages: list[_PipelineStageBase]) -> None:
    """Assert that a completed pipeline step transferred every recv buffer."""
    for stage in stages:
        for recv_info_by_chunk in (stage.args_recv_info, stage.grad_recv_info):
            for recv_infos in recv_info_by_chunk.values():
                for info in recv_infos:
                    test_case.assertIsNone(info.buffer)


def setup_none_grad_model_and_data(config: PipelineTestConfig, n_layers: int):
    torch.manual_seed(0)
    mod = ConditionalGradStack(none_grad_d_hid, n_layers).to(config.device)
    ref_mod = copy.deepcopy(mod)
    x = torch.randn(batch_size, none_grad_d_hid, device=config.device)
    target = torch.randn(batch_size, none_grad_d_hid, device=config.device)
    return mod, ref_mod, x, target


def run_none_grad_reference(ref_mod, x, flag, target) -> None:
    ref_mod.zero_grad()
    for x_mb, flag_mb, target_mb in zip(
        torch.tensor_split(x, none_grad_microbatches),
        torch.tensor_split(flag, none_grad_microbatches),
        torch.tensor_split(target, none_grad_microbatches),
        strict=True,
    ):
        none_grad_loss(ref_mod(x_mb, flag_mb), target_mb).backward()


def step_with_optional_pre_split(
    schedule,
    num_microbatches,
    args=(),
    kwargs=None,
    target=None,
    losses=None,
    return_outputs=True,
    pre_split=False,
):
    kwargs = kwargs or {}
    if not pre_split:
        return schedule.step(
            *args,
            target=target,
            losses=losses,
            return_outputs=return_outputs,
            **kwargs,
        )

    step_kwargs = {
        "losses": losses,
        "return_outputs": return_outputs,
    }
    if args or kwargs:
        arg_mbs, kwarg_mbs = split_args_kwargs_into_chunks(
            args,
            kwargs,
            num_microbatches,
        )
        if args:
            step_kwargs["arg_mbs"] = arg_mbs
        if kwargs:
            step_kwargs["kwarg_mbs"] = kwarg_mbs
    if target is not None:
        step_kwargs["target_mbs"] = list(torch.tensor_split(target, num_microbatches))

    return schedule.step(**step_kwargs)


@contextmanager
def assert_explicit_forward_wait_ownership(test_case, stages):
    """Check that each explicit wait releases its forward-send storage."""
    storage_refs = {}
    released = set()
    released_while_stage_owned = set()
    with ExitStack() as stack:
        for stage in stages:
            stage_index = stage.stage_index
            original_get_fwd_send_ops = stage.get_fwd_send_ops
            original_release_fwd_send_outputs = stage.release_fwd_send_outputs

            def get_fwd_send_ops(
                microbatch_index,
                *,
                _stage_index=stage_index,
                _original=original_get_fwd_send_ops,
            ):
                ops = _original(microbatch_index)
                storage_refs[(_stage_index, microbatch_index)] = [
                    weakref.ref(op.tensor.untyped_storage()) for op in ops
                ]
                return ops

            def release_fwd_send_outputs(
                microbatch_index,
                *,
                _stage=stage,
                _stage_index=stage_index,
                _original=original_release_fwd_send_outputs,
            ):
                key = (_stage_index, microbatch_index)
                refs = storage_refs[key]
                if microbatch_index in _stage._forward_chunk_states:
                    test_case.assertTrue(all(ref() is not None for ref in refs))
                    released_while_stage_owned.add(key)
                _original(microbatch_index)
                test_case.assertTrue(all(ref() is None for ref in refs))
                released.add(key)

            stack.enter_context(
                mock.patch.object(
                    stage, "get_fwd_send_ops", side_effect=get_fwd_send_ops
                )
            )
            stack.enter_context(
                mock.patch.object(
                    stage,
                    "release_fwd_send_outputs",
                    side_effect=release_fwd_send_outputs,
                )
            )
        yield released_while_stage_owned

    test_case.assertEqual(released, storage_refs.keys())


def create_packed_document_block_mask(
    positions: torch.Tensor, num_heads: int
) -> BlockMask:
    doc_ids = torch.cumsum((positions == 0).int(), dim=1) - 1

    def document_causal_mask(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    batch_size, seq_len = positions.shape
    return create_block_mask(
        document_causal_mask,
        B=batch_size,
        H=num_heads,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=positions.device,
        compute_dq_write_order=True,
        dq_kv_order=True,
    )


class ScheduleTest(MultiProcContinuousTest):
    world_size = 4

    @requires_nccl()
    @skip_if_lt_x_gpu(4)
    def test_fsdp_train_eval_cuda_graph_lifetimes(self):
        torch.cuda.set_device(self.rank)
        device = torch.device("cuda", self.rank)
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("pp", "dp"))
        pp_mesh, dp_mesh = mesh["pp"], mesh["dp"]
        pp_rank = pp_mesh.get_local_rank()
        torch.manual_seed(42)
        modules = [torch.nn.Linear(8, 8, device=device) for _ in range(4)]
        inputs = torch.randn(16, 8, device=device)
        target = torch.randn(16, 8, device=device)
        example = torch.empty(4, 8, device=device)
        hidden_example = example.detach().requires_grad_()
        stages = []
        for index in (pp_rank, pp_rank + 2):
            module = modules[index]
            fully_shard(module, mesh=dp_mesh, reshard_after_forward=False)
            stages.append(
                PipelineStage(
                    module,
                    index,
                    4,
                    device,
                    group=pp_mesh.get_group(),
                    input_args=example if index == 0 else hidden_example,
                    output_args=hidden_example,
                    input_grads=(None,) if index == 0 else (example,),
                    output_grads=(None,) if index == 3 else (example,),
                )
            )
        schedule = ScheduleInterleaved1F1B(
            stages, 4, loss_fn=MSELoss(), scale_grads=False
        )

        def train_step():
            for stage in stages:
                stage.submod.zero_grad(set_to_none=False)
            schedule.step(
                *((inputs,) if pp_rank == 0 else ()),
                target=target if pp_rank == 1 else None,
                return_outputs=False,
            )

        def eval_step():
            with torch.no_grad():
                schedule.eval(
                    *((inputs,) if pp_rank == 0 else ()), return_outputs=False
                )

        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                train_step()
                eval_step()
            train_step()
        torch.cuda.current_stream().wait_stream(warmup_stream)
        expected = [
            parameter.grad.to_local().clone()
            for stage in stages
            for parameter in stage.submod.parameters()
        ]
        self.assertTrue(any(gradient.abs().sum().item() > 0 for gradient in expected))
        train_graph, eval_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(train_graph):
            train_step()
        with torch.cuda.graph(eval_graph):
            eval_step()
        for stage in stages:
            self.assertFalse(stage._forward_chunk_states)
            self.assertFalse(stage.output_chunks)
            self.assertIsNone(stage.submod._get_fsdp_state()._comm_ctx.all_gather_state)
        trace_dir = os.environ.get("PIPELINE_TEST_TRACE_DIR")
        profile_context = (
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            if trace_dir
            else nullcontext()
        )
        with profile_context as profiler:
            for _ in range(3):
                train_graph.replay()
                eval_graph.replay()
            torch.cuda.synchronize()
        if trace_dir:
            os.makedirs(trace_dir, exist_ok=True)
            profiler.export_chrome_trace(
                os.path.join(trace_dir, f"rank{self.rank}.json")
            )
        actual = [
            parameter.grad.to_local()
            for stage in stages
            for parameter in stage.submod.parameters()
        ]
        for gradient, reference in zip(actual, expected, strict=True):
            self.assertEqual(gradient, reference)

    @classmethod
    def backend_str(cls, device) -> str:
        # Testing with NCCL backend
        return backend

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.rank)

    @property
    def config(self) -> PipelineTestConfig:
        """Lazily create and return the pipeline test configuration."""
        return PipelineTestConfig(
            world_size=self.world_size, device=self.device, rank=self.rank
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [_ScheduleForwardOnly])
    @skip_if_lt_x_gpu(4)
    def test_forward_only(self, ScheduleClass):
        mod, mod_ref, x, _, _ = setup_models_and_data(self.config)
        x_clone = x.clone()

        num_microbatches = 2 * self.world_size
        stage, _, _ = create_single_stage_pipeline(
            self.config, mod, x, num_microbatches
        )
        schedule = ScheduleClass(stage, num_microbatches, scale_grads=False)

        # Run forward-only schedule
        out = None
        num_iters = 20
        for _ in range(num_iters):
            if self.rank == 0:
                schedule.step(x)
                dist.recv(x, src=self.world_size - 1)
            elif self.rank == self.world_size - 1:
                out = schedule.step()
                dist.send(out, dst=0)
            else:
                schedule.step()

        # Validate pipelined output matches reference model
        if self.rank == self.world_size - 1:
            for _ in range(num_iters):
                x_clone = mod_ref(x_clone)
            torch.testing.assert_close(x_clone, out)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_interleaved_schedule_forward_context(self):
        stages_per_rank = 2
        num_stages = stages_per_rank * self.world_size
        num_microbatches = 2 * self.world_size
        mod, _, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=num_stages
        )
        stage_indices = [
            self.rank + local_index * self.world_size
            for local_index in range(stages_per_rank)
        ]
        sample = x.chunk(num_microbatches)[0].detach().requires_grad_(True)
        stages = []
        observed: dict[int, list[PipelineStageInfo]] = {
            stage_index: [] for stage_index in stage_indices
        }

        for stage_index in stage_indices:
            stage_module = mod.get_submodule(f"layers.{stage_index}")
            output = stage_module(sample)
            stage = PipelineStage(
                stage_module,
                stage_index,
                num_stages,
                self.device,
                input_args=sample,
                output_args=output,
            )

            @contextmanager
            def forward_context(info, *, index=stage_index):
                observed[index].append(info)
                yield

            stage.register_forward_context(forward_context)
            stages.append(stage)

        schedule = ScheduleInterleaved1F1B(
            stages,
            num_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
        )
        step_with_optional_pre_split(
            schedule,
            num_microbatches,
            args=(x,) if any(stage.is_first for stage in stages) else (),
            target=target if any(stage.is_last for stage in stages) else None,
        )

        for stage_index in stage_indices:
            self.assertEqual(
                sorted(
                    observed[stage_index],
                    key=lambda info: (info.stage_index, info.microbatch_index),
                ),
                [
                    PipelineStageInfo(
                        stage_index=stage_index,
                        microbatch_index=microbatch_index,
                    )
                    for microbatch_index in range(num_microbatches)
                ],
            )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "ScheduleClass",
        [
            ScheduleGPipe,
            Schedule1F1B,
            ScheduleInterleaved1F1B,
            ScheduleLoopedBFS,
            ScheduleInterleavedZeroBubble,
        ],
    )
    @skip_if_lt_x_gpu(4)
    def test_eval_inference_mode(self, ScheduleClass):
        num_microbatches = 4
        if ScheduleClass in [
            ScheduleInterleaved1F1B,
            ScheduleLoopedBFS,
            ScheduleInterleavedZeroBubble,
        ]:
            # Multi-stage schedules
            stages_per_rank = 2
            n_stages = stages_per_rank * self.world_size
            mod, _, x, target, loss_fn = setup_models_and_data(
                self.config, n_layers=n_stages
            )

            # Create multi-stage pipeline
            stages, stage_modules, _ = create_multi_stage_pipeline(
                self.config, mod, stages_per_rank, n_stages
            )
            schedule = ScheduleClass(
                stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
            )
        else:
            # Single-stage schedules
            mod, _, x, target, loss_fn = setup_models_and_data(self.config)

            # Create single-stage pipeline
            stage, stage_module, _ = create_single_stage_pipeline(
                self.config, mod, x, num_microbatches
            )
            stage_modules = [stage_module]
            schedule = ScheduleClass(
                stage, num_microbatches, loss_fn=loss_fn, scale_grads=False
            )
        # Clear gradients and run eval
        zero_gradients(stage_modules)
        losses = []

        if self.rank == 0:
            # Support with and without no_grad()
            with torch.no_grad():
                schedule.eval(x)
        elif self.rank == self.world_size - 1:
            schedule.eval(target=target, losses=losses)
        else:
            schedule.eval()

        # Check that gradients were NOT computed during eval
        grad_computed_eval = any(
            param.grad is not None
            for stage_module in stage_modules
            for param in stage_module.parameters()
        )

        # Verify that gradients were not computed during eval
        self.assertFalse(
            grad_computed_eval, "Gradients should not be computed during eval()"
        )

        # Verify that losses are still computed during eval
        if self.rank == self.world_size - 1:
            self.assertTrue(len(losses) > 0, "Losses should be computed during eval()")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "ScheduleClass",
        [
            ScheduleGPipe,
            Schedule1F1B,
            ScheduleInterleaved1F1B,
            ScheduleLoopedBFS,
            ScheduleInterleavedZeroBubble,
        ],
    )
    @skip_if_lt_x_gpu(4)
    def test_return_output(self, ScheduleClass):
        num_microbatches = 4
        if ScheduleClass in [
            ScheduleInterleaved1F1B,
            ScheduleLoopedBFS,
            ScheduleInterleavedZeroBubble,
        ]:
            # Multi-stage schedules
            stages_per_rank = 2
            n_stages = stages_per_rank * self.world_size
            mod, _, x, target, loss_fn = setup_models_and_data(
                self.config, n_layers=n_stages
            )

            # Create multi-stage pipeline
            stages, stage_modules, _ = create_multi_stage_pipeline(
                self.config, mod, stages_per_rank, n_stages
            )
            schedule = ScheduleClass(
                stages,
                num_microbatches,
                loss_fn=loss_fn,
                scale_grads=False,
            )
        else:
            # Single-stage schedules
            mod, _, x, target, loss_fn = setup_models_and_data(self.config)

            # Create single-stage pipeline
            stage, stage_module, _ = create_single_stage_pipeline(
                self.config, mod, x, num_microbatches
            )
            schedule = ScheduleClass(
                stage,
                num_microbatches,
                loss_fn=loss_fn,
                scale_grads=False,
            )

        losses = []

        if self.rank == self.world_size - 1:
            output = schedule.step(target=target, losses=losses, return_outputs=False)
        else:
            schedule.step(x)

        # Verify that output is None
        if self.rank == self.world_size - 1:
            self.assertTrue(output is None, "Output should be None")

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleGPipe, Schedule1F1B])
    @skip_if_lt_x_gpu(4)
    def test_multi_iter(self, ScheduleClass):
        mod, _, x, target, loss_fn = setup_models_and_data(self.config)
        chunks = 4
        stage, _, _ = create_single_stage_pipeline(self.config, mod, x, chunks)
        schedule = ScheduleClass(stage, chunks, loss_fn=loss_fn, scale_grads=False)

        # Run
        for _ in range(20):
            if self.rank == 0:
                schedule.step(x)
            elif self.rank == self.world_size - 1:
                losses = []
                schedule.step(target=target, losses=losses)
            else:
                schedule.step()

            assert_recv_buffers_drained(self, [stage])

        dist.barrier(device_ids=[self.rank])

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleGPipe, Schedule1F1B])
    @parametrize("pre_split", [False, True])
    @skip_if_lt_x_gpu(4)
    def test_kwargs_with_tracer(self, ScheduleClass, pre_split):
        mod = ModelWithKwargs(d_hid, splits=self.world_size)
        mod.to(self.device)

        x = torch.randn(batch_size, d_hid, device=self.device)
        y = torch.randn(batch_size, d_hid, device=self.device)
        target = torch.randn(batch_size, d_hid, device=self.device)
        loss_fn = torch.nn.MSELoss(reduction="sum")

        chunks = 4
        x_mb = x.chunk(chunks)[0]
        y_mb = y.chunk(chunks)[0]

        pipe = pipeline(
            mod,
            mb_args=(x_mb,),
            mb_kwargs={"y": y_mb},
        )

        stage = pipe.build_stage(
            self.rank,
            self.device,
        )

        # Attach to a schedule
        schedule = ScheduleClass(stage, chunks, loss_fn=loss_fn, scale_grads=False)

        # Run
        out = None
        losses = []
        if self.rank == 0:
            step_with_optional_pre_split(
                schedule,
                chunks,
                args=(x,),
                kwargs={"y": y},
                pre_split=pre_split,
            )
        elif self.rank == self.world_size - 1:
            out = step_with_optional_pre_split(
                schedule,
                chunks,
                target=target,
                losses=losses,
                pre_split=pre_split,
            )
        else:
            step_with_optional_pre_split(
                schedule,
                chunks,
                pre_split=pre_split,
            )

        dist.barrier(device_ids=[self.rank])

        # Last rank checks result
        if self.rank == self.world_size - 1:
            ref_out = mod(x, y=y)
            ref_loss = loss_fn(ref_out, target)
            pipe_loss = sum(losses)
            torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=5e-3)
            torch.testing.assert_close(pipe_loss, ref_loss)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleGPipe, Schedule1F1B])
    @parametrize("pre_split", [False, True])
    @skip_if_lt_x_gpu(4)
    def test_grad_with_tracer(self, ScheduleClass, pre_split):
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(self.config)

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create pipeline and schedule
        chunks = 2 * self.world_size
        stage, stage_module, stage_modules = create_single_stage_pipeline(
            self.config, mod, x, chunks
        )
        schedule = ScheduleClass(stage, chunks, loss_fn=loss_fn, scale_grads=False)

        # Run pipeline
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_module)
            if self.rank == 0:
                step_with_optional_pre_split(
                    schedule,
                    chunks,
                    args=(x,),
                    pre_split=pre_split,
                )
            elif self.rank == self.world_size - 1:
                out = step_with_optional_pre_split(
                    schedule,
                    chunks,
                    target=target,
                    losses=losses,
                    pre_split=pre_split,
                )
            else:
                step_with_optional_pre_split(
                    schedule,
                    chunks,
                    pre_split=pre_split,
                )

        dist.barrier(device_ids=[self.rank])

        # Last rank checks result
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_module, ref_mod)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleGPipe, Schedule1F1B])
    @parametrize("shape_inference", [True, False])
    @skip_if_lt_x_gpu(4)
    def test_grad_with_manual(self, ScheduleClass, shape_inference):
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(self.config)

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create manual pipeline stage
        chunks = 2 * self.world_size
        stage, stage_module, _ = create_single_stage_pipeline(
            self.config, mod, x, chunks, use_tracer=False
        )

        # Handle shape inference
        if not shape_inference:
            input_args = (x.chunk(chunks)[0],)
            if self.rank > 0:
                # Non-first stages receive activations from previous stages,
                # which have requires_grad=True in training mode.
                input_args = tuple(a.detach().requires_grad_(True) for a in input_args)
            output_args = stage_module(*input_args)
            output_args = output_args.detach().requires_grad_(output_args.requires_grad)
            stage = PipelineStage(
                stage_module,
                self.rank,
                self.world_size,
                self.device,
                input_args=input_args,
                output_args=output_args,
            )

        schedule = ScheduleClass(stage, chunks, loss_fn=loss_fn, scale_grads=False)

        # Run pipeline
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_module)
            if self.rank == 0:
                schedule.step(x)
            elif self.rank == self.world_size - 1:
                out = schedule.step(target=target, losses=losses)
            else:
                schedule.step()

        dist.barrier(device_ids=[self.rank])

        # Last rank checks result
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_module, ref_mod)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "ScheduleClass,max_outstanding_sends",
        [
            (ScheduleInterleaved1F1B, None),
            (ScheduleInterleaved1F1B, 4),
            (ScheduleLoopedBFS, None),
            (ScheduleLoopedBFS, 4),
            (ScheduleInterleavedZeroBubble, None),
            (ScheduleInterleavedZeroBubble, 4),
        ],
    )
    @parametrize("pre_split", [False, True])
    @skip_if_lt_x_gpu(4)
    def test_grad_with_manual_interleaved(
        self, ScheduleClass, max_outstanding_sends, pre_split
    ):
        stages_per_rank = 2
        n_stages = stages_per_rank * self.world_size
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create multi-stage pipeline
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, stages_per_rank, n_stages
        )
        print(f"Rank {self.rank} stages: {[stage.stage_index for stage in stages]}")

        num_microbatches = (
            ScheduleClass.num_microbatches
            if hasattr(ScheduleClass, "num_microbatches")
            else 2 * self.world_size
        )

        # Create schedule
        schedule = ScheduleClass(
            stages,
            num_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
            **(
                {"max_outstanding_sends": max_outstanding_sends}
                if max_outstanding_sends is not None
                else {}
            ),
        )

        # Run pipeline with tensor leak checking
        out = None
        losses = []
        # Split backward may retain the tensor after schedule ownership ends.
        check_send_ownership = (
            max_outstanding_sends is not None
            and ScheduleClass is not ScheduleInterleavedZeroBubble
        )
        send_ownership_context = (
            assert_explicit_forward_wait_ownership(self, stages)
            if check_send_ownership
            else nullcontext()
        )
        with (
            check_leaked_tensors() as garbage_tensors,
            send_ownership_context as released_while_stage_owned,
        ):
            for _ in range(2):
                zero_gradients(stage_modules)
                if self.rank == 0:
                    step_with_optional_pre_split(
                        schedule,
                        num_microbatches,
                        args=(x,),
                        pre_split=pre_split,
                    )
                elif self.rank == self.world_size - 1:
                    out = step_with_optional_pre_split(
                        schedule,
                        num_microbatches,
                        target=target,
                        losses=losses,
                        pre_split=pre_split,
                    )
                else:
                    step_with_optional_pre_split(
                        schedule,
                        num_microbatches,
                        pre_split=pre_split,
                    )

        if check_send_ownership:
            self.assertTrue(released_while_stage_owned)

        self.assertEqual(
            len(garbage_tensors),
            0,
            "Found leaked tensors, check logs above for debug info",
        )
        assert_recv_buffers_drained(self, stages)
        dist.barrier()

        # Verify results
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients - use relaxed tolerances for interleaved schedules
        # since gradients are small
        check_gradients(
            self.config, stage_modules, ref_mod, submod_names, rtol=5e-3, atol=5e-3
        )

    @requires_accelerator_dist_backend(["nccl"])
    @skip_but_pass_in_sandcastle_if(
        device_type != "cuda" or not TEST_MULTIACCELERATOR,
        "CUDA/NCCL flex attention test requires 4+ GPUs",
    )
    @skip_if_lt_x_gpu(4)
    def test_interleaved_1f1b_pre_split_flex_attention(self):
        stages_per_rank = 2
        n_stages = stages_per_rank * self.world_size
        num_microbatches = 8
        batch = 8
        seq_len = 64
        model_dim = 32
        num_heads = 2
        ffn_dim = 64

        auto_mod = FlexAttentionTransformer(model_dim, num_heads, ffn_dim, n_stages).to(
            self.device
        )
        pre_split_mod = copy.deepcopy(auto_mod)
        ref_mod = copy.deepcopy(auto_mod)
        x = torch.randn(batch, seq_len, model_dim, device=self.device)
        target = torch.randn_like(x)
        positions = torch.stack(
            [
                torch.arange(seq_len, device=self.device) % (8 * (i % 4 + 1))
                for i in range(batch)
            ]
        )
        block_mask = create_packed_document_block_mask(positions, num_heads)
        loss_fn = torch.nn.MSELoss(reduction="sum")

        auto_stages, auto_stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, auto_mod, stages_per_rank, n_stages
        )
        pre_split_stages, pre_split_stage_modules, pre_split_submod_names = (
            create_multi_stage_pipeline(
                self.config, pre_split_mod, stages_per_rank, n_stages
            )
        )
        self.assertEqual(pre_split_submod_names, submod_names)

        has_first_stage = any(stage.is_first for stage in auto_stages)
        has_last_stage = any(stage.is_last for stage in auto_stages)
        self.assertEqual(
            has_first_stage,
            any(stage.is_first for stage in pre_split_stages),
        )
        self.assertEqual(
            has_last_stage,
            any(stage.is_last for stage in pre_split_stages),
        )

        arg_mbs = [(x_mb,) for x_mb in torch.tensor_split(x, num_microbatches)]
        target_mbs = list(torch.tensor_split(target, num_microbatches))
        position_mbs = torch.tensor_split(positions, num_microbatches)
        kwarg_mbs = [
            {"block_mask": create_packed_document_block_mask(positions_mb, num_heads)}
            for positions_mb in position_mbs
        ]

        auto_schedule = ScheduleInterleaved1F1B(
            auto_stages,
            num_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
        )
        pre_split_schedule = ScheduleInterleaved1F1B(
            pre_split_stages,
            num_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
        )

        auto_out = None
        auto_losses = []
        pre_split_out = None
        pre_split_losses = []
        with DeterministicGuard(True):
            ref_out, ref_loss = run_reference_model(
                ref_mod,
                x,
                target,
                loss_fn,
                num_iterations=1,
                block_mask=block_mask,
            )

            zero_gradients(auto_stage_modules)
            auto_out = auto_schedule.step(
                *((x,) if has_first_stage else ()),
                block_mask=block_mask,
                target=target if has_last_stage else None,
                losses=auto_losses if has_last_stage else None,
            )

            dist.barrier()

            zero_gradients(pre_split_stage_modules)
            pre_split_out = pre_split_schedule.step(
                arg_mbs=arg_mbs if has_first_stage else None,
                kwarg_mbs=kwarg_mbs,
                target_mbs=target_mbs if has_last_stage else None,
                losses=pre_split_losses if has_last_stage else None,
            )

            dist.barrier()

        if has_last_stage:
            self.assertEqual(pre_split_out, auto_out)
            self.assertEqual(
                torch.stack(pre_split_losses),
                torch.stack(auto_losses),
            )
            self.assertEqual(auto_out, ref_out)
            self.assertEqual(sum(auto_losses), ref_loss)

        for auto_stage_module, pre_split_stage_module in zip(
            auto_stage_modules,
            pre_split_stage_modules,
            strict=True,
        ):
            for (auto_name, auto_param), (pre_split_name, pre_split_param) in zip(
                auto_stage_module.named_parameters(),
                pre_split_stage_module.named_parameters(),
                strict=True,
            ):
                self.assertEqual(auto_name, pre_split_name)
                self.assertEqual(pre_split_param.grad, auto_param.grad)

        check_gradients(
            self.config,
            auto_stage_modules,
            ref_mod,
            submod_names,
            rtol=1e-4,
            atol=1e-4,
        )
        check_gradients(
            self.config,
            pre_split_stage_modules,
            ref_mod,
            submod_names,
            rtol=1e-4,
            atol=1e-4,
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleInterleavedZeroBubble])
    @skip_if_lt_x_gpu(4)
    def test_schedule_with_weight_update_mlp_e2e(self, ScheduleClass):
        stages_per_rank = 2
        n_stages = stages_per_rank * self.world_size
        full_mod, ref_mod, x, target, _ = setup_models_and_data(
            self.config, n_layers=n_stages, model_class=MultiMLPWithDw
        )
        full_mod.toggle()
        loss_fn = MSELoss()

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create multi-stage pipeline with custom dw_builder
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, full_mod, stages_per_rank, n_stages
        )

        class CustomState:
            def __init__(self, stage_module, stage_idx, rank):
                self.i = 0
                self.stage_module = stage_module
                self.stage_idx = stage_idx
                self.rank = rank

            def dw_builder(self):
                def dw_runner():
                    self.i += 1
                    print(
                        f"[Rank {self.rank}] dw_count={self.i} stage={self.stage_idx}"
                    )
                    self.stage_module.compute_dW()

                return dw_runner

        # Create custom states and rebuild stages with dw_builder
        cs = {}
        stage_indices = [
            self.rank + i * self.world_size for i in range(stages_per_rank)
        ]
        for stage_module, stage_idx in zip(stage_modules, stage_indices):
            cs[stage_idx] = CustomState(stage_module, stage_idx, self.rank)

        stages = [
            PipelineStage(
                stage_module,
                stage_idx,
                n_stages,
                self.device,
                dw_builder=cs[stage_idx].dw_builder,
            )
            for stage_module, stage_idx in zip(stage_modules, stage_indices)
        ]

        schedule = ScheduleClass(stages, 2, loss_fn=loss_fn)

        # Run pipeline
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_modules)
            if self.rank == 0:
                schedule.step(x)
            elif self.rank == self.world_size - 1:
                out = schedule.step(target=target, losses=losses)
            else:
                schedule.step()

        dist.barrier(device_ids=[self.rank])

        # Verify results
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses) / len(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "schedule_class",
        [ScheduleZBVZeroBubble, ScheduleDualPipeV],
    )
    @skip_if_lt_x_gpu(4)
    def test_v_shape_schedules(self, schedule_class):
        n_stages = 8
        rank_stages = {0: [0, 7], 1: [1, 6], 2: [2, 5], 3: [3, 4]}
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create multi-stage pipeline with custom stage indices
        num_microbatches = 8
        stage_indices = rank_stages[self.rank]
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, len(stage_indices), n_stages, stage_indices
        )

        schedule = schedule_class(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )

        # Run pipeline - special case where first and last stage are on rank 0
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_modules)
            if self.rank == 0:
                out = schedule.step(x, target=target, losses=losses)
            else:
                schedule.step()
        assert_recv_buffers_drained(self, stages)

        # Verify results (rank 0 has both first and last stages)
        if self.rank == 0:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_custom_function_callback(self):
        """Test the custom function callback functionality with _PipelineScheduleRuntime."""
        n_stages = 8
        rank_stages = {0: [0, 7], 1: [1, 6], 2: [2, 5], 3: [3, 4]}
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create multi-stage pipeline with custom stage indices
        num_microbatches = 8
        stage_indices = rank_stages[self.rank]
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, len(stage_indices), n_stages, stage_indices
        )

        # Use DualPipeV schedule as the base schedule
        base_schedule = ScheduleDualPipeV(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )
        base_schedule._prepare_schedule_with_comms(base_schedule.pipeline_order)

        # Track both types of callbacks separately
        forward_calls = []
        overlap_calls = []

        def forward_callback(action: _Action, ctx: _PipelineContext):
            """Custom callback for FORWARD computation that mimics the original implementation."""
            schedule = ctx.schedule_ref
            if not isinstance(schedule, _PipelineScheduleRuntime):
                raise AssertionError(
                    f"Expected _PipelineScheduleRuntime, got {type(schedule)}"
                )
            stage_index_to_stage: dict[int, _PipelineStageBase] = {
                stage.stage_index: stage for stage in schedule._stages
            }
            stage = stage_index_to_stage[action.stage_index]
            stage_index = stage.stage_index
            mb_index = action.microbatch_index
            if mb_index is None:
                raise AssertionError("Expected mb_index to not be None")
            fwd_recv_ops = schedule.fwd_recv_ops
            arg_mbs = ctx.arg_mbs
            kwarg_mbs = ctx.kwarg_mbs

            is_next_stage_on_this_rank = stage_index + 1 in stage_index_to_stage
            is_prev_stage_on_this_rank = stage_index - 1 in stage_index_to_stage

            # used in verification at the end
            forward_calls.append((stage_index, mb_index))

            if (
                not stage.is_first
                # no recv op expected for V-schedule special case (see [Note: V-schedule special case])
                and not is_prev_stage_on_this_rank
            ):
                if (stage_index, mb_index) not in fwd_recv_ops:
                    raise AssertionError(f"Computing {action=} before receiving input")
                from torch.distributed.pipelining.schedules import _wait_batch_p2p

                _wait_batch_p2p(fwd_recv_ops.pop((stage_index, mb_index)))

            output = stage.forward_one_chunk(
                mb_index,
                arg_mbs[mb_index],  # type: ignore[index]
                kwarg_mbs[mb_index],  # type: ignore[index]
            )
            schedule._maybe_compute_loss(stage, output, ctx.target_mbs, mb_index)

            # SEND/RECV op are avoided for special case with 2 adjacent stages on same rank
            # see [Note: V-schedule special case]
            if is_next_stage_on_this_rank:
                stage_index_to_stage[stage_index + 1].set_local_fwd_input(
                    output, mb_index
                )

        def overlap_callback(action: _Action, ctx: _PipelineContext):
            """Custom callback for OVERLAP_F_B computation that mimics the original implementation."""
            schedule = ctx.schedule_ref
            if not isinstance(schedule, _PipelineScheduleRuntime):
                raise AssertionError(
                    f"Expected _PipelineScheduleRuntime, got {type(schedule)}"
                )
            stage_index_to_stage: dict[int, _PipelineStageBase] = {
                stage.stage_index: stage for stage in schedule._stages
            }
            if action.sub_actions is None:
                raise AssertionError("Expected action.sub_actions to not be None")
            fwd_action = action.sub_actions[0]
            bwd_action = action.sub_actions[1]

            # Forward ========================================================
            forward_callback(fwd_action, ctx)
            overlap_calls.append(
                (
                    fwd_action.stage_index,
                    fwd_action.microbatch_index,
                    bwd_action.stage_index,
                    bwd_action.microbatch_index,
                )
            )

            # Backward ========================================================
            backward_stage_index = bwd_action.stage_index
            backward_stage = stage_index_to_stage[backward_stage_index]
            backward_mb_index = bwd_action.microbatch_index
            if backward_mb_index is None:
                raise AssertionError("Expected backward_mb_index to not be None")
            bwd_recv_ops = schedule.bwd_recv_ops
            is_next_stage_on_this_rank = (
                backward_stage.stage_index + 1 in stage_index_to_stage
            )
            is_prev_stage_on_this_rank = (
                backward_stage.stage_index - 1 in stage_index_to_stage
            )
            if (
                not backward_stage.is_last
                # no recv op expected for V-schedule special case (see [Note: V-schedule special case])
                and not is_next_stage_on_this_rank
            ):
                if (backward_stage_index, backward_mb_index) not in bwd_recv_ops:
                    raise AssertionError(
                        f"Attempted to run compute {action=} before receiving input"
                    )
                _wait_batch_p2p(
                    bwd_recv_ops.pop((backward_stage_index, backward_mb_index))
                )
            loss = schedule._maybe_get_loss(backward_stage, backward_mb_index)
            schedule.backward_counter[backward_stage_index] += 1
            last_backward = (
                schedule.backward_counter[backward_stage_index]
                == schedule._n_microbatches
            )
            grad_scale_factor = schedule._n_microbatches if schedule.scale_grads else 1
            backward_stage.backward_one_chunk(
                backward_mb_index,
                loss=loss,
                full_backward=True,
                last_backward=last_backward,
            )
            if last_backward:
                backward_stage.scale_grads(grad_scale_factor)
            # SEND/RECV op are avoided for special case with 2 adjacent stages on same rank
            # see [Note: V-schedule special case]
            if is_prev_stage_on_this_rank:
                stage_index_to_stage[backward_stage_index - 1].set_local_bwd_input(
                    backward_stage.get_local_bwd_output(backward_mb_index),
                    backward_mb_index,
                )

        # Add the callback for FORWARD computation type

        base_schedule.register_custom_function(FORWARD, forward_callback)
        base_schedule.register_custom_function(OVERLAP_F_B, overlap_callback)

        # Run pipeline - special case where first and last stage are on rank 0
        out = None
        losses = []
        num_loops = 2
        for _ in range(num_loops):
            zero_gradients(stage_modules)
            if self.rank == 0:
                out = base_schedule.step(x, target=target, losses=losses)
            else:
                base_schedule.step()

        dist.barrier()

        # Verify results (rank 0 has both first and last stages)
        if self.rank == 0:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

            # Verify overlap callbacks were called
            self.assertGreater(
                len(overlap_calls), 0, "OVERLAP_F_B callback should have been called"
            )

            # In a V-schedule with 8 microbatches and 2 stages per rank,
            # rank 0 should have 32 calls (8 microbatches * 2 stages * 2 loops)
            expected_count = num_microbatches * 2 * num_loops
            self.assertEqual(len(forward_calls), expected_count)

            # Verify all callback calls are for stages on this rank
            for stage_idx, _ in forward_calls:
                self.assertIn(
                    stage_idx,
                    stage_indices,
                    lambda msg: f"{msg}\nCallback called for stage {stage_idx} not on rank {self.rank}",
                )

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)

    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, "NCCL test requires 2+ GPUs"
    )
    @parametrize(
        "ScheduleClass",
        [ScheduleInterleavedZeroBubble, ScheduleInterleaved1F1B],
    )
    @skip_if_lt_x_gpu(4)
    def test_zero_bubble_with_model_kwargs(self, ScheduleClass):
        stages_per_rank = 2
        n_stages = stages_per_rank * self.world_size
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages, model_class=MultiMLPKwargs
        )
        unused_kwarg = torch.tensor([1.0], device=self.device)

        # Run reference with kwargs
        ref_out, ref_loss = run_reference_model(
            ref_mod, x, target, loss_fn, unused_kwarg=unused_kwarg
        )

        # Create multi-stage pipeline
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, stages_per_rank, n_stages
        )

        num_microbatches = (
            ScheduleClass.num_microbatches
            if hasattr(ScheduleClass, "num_microbatches")
            else 2 * self.world_size
        )
        schedule = ScheduleClass(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )

        # Run pipeline with kwargs
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_modules)
            if self.rank == 0:
                schedule.step(
                    x,
                    unused_kwarg=unused_kwarg.clone()
                    .unsqueeze(0)
                    .expand(num_microbatches, -1),
                )
            elif self.rank == self.world_size - 1:
                out = schedule.step(target=target, losses=losses)
            else:
                schedule.step()

        dist.barrier()

        # Verify results
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(
            self.config, stage_modules, ref_mod, submod_names, rtol=3e-5, atol=5e-3
        )

    def _none_grad_stage_indices(self, ScheduleClass):
        if ScheduleClass is ScheduleGPipe:
            return self.world_size, [self.rank]
        n_stages = 2 * self.world_size
        if ScheduleClass is ScheduleZBVZeroBubble:
            return n_stages, [self.rank, n_stages - 1 - self.rank]
        return n_stages, [self.rank, self.rank + self.world_size]

    def _run_none_grad_schedule(self, ScheduleClass, pattern):
        n_stages, stage_indices = self._none_grad_stage_indices(ScheduleClass)
        mod, ref_mod, x, target = setup_none_grad_model_and_data(self.config, n_stages)
        flag = make_none_grad_flags(pattern, self.device)
        run_none_grad_reference(ref_mod, x, flag, target)

        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, len(stage_indices), n_stages, stage_indices
        )
        schedule = (
            ScheduleClass(
                stages[0],
                none_grad_microbatches,
                loss_fn=none_grad_loss,
                scale_grads=False,
            )
            if ScheduleClass is ScheduleGPipe
            else ScheduleClass(
                stages,
                none_grad_microbatches,
                loss_fn=none_grad_loss,
                scale_grads=False,
            )
        )

        losses = []
        has_first = any(stage.is_first for stage in stages)
        has_last = any(stage.is_last for stage in stages)
        if has_first and has_last:
            schedule.step(x, flag, target=target, losses=losses)
        elif has_first:
            schedule.step(x, flag)
        elif has_last:
            schedule.step(target=target, losses=losses)
        else:
            schedule.step()

        assert_recv_buffers_drained(self, stages)
        dist.barrier()
        check_gradients(
            self.config, stage_modules, ref_mod, submod_names, rtol=1e-5, atol=1e-5
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_unshard_lookahead_fsdp_parity(self):
        # Bind each worker before the 2D mesh creates its NCCL process groups.
        torch.accelerator.set_device_index(self.rank)
        mesh = init_device_mesh(device_type, (2, 2), mesh_dim_names=("dp", "pp"))
        pp_mesh = mesh["pp"]
        dp_mesh = mesh["dp"]
        pp_group = pp_mesh.get_group()
        pp_rank = pp_mesh.get_local_rank()
        pp_size = pp_mesh.size()
        config = PipelineTestConfig(pp_size, self.device, pp_rank)
        num_stages = 2 * pp_size
        base_mod, _, x, target, loss_fn = setup_models_and_data(
            config, n_layers=num_stages
        )
        # Static receive metadata must preserve activation gradients across PP
        # boundaries, so its input exemplar must require gradients.
        x.requires_grad_(True)
        results = []

        for lookahead in ("full", (1,) * pp_size):
            mod = copy.deepcopy(base_mod)
            stage_indices = [pp_rank + i * pp_size for i in range(2)]
            stage_modules = [mod.layers[index] for index in stage_indices]
            microbatch = x.chunk(2 * pp_size)[0]
            stages = []
            for module, stage_index in zip(stage_modules, stage_indices, strict=True):
                example_output = module(microbatch)
                stages.append(
                    PipelineStage(
                        module,
                        stage_index,
                        num_stages,
                        self.device,
                        group=pp_group,
                        input_args=microbatch,
                        output_args=example_output,
                    )
                )
            for stage_module in stage_modules:
                fully_shard(stage_module, mesh=dp_mesh)
            schedule = ScheduleInterleaved1F1B(
                stages,
                2 * pp_size,
                loss_fn=loss_fn,
                scale_grads=False,
                max_active_stages=2,
                unshard_lookahead=lookahead,
            )
            unshard_positions = tuple(
                index
                for index, action in enumerate(
                    schedule.pipeline_order_with_comms[pp_rank]
                )
                if action.computation_type == UNSHARD
            )

            losses = []
            if pp_rank == 0:
                output = schedule.step(x)
            elif pp_rank == pp_size - 1:
                output = schedule.step(target=target, losses=losses)
            else:
                output = schedule.step()
            grads = []
            for module in stage_modules:
                for parameter in module.parameters():
                    grad = parameter.grad
                    if grad is None:
                        raise AssertionError("FSDP parameter gradient is missing")
                    grads.append(grad.to_local().clone())
            results.append((output, list(losses), grads, unshard_positions))

        full_output, full_losses, full_grads, full_unshards = results[0]
        limited_output, limited_losses, limited_grads, limited_unshards = results[1]
        self.assertNotEqual(limited_unshards, full_unshards)
        self.assertTrue(any(torch.count_nonzero(grad).item() for grad in full_grads))
        if pp_rank == pp_size - 1:
            torch.testing.assert_close(limited_output, full_output)
            torch.testing.assert_close(
                torch.stack(limited_losses), torch.stack(full_losses)
            )
        for limited_grad, full_grad in zip(limited_grads, full_grads, strict=True):
            torch.testing.assert_close(limited_grad, full_grad)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "ScheduleClass",
        [ScheduleGPipe, ScheduleInterleaved1F1B, ScheduleZBVZeroBubble],
    )
    @parametrize("pattern", ["first_false_then_true", "first_true_then_false"])
    @skip_if_lt_x_gpu(4)
    def test_NoneGrad_conditional_input_grad(self, ScheduleClass, pattern):
        self._run_none_grad_schedule(ScheduleClass, pattern)


instantiate_parametrized_tests(ScheduleTest)


class CustomSchedulesTest(MultiProcContinuousTest):
    """
    These schedules are from the ScheduleRegistry and require world_size == 2
    The schedules test weird and unconventional schedules for edge cases
    """

    world_size = 2

    @classmethod
    def backend_str(cls, device) -> str:
        # Testing with NCCL backend
        return backend

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.rank)

    @property
    def config(self) -> PipelineTestConfig:
        """Lazily create and return the pipeline test configuration."""
        return PipelineTestConfig(
            world_size=self.world_size, device=self.device, rank=self.rank
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize(
        "schedule_class",
        [ScheduleVShaped, ScheduleUnbalanced],
    )
    @skip_if_lt_x_gpu(4)
    def test_non_symmetric_stage_ids(self, schedule_class):
        n_stages = schedule_class.n_stages
        rank_stages = schedule_class.rank_stages

        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create multi-stage pipeline with custom stage indices
        num_microbatches = 1
        stage_indices = rank_stages[self.rank]
        print(f"Rank {self.rank} stages: {stage_indices}")
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, len(stage_indices), n_stages, stage_indices
        )

        schedule = schedule_class(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )

        # Run pipeline - special case where first and last stage are on rank 0
        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_modules)
            if self.rank == 0:
                out = schedule.step(x, target=target, losses=losses)
            else:
                schedule.step()

        dist.barrier()

        # Verify results (rank 0 has both first and last stages)
        if self.rank == 0:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleWithReorderedB])
    @skip_if_lt_x_gpu(4)
    def test_pipeline_schedule_runtime_custom_sched(self, ScheduleClass):
        n_stages = 2
        stages_per_rank = 1
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Run reference
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

        # Create pipeline stages
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, stages_per_rank, n_stages
        )
        print(f"Rank {self.rank} stages: {[stage.stage_index for stage in stages]}")

        num_microbatches = (
            ScheduleClass.num_microbatches
            if hasattr(ScheduleClass, "num_microbatches")
            else 8
        )

        schedule = ScheduleClass(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )
        if not isinstance(schedule, _PipelineScheduleRuntime):
            raise AssertionError(
                f"Expected _PipelineScheduleRuntime, got {type(schedule)}"
            )

        # Run pipeline with tensor leak checking
        with check_leaked_tensors() as garbage_tensors:
            for _ in range(2):
                zero_gradients(stage_modules)
                if self.rank == 0:
                    schedule.step(x)
                elif self.rank == self.world_size - 1:
                    losses = []
                    out = schedule.step(target=target, losses=losses)
                else:
                    schedule.step()

        self.assertEqual(
            len(garbage_tensors),
            0,
            "Found leaked tensors, check logs above for debug info",
        )
        dist.barrier()

        # Verify results
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_out)
            pipe_loss = sum(losses)
            torch.testing.assert_close(pipe_loss, ref_loss)

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_pipeline_schedule_runtime_eval_explicit_send_waits(self):
        n_stages = ScheduleWithReorderedB.n_stages
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )
        stages, stage_modules, _ = create_multi_stage_pipeline(
            self.config, mod, 1, n_stages
        )
        schedule = ScheduleWithReorderedB(
            stages,
            ScheduleWithReorderedB.num_microbatches,
            loss_fn=loss_fn,
            scale_grads=False,
        )

        losses = []
        with assert_explicit_forward_wait_ownership(self, stages):
            if self.rank == 0:
                schedule.eval(x)
            else:
                out = schedule.eval(target=target, losses=losses)

        self.assertFalse(
            any(
                param.grad is not None
                for stage_module in stage_modules
                for param in stage_module.parameters()
            )
        )
        if self.rank == self.world_size - 1:
            torch.testing.assert_close(out, ref_mod(x))

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleWithW])
    @skip_if_lt_x_gpu(4)
    def test_schedule_with_native_zero_bubble(self, ScheduleClass):
        n_stages = ScheduleClass.n_stages
        num_microbatches = ScheduleClass.num_microbatches
        rank_stages = ScheduleClass.rank_stages

        num_steps = 4
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config, n_layers=n_stages
        )

        # Create multi-stage pipeline with custom stage indices
        stage_indices = rank_stages[self.rank]
        print(f"Rank {self.rank} stages: {stage_indices}")
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config, mod, len(stage_indices), n_stages, stage_indices
        )

        schedule = ScheduleClass(
            stages, num_microbatches, loss_fn=loss_fn, scale_grads=False
        )

        # Run reference model
        ref_x = x.detach().clone().requires_grad_(x.requires_grad)
        torch.testing.assert_close(x, ref_x)
        for _ in range(num_steps):
            ref_out = ref_mod(ref_x)
            ref_loss = loss_fn(ref_out, target)
            ref_loss.backward()

        # Run pipeline with tensor leak checking
        losses = []
        with check_leaked_tensors() as garbage_tensors:
            for _ in range(num_steps):
                if self.rank == 0:
                    schedule.step(x)
                elif self.rank == self.world_size - 1:
                    schedule.step(target=target, losses=losses)
                else:
                    schedule.step()

        self.assertEqual(
            len(garbage_tensors),
            0,
            "Found leaked tensors, check logs above for debug info",
        )

        # Check gradients using helper method
        check_gradients(self.config, stage_modules, ref_mod, submod_names)


instantiate_parametrized_tests(CustomSchedulesTest)


class PerEdgeScheduleTest(MultiProcContinuousTest):
    """Per-edge PP communicators (``config.pipeline_per_edge_p2p``).

    A single PP communicator serializes all send/recv in one FIFO. The schedule
    initializes the PP parent and derives directed children from its final
    logical-stage placement.
    """

    world_size = 4

    @classmethod
    def backend_str(cls, device) -> str:
        return backend

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        """Initialize a lazy default PG to exercise parent-local initialization."""
        if rdvz_file is None:
            raise AssertionError("Expected rdvz_file to not be None")
        os.environ["LOCAL_RANK"] = str(rank)
        store = dist.FileStore(rdvz_file, world_size)
        device = cls.device_type
        if isinstance(device, property):
            device = device.fget(cls)
        dist.init_process_group(
            backend=cls.backend_str(device),
            world_size=world_size,
            rank=rank,
            store=store,
            pg_options=cls.opts(),
            timeout=cls.timeout,
        )
        cls.pg = dist.distributed_c10d._get_default_group()

    @property
    def device(self) -> torch.device:
        return torch.device(device_type, self.rank)

    @property
    def config(self) -> PipelineTestConfig:
        return PipelineTestConfig(
            world_size=self.world_size, device=self.device, rank=self.rank
        )

    def _run_gpipe_on_group(
        self, group: dist.ProcessGroup, device: torch.device
    ) -> PipelineStage:
        """Run two training steps and check numerics on an arbitrary PP group."""
        group_rank = dist.get_rank(group)
        group_size = dist.get_world_size(group)
        config = PipelineTestConfig(group_size, device, group_rank)
        torch.manual_seed(0)
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(config)
        x.requires_grad_(True)
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)
        stage_module = mod.get_submodule(f"layers.{group_rank}")
        microbatch = x.chunk(2 * group_size)[0]
        stage = PipelineStage(
            stage_module,
            group_rank,
            group_size,
            device,
            group=group,
            input_args=microbatch,
            output_args=stage_module(microbatch),
        )
        schedule = ScheduleGPipe(
            stage, 2 * group_size, loss_fn=loss_fn, scale_grads=False
        )

        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_module)
            if group_rank == 0:
                schedule.step(x)
            elif group_rank == group_size - 1:
                out = schedule.step(target=target, losses=losses)
            else:
                schedule.step()

        if group_rank == group_size - 1:
            torch.testing.assert_close(out, ref_out)
            torch.testing.assert_close(sum(losses), ref_loss)
        check_gradients(config, stage_module, ref_mod)
        return stage

    @requires_nccl()
    @skip_if_lt_x_gpu(4)
    def test_per_edge_two_tensor_graph_replay(self):
        class TwoOutputs(torch.nn.Module):
            def forward(self, x, y):
                return x + 1, y - 1

        with (
            torch.cuda.device(self.device),
            dist_config.patch(pipeline_per_edge_p2p=True),
        ):
            stage = PipelineStage(TwoOutputs(), self.rank, self.world_size, self.device)
            schedule = _ScheduleForwardOnly(stage, n_microbatches=1)
            x = torch.zeros(8, 16, device=self.device)
            y = torch.zeros_like(x)
            args = (x, y) if stage.is_first else ()
            schedule.step(*args)  # Initialize metadata and preconnect the edges.

            graph = torch.cuda.CUDAGraph()
            with (
                mock.patch.object(
                    dist, "batch_isend_irecv", wraps=dist.batch_isend_irecv
                ) as batch,
                torch.cuda.graph(graph),
            ):
                out = schedule.step(*args)
            self.assertTrue(batch.called)
            for call in batch.call_args_list:
                self.assertEqual(len(call.args[0]), 2)
            for value in (1, 2):
                x.fill_(value)
                y.fill_(-value)
                graph.replay()
                if stage.is_last:
                    self.assertEqual(out[0], x + self.world_size)
                    self.assertEqual(out[1], y - self.world_size)
            graph.reset()

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_mixed_parent_filters_to_stage_backend(self):
        """A mixed parent retains only its accelerator backend in PP children."""
        group = dist.new_group(
            ranks=list(range(self.world_size)),
            backend=f"cpu:gloo,{device_type}:{backend}",
            device_id=self.device,
        )
        with dist_config.patch(pipeline_per_edge_p2p=True):
            stage = self._run_gpipe_on_group(group, self.device)
        self.assertTrue(stage._p2p_edge_groups)
        self.assertTrue(
            all(
                {group_device.type for group_device in child._device_types}
                == {device_type}
                for child in stage._p2p_edge_groups.values()
            )
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_mixed_parent_cpu_stage_initializes_retained_backends(self):
        """A CPU stage initializes every backend retained by mixed children."""
        group = dist.new_group(
            ranks=list(range(self.world_size)),
            backend=f"cpu:gloo,{device_type}:{backend}",
            device_id=self.device,
        )
        with dist_config.patch(pipeline_per_edge_p2p=True):
            stage = self._run_gpipe_on_group(group, torch.device("cpu"))
        self.assertTrue(stage._p2p_edge_groups)
        self.assertTrue(
            all(
                {group_device.type for group_device in child._device_types}
                == {"cpu", device_type}
                for child in stage._p2p_edge_groups.values()
            )
        )

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_non_world_pipeline_subgroups(self):
        """Directed children preserve non-contiguous parent-rank mappings."""
        rank_pairs = ((0, 2), (1, 3))
        groups = [dist.new_group(ranks=list(ranks)) for ranks in rank_pairs]
        pair_index = self.rank % 2
        group = groups[pair_index]
        self.assertIsInstance(group, dist.ProcessGroup)
        with dist_config.patch(pipeline_per_edge_p2p=True):
            stage = self._run_gpipe_on_group(group, self.device)
        self.assertEqual(set(stage._p2p_edge_groups), {(0, 1), (1, 0)})

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @parametrize("ScheduleClass", [ScheduleGPipe, Schedule1F1B])
    @parametrize("use_tracer", [False, True])
    @skip_if_lt_x_gpu(4)
    def test_grad_with_per_edge(self, ScheduleClass, use_tracer):
        """Per-edge P2P only changes which communicator carries the bytes,
        not the math: gradients/outputs must still match the reference model."""
        with dist_config.patch(pipeline_per_edge_p2p=True):
            mod, ref_mod, x, target, loss_fn = setup_models_and_data(self.config)

            # Run reference
            ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)

            chunks = 2 * self.world_size
            stage, stage_module, _ = create_single_stage_pipeline(
                self.config, mod, x, chunks, use_tracer=use_tracer
            )
            self.assertTrue(stage.p2p_per_edge)
            self.assertFalse(stage._p2p_edge_groups)

            schedule = ScheduleClass(stage, chunks, loss_fn=loss_fn, scale_grads=False)

            # Run pipeline
            out = None
            losses = []
            for _ in range(2):
                zero_gradients(stage_module)
                if self.rank == 0:
                    schedule.step(x)
                elif self.rank == self.world_size - 1:
                    out = schedule.step(target=target, losses=losses)
                else:
                    schedule.step()

            directed_edges = {
                edge
                for rank in range(self.world_size - 1)
                for edge in ((rank, rank + 1), (rank + 1, rank))
            }
            self.assertEqual(
                set(stage._p2p_edge_groups),
                {edge for edge in directed_edges if self.rank in edge},
            )
            groups = list(stage._p2p_edge_groups.values())
            self.assertEqual(len({id(group) for group in groups}), len(groups))
            self.assertTrue(all(group is not dist.group.WORLD for group in groups))
            self.assertTrue(
                all(
                    {group_device.type for group_device in group._device_types}
                    == {self.device.type}
                    for group in groups
                )
            )

            dist.barrier(device_ids=[self.rank])

            # Last rank checks result
            if self.rank == self.world_size - 1:
                torch.testing.assert_close(out, ref_out)
                pipe_loss = sum(losses)
                torch.testing.assert_close(pipe_loss, ref_loss)

            # Check gradients using helper method
            check_gradients(self.config, stage_module, ref_mod)

    @requires_accelerator_dist_backend(["nccl", "xccl"])
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR, f"{backend} test requires 2+ GPUs"
    )
    @skip_if_lt_x_gpu(4)
    def test_grad_with_v_schedule(self):
        """A V schedule uses local transfer at its turn and P2P elsewhere."""
        with dist_config.patch(pipeline_per_edge_p2p=True):
            num_stages = 2 * self.world_size
            rank_stages = {
                0: [0, 7],
                1: [1, 6],
                2: [2, 5],
                3: [3, 4],
            }
            mod, ref_mod, x, target, loss_fn = setup_models_and_data(
                self.config, n_layers=num_stages
            )
            ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)
            stage_indices = rank_stages[self.rank]
            stages, stage_modules, submod_names = create_multi_stage_pipeline(
                self.config, mod, len(stage_indices), num_stages, stage_indices
            )
            schedule = ScheduleDualPipeV(
                stages,
                2 * self.world_size,
                loss_fn=loss_fn,
                scale_grads=False,
            )

            out = None
            losses = []
            group_ids = None
            for step in range(2):
                zero_gradients(stage_modules)
                if self.rank == 0:
                    out = schedule.step(x, target=target, losses=losses)
                else:
                    schedule.step()
                current_group_ids = {
                    edge: id(group)
                    for edge, group in stages[0]._p2p_edge_groups.items()
                }
                if step == 0:
                    group_ids = current_group_ids
                else:
                    self.assertEqual(current_group_ids, group_ids)

            expected_edges = {
                edge
                for rank in range(self.world_size - 1)
                for edge in ((rank, rank + 1), (rank + 1, rank))
            }
            self.assertEqual(
                set(stages[0]._p2p_edge_groups),
                {edge for edge in expected_edges if self.rank in edge},
            )
            self.assertTrue(
                all(
                    stage._p2p_edge_groups is stages[0]._p2p_edge_groups
                    for stage in stages
                )
            )

            dist.barrier(device_ids=[self.rank])
            if self.rank == 0:
                torch.testing.assert_close(out, ref_out)
                torch.testing.assert_close(sum(losses), ref_loss)
            check_gradients(self.config, stage_modules, ref_mod, submod_names)


instantiate_parametrized_tests(PerEdgeScheduleTest)


class _NCCLLazyP2PTest(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device) -> str:
        return "nccl-lazy"

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    @property
    def config(self) -> PipelineTestConfig:
        return PipelineTestConfig(self.world_size, self.device, self.rank)


class NCCLLazyP2PDispatchTest(_NCCLLazyP2PTest):
    # Splitting a lazy group creates NCCL2 children. Use the parent directly.
    world_size = 3

    @requires_nccl()
    @skip_but_pass_in_sandcastle_if(
        not dist.is_backend_available("nccl-lazy"),
        "nccl-lazy backend is unavailable",
    )
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR,
        "nccl-lazy pipeline test requires multiple GPUs",
    )
    @skip_if_lt_x_gpu(3)
    def test_shared_group_receives_from_two_peers(self):
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(self.config)
        ref_out, _ = run_reference_model(ref_mod, x, target, loss_fn)
        module = mod.get_submodule(f"layers.{self.rank}")
        with dist_config.patch(pipeline_per_edge_p2p=False):
            stage = PipelineStage(module, self.rank, self.world_size, self.device)
        schedule = PipelineScheduleMulti(
            [stage], n_microbatches=2, loss_fn=loss_fn, scale_grads=False
        )

        # In column 3 rank 1 receives activation 1 and gradient 0 together.
        # Each sender sees only rank 1. All three must use raw pair channels.
        rows = [
            "0F0,   ,   ,0F1,   ,0B0,   ,   ,   ,0B1",
            "   ,1F0,   ,   ,1B0,1F1,   ,   ,1B1,   ",
            "   ,   ,2F0,2B0,   ,   ,2F1,2B1,   ,   ",
        ]
        schedule.pipeline_order = {
            rank: [_Action.from_str(s) for s in row.split(",")]
            for rank, row in enumerate(rows)
        }
        schedule._validate_and_set_stage_mapping(schedule.pipeline_order)
        if stage.is_first:
            schedule.step(x)
        elif stage.is_last:
            self.assertEqual(schedule.step(target=target), ref_out)
        else:
            schedule.step()
        check_gradients(self.config, module, ref_mod)


class NCCLLazyP2PInitializationTest(_NCCLLazyP2PTest):
    """Exercise shared-parent P2P initialization on lazy NCCL channels."""

    world_size = 4

    @requires_nccl()
    @skip_but_pass_in_sandcastle_if(
        not dist.is_backend_available("nccl-lazy"),
        "nccl-lazy backend is unavailable",
    )
    @skip_but_pass_in_sandcastle_if(
        not TEST_MULTIACCELERATOR,
        "nccl-lazy pipeline test requires multiple GPUs",
    )
    @skip_if_lt_x_gpu(4)
    def test_dual_pipe_v_preconnects_physical_peers(self):
        """Preconnect pair channels before running bidirectional PP traffic."""
        num_stages = 2 * self.world_size
        rank_stages = {
            0: [0, 7],
            1: [1, 6],
            2: [2, 5],
            3: [3, 4],
        }
        mod, ref_mod, x, target, loss_fn = setup_models_and_data(
            self.config,
            n_layers=num_stages,
        )
        ref_out, ref_loss = run_reference_model(ref_mod, x, target, loss_fn)
        stage_indices = rank_stages[self.rank]
        stages, stage_modules, submod_names = create_multi_stage_pipeline(
            self.config,
            mod,
            len(stage_indices),
            num_stages,
            stage_indices,
        )
        schedule = ScheduleDualPipeV(
            stages,
            2 * self.world_size,
            loss_fn=loss_fn,
            scale_grads=False,
        )

        backend = dist.get_backend_impl(device=self.device)
        channels_before = backend._num_active_channels()
        # Isolate schedule-owned setup so the assertion cannot be satisfied by
        # the first runtime send or receive creating a missing pair channel.
        schedule._initialize_pipeline_distributed_state(
            stages,
            has_backward=True,
            initialize_p2p=True,
        )
        # The following schedule steps must observe, not repeat, this setup.
        schedule._p2p_initialized = True
        expected_peers = 1 if self.rank in (0, self.world_size - 1) else 2
        self.assertEqual(
            backend._num_active_channels() - channels_before,
            expected_peers,
        )

        out = None
        losses = []
        for _ in range(2):
            zero_gradients(stage_modules)
            if self.rank == 0:
                out = schedule.step(x, target=target, losses=losses)
            else:
                schedule.step()

        dist.barrier(device_ids=[self.rank])
        if self.rank == 0:
            torch.testing.assert_close(out, ref_out)
            torch.testing.assert_close(sum(losses), ref_loss)
        check_gradients(self.config, stage_modules, ref_mod, submod_names)


if __name__ == "__main__":
    run_tests()
