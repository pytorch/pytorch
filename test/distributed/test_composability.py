# Owner(s): ["oncall: distributed"]
import copy
import unittest
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, share_comm_ctx
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining.schedules import (
    _Action,
    _ComputationType,
    _PipelineScheduleRuntime,
    PipelineScheduleSingle,
    Schedule1F1B,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleInterleavedZeroBubble,
    ScheduleLoopedBFS,
)
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_distributed import (
    MultiProcContinuousTest,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    skipIfRocm,
)


# MLP Layer
class MLPModule(torch.nn.Module):
    def __init__(self, d_hid: int):
        super().__init__()
        self.net1 = torch.nn.Linear(d_hid, d_hid)
        self.relu = torch.nn.ReLU()
        self.net2 = torch.nn.Linear(d_hid, d_hid)
        self.init_weights()

    def init_weights(self):
        # ensure a proper init otherwise gradient tests will be more likely to get zero grad values
        torch.nn.init.kaiming_uniform_(
            self.net1.weight, mode="fan_in", nonlinearity="relu"
        )
        torch.nn.init.kaiming_uniform_(
            self.net2.weight, mode="fan_in", nonlinearity="relu"
        )

    def forward(self, x):
        x = self.net1(x)
        x = self.relu(x)
        x = self.net2(x)
        return x


class MLPModuleEven(torch.nn.Module):
    def __init__(self, d_hid: int):
        super().__init__()
        self.net1 = nn.Linear(d_hid, d_hid)
        self.net2 = nn.Linear(d_hid, d_hid)
        self.net3 = nn.Linear(d_hid, d_hid * 2)
        self.init_weights()

    def init_weights(self):
        torch.nn.init.kaiming_uniform_(
            self.net1.weight, mode="fan_in", nonlinearity="relu"
        )
        torch.nn.init.kaiming_uniform_(
            self.net2.weight, mode="fan_in", nonlinearity="relu"
        )
        torch.nn.init.kaiming_uniform_(
            self.net3.weight, mode="fan_in", nonlinearity="relu"
        )

    def forward(self, x):
        x = F.relu(self.net1(x))
        x = F.relu(self.net2(x))
        x = F.relu(self.net3(x))
        return x


def loss_fn(y, target, scale=1e-4):
    # Scale the loss to simulate a small learning rate and avoid exploding grads
    return torch.nn.functional.cross_entropy(y, target) * scale


class ComposabilityTest(MultiProcContinuousTest):
    hw_classification = HardwareClassification.ACCELERATOR

    @classmethod
    def setUpClass(cls):
        # Probe backend availability before process-group setup: without
        # this, get_default_backend_for_device raises at class-init time,
        # before any per-test skip can run (error instead of skip on
        # accelerators with no registered distributed backend).
        try:
            torch.distributed.get_default_backend_for_device(cls.device_type)
        except (ValueError, KeyError, RuntimeError) as e:
            raise unittest.SkipTest(
                f"no distributed backend registered for {cls.device_type}"
            ) from e
        super().setUpClass()

    @classmethod
    # device=None keeps this override callable under framework versions that
    # invoke backend_str() without a device argument.
    def backend_str(cls, device=None):
        if device is None:
            device = cls.device_type
            for _ in range(3):
                if isinstance(device, property):
                    device = device.fget(cls)
                elif callable(device):
                    device = device()
                else:
                    break
        return torch.distributed.get_default_backend_for_device(device)

    # The workers are reused for every test in this class, and each new mesh adds
    # NCCL communicators that hold /dev/shm until the workers exit, so build each
    # distinct mesh once and share it across tests.
    _meshes: ClassVar[dict[tuple, DeviceMesh]] = {}

    def _get_mesh(self, mesh_shape, mesh_dim_names) -> DeviceMesh:
        key = (self.device_type, mesh_shape, mesh_dim_names)
        if key not in self._meshes:
            self._meshes[key] = init_device_mesh(
                self.device_type, mesh_shape=mesh_shape, mesh_dim_names=mesh_dim_names
            )
        return self._meshes[key]

    def _rand_microbatches(
        self, dp_mesh, num_microbatches, dim, dtype=torch.float32, device=None
    ):
        device = device or self.device_type
        full = [
            torch.rand((num_microbatches, dim), device=device, dtype=dtype)
            for _ in range(dp_mesh.size())
        ]
        local = full[dp_mesh.get_local_rank()]
        local_mb = [[local[i].reshape((1, dim))] for i in range(num_microbatches)]
        return full, local, local_mb

    # build a pipeline stage
    def _build_pp_stage(
        self,
        pp_group,
        full_model,
        total_layers,
        apply_dp,
        stage_idx,
        num_stages,
        device,
    ):
        # divide the model (e.g. 8 layers) by the number of stages
        layers_per_stage = total_layers // num_stages
        if layers_per_stage * num_stages != total_layers:
            raise AssertionError(
                f"layers_per_stage * num_stages != total_layers: "
                f"{layers_per_stage * num_stages} vs {total_layers}"
            )
        # return offset so validation code can match partial layer back to orig model
        offset = stage_idx * layers_per_stage
        partial_model = nn.Sequential(
            *full_model[offset : (stage_idx + 1) * layers_per_stage]
        )
        partial_model.to(device)
        dp_model = apply_dp(partial_model)
        stage = PipelineStage(
            dp_model,
            stage_idx,
            num_stages,
            device,
            group=pp_group,
        )
        return stage, offset

    def _build_pp_schedule(
        self,
        device,
        ScheduleClass,
        num_microbatches,
        pp_group,
        full_model,
        total_layers,
        apply_dp,
        loss_fn,
        scale_grads=True,
        schedule_kwargs=None,
    ):
        schedule_kwargs = schedule_kwargs or {}
        if issubclass(ScheduleClass, PipelineScheduleSingle):
            pipeline_stage, offset = self._build_pp_stage(
                pp_group,
                full_model,
                total_layers,
                apply_dp,
                pp_group.rank(),
                pp_group.size(),
                device,
            )

            partial_models = [pipeline_stage.submod]
            offsets = [offset]
            pipeline_schedule = ScheduleClass(
                pipeline_stage,
                n_microbatches=num_microbatches,
                loss_fn=loss_fn,
                scale_grads=scale_grads,
                **schedule_kwargs,
            )
        else:
            n_virtual = 2
            num_stages = pp_group.size() * n_virtual
            stages = []
            offsets = []
            for i in range(n_virtual):
                stage, offset = self._build_pp_stage(
                    pp_group,
                    full_model,
                    total_layers,
                    apply_dp,
                    pp_group.rank() + n_virtual * i,
                    num_stages,
                    device,
                )
                stages.append(stage)
                offsets.append(offset)
            partial_models = [pipeline_stage.submod for pipeline_stage in stages]
            pipeline_schedule = ScheduleClass(
                stages,
                n_microbatches=num_microbatches,
                loss_fn=loss_fn,
                scale_grads=scale_grads,
                **schedule_kwargs,
            )
        return pipeline_schedule, partial_models, offsets

    @skip_if_lt_x_gpu(4)
    @parametrize(
        "ScheduleClass",
        [
            ScheduleGPipe,
            ScheduleInterleaved1F1B,
            ScheduleInterleavedZeroBubble,
        ],
    )
    def test_pp_ddp(self, device, ScheduleClass):
        device = torch.device(device).type
        if ScheduleClass == ScheduleInterleavedZeroBubble:
            # TODO: DDP + InterleavedZeroBubble is not currently supported due to issue with DDP reducer not triggering
            # https://github.com/pytorch/pytorch/issues/144530
            return

        torch.get_device_module(device).set_device(torch.device(device, self.rank))
        mesh_shape = (self.world_size // 2, 2)
        mesh_dim_names = ("dp", "pp")
        device_mesh = self._get_mesh(mesh_shape, mesh_dim_names)
        pp_group = device_mesh["pp"].get_group()
        dp_mesh = device_mesh["dp"]

        # create "entire model"
        total_layers = 8
        num_microbatches = 8
        dim = 10
        full_model = nn.ModuleList([MLPModule(dim) for _ in range(total_layers)])
        ref_model = nn.Sequential(*copy.deepcopy(full_model))
        ref_model.to(device)

        # Prepare inputs
        inputs, input_local, _ = self._rand_microbatches(
            dp_mesh, num_microbatches, dim, device=device
        )
        targets, target_local, _ = self._rand_microbatches(
            dp_mesh, num_microbatches, dim
        )

        def apply_dp(partial_model):
            return DDP(partial_model, process_group=dp_mesh.get_group())

        # Build pipeline stages, apply data parallelism and attach to a schedule
        pipeline_schedule, partial_models, offsets = self._build_pp_schedule(
            device,
            ScheduleClass,
            num_microbatches,
            pp_group,
            full_model,
            total_layers,
            apply_dp,
            loss_fn,
        )

        # Run the pipeline
        if pp_group.rank() == 0:
            pipeline_schedule.step(input_local)
        else:
            pipeline_schedule.step(target=target_local)

        # Ref model runs on 2 different inputs, accumulating grads across them.
        # this ensures that we detect if the DDP all-reduce becomes a no-op.
        for sim_dp_rank in range(dp_mesh.size()):
            loss_fn(ref_model(inputs[sim_dp_rank]), targets[sim_dp_rank]).backward()
        ref_model.to(torch.float32)
        for p in ref_model.parameters():
            p.grad = p.grad.to(torch.float32)
            p.grad /= dp_mesh.size()

        # Validate that whichever weights we have locally match that part of our local/full ref model
        ref_parameters = dict(ref_model.named_parameters())
        for partial_model, offset in zip(partial_models, offsets):
            for name, p in partial_model.named_parameters():
                parts = name.split(".")[
                    1:
                ]  # remove the DDP module. prefix (FSDP2 doesn't have one)
                parts[0] = str(int(parts[0]) + offset)
                name = ".".join(parts)
                ref_p = ref_parameters[name]
                torch.testing.assert_close(p.grad, ref_p.grad)

    @skip_if_lt_x_gpu(4)
    @parametrize("dp_type", ["FSDP", "FSDP_MP"])
    @parametrize(
        "ScheduleClass,defer_reduce_grad_wait",
        [
            (Schedule1F1B, False),
            (ScheduleInterleaved1F1B, False),
            (ScheduleInterleaved1F1B, True),
            (ScheduleLoopedBFS, False),
            (ScheduleLoopedBFS, True),
            (ScheduleInterleavedZeroBubble, False),
            (ScheduleInterleavedZeroBubble, True),
        ],
    )
    def test_pp_fsdp(self, device, dp_type, defer_reduce_grad_wait, ScheduleClass):
        device = torch.device(device).type
        torch.get_device_module(device).set_device(torch.device(device, self.rank))
        mesh_shape = (self.world_size // 2, 2)
        mesh_dim_names = ("dp", "pp")
        device_mesh = self._get_mesh(mesh_shape, mesh_dim_names)
        pp_group = device_mesh["pp"].get_group()
        dp_mesh = device_mesh["dp"]

        # fsdp_mixed-precision dtype
        mp_dtype = torch.bfloat16 if dp_type == "FSDP_MP" else torch.float32

        # create "entire model"
        total_layers = 8
        num_microbatches = 8
        dim = 10
        full_model = nn.ModuleList([MLPModule(dim) for _ in range(total_layers)])
        ref_model = nn.Sequential(*copy.deepcopy(full_model))
        ref_model.to(device)
        if dp_type == "FSDP_MP":
            ref_model.to(dtype=mp_dtype)

        # Prepare inputs
        inputs, input_local, _ = self._rand_microbatches(
            dp_mesh, num_microbatches, dim, dtype=mp_dtype, device=device
        )
        targets, target_local, _ = self._rand_microbatches(
            dp_mesh, num_microbatches, dim, dtype=mp_dtype, device=device
        )

        # Apply FSDP to stage module
        def apply_dp(partial_model):
            mp_policy = MixedPrecisionPolicy(
                param_dtype=mp_dtype,
                reduce_dtype=torch.float32,
            )
            fsdp_config = {"mesh": dp_mesh, "mp_policy": mp_policy}
            for layer in partial_model.children():
                fully_shard(
                    layer,
                    **fsdp_config,
                    reshard_after_forward=False,
                )
            return fully_shard(partial_model, **fsdp_config)

        # Build pipeline stages, apply data parallelism and attach to a schedule
        pipeline_schedule, partial_models, offsets = self._build_pp_schedule(
            device,
            ScheduleClass,
            num_microbatches,
            pp_group,
            full_model,
            total_layers,
            apply_dp,
            loss_fn,
            schedule_kwargs=(
                {"defer_reduce_grad_wait": True} if defer_reduce_grad_wait else {}
            ),
        )

        if defer_reduce_grad_wait:
            if pp_group.rank() == 0:
                pipeline_schedule.eval(input_local)
            else:
                pipeline_schedule.eval(target=target_local)
            for stage in pipeline_schedule._stages:
                self.assertIsNone(stage._gradient_reduction_handle)

        # Run the pipeline
        if pp_group.rank() == 0:
            pipeline_schedule.step(input_local)
        else:
            pipeline_schedule.step(target=target_local)
        for m in partial_models:
            for p in m.parameters():
                if p.grad is None:
                    raise AssertionError("Expected p.grad to not be None")
                # introduce a race condition for FSDP's reduce-scatter which could corrupt gradients if pipelining
                # does not properly synchronize with FSDP
                p.grad.div_(2.0)
                p.grad.mul_(2.0)

        # Ref model runs on 2 different inputs, accumulating grads across them.
        # this ensures that we detect if the FSDP reduce becomes a no-op.
        # (in fsdp case, we use one of these inputs on each DP rank)
        for sim_dp_rank in range(dp_mesh.size()):
            loss_fn(ref_model(inputs[sim_dp_rank]), targets[sim_dp_rank]).backward()
        ref_model.to(torch.float32)
        for p in ref_model.parameters():
            p.grad = p.grad.to(torch.float32)
            p.grad /= dp_mesh.size()

        # Validate that whichever weights we have locally match that part of our local/full ref model
        # (we force FSDP's grads to be all-gathered (.full_tensor) to make it simpler)
        ref_parameters = dict(ref_model.named_parameters())
        for partial_model, offset in zip(partial_models, offsets):
            for name, p in partial_model.named_parameters():
                parts = name.split(".")
                parts[0] = str(int(parts[0]) + offset)
                name = ".".join(parts)
                ref_p = ref_parameters[name]
                self.assertTrue(isinstance(p.grad, DTensor))
                torch.testing.assert_close(
                    p.grad.full_tensor(), ref_p.grad, atol=5e-5, rtol=2e-2
                )

    @skip_if_lt_x_gpu(4)
    @skipIfRocm
    @parametrize("defer_reduce_grad_wait", [False, True])
    def test_pp_fsdp_outer_gradient_accumulation(self, device, defer_reduce_grad_wait):
        device = torch.device(device).type
        torch.get_device_module(device).set_device(torch.device(device, self.rank))
        device_mesh = self._get_mesh((self.world_size, 1), ("dp", "pp"))
        dp_mesh = device_mesh["dp"]
        pp_group = device_mesh["pp"].get_group()
        dim = 10
        microbatches_per_step = 2
        num_deferred_steps = 2
        total_steps = num_deferred_steps + 1
        total_microbatches = microbatches_per_step * total_steps
        model = nn.Sequential(MLPModule(dim)).to(device)
        ref_model = copy.deepcopy(model)
        _, inputs, _ = self._rand_microbatches(
            dp_mesh, total_microbatches, dim, device=device
        )
        _, targets, _ = self._rand_microbatches(
            dp_mesh, total_microbatches, dim, device=device
        )

        def make_schedule(model, n_microbatches):
            for layer in model.children():
                fully_shard(layer, mesh=dp_mesh, reshard_after_forward=False)
            fully_shard(model, mesh=dp_mesh)
            fully_shard.state(model)._lazy_init()
            stage = PipelineStage(model, 0, 1, device, group=pp_group)
            schedule = _PipelineScheduleRuntime(
                [stage],
                n_microbatches=n_microbatches,
                loss_fn=loss_fn,
                scale_grads=False,
                defer_reduce_grad_wait=defer_reduce_grad_wait,
            )
            actions = [
                _Action(0, _ComputationType.FORWARD, i) for i in range(n_microbatches)
            ]
            actions.extend(
                _Action(0, _ComputationType.FULL_BACKWARD, i)
                for i in range(n_microbatches)
            )
            schedule._prepare_schedule_with_comms({0: actions})
            return schedule, stage

        def assert_unsharded(model, expected):
            states = [
                fsdp_param.sharded_state
                for state in fully_shard.state(model)._state_ctx.all_states
                for group in state._fsdp_param_groups
                for fsdp_param in group.fsdp_params
            ]
            self.assertNotEqual(states, [])
            self.assertEqual(
                [state == ShardedState.UNSHARDED for state in states],
                [expected] * len(states),
            )

        schedule, stage = make_schedule(model, microbatches_per_step)
        for step in range(total_steps):
            start = step * microbatches_per_step
            end = start + microbatches_per_step
            finalize_gradients = step == num_deferred_steps
            schedule.step(
                inputs[start:end],
                target=targets[start:end],
                finalize_gradients=finalize_gradients,
            )
            assert_unsharded(model, not finalize_gradients)
            self.assertIsNone(schedule._stages[0]._gradient_reduction_handle)

        self.assertNotIn(0, schedule.unsharded_stages)
        ref_schedule, _ = make_schedule(ref_model, total_microbatches)
        ref_schedule.step(inputs, target=targets)

        ref_parameters = dict(ref_model.named_parameters())
        for name, param in model.named_parameters():
            ref_param = ref_parameters[name]
            self.assertIsInstance(param.grad, DTensor)
            self.assertIsInstance(ref_param.grad, DTensor)
            self.assertEqual(
                param.grad.full_tensor(),
                ref_param.grad.full_tensor(),
                atol=1e-6,
                rtol=1e-5,
            )

        forward_only_schedule = ScheduleGPipe(
            stage,
            n_microbatches=1,
            loss_fn=loss_fn,
            scale_grads=False,
        )
        forward_only_schedule.eval(inputs[0], target=targets[0])

        state = fully_shard.state(model)
        self.assertFalse(state._state_ctx.manual_backward_finalization)
        model.zero_grad(set_to_none=True)
        model(inputs[0]).sum().backward()
        self.assertEqual(state._comm_ctx.reduce_scatter_states, [])

    @skip_if_lt_x_gpu(2)
    def test_pp_fsdp_deferred_reduction_rejects_shared_comm_ctx(self, device):
        device = torch.device(device).type
        torch.get_device_module(device).set_device(torch.device(device, self.rank))
        device_mesh = self._get_mesh((self.world_size, 1), ("dp", "pp"))
        dp_mesh = device_mesh["dp"]
        pp_group = device_mesh["pp"].get_group()
        models = [
            fully_shard(nn.Linear(8, 8).to(device), mesh=dp_mesh) for _ in range(2)
        ]
        share_comm_ctx(models)
        stages = [
            PipelineStage(model, stage_idx, 2, device, group=pp_group)
            for stage_idx, model in enumerate(models)
        ]
        with self.assertRaisesRegex(ValueError, "Do not call share_comm_ctx"):
            ScheduleLoopedBFS(
                stages,
                n_microbatches=2,
                loss_fn=loss_fn,
                defer_reduce_grad_wait=True,
            )

    @skip_if_lt_x_gpu(4)
    @parametrize("dp_type", ["FSDP", "FSDP_MP"])
    def test_pp_fsdp_unshard_reshard_runtime(self, device, dp_type):
        device = torch.device(device).type
        """Test FSDP UNSHARD/RESHARD functionality using _PipelineScheduleRuntime with custom schedules."""

        torch.get_device_module(device).set_device(torch.device(device, self.rank))
        mesh_shape = (self.world_size, 1)
        mesh_dim_names = ("dp", "pp")
        device_mesh = self._get_mesh(mesh_shape, mesh_dim_names)
        pp_group = device_mesh["pp"].get_group()
        dp_mesh = device_mesh["dp"]

        # fsdp_mixed-precision dtype
        mp_dtype = torch.bfloat16 if dp_type == "FSDP_MP" else torch.float32
        total_layers = 4
        dim = 10
        full_model = nn.ModuleList([MLPModule(dim) for _ in range(total_layers)])

        def apply_dp(partial_model):
            mp_policy = MixedPrecisionPolicy(
                param_dtype=mp_dtype,
                reduce_dtype=torch.float32,
            )
            fsdp_config = {"mesh": dp_mesh, "mp_policy": mp_policy}
            for layer in partial_model.children():
                fully_shard(
                    layer,
                    **fsdp_config,
                    reshard_after_forward=False,
                )
            return fully_shard(partial_model, **fsdp_config)

        # Build pipeline stages
        num_stages = pp_group.size()
        layers_per_stage = total_layers // num_stages
        stage_idx = pp_group.rank()
        offset = stage_idx * layers_per_stage

        partial_model = nn.Sequential(
            *full_model[offset : (stage_idx + 1) * layers_per_stage]
        )
        partial_model.to(device)
        fsdp_model = apply_dp(partial_model)
        distributed_state = fully_shard.state(fsdp_model)
        distributed_state._lazy_init()

        stage = PipelineStage(
            fsdp_model,
            stage_idx,
            num_stages,
            device,
            group=pp_group,
        )

        # Helper function to check FSDP sharding state
        def check_fsdp_unsharded_state(module, expected_unsharded=False):
            """Check if FSDP parameters are in expected sharding state."""
            distributed_state = fully_shard.state(module)
            unsharded_count = 0
            total_fsdp_params = 0

            for state in distributed_state._state_ctx.all_states:
                for group in state._fsdp_param_groups:
                    for fsdp_param in group.fsdp_params:
                        total_fsdp_params += 1
                        if fsdp_param.sharded_state == ShardedState.UNSHARDED:
                            unsharded_count += 1

            if expected_unsharded:
                self.assertEqual(
                    unsharded_count,
                    total_fsdp_params,
                    lambda msg: f"{msg}\nExpected all {total_fsdp_params} FSDP parameters to be unsharded, "
                    f"but only {unsharded_count} are unsharded",
                )
            else:
                self.assertEqual(
                    unsharded_count,
                    0,
                    lambda msg: f"{msg}\nExpected all FSDP parameters to be sharded, "
                    f"but {unsharded_count} out of {total_fsdp_params} are unsharded",
                )

            return total_fsdp_params > 0  # Return whether we found any FSDP parameters

        # Test initial state - should be sharded
        has_fsdp = check_fsdp_unsharded_state(stage.submod, expected_unsharded=False)

        if not has_fsdp:
            self.skipTest("No FSDP parameters found in the model")

        def create_schedule(computation_types, microbatch_index=None):
            schedule = {
                0: [
                    _Action(
                        stage_index=0,  # stage 0 (the only stage)
                        computation_type=comp_type,
                        microbatch_index=microbatch_index
                        if comp_type
                        in (_ComputationType.FORWARD, _ComputationType.FULL_BACKWARD)
                        else None,
                    )
                    for comp_type in computation_types
                ]
            }
            return schedule

        finalize_schedule = create_schedule(
            [
                _ComputationType.UNSHARD,
                _ComputationType.FORWARD,
                _ComputationType.FULL_BACKWARD,
                _ComputationType.REDUCE_GRAD,
                _ComputationType.WAIT_REDUCE_GRAD,
            ],
            microbatch_index=0,
        )
        unshard_reshard_schedule = create_schedule(
            [
                _ComputationType.UNSHARD,
                _ComputationType.FORWARD,
                _ComputationType.RESHARD,
            ],
            microbatch_index=0,
        )

        # Test 1: Run UNSHARD + RESHARD schedule
        runtime = _PipelineScheduleRuntime(
            [stage], n_microbatches=1, loss_fn=None, scale_grads=False
        )
        runtime.pipeline_order_with_comms = unshard_reshard_schedule
        dummy_input = torch.randn(1, dim, device=device, dtype=mp_dtype)
        runtime.step(dummy_input)

        # Verify parameters are now sharded again
        check_fsdp_unsharded_state(stage.submod, expected_unsharded=False)

        # Test 2: Run a backward schedule with explicit FSDP finalization
        runtime = _PipelineScheduleRuntime(
            [stage], n_microbatches=1, loss_fn=loss_fn, scale_grads=False
        )
        runtime.pipeline_order_with_comms = finalize_schedule
        target = torch.randn_like(dummy_input)
        runtime.step(dummy_input, target=target)

        # Verify parameters are still sharded
        check_fsdp_unsharded_state(stage.submod, expected_unsharded=False)
        self.assertNotIn(0, runtime.unsharded_stages)

        # The bookkeeping must allow the next step to unshard again.
        runtime.step(dummy_input, target=target)
        check_fsdp_unsharded_state(stage.submod, expected_unsharded=False)


instantiate_device_type_tests(
    ComposabilityTest,
    globals(),
    except_for=["cpu"],
    allow_xpu=True,
)
if __name__ == "__main__":
    run_tests()
