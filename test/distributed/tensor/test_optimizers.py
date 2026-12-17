# Owner(s): ["oncall: distributed"]

from copy import deepcopy

import torch
import torch.nn as nn
from torch.distributed.tensor import (
    distribute_module,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Replicate,
    Shard,
)
from torch.distributed.tensor.debug import CommDebugMode
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    LocalDTensorContinuousTestBase,
    map_local_tensor_for_rank,
    MLPModule,
    NUM_DEVICES,
    with_comms,
)


# shard function to do full sharding on all parameters of a module
def shard_fn(name, module, device_mesh):
    if isinstance(module, nn.Linear):
        for name, param in module.named_parameters():
            dist_param = torch.nn.Parameter(
                distribute_tensor(param, device_mesh, [Shard(0)])
            )
            # make sure partial sum get cleared after backward()
            dist_param.register_hook(
                lambda grad: grad.redistribute(placements=[Shard(0)])
            )
            module.register_parameter(name, dist_param)


# prepare input
def input_fn(mod, inputs, device_mesh):
    # split the input tensor to be sharded input
    dist_inp = distribute_tensor(inputs[0], device_mesh, [Shard(0)])
    return dist_inp


# prepare output to be local torch.Tensor
def output_fn(mod, outputs, device_mesh):
    if not isinstance(outputs, DTensor):
        raise AssertionError(f"Expected DTensor, got {type(outputs)}")
    return outputs.redistribute(placements=[Replicate()] * device_mesh.ndim).to_local()


class TestDTensorOptimizer(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

    def _assert_optimizer(
        self,
        mesh,
        model,
        optim,
        dist_model,
        dist_optim,
        inputs,
        *,
        rtol: float = 1.3e-6,
        atol: float = 1e-5,
    ):
        for iter_idx in range(2):
            # run forward/backward/optim for original model
            optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            out = model(inputs)
            loss = out.sum()
            loss.backward()
            optim.step()

            # run forward/backward/optim for distributed model
            dist_optim.zero_grad(set_to_none=(iter_idx % 2 == 0))
            dist_out = dist_model(inputs)
            dist_loss = dist_out.sum()
            dist_loss.backward()
            dist_optim.step()

            # check that the optimizer update parameters with same numerics
            for p1, p2 in zip(model.parameters(), dist_model.parameters()):
                p2 = p2.full_tensor()
                # Default 'rtol' and 'atol' for attr:`~torch.float32` are ``1.3e-6`` and ``1e-5``
                self.assertEqual(p1, p2, atol=atol, rtol=rtol)

    def test_optimizer_foreach_supported_types_include_DTensor(self):
        from torch.optim.optimizer import _foreach_supported_types

        self.assertTrue(DTensor in _foreach_supported_types)

    @with_comms
    def test_adam_1d_sharding(self):
        mesh = self.build_device_mesh()

        # lr as a Tensor is not supported for capturable=False and foreach=True
        adam_float_lr_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05},
            {"lr": 0.1, "weight_decay": 0.05, "amsgrad": True},
            {
                "lr": 0.1,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
            },
        ]
        fused_adam_float_lr_configs = [
            {"lr": 0.1, "fused": True},
            {"lr": 0.1, "weight_decay": 0.05, "amsgrad": True, "fused": True},
            {
                "lr": 0.1,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
                "fused": True,
            },
        ]
        # lr could be a Tensor or a float when fused=True for adam optimizer
        fused_adam_tensor_lr_configs = [
            {**config, "lr": torch.tensor(0.1)}
            for config in fused_adam_float_lr_configs
        ]
        fused_adam_tensor_lr_configs.extend(
            [
                {**config, "lr": torch.tensor([0.1])}
                for config in fused_adam_float_lr_configs
            ]
        )
        adam_configs = [
            *adam_float_lr_configs,
            *fused_adam_float_lr_configs,
            *fused_adam_tensor_lr_configs,
        ]

        for config in adam_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.Adam(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.Adam(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_adamw_1d_sharding(self):
        mesh = self.build_device_mesh()

        # lr as a Tensor is not supported for capturable=False and foreach=True
        adamw_float_lr_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "amsgrad": True,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
            },
        ]
        fused_adamw_float_lr_configs = [
            {"lr": 0.1, "weight_decay": 0.05, "fused": True},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "amsgrad": True,
                "fused": True,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
                "fused": True,
            },
        ]
        # lr could be a Tensor or a float when fused=True for adamW optimizer
        fused_adamw_tensor_lr_configs = [
            {**config, "lr": torch.tensor(0.1)}
            for config in fused_adamw_float_lr_configs
        ]
        fused_adamw_tensor_lr_configs.extend(
            [
                {**config, "lr": torch.tensor([0.1])}
                for config in fused_adamw_float_lr_configs
            ]
        )
        adamw_configs = [
            *adamw_float_lr_configs,
            *fused_adamw_float_lr_configs,
            *fused_adamw_tensor_lr_configs,
        ]

        for config in adamw_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.AdamW(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.AdamW(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_sgd_1d_sharding(self):
        mesh = self.build_device_mesh()

        sgd_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "momentum": 0.05, "foreach": False},
            {"lr": 0.1, "momentum": 0.05},
            {"lr": 0.1, "momentum": 0.06, "dampening": 0.07},
            {
                "lr": 0.1,
                "momentum": 0.08,
                "weight_decay": 0.05,
                "nesterov": True,
                "maximize": True,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "momentum": 0.08,
                "weight_decay": 0.05,
                "nesterov": True,
                "maximize": True,
            },
        ]

        for config in sgd_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.SGD(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.SGD(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_adagrad_1d_sharding(self):
        mesh = self.build_device_mesh()

        adagrad_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "lr_decay": 0.05, "foreach": False},
            {"lr": 0.1, "lr_decay": 0.02, "weight_decay": 0.05, "foreach": False},
            {
                "lr": 0.1,
                "lr_decay": 0.02,
                "weight_decay": 0.05,
                "initial_accumulator_value": 0.03,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "lr_decay": 0.02,
                "weight_decay": 0.05,
                "initial_accumulator_value": 0.03,
                "eps": 1e-6,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "lr_decay": 0.02,
                "weight_decay": 0.05,
                "initial_accumulator_value": 0.03,
                "eps": 1e-6,
                "maximize": True,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "lr_decay": 0.02,
                "weight_decay": 0.05,
                "initial_accumulator_value": 0.03,
                "eps": 1e-6,
                "maximize": True,
            },
        ]

        for config in adagrad_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.Adagrad(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.Adagrad(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_RMSprop_1d_sharding(self):
        mesh = self.build_device_mesh()

        RMSprop_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "alpha": 0.85, "foreach": False},
            {"lr": 0.1, "alpha": 0.88, "eps": 1e-6, "foreach": False},
            {
                "lr": 0.1,
                "alpha": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "alpha": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "momentum": 0.9,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "alpha": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "momentum": 0.9,
                "centered": True,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "alpha": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "momentum": 0.9,
                "centered": True,
                "maximize": True,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "alpha": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "momentum": 0.9,
                "centered": True,
                "maximize": True,
            },
        ]

        for config in RMSprop_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.RMSprop(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.RMSprop(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_adadelta_1d_sharding(self):
        mesh = self.build_device_mesh()

        adadelta_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "rho": 0.85, "foreach": False},
            {"lr": 0.1, "rho": 0.88, "eps": 1e-5, "foreach": False},
            {
                "lr": 0.1,
                "rho": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "rho": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
            },
            {
                "lr": 0.1,
                "rho": 0.88,
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
            },
        ]

        for config in adadelta_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.Adadelta(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.Adadelta(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_nadam_1d_sharding(self):
        mesh = self.build_device_mesh()

        nadam_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "decoupled_weight_decay": True,
            },
        ]

        for config in nadam_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.NAdam(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.NAdam(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_radam_1d_sharding(self):
        mesh = self.build_device_mesh()

        radam_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05, "foreach": False},
            {
                "lr": 0.1,
                "weight_decay": 0.05,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "decoupled_weight_decay": True,
            },
        ]

        for config in radam_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.RAdam(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.RAdam(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_adamax_1d_sharding(self):
        mesh = self.build_device_mesh()

        adamax_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "betas": (0.6, 0.66), "foreach": False},
            {"lr": 0.1, "betas": (0.6, 0.66), "eps": 1e-6, "foreach": False},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
            },
        ]

        for config in adamax_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.Adamax(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.Adamax(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(mesh, mod, opt, dist_mod, dist_opt, inp)

    @with_comms
    def test_asgd_1d_sharding(self):
        mesh = self.build_device_mesh()

        asgd_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "lambd": 0.001, "foreach": False},
            {"lr": 0.1, "lambd": 0.001, "alpha": 0.85, "foreach": False},
            {"lr": 0.1, "lambd": 0.001, "alpha": 0.85, "t0": 1e5, "foreach": False},
            {
                "lr": 0.1,
                "lambd": 0.001,
                "alpha": 0.85,
                "t0": 1e5,
                "weight_decay": 0.05,
                "foreach": False,
            },
            {
                "lr": 0.1,
                "lambd": 0.001,
                "alpha": 0.85,
                "t0": 1e5,
                "weight_decay": 0.05,
                "foreach": True,
            },
            {
                "lr": 0.1,
                "lambd": 0.001,
                "alpha": 0.85,
                "t0": 1e5,
                "weight_decay": 0.05,
                "foreach": True,
                "maximize": True,
            },
        ]

        for config in asgd_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.ASGD(mod.parameters(), **config)

            dist_mod = distribute_module(
                deepcopy(mod), mesh, shard_fn, input_fn, output_fn
            )
            dist_opt = torch.optim.ASGD(dist_mod.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)

            # TODO: We want to keep a unit test for ASGD optimizer for the time being, but we need to look into why
            # when using ASGD we need higher atol and rtol when comparing model parameters.
            # Default 'rtol' and 'atol' for attr:`~torch.float32` are ``1.3e-6`` and ``1e-5``
            # Pointer here: https://github.com/pytorch/pytorch/blob/main/torch/testing/_comparison.py#L65
            self._assert_optimizer(
                mesh, mod, opt, dist_mod, dist_opt, inp, atol=1.3e-5, rtol=1e-4
            )

    @with_comms
    def test_admaw_fused_across_meshes(self):
        mesh_shape = (2, self.world_size // 2)
        mesh_2d = init_device_mesh(
            self.device_type, mesh_shape, mesh_dim_names=("x", "y")
        )
        mesh_flatten = mesh_2d[("x", "y")]._flatten(mesh_dim_name="mesh_flatten")

        # lr as a Tensor is not supported for capturable=False and foreach=True
        adamw_float_lr_configs = [
            {"lr": 0.1, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05, "foreach": False},
            {"lr": 0.1, "weight_decay": 0.05},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "amsgrad": True,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
            },
        ]
        fused_adamw_float_lr_configs = [
            {"lr": 0.1, "weight_decay": 0.05, "fused": True},
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "amsgrad": True,
                "fused": True,
            },
            {
                "lr": 0.1,
                "betas": (0.6, 0.66),
                "eps": 1e-6,
                "weight_decay": 0.05,
                "maximize": True,
                "amsgrad": True,
                "fused": True,
            },
        ]
        # lr could be a Tensor or a float when fused=True for adamW optimizer
        fused_adamw_tensor_lr_configs = [
            {**config, "lr": torch.tensor(0.1)}
            for config in fused_adamw_float_lr_configs
        ]
        fused_adamw_tensor_lr_configs.extend(
            [
                {**config, "lr": torch.tensor([0.1])}
                for config in fused_adamw_float_lr_configs
            ]
        )
        adamw_configs = [
            *adamw_float_lr_configs,
            *fused_adamw_float_lr_configs,
            *fused_adamw_tensor_lr_configs,
        ]

        # shard function to do full sharding on all parameters of a module
        def _shard_fn_2d(name, module, device_mesh):
            if isinstance(module, nn.Linear):
                for name, param in module.named_parameters():
                    dist_param = torch.nn.Parameter(
                        distribute_tensor(param, device_mesh, [Replicate(), Shard(0)])
                    )
                    # make sure partial sum get cleared after backward()
                    dist_param.register_hook(
                        lambda grad: grad.redistribute(
                            placements=[Replicate(), Shard(0)]
                        )
                    )
                    module.register_parameter(name, dist_param)

        # prepare input
        def _input_fn_2d(mod, inputs, device_mesh):
            # split the input tensor to be sharded input on a 2d mesh
            dist_inp = DTensor.from_local(
                inputs[0], device_mesh, [Replicate(), Shard(0)], run_check=False
            )
            return dist_inp

        for config in adamw_configs:
            mod = MLPModule(self.device_type)
            opt = torch.optim.AdamW(mod.parameters(), **config)

            mod_copy = deepcopy(mod)
            # MLPModule.net1 is sharded on the flatten mesh
            distribute_module(
                mod_copy.net1, mesh_flatten, shard_fn, input_fn, output_fn
            )
            # MLPModule.net2 is sharded on the 2d mesh
            distribute_module(
                mod_copy.net2, mesh_2d, _shard_fn_2d, _input_fn_2d, output_fn
            )
            dist_opt = torch.optim.AdamW(mod_copy.parameters(), **config)

            # use ones to make sure the single machine model have the same input
            # on different ranks
            inp = torch.ones(8, 10, device=self.device_type)
            self._assert_optimizer(None, mod, opt, mod_copy, dist_opt, inp)

    def _grad_scaler_step(self, params):
        # one GradScaler step from scale 2.0, returns the scale after update()
        opt = torch.optim.SGD(params, lr=0.5)
        scaler = torch.amp.GradScaler(self.device_type, init_scale=2.0)
        scaler.scale(torch.tensor(1.0, device=self.device_type))
        scaler.step(opt)
        scaler.update()
        return scaler.get_scale()

    def _ones_param(self, size, mesh=None, placements=None, grad=None):
        tensor = torch.ones(size, device=self.device_type)
        grad = torch.ones_like(tensor) if grad is None else grad
        if mesh is None:
            param = nn.Parameter(tensor)
        else:
            param = nn.Parameter(distribute_tensor(tensor, mesh, placements))
            grad = distribute_tensor(grad, mesh, placements)
        param.grad = grad
        return param

    @with_comms
    def test_grad_scaler_found_inf_replicate_first_grad(self):
        # GradScaler checks all grads of a device and dtype in one call. With a
        # Replicate grad first and one inf in a sharded grad that only one rank
        # (or one row of the mesh) holds, every rank must skip the step.
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        mesh_2d = init_device_mesh(self.device_type, (2, self.world_size // 2))
        cases = [(mesh_1d, [Shard(0)]), (mesh_2d, [Shard(0), Replicate()])]
        # with fewer than 4 ranks, mesh dim 1 has size 1 and every rank holds the inf
        if self.world_size >= 4:
            cases.append((mesh_2d, [Replicate(), Shard(0)]))
        for mesh, placements in cases:
            size = (self.world_size, 4)
            weight_grad = torch.ones(size, device=self.device_type)
            weight_grad[-1, 0] = float("inf")
            bias = self._ones_param(4, mesh, [Replicate()] * mesh.ndim)
            weight = self._ones_param(size, mesh, placements, grad=weight_grad)

            self.assertEqual(self._grad_scaler_step([bias, weight]), 1.0)
            self.assertEqual(bias.to_local(), torch.ones(4))
            self.assertEqual(weight.full_tensor(), torch.ones(size))

    @with_comms
    @parametrize("has_inf", [True, False])
    def test_grad_scaler_plain_scalar_first_grad(self, has_inf):
        # a plain scalar param registered before the DTensor params comes first in
        # the grads list; the inf (if any) is in a sharded grad that one rank holds
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        size = (self.world_size, 4)
        weight_grad = torch.ones(size, device=self.device_type)
        if has_inf:
            weight_grad[-1, 0] = float("inf")
        params = [
            self._ones_param(()),
            self._ones_param(4, mesh, [Replicate()]),
            self._ones_param(size, mesh, [Shard(0)], grad=weight_grad),
        ]

        self.assertEqual(self._grad_scaler_step(params), 1.0 if has_inf else 2.0)
        # without an inf, the unscaled grads are 0.5 and SGD with lr 0.5 subtracts 0.25
        expected = 1.0 if has_inf else 0.75
        for param in params:
            full = param.full_tensor() if isinstance(param, DTensor) else param
            self.assertEqual(full, torch.full(param.shape, expected))

    @with_comms
    def test_grad_scaler_finite_grads_mixed_meshes(self):
        # finite grads still step when a Replicate DTensor grad is followed by a
        # plain 0-dim tensor grad, or by a grad on a mesh of another ndim
        mesh_1d = init_device_mesh(self.device_type, (self.world_size,))
        mesh_2d = init_device_mesh(self.device_type, (2, self.world_size // 2))
        for first_mesh, second in [
            (mesh_1d, lambda: self._ones_param(())),
            (mesh_2d, lambda: self._ones_param(4, mesh_1d, [Replicate()])),
        ]:
            params = [
                self._ones_param(4, first_mesh, [Replicate()] * first_mesh.ndim),
                second(),
            ]

            self.assertEqual(self._grad_scaler_step(params), 2.0)
            # the unscaled grads are 0.5, so SGD with lr 0.5 subtracts 0.25
            for param in params:
                local = param.to_local() if isinstance(param, DTensor) else param
                self.assertEqual(local, torch.full(param.shape, 0.75))

    def _dp_tp_mesh(self):
        return init_device_mesh(
            self.device_type, (2, self.world_size // 2), mesh_dim_names=("dp", "tp")
        )

    @with_comms
    @parametrize("dp_first", [True, False])
    def test_grad_scaler_found_inf_dp_and_dp_tp_meshes(self, dp_first):
        # FSDP2 + TP: a grad on the 1-D dp sub-mesh (e.g. a norm weight) and a grad
        # on the 2-D (dp, tp) mesh come in one call. Only the last rank holds the
        # inf, so found_inf has to cross tp too, whichever mesh comes first.
        mesh_2d = self._dp_tp_mesh()
        size = (self.world_size, 4)
        weight_grad = torch.ones(size, device=self.device_type)
        weight_grad[-1, -1] = float("inf")
        norm = self._ones_param(size, mesh_2d["dp"], [Shard(0)])
        weight = self._ones_param(size, mesh_2d, [Shard(0), Shard(1)], grad=weight_grad)
        params = [norm, weight] if dp_first else [weight, norm]

        self.assertEqual(self._grad_scaler_step(params), 1.0)
        for param in params:
            self.assertEqual(param.full_tensor(), torch.ones(size))

    @with_comms
    @parametrize("bridge_first", [True, False])
    def test_grad_scaler_found_inf_replicated_bridge(self, bridge_first):
        # a [Replicate(), Replicate()] grad on (dp, tp) and a Shard(0) grad on the
        # dp sub-mesh with an inf that only the last rank sees. The 2-D grad has no
        # non-Replicate dim, but found_inf still has to cross tp.
        mesh_2d = self._dp_tp_mesh()
        dp_mesh = mesh_2d["dp"]
        size = (self.world_size, 4)
        inf_rank = self.world_size - 1

        def local_grad(tensor, rank):
            tensor = tensor.clone()
            if rank == inf_rank:
                tensor[-1, 0] = float("inf")
            return tensor

        local = map_local_tensor_for_rank(
            torch.ones(size[0] // dp_mesh.size(), 4, device=self.device_type),
            self.rank,
            local_grad,
        )
        norm = self._ones_param(size, dp_mesh, [Shard(0)])
        norm.grad = DTensor.from_local(local, dp_mesh, [Shard(0)], run_check=False)
        bridge = self._ones_param(4, mesh_2d, [Replicate(), Replicate()])
        params = [bridge, norm] if bridge_first else [norm, bridge]

        self.assertEqual(self._grad_scaler_step(params), 1.0)
        self.assertEqual(bridge.to_local(), torch.ones(4))
        self.assertEqual(norm.full_tensor(), torch.ones(size))

    @with_comms
    @parametrize("has_inf", [True, False])
    def test_grad_scaler_all_replicate_grads_no_comms(self, has_inf):
        # with only Replicate grads on one mesh, every rank already has the same
        # found_inf, so the handler issues no collective
        mesh_2d = self._dp_tp_mesh()
        grad = torch.ones(4, device=self.device_type)
        if has_inf:
            grad[0] = float("inf")
        params = [
            self._ones_param(4, mesh_2d, [Replicate(), Replicate()]),
            self._ones_param(4, mesh_2d, [Replicate(), Replicate()], grad=grad),
        ]

        with CommDebugMode() as comm_mode:
            scale = self._grad_scaler_step(params)
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(scale, 1.0 if has_inf else 2.0)
        # without an inf, the unscaled grads are 0.5 and SGD with lr 0.5 subtracts 0.25
        expected = 1.0 if has_inf else 0.75
        for param in params:
            self.assertEqual(param.to_local(), torch.full((4,), expected))

    @with_comms
    @parametrize("foreach", [True, False])
    def test_adamw_sharding_cache_no_leak(self, foreach):
        """Step-varying scalar args (like AdamW's bias corrections) must not
        cause unbounded growth of the DTensor sharding propagation cache.

        foreach=True exercises the ScalarList-in-list path (_foreach_addcdiv_),
        foreach=False exercises the scalar-kwarg path (addcdiv_ value=...).
        """
        mesh = init_device_mesh(self.device_type, (self.world_size,))
        model = MLPModule(self.device_type)
        for name, param in model.named_parameters():
            dist_param = nn.Parameter(distribute_tensor(param, mesh, [Shard(0)]))
            dist_param.register_hook(
                lambda grad: grad.redistribute(placements=[Shard(0)])
            )
            # set the parameter on the parent module
            parts = name.split(".")
            mod = model
            for part in parts[:-1]:
                mod = getattr(mod, part)
            mod.register_parameter(parts[-1], dist_param)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=foreach)

        def run_step():
            inp = distribute_tensor(
                torch.randn(8, 10, device=self.device_type), mesh, [Shard(0)]
            )
            out = model(inp)
            out.sum().backward()
            optimizer.step()
            optimizer.zero_grad()

        # Warmup to populate caches
        for _ in range(3):
            run_step()

        _, misses_after_warmup = torch._C._get_DTensor_sharding_propagator_cache_stats()

        for _ in range(10):
            run_step()

        # After warmup, the cache should be fully populated: no new
        # misses across subsequent training steps.
        _, misses_after_steps = torch._C._get_DTensor_sharding_propagator_cache_stats()
        self.assertEqual(
            misses_after_warmup,
            misses_after_steps,
            lambda msg: f"{msg}\nCache misses increased from {misses_after_warmup} to "
            f"{misses_after_steps} over 10 steps (expected 0 new misses "
            "after warmup)",
        )


instantiate_parametrized_tests(TestDTensorOptimizer)

TestDTensorOptimizerWithLocalTensor = create_local_tensor_test_class(
    TestDTensorOptimizer,
    base_class=LocalDTensorContinuousTestBase,
)

if __name__ == "__main__":
    run_tests()
