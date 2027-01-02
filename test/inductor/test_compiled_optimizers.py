# Owner(s): ["module: inductor"]

import random
import sys
import types
import unittest
import weakref
from contextlib import ExitStack
from copy import deepcopy
from typing import NamedTuple

from expecttest import assert_expected_inline

import torch
import torch._inductor
import torch._inductor.cudagraph_trees
import torch.optim.lr_scheduler
from torch._higher_order_ops import foreach_map
from torch._inductor import config
from torch._inductor.test_case import TestCase
from torch.optim import (
    Adadelta,
    Adagrad,
    Adam,
    Adamax,
    AdamW,
    ASGD,
    NAdam,
    RAdam,
    RMSprop,
    Rprop,
    SGD,
    SparseAdam,
)
from torch.optim.lr_scheduler import (
    ChainedScheduler,
    ConstantLR,
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    CyclicLR,
    ExponentialLR,
    LambdaLR,
    LinearLR,
    MultiplicativeLR,
    MultiStepLR,
    OneCycleLR,
    PolynomialLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_optimizers import (
    _get_optim_inputs_including_global_cliquey_kwargs,
    optim_db,
    optims,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    skipIfRocm,
    skipIfXpu,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_TRITON, requires_triton


def get_inputs(optim):
    steps = []
    params = []
    grads = []
    exp_avgs = []
    exp_avg_sqs = []
    for group in optim.param_groups:
        for p in group["params"]:
            params.append(p)
            grads.append(p.grad)
            state = optim.state[p]
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            steps.append(state["step"])

    return steps, params, exp_avgs, exp_avg_sqs


def update_exp_avg_sq(exp_avg_sq, grad, beta2):
    return exp_avg_sq.mul(beta2).addcmul(grad, grad, value=1 - beta2)


def update_param(param, step, exp_avg, exp_avg_sq, beta1, beta2, lr, eps):
    bias_correction1 = 1 - torch.pow(beta1, step)
    bias_correction2 = (1 - torch.pow(beta2, step)).sqrt()
    step_size = (lr / bias_correction1).neg()
    denom = (exp_avg_sq.sqrt() / (bias_correction2 * step_size)).add(eps / step_size)
    return torch.add(param, torch.div(exp_avg, denom))


def foreach_map_adam(
    steps,
    params,
    exp_avgs,
    exp_avg_sqs,
    weight_decay=0,
    beta1=0.9,
    beta2=0.999,
    lr=1e-3,
    eps=1e-8,
):
    with torch.no_grad():
        grads = [param.grad for param in params]
        # update step
        updated_steps = foreach_map(lambda x: x + 1, steps)
        torch._foreach_copy_(steps, updated_steps)

        if weight_decay != 0:
            grads = foreach_map(torch.add, grads, params, alpha=weight_decay)

        # HOPS cannot have multiple outputs at the moment
        # need to call foreach_map once for each output
        exp_avgs_updated = foreach_map(torch.lerp, exp_avgs, grads, 1 - beta1)
        exp_avgs_sq_updated = foreach_map(update_exp_avg_sq, exp_avg_sqs, grads, beta2)
        params_updated = foreach_map(
            update_param,
            params,
            steps,
            exp_avgs_updated,
            exp_avgs_sq_updated,
            beta1,
            beta2,
            lr,
            eps,
        )
        # No input mutation for HOPS
        torch._foreach_copy_(exp_avgs, exp_avgs_updated)
        torch._foreach_copy_(exp_avg_sqs, exp_avgs_sq_updated)
        torch._foreach_copy_(params, params_updated)
    return


# Note: we use atypical values to amplify error
LR_SCHEDULER_TO_KWARGS = {
    LambdaLR: {"lr_lambda": lambda x: 10},
    MultiplicativeLR: {"lr_lambda": lambda x: 10},
    StepLR: {"step_size": 1, "gamma": 100},
    MultiStepLR: {"milestones": [1, 2], "gamma": 100},
    ExponentialLR: {"gamma": 100},
    SequentialLR: {"schedulers": None, "milestones": [1, 2]},
    CosineAnnealingLR: {"T_max": 7},
    ChainedScheduler: {"schedulers": None},
    CyclicLR: {"base_lr": 0.001, "max_lr": 0.02, "cycle_momentum": False},
    CosineAnnealingWarmRestarts: {"T_0": 1},
    OneCycleLR: {
        "max_lr": 0.02,
        "cycle_momentum": False,
        "steps_per_epoch": 1,
        "epochs": 10,
    },
    ConstantLR: {"factor": 0.001},
    LinearLR: {},
    ReduceLROnPlateau: {"factor": 0.99, "patience": 1},
    PolynomialLR: {},
}


def create_scheduler(scheduler, optim):
    kwargs = deepcopy(LR_SCHEDULER_TO_KWARGS[scheduler])
    if "schedulers" in kwargs:
        kwargs["schedulers"] = [
            create_scheduler(torch.optim.lr_scheduler.ConstantLR, optim)
            for _ in range(2)
        ] + [create_scheduler(torch.optim.lr_scheduler.LambdaLR, optim)]

    if scheduler == ChainedScheduler:
        return scheduler(**kwargs)
    else:
        return scheduler(optim, **kwargs)


class KernelCounts(NamedTuple):
    multitensor: int
    singletensor: int


# With different settings for certain
# tests you can get different kernel counts
# This maps the test name to the
# expected kernel count

# fmt: off
# expecttest got error after PYFMT add line break for the triple quotes
pu1_name = torch._C._get_privateuse1_backend_name()
KERNEL_COUNT_OVERRIDES = {
    "test_rmsprop_foreach_weight_decay_cpu": lambda x: assert_expected_inline(x, """12""") ,
    "test_nadam_foreach_weight_decay_momentum_decay_cpu": lambda x: assert_expected_inline(x, """20"""),
    "test_adam_capturable_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adam_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adam_weight_decay_amsgrad_capturable_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adam_weight_decay_amsgrad_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adam_weight_decay_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adam_weight_decay_maximize_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    "test_adamw_amsgrad_capturable_foreach_cuda": lambda x: assert_expected_inline(x, """3"""),
    "test_adamw_amsgrad_capturable_foreach_xpu": lambda x: assert_expected_inline(x, """3"""),
    f"test_adamw_amsgrad_capturable_foreach_{pu1_name}": lambda x: assert_expected_inline(x, """3"""),
    "test_adamw_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adamw_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_tensor_betas_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_tensor_betas_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adamw_tensor_lr_tensor_betas_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_tensor_betas_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_tensor_betas_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adamw_tensor_lr_tensor_betas_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adamw_tensor_lr_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adamw_tensor_lr_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adam_tensor_lr_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_tensor_betas_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_tensor_betas_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adam_tensor_lr_tensor_betas_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_tensor_betas_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_tensor_lr_tensor_betas_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adam_tensor_lr_tensor_betas_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_amsgrad_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adam_amsgrad_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adam_amsgrad_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adadelta_tensor_lr_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adadelta_tensor_lr_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adadelta_tensor_lr_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_rmsprop_tensor_lr_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_rmsprop_tensor_lr_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_rmsprop_tensor_lr_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adadelta_foreach_weight_decay_maximize_cpu": lambda x: assert_expected_inline(x, """12"""),
    "test_adadelta_foreach_rho_weight_decay_cpu": lambda x: assert_expected_inline(x, """12"""),
    "test_adadelta_foreach_weight_decay_cpu": lambda x: assert_expected_inline(x, """12"""),
    "test_sgd_foreach_momentum_weight_decay_cpu": lambda x: assert_expected_inline(x, """16"""),
    "test_sgd_foreach_momentum_nesterov_weight_decay_cpu": lambda x: assert_expected_inline(x, """16"""),
    "test_sgd_momentum_dampening_foreach_cuda": lambda x: assert_expected_inline(x, """5"""),
    "test_sgd_momentum_dampening_foreach_xpu": lambda x: assert_expected_inline(x, """5"""),
    f"test_sgd_momentum_dampening_foreach_{pu1_name}": lambda x: assert_expected_inline(x, """5"""),
    "test_sgd_momentum_foreach_cuda": lambda x: assert_expected_inline(x, """5"""),
    "test_sgd_momentum_foreach_xpu": lambda x: assert_expected_inline(x, """5"""),
    f"test_sgd_momentum_foreach_{pu1_name}": lambda x: assert_expected_inline(x, """5"""),
    "test_sgd_weight_decay_maximize_cuda": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_weight_decay_maximize_xpu": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_weight_decay_maximize_cpu": lambda x: assert_expected_inline(x, """4"""),
    f"test_sgd_weight_decay_maximize_{pu1_name}": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_weight_decay_cpu": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_weight_decay_cuda": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_weight_decay_xpu": lambda x: assert_expected_inline(x, """4"""),
    f"test_sgd_weight_decay_{pu1_name}": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_momentum_weight_decay_foreach_cuda": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_momentum_weight_decay_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    f"test_sgd_momentum_weight_decay_foreach_{pu1_name}": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_momentum_nesterov_weight_decay_foreach_cuda": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_momentum_nesterov_weight_decay_foreach_xpu": lambda x: assert_expected_inline(x, """2"""),
    f"test_sgd_momentum_nesterov_weight_decay_foreach_{pu1_name}": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_cuda": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_cpu": lambda x: assert_expected_inline(x, """4"""),
    "test_sgd_xpu": lambda x: assert_expected_inline(x, """4"""),
    f"test_sgd_{pu1_name}": lambda x: assert_expected_inline(x, """4"""),
    "test_adagrad_tensor_lr_cpu": lambda x: assert_expected_inline(x, """6"""),
    "test_adagrad_tensor_lr_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adagrad_tensor_lr_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adagrad_tensor_lr_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_adamax_tensor_lr_weight_decay_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_adamax_tensor_lr_weight_decay_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_adamax_tensor_lr_weight_decay_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_asgd_tensor_lr_weight_decay_maximize_capturable_cuda": lambda x: assert_expected_inline(x, """5"""),
    "test_asgd_tensor_lr_weight_decay_maximize_capturable_xpu": lambda x: assert_expected_inline(x, """5"""),
    f"test_asgd_tensor_lr_weight_decay_maximize_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """5"""),
    "test_nadam_tensor_lr_weight_decay_momentum_decay_decoupled_weight_decay_capturable_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_nadam_tensor_lr_weight_decay_momentum_decay_decoupled_weight_decay_capturable_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_nadam_tensor_lr_weight_decay_momentum_decay_decoupled_weight_decay_capturable_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_radam_tensor_lr_capturable_weight_decay_decoupled_weight_decay_cuda": lambda x: assert_expected_inline(x, """6"""),
    "test_radam_tensor_lr_capturable_weight_decay_decoupled_weight_decay_xpu": lambda x: assert_expected_inline(x, """6"""),
    f"test_radam_tensor_lr_capturable_weight_decay_decoupled_weight_decay_{pu1_name}": lambda x: assert_expected_inline(x, """6"""),
    "test_sgd_tensor_lr_cpu": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_tensor_lr_cuda": lambda x: assert_expected_inline(x, """2"""),
    "test_sgd_tensor_lr_xpu": lambda x: assert_expected_inline(x, """2"""),
    f"test_sgd_tensor_lr_{pu1_name}": lambda x: assert_expected_inline(x, """2"""),
}
# fmt: on

# also tracks currently supported optimizers
KERNEL_COUNTS = {
    Adam: KernelCounts(multitensor=2, singletensor=8),
    AdamW: KernelCounts(multitensor=2, singletensor=8),
    NAdam: KernelCounts(multitensor=2, singletensor=8),
    Rprop: KernelCounts(multitensor=2, singletensor=8),
    RMSprop: KernelCounts(multitensor=2, singletensor=8),
    Adadelta: KernelCounts(multitensor=2, singletensor=8),
    Adagrad: KernelCounts(multitensor=2, singletensor=8),
    SGD: KernelCounts(multitensor=1, singletensor=8),
    ASGD: KernelCounts(multitensor=2, singletensor=8),
    RAdam: KernelCounts(multitensor=2, singletensor=8),
    Adamax: KernelCounts(multitensor=2, singletensor=8),
}


def build_opt_kwarg_db():
    compiled_opt_db = []
    for optim_info in optim_db:
        if optim_info.optim_cls not in KERNEL_COUNTS:
            continue

        device_list = ["cpu"]
        if acc := torch.accelerator.current_accelerator():
            device_list.append(acc.type)
        for device in device_list:
            for optim_inputs in _get_optim_inputs_including_global_cliquey_kwargs(
                device, None, optim_info, skip=("differentiable", "fused")
            ):
                kwargs = dict(optim_inputs.kwargs)
                name = f"test_{optim_info.optim_cls.__name__.lower()}"

                has_tensor_lr = False
                for key, val in kwargs.items():
                    if (key != "lr" and key != "betas") and (
                        not isinstance(val, bool) or (isinstance(val, bool) and val)
                    ):
                        name += "_" + key

                    if key == "lr" and isinstance(kwargs["lr"], torch.Tensor):
                        has_tensor_lr = True
                        name += "_tensor_lr"

                    if key == "betas" and isinstance(kwargs["betas"][0], torch.Tensor):
                        name += "_tensor_betas"

                name += f"_{device}"

                kwargs["device"] = device
                if name in KERNEL_COUNT_OVERRIDES:
                    kwargs["kernel_count"] = KERNEL_COUNT_OVERRIDES[name]
                else:
                    kwargs["kernel_count"] = (
                        KERNEL_COUNTS[optim_info.optim_cls].multitensor
                        if kwargs.get("foreach", False) and device != "cpu"
                        else KERNEL_COUNTS[optim_info.optim_cls].singletensor
                    )

                if kwargs["kernel_count"] is None or kwargs.get("fused", False):
                    continue

                if has_tensor_lr:
                    for scheduler_cls in LR_SCHEDULER_TO_KWARGS:
                        name_w_scheduler = name + f"_{scheduler_cls.__name__.lower()}"
                        compiled_opt_db.append(
                            (
                                optim_info.optim_cls,
                                name_w_scheduler,
                                kwargs,
                                scheduler_cls,
                            )
                        )
                else:
                    compiled_opt_db.append((optim_info.optim_cls, name, kwargs, None))

    return compiled_opt_db


COMPILED_OPT_KWARG_DB = build_opt_kwarg_db()

aten = torch.ops.aten


try:
    try:
        from .test_torchinductor import check_model, check_model_gpu
    except ImportError:
        from test_torchinductor import (  # @manual=fbcode//caffe2/test/inductor:test_inductor-library
            check_model,
            check_model_gpu,
        )
except (unittest.SkipTest, ImportError) as e:
    sys.stderr.write(f"{type(e)}: {e}\n")
    if __name__ == "__main__":
        sys.exit(0)
    raise


def call_scheduler(scheduler):
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(1.0)  # we won't reduce the metric over two iters anyway
    else:
        scheduler.step()


def compile_opt(opt_compiled, closure=None, fullgraph=True):
    # run the patcher so that step has the expected structure
    torch._dynamo.eval_frame.TorchPatcher.patch()

    # unwrap step TWICE to avoid a deliberate graph break due to
    # a limitation of functionalization/no_grad detection
    # see the [Note on graph break] in optimizer.py
    # This ignores the outer _use_grad_if_differentiable wrapper
    # and instead manually disables grad before calling step, which is fine
    # for now as dynamo does not support differentiable optimizers anyway
    step_fn = opt_compiled.step.__wrapped__.__wrapped__

    # This ensures we don't receive spam of warnings from LR Scheduler
    opt_compiled._opt_called = True

    if closure is not None:

        def fn():
            step_fn(opt_compiled, closure)

    else:

        def fn():
            step_fn(opt_compiled)

    return torch.compile(fn, backend="inductor", fullgraph=fullgraph)


def check_optim(
    self,
    optim_cls,
    params_eager,
    params_compiled,
    state_eager,
    state_compiled,
    atol=None,
    rtol=None,
):
    params_eager = list(params_eager)
    params_compiled = list(params_compiled)
    # Note on tolerances:
    # test_correctness_Adadelta_cuda_float32
    # Mismatched elements: 10 / 100 (10.0%)
    # Greatest absolute difference: 4.838220775127411e-05 at index (7, 4) (up to 1e-05 allowed)
    # Greatest relative difference: 0.007270356640219688 at index (7, 2) (up to 1e-05 allowed)
    # This is due to floating point ordering error + usage of sqrt
    rtol = None
    atol = None
    if optim_cls is Adadelta:
        rtol = 5.5e-4
        atol = 5e-5

    # inductor/test_compiled_optimizers.py::CompiledOptimizerTests::test_nadam_tensor_lr_weight_decay_momentum_decay_decoupled_weight_decay_capturable_foreach_cuda_lambdalr
    # Mismatched elements: 100 / 100 (100.0%)
    # Greatest absolute difference: 1.4960765838623047e-05 at index (2, 0) (up to 1e-05 allowed)
    # Greatest relative difference: 1.686977884673979e-05 at index (2, 0) (up to 1.3e-06 allowed)
    if optim_cls is NAdam:
        atol = 1.5e-5
        rtol = 1.7e-5

    self.assertEqual(list(params_eager), list(params_compiled), atol=atol, rtol=rtol)

    for p_eager, p_compiled in zip(params_eager, params_compiled):
        self.assertEqual(
            state_eager[p_eager],
            state_compiled[p_compiled],
            atol=atol,
            rtol=rtol,
        )


def make_test(
    optim_cls,
    closure=None,
    scheduler_cls=None,
    kernel_count=2,
    device=None,
    **kwargs,
):
    @config.patch("score_fusion_memory_threshold", 1)
    def test_fn(self):
        stack = ExitStack()
        try:
            # https://github.com/pytorch/pytorch/issues/118715 for capturable Adagrad support
            # https://github.com/pytorch/pytorch/issues/118018 for capturable SGD support
            run_cudagraphs = device == "cuda" and optim_cls not in (Adagrad, SGD)
            if run_cudagraphs:
                stack.enter_context(config.patch({"triton.cudagraphs": True}))

            kwargs_compiled = deepcopy(kwargs)
            if isinstance(kwargs.get("lr"), torch.Tensor):
                kwargs["lr"] = kwargs["lr"].to(device)
                kwargs_compiled["lr"] = kwargs_compiled["lr"].to(device)

            if "betas" in kwargs and isinstance(kwargs["betas"][0], torch.Tensor):
                kwargs["betas"] = (
                    kwargs["betas"][0].to(device),
                    kwargs["betas"][1].to(device),
                )
                kwargs_compiled["betas"] = (
                    kwargs_compiled["betas"][0].to(device),
                    kwargs_compiled["betas"][1].to(device),
                )

            torch._dynamo.reset()
            torch._inductor.metrics.reset()
            input = torch.ones([10, 10], device=device)
            model_eager = torch.nn.Sequential(
                *[torch.nn.Linear(10, 10, device=device) for _ in range(2)]
            )
            model_eager(input).sum().backward()

            input = torch.ones([10, 10], device=device)
            model_compiled = deepcopy(model_eager)
            model_compiled(input).sum().backward()

            opt_eager = optim_cls(model_eager.parameters(), **kwargs)
            opt_compiled = optim_cls(model_compiled.parameters(), **kwargs_compiled)
            compiled_step = compile_opt(opt_compiled, closure=closure)

            if scheduler_cls:
                scheduler_compiled = create_scheduler(scheduler_cls, opt_compiled)
                scheduler_eager = create_scheduler(scheduler_cls, opt_eager)
                # some schedulers only change after at least an epoch has passed
                scheduler_compiled.last_epoch = 1
                scheduler_eager.last_epoch = 1

            with torch.set_grad_enabled(False):
                for _ in range(2):
                    compiled_step()
                    opt_eager.step()
                    if scheduler_cls:
                        call_scheduler(scheduler_eager)
                        call_scheduler(scheduler_compiled)

            check_optim(
                self,
                optim_cls,
                model_eager.parameters(),
                model_compiled.parameters(),
                opt_eager.state,
                opt_compiled.state,
            )

            if run_cudagraphs:
                self.check_cudagraphs_ran()

            if self.check_kernel_count:
                # currently, we compile the step and the rest of the computation
                # separately because the step is a single element tensor
                # hence, the usual kernel count is 2
                if isinstance(kernel_count, types.LambdaType):
                    kernel_count(str(torch._inductor.metrics.generated_kernel_count))
                else:
                    self.assertEqual(
                        torch._inductor.metrics.generated_kernel_count, kernel_count
                    )
        finally:
            stack.close()

    if device != "cpu":
        test_fn = requires_triton()(test_fn)

    return test_fn


def make_recompile_test(optim_cls, closure=None, kernel_count=2, **kwargs):
    @config.patch("score_fusion_memory_threshold", 1)
    @onlyAccelerator
    @requires_triton()
    def test_fn(self, device):
        torch._dynamo.reset()
        torch._inductor.metrics.reset()
        input = torch.ones([10, 10], device=device)
        model = torch.nn.Sequential(
            *[torch.nn.Linear(10, 10, device=device) for _ in range(2)]
        )
        model(input).sum().backward()

        opt_compiled = optim_cls(model.parameters(), **kwargs)
        compiled_step = compile_opt(opt_compiled)

        # check no recompile here
        with torch.set_grad_enabled(False):
            for _ in range(4):
                compiled_step()

            # perturb state to force recompile
            # SGD has an empty state
            if optim_cls is SGD:
                opt_compiled.param_groups[0]["lr"] = 0.02
            elif optim_cls is Adagrad:
                state_tensor = opt_compiled.state[
                    opt_compiled.param_groups[0]["params"][0]
                ]["sum"]
                opt_compiled.state[opt_compiled.param_groups[0]["params"][0]]["sum"] = (
                    torch.zeros_like(state_tensor)
                )
            elif optim_cls is Adam:  # ensure we are guarding on the data_ptr of states
                state_tensor = opt_compiled.state[
                    opt_compiled.param_groups[0]["params"][0]
                ]["exp_avg"]
                opt_compiled.state[opt_compiled.param_groups[0]["params"][0]][
                    "exp_avg"
                ] = torch.zeros_like(state_tensor)
            else:
                opt_compiled.state.clear()

            compiled_step()

        if self.check_kernel_count and kernel_count is not None:
            # currently, we compile the step and the rest of the computation
            # separately because the step is a single element tensor
            # hence, the usual kernel count is 2
            # multiply by 2 to account for the recompile
            multiplier = 2

            self.assertEqual(
                torch._inductor.metrics.generated_kernel_count,
                multiplier * kernel_count,
            )

    return test_fn


class CompiledOptimizerParityTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @requires_triton()
    @optims(optim_db, dtypes=[torch.float32])
    @parametrize("use_closure", [True, False])
    def test_correctness(self, device, dtype, optim_info, use_closure):
        torch.get_device_module(device).manual_seed_all(0)
        torch.manual_seed(0)
        random.seed(0)
        optim_cls = optim_info.optim_cls
        all_optim_inputs = _get_optim_inputs_including_global_cliquey_kwargs(
            device, dtype, optim_info, skip=("differentiable",)
        )

        if optim_info.step_requires_closure and not use_closure:
            return

        for optim_input in all_optim_inputs:
            kwargs = optim_input.kwargs

            use_scheduler = isinstance(kwargs.get("lr", None), torch.Tensor)
            scheduler_classes = (
                list(LR_SCHEDULER_TO_KWARGS.keys()) if use_scheduler else [None]
            )

            for scheduler_cls in scheduler_classes:
                torch._dynamo.reset()
                torch._inductor.metrics.reset()
                input = torch.ones([10, 10], device=device)
                model_eager = torch.nn.Sequential(
                    *[
                        torch.nn.Linear(10, 10, device=device, bias=False)
                        for _ in range(2)
                    ]
                )
                model_eager(input).sum().backward()
                model_compiled = deepcopy(model_eager)
                model_compiled(input).sum().backward()

                if optim_cls is SparseAdam:
                    for param in model_eager.parameters():
                        param.grad = param.grad.to_sparse()
                    for param in model_compiled.parameters():
                        param.grad = param.grad.to_sparse()

                opt_compiled = optim_cls(
                    model_compiled.parameters(), **deepcopy(kwargs)
                )
                opt_eager = optim_cls(model_eager.parameters(), **deepcopy(kwargs))
                if scheduler_cls:
                    scheduler_compiled = create_scheduler(scheduler_cls, opt_compiled)
                    scheduler_eager = create_scheduler(scheduler_cls, opt_eager)
                    # some schedulers only change after at least an epoch has passed
                    scheduler_compiled.last_epoch = 1
                    scheduler_eager.last_epoch = 1

                num_steps = 2
                if use_closure:

                    @torch.compile()
                    def fn():
                        def closure():
                            loss = model_compiled(input).sum()
                            loss.backward()
                            if optim_info.only_supports_sparse_grads:
                                for param in model_compiled.parameters():
                                    param.grad = param.grad.to_sparse()
                            return loss

                        opt_compiled.step(closure)
                        if scheduler_cls:
                            call_scheduler(scheduler_compiled)

                    def closure_eager():
                        loss = model_eager(input).sum()
                        loss.backward()
                        if optim_info.only_supports_sparse_grads:
                            for param in model_eager.parameters():
                                param.grad = param.grad.to_sparse()

                        return loss

                    for _ in range(num_steps):
                        opt_eager.step(closure_eager)
                        if scheduler_cls:
                            call_scheduler(scheduler_eager)
                else:

                    @torch.compile()
                    def fn():
                        opt_compiled.step()
                        if scheduler_cls:
                            call_scheduler(scheduler_compiled)

                    for _ in range(num_steps):
                        opt_eager.step()
                        if scheduler_cls:
                            call_scheduler(scheduler_eager)

                for _ in range(num_steps):
                    fn()

                check_optim(
                    self,
                    optim_cls,
                    model_eager.parameters(),
                    model_compiled.parameters(),
                    opt_eager.state,
                    opt_compiled.state,
                )


class CompiledOptimizerTestsBase(TestCase):
    check_model_gpu = check_model_gpu
    check_model_cpu = check_model
    check_kernel_count = True

    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        torch._inductor.metrics.reset()

    def tearDown(self):
        super().tearDown()
        torch._dynamo.reset()
        torch._inductor.metrics.reset()

    def check_cudagraphs_ran(self):
        # We run the zeroth device currently
        manager = torch._inductor.cudagraph_trees.get_container(0).tree_manager
        self.assertIsNotNone(manager)
        self.assertEqual(manager.new_graph_id().id, 1)


class CompiledOptimizerTestsDevice(CompiledOptimizerTestsBase):
    hw_classification = HardwareClassification.ACCELERATOR

    test_adam_recompile = make_recompile_test(Adam, lr=0.01)
    test_adamw_recompile = make_recompile_test(AdamW, lr=0.01)
    test_adamax_recompile = make_recompile_test(Adamax, lr=0.01)
    test_nadam_recompile = make_recompile_test(NAdam, lr=0.01)
    test_rprop_recompile = make_recompile_test(Rprop, lr=0.01, kernel_count=2)
    test_rmsprop_recompile = make_recompile_test(RMSprop, lr=0.01)
    test_adadelta_recompile = make_recompile_test(Adadelta, lr=0.01)
    test_adagrad_recompile = make_recompile_test(Adagrad, lr=0.01, kernel_count=None)
    test_asgd_recompile_default = make_recompile_test(ASGD, lr=0.01)
    test_asgd_recompile_single = make_recompile_test(
        ASGD, kernel_count=8, lr=0.01, foreach=False
    )
    test_asgd_recompile_foreach = make_recompile_test(ASGD, lr=0.01, foreach=True)
    test_sgd_recompile_single = make_recompile_test(
        SGD, kernel_count=4, lr=0.01, foreach=False
    )
    test_sgd_recompile_foreach = make_recompile_test(
        SGD, kernel_count=1, lr=0.01, foreach=True
    )

    @onlyAccelerator
    @requires_triton()
    def test_static_address_finalizer(self, device):
        import gc

        gc.disable()
        p_ref = None

        def fn():
            nonlocal p_ref
            mod = torch.nn.Linear(10, 10, device=device, bias=False)
            for p in mod.parameters():
                p.grad = torch.rand_like(p)

            opt = torch.optim.Adam(mod.parameters(), lr=0.1)

            def fn():
                opt.step()

            with torch.set_grad_enabled(False):
                step_fn_compiled = torch.compile(fn)
                step_fn_compiled()
            p_ref = weakref.ref(p)
            self.assertTrue(p_ref() is not None)

        fn()

        self.assertTrue(p_ref() is None)
        gc.enable()

    # Basic shampoo test to verify we support compiling the various ops without error
    @onlyAccelerator
    @requires_triton()
    def test_basic_shampoo(self, device):
        param_buf = torch.rand((1024, 128), device=device)
        param_buf_c = param_buf.detach().clone()

        params_c = [param_buf_c[0:512, :].t(), param_buf_c[512:, :].t()]
        params = [param_buf[0:512, :].t(), param_buf[512:, :].t()]

        for p, p_c in zip(params, params_c):
            p.grad = torch.rand_like(p)
            p_c.grad = p.grad.detach().clone()

        # note this skips the root inverse because this has a lot of internal dependencies
        # we also don't compile it regardless
        @torch.no_grad()
        def shampoo_functional_basic(params):
            step = 1
            weight_decay = 0.1
            grads = [p.grad for p in params]
            beta1 = 0.9
            beta2 = 1.0
            epsilon = 1e-10
            preconditioners = [torch.zeros_like(p) for p in params]
            lr = 0.01

            # pt2 region 1
            # weight decay
            torch._foreach_add_(grads, params, alpha=weight_decay)

            # update preconditioners
            torch._foreach_addcmul_(preconditioners, grads, grads, value=1.0)

            torch._foreach_mul_(grads, beta1)
            torch._foreach_add_(
                grads,
                grads,
                alpha=1 - beta1,
            )
            bias_correction1 = 1.0 - beta1**step
            grad_list = torch._foreach_div(grads, bias_correction1)

            # pt2 region 2
            # precondition (with shampoo branch), with no grafting
            bias_correction2 = 1.0 - beta2**step
            bias_corrected_preconditioner_list = torch._foreach_div(
                preconditioners, bias_correction2
            )
            torch._foreach_sqrt_(bias_corrected_preconditioner_list)
            torch._foreach_add_(bias_corrected_preconditioner_list, epsilon)
            search_directions = torch._foreach_div(
                grad_list, bias_corrected_preconditioner_list
            )

            torch._foreach_add_(
                search_directions,
                params,
                alpha=weight_decay,
            )

            torch._foreach_mul_(search_directions, -lr)
            # pt2 region 3 update params
            torch._foreach_add_(params, search_directions)

            return params, preconditioners, grads

        compiled_fn = torch.compile(shampoo_functional_basic)

        self.assertEqual(compiled_fn(params_c), shampoo_functional_basic(params))

    @onlyAccelerator
    @requires_triton()
    def test_closure_graph_break(self, device):
        param = torch.rand(2, 3, dtype=torch.float32, device=device, requires_grad=True)
        param_c = param.detach().clone().requires_grad_(True)

        def closure():
            param.grad = torch.ones_like(param) * 2
            return param.grad

        def closure_c():
            param_c.grad = torch.ones_like(param_c) * 2
            return param_c.grad

        optimizer = torch.optim.AdamW([param])
        optimizer_c = torch.optim.AdamW([param_c])

        def loop(opt, c):
            opt.step(c)

        compiled_loop = torch.compile(loop, backend="eager")

        compiled_loop(optimizer, closure)
        loop(optimizer_c, closure_c)

        self.assertEqual(param, param_c)

    # compile a large foreach op and verify
    # that the time taken is within an expected range
    @onlyAccelerator
    @requires_triton()
    def test_compile_time_smoketest(self, device):
        import time

        xs = [torch.ones(2, 2, device=device) for _ in range(100)]
        ys = [torch.ones(2, 2, device=device) for _ in range(100)]

        @torch.compile
        def fn(xs, ys):
            return torch._foreach_add(xs, ys)

        start = time.perf_counter()
        fn(xs, ys)
        end = time.perf_counter()

        self.assertLess(end - start, 90)

    @onlyAccelerator
    @requires_triton()
    @skipIfRocm(msg="ROCm Triton compile time regresses on joined foreach bodies")
    def test_foreach_shared_body_codegen(self, device):
        from torch._inductor.utils import fresh_cache, run_and_get_code

        def fn(xs, ys):
            return torch._foreach_add(xs, ys)

        for sizes, last_branch in (
            ((1536, 2048, 2560), "elif pid < num_xblocks_2"),
            ((1536, 2048, 2304), "elif pid % 3 == 2"),
        ):
            with (
                self.subTest(sizes=sizes),
                fresh_cache(),
                config.patch(combo_kernel_allow_mixed_sizes=2),
            ):
                xs = [torch.randn(n, device=device) for n in sizes]
                ys = [torch.randn_like(x) for x in xs]
                expected = torch._foreach_add(xs, ys)
                actual, codes = run_and_get_code(
                    torch.compile(fn, fullgraph=True), xs, ys
                )

            self.assertEqual(actual, expected)
            foreach_codes = [
                code for code in codes if "@triton_heuristics.foreach" in code
            ]
            self.assertEqual(len(foreach_codes), 1)
            code = foreach_codes[0]
            self.assertEqual(code.count("tl.load("), 2)
            self.assertEqual(code.count("tl.store("), 1)
            self.assertIn("foreach_arg0 = in_ptr0", code)
            self.assertIn("foreach_arg0 = in_ptr2", code)
            self.assertGreater(
                code.rfind("tmp0 = tl.load(foreach_arg0"),
                code.rfind(last_branch),
            )

    @onlyAccelerator
    @requires_triton()
    def test_foreach_optimizer_shared_body_correctness(self, device):
        from torch._inductor.utils import fresh_cache, run_and_get_code

        def opt_step(params, grads, momentum):
            torch._foreach_mul_(momentum, 0.9)
            torch._foreach_add_(momentum, grads, alpha=0.1)
            torch._foreach_add_(params, momentum, alpha=-0.01)
            return params, momentum

        params = [torch.randn(n, device=device) for n in (1536, 2048, 2560)]
        grads = [torch.randn_like(p) for p in params]
        momentum = [torch.zeros_like(p) for p in params]
        params_ref = [p.clone() for p in params]
        momentum_ref = [m.clone() for m in momentum]

        with fresh_cache():
            _, codes = run_and_get_code(
                torch.compile(opt_step, fullgraph=True), params, grads, momentum
            )
        opt_step(params_ref, grads, momentum_ref)

        self.assertEqual(params, params_ref)
        self.assertEqual(momentum, momentum_ref)
        foreach_codes = [code for code in codes if "@triton_heuristics.foreach" in code]
        if torch.version.hip is not None:
            self.assertFalse(any("foreach_arg0" in code for code in foreach_codes))
        else:
            self.assertTrue(any("foreach_arg0" in code for code in foreach_codes))

    @onlyAccelerator
    @requires_triton()
    def test_S429861(self, device):
        # Just verify we can compile this function without error
        try:
            from . import s429861_repro
        except ImportError:
            import s429861_repro  # @manual

        forward = s429861_repro.forward

        import torch._dynamo
        import torch._inductor
        from torch._dynamo.debug_utils import aot_graph_input_parser
        from torch._inductor.utils import fresh_cache

        with fresh_cache():
            kwargs = aot_graph_input_parser(forward, device=device)
            torch.compile(forward)(**kwargs)

    @onlyAccelerator
    @requires_triton()
    def test_foreach_map_adam(self, device):
        params = [
            torch.rand(
                1000, 1000, dtype=torch.float32, device=device, requires_grad=True
            )
            for _ in range(10)
        ]

        for param in params:
            param.grad = torch.rand_like(param)

        params_ref = [p.detach().clone().requires_grad_(True) for p in params]
        for param, param_ref in zip(params, params_ref):
            param_ref.grad = param.grad.detach().clone()

        optimizer = torch.optim.Adam(params, capturable=True, foreach=True)
        optimizer_ref = torch.optim.Adam(params_ref, capturable=True, foreach=True)

        # warm up the optimizer state
        optimizer.step()
        optimizer_ref.step()

        inps = get_inputs(optimizer)

        @torch.compile()
        def foreach_map_adam_step():
            foreach_map_adam(*inps)

        def loop():
            foreach_map_adam_step()
            optimizer_ref.step()

        loop()

        self.assertEqual(torch._inductor.metrics.generated_kernel_count, 2)

        for param, param_ref in zip(params, params_ref):
            self.assertEqual(param, param_ref)

    def test_capturable_does_not_leak_to_param_groups(self, device):
        m = torch.nn.Linear(2, 2, device=device)
        opt = AdamW(m.parameters(), lr=0.01)
        original_capturable = opt.param_groups[0]["capturable"]
        m(torch.randn(2, 2, device=device)).sum().backward()

        # Compile step while state is empty so eager _init_group runs. On GPU
        # that path temporarily sets capturable=True on the live dict.
        with torch.set_grad_enabled(False):
            compile_opt(opt, fullgraph=True)()
        self.assertEqual(opt.param_groups[0]["capturable"], original_capturable)

        # Accessing param_groups traces OptimizerCapturableVariable. Reconstruct
        # (state_dict / lr mutation) must emit the original value, not True.
        def fn():
            opt.param_groups[0]["lr"] = 5.0
            sd = deepcopy(opt.state_dict())
            opt.param_groups[0]["lr"] = 0.01
            return sd

        sd = torch._dynamo.optimize("eager_noexcept", nopython=False)(fn)()
        self.assertEqual(
            sd["param_groups"][0].get("capturable", False), original_capturable
        )
        self.assertEqual(opt.param_groups[0]["capturable"], original_capturable)


class CompiledOptimizerTestsAutoGen(CompiledOptimizerTestsBase):
    hw_classification = HardwareClassification.ACCELERATOR


class CompiledOptimizerTestsGeneric(CompiledOptimizerTestsBase):
    hw_classification = HardwareClassification.GENERIC

    def test_create_scheduler_does_not_mutate_kwargs(self):
        for scheduler_cls in (ChainedScheduler, SequentialLR):
            expected_kwargs = deepcopy(LR_SCHEDULER_TO_KWARGS[scheduler_cls])
            model = torch.nn.Linear(1, 1)
            opt = SGD(model.parameters(), lr=0.1)

            create_scheduler(scheduler_cls, opt)

            self.assertEqual(LR_SCHEDULER_TO_KWARGS[scheduler_cls], expected_kwargs)

    def test_guard_on_none_grads(self):
        def training_loop():
            input = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).reshape(3, 2)

            model = torch.nn.Sequential(
                torch.nn.Linear(2, 3),
                torch.nn.Sigmoid(),
                torch.nn.Linear(3, 1),
                torch.nn.Sigmoid(),
            )

            params = list(model.parameters())
            optimizer = torch.optim.Adam(params)
            step_list = []

            for i in range(6):
                optimizer.zero_grad()
                # Test that step behaves as expected (a no-op) when grads are set to None
                if i != 3:
                    output = model(input)
                    loss = output.sum()
                    loss.backward()

                optimizer.step()
                step_list.append(optimizer.state[params[0]]["step"])

            return step_list

        compiled_training_loop = torch.compile(training_loop, backend="eager")
        actual_steps = compiled_training_loop()
        expected_steps = training_loop()
        self.assertEqual(actual_steps, expected_steps)

    def test_get_value_on_static_address(self):
        from torch._dynamo.decorators import mark_static_address
        from torch.optim.optimizer import _get_value

        compiled = torch.compile(_get_value)

        x = torch.ones(2, 2)
        mark_static_address(x, guard=True)

        ret_val = compiled(x)

        self.assertEqual(ret_val, x)


def _fp16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise fp16 ULP distance between two float16 tensors.

    Reinterprets each value's fp16 bits as int16 and maps the sign-magnitude
    pattern to a monotonic integer ordering in which adjacent representable
    values differ by exactly one, so the result counts the representable fp16
    values between ``a`` and ``b`` (0 == bitwise identical).
    """

    def _ordered(t: torch.Tensor) -> torch.Tensor:
        i = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -32768 - i, i)

    return (_ordered(a) - _ordered(b)).abs()


@requires_triton()
class CompiledOptimizerBitwiseTests(TestCase):
    """
    Tests that compiled optimizers produce bitwise identical results to eager
    when precision configs are enabled.

    These tests verify that with the following config options:
    - eager_numerics.division_rounding = True
    - eager_numerics.use_pytorch_libdevice = True
    - emulate_precision_casts = True

    The compiled optimizer step produces results that are bitwise identical
    to the eager optimizer step.
    """

    hw_classification = HardwareClassification.ACCELERATOR

    @config.patch(
        {
            "score_fusion_memory_threshold": 1,
            "eager_numerics.division_rounding": True,
            "eager_numerics.use_pytorch_libdevice": True,
            "emulate_precision_casts": True,
        }
    )
    def test_foreach_lerp_scalar_high_weight_bitwise(self, device):
        cases = [
            (0.9, (torch.float32, torch.float32)),
            (0.1, (torch.float32, torch.float32)),
            (0.9, (torch.float32, torch.float64)),
            (0.49999999, (torch.float32, torch.float64)),
            (0.9, (torch.float16, torch.float16)),
        ]

        for weight, dtypes in cases:
            with self.subTest(weight=weight, dtypes=dtypes):

                def fn(start, end):
                    return torch._foreach_lerp(start, end, weight)

                torch.manual_seed(42)
                start = [
                    torch.randn(32, device=device, dtype=dtypes[0]),
                    torch.randn(16, device=device, dtype=dtypes[1]),
                ]
                end = [
                    torch.randn(32, device=device, dtype=dtypes[0]),
                    torch.randn(16, device=device, dtype=dtypes[1]),
                ]
                expected = fn(start, end)
                actual = torch.compile(fn)(start, end)

                if TEST_WITH_ROCM and dtypes == (torch.float16, torch.float16):
                    # On ROCm the fp16 lerp result for the tying element is an
                    # exact fp16 tie: eager rounds twice (fp32 FMA, then convert to
                    # fp16) while the AMDGPU backend fuses fma(...).to(float16) into
                    # a single v_fma_mixlo_f16 that rounds once to the correctly-
                    # rounded neighbor -- a 1-ulp difference. Enforce exactly that:
                    # every element must be bitwise-identical to eager or at most
                    # one fp16 ULP away. (A fixed atol/rtol would instead admit
                    # >1-ulp drift for mid-range values and many ulps near zero,
                    # hiding the compiled-vs-eager regressions this test detects.)
                    for a, e in zip(actual, expected):
                        self.assertLessEqual(
                            _fp16_ulp_distance(a, e).max().item(),
                            1,
                            "compiled vs eager fp16 result differs by more than 1 ULP",
                        )
                else:
                    # Require bitwise-identical compiled vs eager results.
                    self.assertEqual(actual, expected, atol=0, rtol=0)

    @staticmethod
    def _test_optimizer_bitwise(
        test_case,
        optim_cls,
        device,
        kernel_count=None,
        num_steps=10,
        **optim_kwargs,
    ):
        """Helper to test optimizer bitwise equality."""
        torch._dynamo.reset()
        torch._inductor.metrics.reset()
        torch.manual_seed(42)

        input = torch.ones([10, 10], device=device)
        model_eager = torch.nn.Sequential(
            *[torch.nn.Linear(10, 10, device=device) for _ in range(2)]
        )
        model_eager(input).sum().backward()

        model_compiled = deepcopy(model_eager)
        model_compiled(input).sum().backward()

        opt_eager = optim_cls(model_eager.parameters(), **optim_kwargs)
        opt_compiled = optim_cls(model_compiled.parameters(), **optim_kwargs)
        compiled_step = compile_opt(opt_compiled)

        with torch.set_grad_enabled(False):
            for step in range(num_steps):
                compiled_step()
                opt_eager.step()

                # Check bitwise equality
                for i, (p_eager, p_compiled) in enumerate(
                    zip(model_eager.parameters(), model_compiled.parameters())
                ):
                    test_case.assertEqual(
                        p_eager,
                        p_compiled,
                        atol=0,
                        rtol=0,
                        msg=lambda msg: f"{msg}\nStep {step + 1}, param {i}: params differ",
                    )

        # Also check optimizer state
        for p_eager, p_compiled in zip(
            model_eager.parameters(), model_compiled.parameters()
        ):
            for key in opt_eager.state[p_eager]:
                eager_val = opt_eager.state[p_eager][key]
                compiled_val = opt_compiled.state[p_compiled][key]
                if isinstance(eager_val, torch.Tensor):
                    test_case.assertEqual(
                        eager_val,
                        compiled_val,
                        atol=0,
                        rtol=0,
                        msg=lambda msg: f"{msg}\nState '{key}' differs",
                    )

        if kernel_count is not None and test_case.check_kernel_count:
            if isinstance(kernel_count, types.LambdaType):
                kernel_count(str(torch._inductor.metrics.generated_kernel_count))
            else:
                test_case.assertEqual(
                    torch._inductor.metrics.generated_kernel_count, kernel_count
                )


for optim_cls, name, kwargs, scheduler_cls in COMPILED_OPT_KWARG_DB:
    setattr(
        CompiledOptimizerTestsAutoGen,
        name,
        make_test(optim_cls, scheduler_cls=scheduler_cls, **kwargs),
    )


_bitwise_test_impl = CompiledOptimizerBitwiseTests._test_optimizer_bitwise


def _make_bitwise_test(optim_cls, device, kernel_count=None, **optim_kwargs):
    @skipIfXpu(msg="AttributeError, torch-xpu-ops: #2999")
    @requires_triton()
    @config.patch(
        {
            "score_fusion_memory_threshold": 1,
            "eager_numerics.division_rounding": True,
            "eager_numerics.use_pytorch_libdevice": True,
            "emulate_precision_casts": True,
        }
    )
    def test_fn(self):
        _bitwise_test_impl(
            self, optim_cls, device, kernel_count=kernel_count, **optim_kwargs
        )

    return test_fn


_BITWISE_CAPTURABLE_OPTIMS = (
    Adam,
    AdamW,
    Adadelta,
    Adamax,
    ASGD,
    NAdam,
    RAdam,
    RMSprop,
    Rprop,
)
# SGD doesn't support capturable but has no item() calls
# so it compiles without graph breaks and can be tested bitwise.
_BITWISE_NON_CAPTURABLE_OPTIMS = (SGD,)

for optim_cls, name, kwargs, scheduler_cls in COMPILED_OPT_KWARG_DB:
    if (
        kwargs.get("device") != "cpu"
        and "tensor_lr" not in name
        and scheduler_cls is None
        and (
            (
                optim_cls in _BITWISE_CAPTURABLE_OPTIMS
                and kwargs.get("capturable", False)
            )
            or optim_cls in _BITWISE_NON_CAPTURABLE_OPTIMS
        )
    ):
        bitwise_name = name.replace("test_", "test_bitwise_")
        # Use the same kernel count as the non-bitwise test, including
        # any overrides for specific test configurations.
        if name in KERNEL_COUNT_OVERRIDES:
            kernel_count = KERNEL_COUNT_OVERRIDES[name]
        else:
            kernel_count = (
                KERNEL_COUNTS[optim_cls].multitensor
                if kwargs.get("foreach", False)
                else KERNEL_COUNTS[optim_cls].singletensor
            )
        optim_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("device", "kernel_count")
        }
        setattr(
            CompiledOptimizerTestsAutoGen,
            bitwise_name,
            _make_bitwise_test(
                optim_cls,
                kwargs.get("device"),
                kernel_count=kernel_count,
                **optim_kwargs,
            ),
        )


instantiate_device_type_tests(
    CompiledOptimizerParityTests, globals(), allow_xpu=True, except_for="cpu"
)
instantiate_device_type_tests(CompiledOptimizerTestsDevice, globals(), allow_xpu=True)
instantiate_device_type_tests(
    CompiledOptimizerBitwiseTests, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    from torch._inductor.test_case import run_tests

    if HAS_CPU or HAS_TRITON:
        run_tests(needs="filelock")
