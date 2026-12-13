# Owner(s): ["module: dynamo"]
"""
PYTEST_DONT_REWRITE (prevents pytest from rewriting assertions, which interferes
with test_adam in OptimizerTests)
"""

import functools
from copy import deepcopy

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.variables.optimizer import OptimizerVariable
from torch.nn import Parameter
from torch.testing._internal.common_utils import HardwareClassification
from torch.utils._pytree import tree_leaves


class MyOptimizer(torch.optim.Optimizer):
    def __init__(self, params):
        super().__init__(params, {})

    def _init_group(self, params, group):
        any_complex = False
        for p in group["params"]:
            params.append(p)
            any_complex |= p.is_complex()
        return any_complex

    def step(self):
        for group in self.param_groups:
            params = []
            any_complex = self._init_group(params, group)
            if any_complex:
                params[0] -= 1
            else:
                params[0] += 1


class End2EndTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    # https://github.com/pytorch/torchdynamo/issues/1604
    def test_optimizing_over_tensor_with_requires_grad(self):
        class Net(torch.nn.Module):
            def forward(self, x, y):
                z = torch.bmm(x, y)
                z = torch.flatten(z, 1)
                return z

        def training_iter_fn(batch, model, optimizer):
            optimizer.zero_grad()
            out = model(**batch)
            target = torch.tensor([0, 7])
            loss = torch.nn.CrossEntropyLoss()(out, target)
            loss.backward()
            optimizer.step()
            return loss

        net = Net()
        input1 = torch.randn(2, 1, 4)
        input2 = torch.randn(2, 4, 8, requires_grad=True)
        optimizer = torch.optim.Adam([input2], lr=0.1)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_training_iter_fn = torch.compile(training_iter_fn, backend=cnts)
        batch = {"x": input1, "y": input2}
        for _ in range(2):
            opt_training_iter_fn(batch, net, optimizer)
        self.assertEqual(cnts.frame_count, 2)

    def test_state_dict(self):
        @torch.compile(backend="eager")
        def _test_state_dict(weight, bias, input):
            def fn_base(optimizer, weight, bias):
                optimizer.zero_grad()
                i = input
                loss = (weight.mv(i) + bias).pow(2).sum()
                loss.backward()
                return loss

            optimizer = torch.optim.Adagrad([weight, bias])
            fn = functools.partial(fn_base, optimizer, weight, bias)
            return optimizer, fn

        optimizer, fn = _test_state_dict(
            Parameter(torch.randn(10, 5)),
            Parameter(torch.randn(10)),
            torch.randn(5, requires_grad=True),
        )
        optimizer.step(fn)

    def test_init_group(self):
        for dtype in [torch.float32, torch.cfloat]:
            tensor = torch.randn(5, 5, dtype=dtype)
            params = Parameter(tensor.detach().clone(), requires_grad=False)
            opt_params = Parameter(tensor.detach().clone(), requires_grad=False)

            optim = MyOptimizer([params])
            optim.step()

            opt_optim = MyOptimizer([opt_params])
            opt_step = torch.compile(backend="eager", fullgraph=True)(opt_optim.step)
            opt_step()

            self.assertEqual(params, opt_params)

    def test_stock_optimizer_init_group_after_disable_patch(self):
        # TorchPatcher wraps stock Optimizer._init_group with compiler.disable.
        # Compiling the inner step must still constant-fold _init_group via
        # OptimizerVariable.tp_methods, not inline the disable wrapper.
        torch._dynamo.eval_frame.TorchPatcher.patch()

        # Adadelta is the inductor compiled-optimizer shard that failed; Adamax
        # is the dynamo-wrapped test_optim case. Both wrap _init_group.
        for opt_cls in (torch.optim.Adadelta, torch.optim.Adamax):
            with self.subTest(opt_cls=opt_cls.__name__):
                p = Parameter(torch.ones(2, 2), requires_grad=True)
                opt = opt_cls([p])
                p.grad = torch.ones_like(p)

                step_fn = opt.step.__wrapped__.__wrapped__

                @torch.compile(backend="eager", fullgraph=True)
                def compiled_step():
                    step_fn(opt)

                before = p.detach().clone()
                with torch.no_grad():
                    compiled_step()
                self.assertFalse(torch.equal(p, before))
                torch._dynamo.reset()

    def test_capturable_optim_on_privateuse1(self):
        backend_name = torch._C._get_privateuse1_backend_name()
        if (
            backend_name == "privateuseone"
            or not getattr(torch, backend_name).is_available()
        ):
            self.skipTest("no PrivateUse1 accelerator available")

        dev = backend_name
        p = torch.randn(8, device=dev).requires_grad_(True)
        p.grad = torch.full_like(p, 1.0)
        opt = torch.optim.Adam([p], lr=1e-2)

        original_capturable = opt.param_groups[0]["capturable"]
        self.assertFalse(original_capturable)

        ov = OptimizerVariable(opt)
        self.assertTrue(ov._safe_to_set_capturable(opt.param_groups[0]))

        opt.step()
        self.assertEqual(opt.param_groups[0]["capturable"], original_capturable)

        sd = deepcopy(opt.state_dict())
        self.assertEqual(
            sd["param_groups"][0].get("capturable", False),
            original_capturable,
        )

    def test_capturable_predicate_covers_runtime_devices(self):
        from torch.optim.optimizer import _get_capturable_supported_devices

        class FakeParam:
            def __init__(self, device_type):
                self.device = type("Device", (), {"type": device_type})()

        opt = torch.optim.Adam([torch.randn(2)], lr=1e-2)
        ov = OptimizerVariable(opt)

        def fake_group(device_type):
            return {"params": [FakeParam(device_type)], "capturable": False}

        for device_type in _get_capturable_supported_devices(supports_xla=True):
            with self.subTest(device=device_type):
                self.assertTrue(
                    ov._safe_to_set_capturable(fake_group(device_type)),
                    f"{device_type} should be capturable",
                )

        for device_type in ("cpu", "mps"):
            with self.subTest(device=device_type):
                self.assertFalse(
                    ov._safe_to_set_capturable(fake_group(device_type)),
                    f"{device_type} should NOT be capturable",
                )

    _DOUBLE_PRECISION_OPT_CONFIGS = (
        (torch.optim.Adam, {"lr": 1e-3}),
        (torch.optim.AdamW, {"lr": 1e-3}),
        (torch.optim.NAdam, {"lr": 2e-3}),
        (torch.optim.RAdam, {"lr": 1e-3}),
        (torch.optim.Adamax, {"lr": 2e-3}),
        (torch.optim.Adagrad, {"lr": 1e-2, "lr_decay": 1e-2}),
    )

    @staticmethod
    def _make_init_and_grads(dtype, num_steps):
        if dtype.is_complex:
            init_p = torch.randn(8, dtype=torch.float64) + 1j * torch.randn(
                8, dtype=torch.float64
            )
            grads = [
                torch.randn(8, dtype=torch.float64)
                + 1j * torch.randn(8, dtype=torch.float64)
                for _ in range(num_steps)
            ]
        else:
            init_p = torch.randn(8, dtype=dtype)
            grads = [torch.randn(8, dtype=dtype) for _ in range(num_steps)]
        return init_p, grads

    @staticmethod
    def _run_eager_and_compiled(params_e, opt_e, params_c, opt_c, grad_steps):
        torch._dynamo.reset()
        compiled_step = torch.compile(opt_c.step, backend="aot_eager")
        for grads in grad_steps:
            for p, g in zip(params_e, grads):
                p.grad = g.clone()
            opt_e.step()
            for p, g in zip(params_c, grads):
                p.grad = g.clone()
            compiled_step()

    def test_compiled_optimizer_float64_step_precision(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/204992
        # Step-derived constants must retain float64 precision when compiling
        # optimizers over float64/complex128 params under float32 default dtype.
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        # ASGD only has a scalar-constant path in _single_tensor_asgd (foreach=False).
        cases = [
            (opt_cls, kwargs, foreach)
            for foreach in (False, True)
            for opt_cls, kwargs in self._DOUBLE_PRECISION_OPT_CONFIGS
        ] + [(torch.optim.ASGD, {"lr": 1e-2, "t0": 3.0}, False)]

        # Run 6 steps so RAdam exercises both unrectified (rho_t <= 5) and
        # rectified (rho_t > 5) branches.
        num_steps = 6
        for dtype in (torch.float64, torch.complex128):
            for opt_cls, kwargs, foreach in cases:
                with self.subTest(opt=opt_cls.__name__, dtype=dtype, foreach=foreach):
                    torch.manual_seed(0)
                    init_p, grads = self._make_init_and_grads(dtype, num_steps)

                    p_eager = Parameter(init_p.clone())
                    p_comp = Parameter(init_p.clone())
                    opt_eager = opt_cls([p_eager], foreach=foreach, **kwargs)
                    opt_comp = opt_cls([p_comp], foreach=foreach, **kwargs)

                    self._run_eager_and_compiled(
                        [p_eager], opt_eager, [p_comp], opt_comp, [(g,) for g in grads]
                    )

                    torch.testing.assert_close(p_comp, p_eager, atol=0, rtol=1e-12)
                    self.assertEqual(
                        opt_comp.state[p_comp]["step"].dtype, torch.float32
                    )

    def test_compiled_optimizer_float64_mixed_dtype_and_checkpoint(self):
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        # 1. Mixed float32 + float64 params in the same param group
        for foreach in (False, True):
            for opt_cls, kwargs in self._DOUBLE_PRECISION_OPT_CONFIGS:
                with self.subTest(
                    case="mixed_dtype", opt=opt_cls.__name__, foreach=foreach
                ):
                    torch.manual_seed(1)
                    p32_init, g32s = self._make_init_and_grads(torch.float32, 6)
                    p64_init, g64s = self._make_init_and_grads(torch.float64, 6)

                    p32_e, p64_e = (
                        Parameter(p32_init.clone()),
                        Parameter(p64_init.clone()),
                    )
                    p32_c, p64_c = (
                        Parameter(p32_init.clone()),
                        Parameter(p64_init.clone()),
                    )
                    opt_e = opt_cls([p32_e, p64_e], foreach=foreach, **kwargs)
                    opt_c = opt_cls([p32_c, p64_c], foreach=foreach, **kwargs)

                    self._run_eager_and_compiled(
                        [p32_e, p64_e],
                        opt_e,
                        [p32_c, p64_c],
                        opt_c,
                        list(zip(g32s, g64s)),
                    )

                    torch.testing.assert_close(p64_c, p64_e, atol=0, rtol=1e-12)
                    torch.testing.assert_close(p32_c, p32_e, atol=1e-6, rtol=1e-6)

        # 2. Loading a checkpoint with float32 step state before compiling
        for opt_cls, kwargs in self._DOUBLE_PRECISION_OPT_CONFIGS:
            with self.subTest(case="checkpoint", opt=opt_cls.__name__):
                torch.manual_seed(2)
                init_p, grads = self._make_init_and_grads(torch.float64, 6)

                p_init = Parameter(init_p.clone())
                opt_init = opt_cls([p_init], **kwargs)
                for g in grads[:2]:
                    p_init.grad = g.clone()
                    opt_init.step()
                sd = deepcopy(opt_init.state_dict())
                self.assertEqual(sd["state"][0]["step"].dtype, torch.float32)

                p_e = Parameter(p_init.detach().clone())
                p_c = Parameter(p_init.detach().clone())
                opt_e = opt_cls([p_e], **kwargs)
                opt_c = opt_cls([p_c], **kwargs)
                opt_e.load_state_dict(deepcopy(sd))
                opt_c.load_state_dict(deepcopy(sd))

                self._run_eager_and_compiled(
                    [p_e], opt_e, [p_c], opt_c, [(g,) for g in grads[2:]]
                )

                torch.testing.assert_close(p_c, p_e, atol=0, rtol=1e-12)

    def test_compiled_functional_optimizer_non_capturable_float64(self):
        # Compiling functional APIs directly with capturable=False exercises the
        # _get_value() non-capturable paths that OptimizerVariable otherwise
        # redirects to capturable=True.
        self.assertEqual(torch.get_default_dtype(), torch.float32)
        F = torch.optim._functional

        def make_cases():
            return [
                (
                    "adam",
                    lambda p, g, s, fe: F.adam(
                        [p],
                        [g],
                        [s["exp_avg"]],
                        [s["exp_avg_sq"]],
                        [],
                        [s["step"]],
                        amsgrad=False,
                        beta1=0.9,
                        beta2=0.999,
                        lr=1e-3,
                        weight_decay=0.0,
                        eps=1e-8,
                        maximize=False,
                        foreach=fe,
                        capturable=False,
                        differentiable=False,
                        fused=False,
                    ),
                    lambda p: {
                        "exp_avg": torch.zeros_like(p),
                        "exp_avg_sq": torch.zeros_like(p),
                        "step": torch.tensor(0.0, dtype=torch.float32),
                    },
                    (False, True),
                ),
                (
                    "nadam",
                    lambda p, g, s, fe: F.nadam(
                        [p],
                        [g],
                        [s["exp_avg"]],
                        [s["exp_avg_sq"]],
                        [s["mu_product"]],
                        [s["step"]],
                        beta1=0.9,
                        beta2=0.999,
                        lr=2e-3,
                        weight_decay=0.0,
                        momentum_decay=4e-3,
                        eps=1e-8,
                        foreach=fe,
                        capturable=False,
                        differentiable=False,
                    ),
                    lambda p: {
                        "exp_avg": torch.zeros_like(p),
                        "exp_avg_sq": torch.zeros_like(p),
                        "mu_product": torch.tensor(1.0, dtype=torch.float32),
                        "step": torch.tensor(0.0, dtype=torch.float32),
                    },
                    (False, True),
                ),
                (
                    "radam",
                    lambda p, g, s, fe: F.radam(
                        [p],
                        [g],
                        [s["exp_avg"]],
                        [s["exp_avg_sq"]],
                        [s["step"]],
                        beta1=0.9,
                        beta2=0.999,
                        lr=1e-3,
                        weight_decay=0.0,
                        eps=1e-8,
                        foreach=fe,
                        capturable=False,
                        differentiable=False,
                    ),
                    lambda p: {
                        "exp_avg": torch.zeros_like(p),
                        "exp_avg_sq": torch.zeros_like(p),
                        "step": torch.tensor(0.0, dtype=torch.float32),
                    },
                    (False, True),
                ),
                (
                    "adamax",
                    lambda p, g, s, fe: F.adamax(
                        [p],
                        [g],
                        [s["exp_avg"]],
                        [s["exp_inf"]],
                        [s["step"]],
                        eps=1e-8,
                        beta1=0.9,
                        beta2=0.999,
                        lr=2e-3,
                        weight_decay=0.0,
                        foreach=fe,
                        capturable=False,
                        differentiable=False,
                    ),
                    lambda p: {
                        "exp_avg": torch.zeros_like(p),
                        "exp_inf": torch.zeros_like(p),
                        "step": torch.tensor(0.0, dtype=torch.float32),
                    },
                    # _multi_tensor_adamax non-capturable does not stack step_size for compile.
                    (False,),
                ),
                (
                    "asgd",
                    lambda p, g, s, fe: F.asgd(
                        [p],
                        [g],
                        [s["ax"]],
                        [s["mu"]],
                        [s["eta"]],
                        [s["step"]],
                        lambd=1e-4,
                        lr=1e-2,
                        t0=3.0,
                        alpha=0.75,
                        weight_decay=0.0,
                        foreach=fe,
                        capturable=False,
                        differentiable=False,
                    ),
                    lambda p: {
                        "ax": torch.zeros_like(p),
                        "mu": torch.tensor(1.0, dtype=torch.float32),
                        "eta": torch.tensor(1e-2, dtype=torch.float32),
                        "step": torch.tensor(0.0, dtype=torch.float32),
                    },
                    (False,),
                ),
            ]

        for name, step_fn, make_state, foreach_opts in make_cases():
            for foreach in foreach_opts:
                with self.subTest(fn=name, foreach=foreach):
                    torch.manual_seed(3)
                    init_p, grads = self._make_init_and_grads(torch.float64, 6)
                    p_e, p_c = init_p.clone(), init_p.clone()
                    state_e, state_c = make_state(p_e), make_state(p_c)

                    # Foreach non-capturable passes stacked CPU scalar tensors to
                    # _foreach_addcdiv_, which requires eager backend under Dynamo.
                    backend = "eager" if foreach else "aot_eager"
                    torch._dynamo.reset()

                    def fn(p, g, s):
                        step_fn(p, g, s, foreach)

                    compiled_fn = torch.compile(fn, backend=backend)
                    for g in grads:
                        fn(p_e, g, state_e)
                        compiled_fn(p_c, g, state_c)

                    torch.testing.assert_close(p_c, p_e, atol=0, rtol=1e-12)

    def test_compiled_optimizer_float32_no_float64_upcast(self):
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        cases = [
            (opt_cls, foreach)
            for foreach in (False, True)
            for opt_cls, _ in self._DOUBLE_PRECISION_OPT_CONFIGS
        ] + [(torch.optim.ASGD, False)]

        for opt_cls, foreach in cases:
            with self.subTest(opt=opt_cls.__name__, foreach=foreach):
                p = Parameter(torch.randn(8, dtype=torch.float32))
                opt = opt_cls([p], foreach=foreach)
                p.grad = torch.randn(8, dtype=torch.float32)
                opt.step()

                found_f64 = []
                backend_calls = 0

                def check_backend(gm, example_inputs):
                    nonlocal backend_calls
                    backend_calls += 1
                    for node in gm.graph.nodes:
                        if any(
                            leaf is torch.float64
                            for leaf in tree_leaves((node.args, node.kwargs))
                        ):
                            found_f64.append(str(node))
                        for leaf in tree_leaves(node.meta.get("example_value")):
                            if (
                                isinstance(leaf, torch.Tensor)
                                and leaf.dtype == torch.float64
                            ):
                                found_f64.append(str(node))
                    return gm.forward

                torch._dynamo.reset()
                compiled_step = torch.compile(opt.step, backend=check_backend)
                p.grad = torch.randn(8, dtype=torch.float32)
                compiled_step()
                self.assertGreater(backend_calls, 0)
                self.assertEqual(found_f64, [])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
