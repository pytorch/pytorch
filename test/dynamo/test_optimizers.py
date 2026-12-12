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

    def test_compiled_optimizer_float64_step_precision(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/204992
        # Step-derived constants must retain float64 precision when compiling
        # optimizers over float64/complex128 params under float32 default dtype.
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        opt_configs = [
            (torch.optim.Adam, {"lr": 1e-3}),
            (torch.optim.AdamW, {"lr": 1e-3}),
            (torch.optim.NAdam, {"lr": 2e-3}),
            (torch.optim.RAdam, {"lr": 1e-3}),
            (torch.optim.Adamax, {"lr": 2e-3}),
            (torch.optim.Adagrad, {"lr": 1e-2, "lr_decay": 1e-2}),
            (torch.optim.ASGD, {"lr": 1e-2, "t0": 3.0}),
        ]

        # Run 6 steps so RAdam exercises both unrectified (rho_t <= 5) and
        # rectified (rho_t > 5) branches.
        num_steps = 6
        for dtype in (torch.float64, torch.complex128):
            for foreach in (False, True):
                for opt_cls, kwargs in opt_configs:
                    with self.subTest(
                        opt=opt_cls.__name__, dtype=dtype, foreach=foreach
                    ):
                        torch.manual_seed(0)
                        if dtype.is_complex:
                            init_p = torch.randn(
                                8, dtype=torch.float64
                            ) + 1j * torch.randn(8, dtype=torch.float64)
                            grads = [
                                torch.randn(8, dtype=torch.float64)
                                + 1j * torch.randn(8, dtype=torch.float64)
                                for _ in range(num_steps)
                            ]
                        else:
                            init_p = torch.randn(8, dtype=dtype)
                            grads = [
                                torch.randn(8, dtype=dtype) for _ in range(num_steps)
                            ]

                        p_eager = Parameter(init_p.clone())
                        p_comp = Parameter(init_p.clone())
                        opt_eager = opt_cls([p_eager], foreach=foreach, **kwargs)
                        opt_comp = opt_cls([p_comp], foreach=foreach, **kwargs)

                        torch._dynamo.reset()
                        compiled_step = torch.compile(
                            opt_comp.step, backend="aot_eager"
                        )
                        for g in grads:
                            p_eager.grad = g.clone()
                            opt_eager.step()
                            p_comp.grad = g.clone()
                            compiled_step()

                        torch.testing.assert_close(p_comp, p_eager, atol=0, rtol=1e-12)
                        self.assertEqual(
                            opt_comp.state[p_comp]["step"].dtype, torch.float32
                        )

    def test_compiled_optimizer_float64_mixed_dtype_and_checkpoint(self):
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        opt_configs = [
            (torch.optim.Adam, {"lr": 1e-3}),
            (torch.optim.AdamW, {"lr": 1e-3}),
            (torch.optim.NAdam, {"lr": 2e-3}),
            (torch.optim.RAdam, {"lr": 1e-3}),
            (torch.optim.Adamax, {"lr": 2e-3}),
            (torch.optim.Adagrad, {"lr": 1e-2, "lr_decay": 1e-2}),
        ]

        # 1. Mixed float32 + float64 params in the same param group
        for foreach in (False, True):
            for opt_cls, kwargs in opt_configs:
                with self.subTest(
                    case="mixed_dtype", opt=opt_cls.__name__, foreach=foreach
                ):
                    torch.manual_seed(1)
                    p32_init = torch.randn(8, dtype=torch.float32)
                    p64_init = torch.randn(8, dtype=torch.float64)
                    g32s = [torch.randn(8, dtype=torch.float32) for _ in range(6)]
                    g64s = [torch.randn(8, dtype=torch.float64) for _ in range(6)]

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

                    torch._dynamo.reset()
                    compiled_step = torch.compile(opt_c.step, backend="aot_eager")
                    for g32, g64 in zip(g32s, g64s):
                        p32_e.grad, p64_e.grad = g32.clone(), g64.clone()
                        opt_e.step()
                        p32_c.grad, p64_c.grad = g32.clone(), g64.clone()
                        compiled_step()

                    torch.testing.assert_close(p64_c, p64_e, atol=0, rtol=1e-12)
                    torch.testing.assert_close(p32_c, p32_e, atol=1e-6, rtol=1e-6)

        # 2. Loading a checkpoint with float32 step state before compiling
        for opt_cls, kwargs in opt_configs:
            with self.subTest(case="checkpoint", opt=opt_cls.__name__):
                torch.manual_seed(2)
                init_p = torch.randn(8, dtype=torch.float64)
                grads = [torch.randn(8, dtype=torch.float64) for _ in range(6)]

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

                torch._dynamo.reset()
                compiled_step = torch.compile(opt_c.step, backend="aot_eager")
                for g in grads[2:]:
                    p_e.grad = g.clone()
                    opt_e.step()
                    p_c.grad = g.clone()
                    compiled_step()

                torch.testing.assert_close(p_c, p_e, atol=0, rtol=1e-12)

    def test_compiled_optimizer_float32_no_float64_upcast(self):
        self.assertEqual(torch.get_default_dtype(), torch.float32)

        for opt_cls in (
            torch.optim.Adam,
            torch.optim.AdamW,
            torch.optim.NAdam,
            torch.optim.RAdam,
            torch.optim.Adamax,
            torch.optim.Adagrad,
            torch.optim.ASGD,
        ):
            for foreach in (False, True):
                with self.subTest(opt=opt_cls.__name__, foreach=foreach):
                    p = Parameter(torch.randn(8, dtype=torch.float32))
                    opt = opt_cls([p], foreach=foreach)
                    p.grad = torch.randn(8, dtype=torch.float32)
                    opt.step()

                    found_f64 = []

                    def check_backend(gm, example_inputs):
                        for node in gm.graph.nodes:
                            if (
                                torch.float64 in node.args
                                or torch.float64 in node.kwargs.values()
                            ):
                                found_f64.append(str(node))
                            val = node.meta.get("example_value")
                            if (
                                isinstance(val, torch.Tensor)
                                and val.dtype == torch.float64
                            ):
                                found_f64.append(str(node))
                        return gm.forward

                    torch._dynamo.reset()
                    compiled_step = torch.compile(opt.step, backend=check_backend)
                    p.grad = torch.randn(8, dtype=torch.float32)
                    compiled_step()
                    self.assertEqual(found_f64, [])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
