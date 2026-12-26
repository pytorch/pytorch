# Owner(s): ["module: dynamo"]
"""
PYTEST_DONT_REWRITE (prevents pytest from rewriting assertions, which interferes
with test_adam in OptimizerTests)
"""

import functools
import inspect
from copy import deepcopy
from unittest.mock import patch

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

    def _patch_create_finalizer(self):
        return patch.object(
            OptimizerVariable,
            "create_finalizer",
            autospec=True,
            side_effect=OptimizerVariable.create_finalizer,
        )

    def test_init_group_with_int_step(self):
        class IntStepOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=1e-2):
                super().__init__(params, {"lr": lr})

            def _init_group(self, group):
                for p in group["params"]:
                    if not self.state[p]:
                        self.state[p]["step"] = 0

            def step(self):
                for group in self.param_groups:
                    self._init_group(group)
                    for p in group["params"]:
                        if p.grad is not None:
                            self.state[p]["step"] += 1
                            p.data.add_(
                                p.grad, alpha=-group["lr"] * self.state[p]["step"]
                            )

        for warm_start in (False, True):
            with self.subTest(warm_start=warm_start):
                torch._dynamo.reset()
                p_eager = Parameter(torch.ones(4, 4))
                p_compiled = Parameter(torch.ones(4, 4))
                p_eager.grad = torch.ones_like(p_eager)
                p_compiled.grad = torch.ones_like(p_compiled)

                opt_eager = IntStepOptimizer([p_eager])
                opt_compiled = IntStepOptimizer([p_compiled])
                cnts = torch._dynamo.testing.CompileCounter()
                compiled_step = torch.compile(
                    opt_compiled.step, backend=cnts, fullgraph=True
                )

                if warm_start:
                    # Warm up eagerly so state["step"] is an int before tracing
                    opt_eager.step()
                    opt_compiled.step()

                with self._patch_create_finalizer() as mock_finalizer:
                    for _ in range(5):
                        opt_eager.step()
                        compiled_step()

                expected_step = 6 if warm_start else 5
                self.assertEqual(p_compiled, p_eager)
                self.assertIs(type(opt_compiled.state[p_compiled]["step"]), int)
                self.assertEqual(
                    opt_compiled.state[p_compiled]["step"],
                    opt_eager.state[p_eager]["step"],
                )
                self.assertEqual(opt_compiled.state[p_compiled]["step"], expected_step)
                # Frame 1: specializes the initial concrete int step (0 cold, 1 warm).
                # Frame 2: promotes state["step"] to SymInt on the first miss; steps 3-5 reuse it.
                self.assertEqual(cnts.frame_count, 2)
                # Both traced frames complete the OptimizerVariable._init_group fast path.
                self.assertEqual(mock_finalizer.call_count, 2)

    def test_init_group_list_args_with_int_step(self):
        class ListIntStepOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=1e-2, mutate_in_init=False):
                super().__init__(params, {"lr": lr})
                self.mutate_in_init = mutate_in_init

            def _init_group(self, group, params, steps):
                for p in group["params"]:
                    params.append(p)
                    state = self.state[p]
                    if not state:
                        state["step"] = 0
                    if self.mutate_in_init:
                        state["step"] += 1
                    steps.append(state["step"])

            def step(self):
                for group in self.param_groups:
                    params = []
                    steps = []
                    self._init_group(group, params, steps)
                    for p, step in zip(params, steps):
                        if not self.mutate_in_init:
                            step += 1
                            self.state[p]["step"] = step
                        if p.grad is not None:
                            p.data.add_(p.grad, alpha=-group["lr"] * step)

        for mutate_in_init, warm_start in (
            (False, False),
            (True, False),
            (True, True),
        ):
            with self.subTest(mutate_in_init=mutate_in_init, warm_start=warm_start):
                torch._dynamo.reset()
                p_eager = Parameter(torch.ones(4, 4))
                p_compiled = Parameter(torch.ones(4, 4))
                p_eager.grad = torch.ones_like(p_eager)
                p_compiled.grad = torch.ones_like(p_compiled)

                opt_eager = ListIntStepOptimizer(
                    [p_eager], mutate_in_init=mutate_in_init
                )
                opt_compiled = ListIntStepOptimizer(
                    [p_compiled], mutate_in_init=mutate_in_init
                )
                cnts = torch._dynamo.testing.CompileCounter()
                compiled_step = torch.compile(
                    opt_compiled.step, backend=cnts, fullgraph=True
                )

                state_alias = None
                if warm_start:
                    opt_eager.step()
                    opt_compiled.step()
                    state_alias = opt_compiled.state[p_compiled]

                with self._patch_create_finalizer() as mock_finalizer:
                    for _ in range(5):
                        opt_eager.step()
                        compiled_step()

                expected_step = 6 if warm_start else 5
                expected_frames = 2 if warm_start else 3
                self.assertEqual(p_compiled, p_eager)
                self.assertIs(type(opt_compiled.state[p_compiled]["step"]), int)
                self.assertEqual(
                    opt_compiled.state[p_compiled]["step"],
                    opt_eager.state[p_eager]["step"],
                )
                self.assertEqual(opt_compiled.state[p_compiled]["step"], expected_step)
                if state_alias is not None:
                    # _restore_state updates per-param dicts in place instead of replacing them.
                    self.assertIs(opt_compiled.state[p_compiled], state_alias)
                # Cold start: Frame 1 traces empty state, Frame 2 specializes step=1,
                # Frame 3 promotes step to SymInt on step=2. Warm start starts at Frame 2/3.
                self.assertEqual(cnts.frame_count, expected_frames)
                # Sourceless non-Tensor list args decline fast path on every traced frame.
                self.assertEqual(mock_finalizer.call_count, 0)

    def test_init_group_keyword_list_args(self):
        class KwargFastPathOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=1e-2):
                super().__init__(params, {"lr": lr})

            def _init_group(self, group, params, steps):
                for p in group["params"]:
                    params.append(p)
                    state = self.state[p]
                    if not state:
                        state["step"] = torch.tensor(0.0)
                    steps.append(state["step"])

            def step(self):
                for group in self.param_groups:
                    params = [None]
                    steps = []
                    self._init_group(group, params=params, steps=steps)
                    # [None] must not be duplicated when update_list_args runs.
                    if len(params) != 2 or params[0] is not None:
                        raise AssertionError(f"unexpected params list: {params}")
                    for p, step in zip(params[1:], steps):
                        step += 1
                        if p.grad is not None:
                            p.data.add_(p.grad, alpha=-group["lr"] * step)

        class KwargIntStepOptimizer(torch.optim.Optimizer):
            def __init__(self, params, lr=1e-2):
                super().__init__(params, {"lr": lr})

            def _init_group(self, group, params, steps):
                for p in group["params"]:
                    params.append(p)
                    state = self.state[p]
                    if not state:
                        state["step"] = 0
                    steps.append(state["step"])

            def step(self):
                for group in self.param_groups:
                    params = []
                    steps = []
                    self._init_group(group, params=params, steps=steps)
                    for p, step in zip(params, steps):
                        step += 1
                        self.state[p]["step"] = step
                        if p.grad is not None:
                            p.data.add_(p.grad, alpha=-group["lr"] * step)

        with self.subTest(case="fast_path_prefilled_none_kwarg"):
            torch._dynamo.reset()
            p_eager = Parameter(torch.ones(4, 4))
            p_compiled = Parameter(torch.ones(4, 4))
            p_eager.grad = torch.ones_like(p_eager)
            p_compiled.grad = torch.ones_like(p_compiled)

            opt_eager = KwargFastPathOptimizer([p_eager])
            opt_compiled = KwargFastPathOptimizer([p_compiled])
            cnts = torch._dynamo.testing.CompileCounter()
            compiled_step = torch.compile(
                opt_compiled.step, backend=cnts, fullgraph=True
            )

            with self._patch_create_finalizer() as mock_finalizer:
                for _ in range(5):
                    opt_eager.step()
                    compiled_step()

            self.assertEqual(p_compiled, p_eager)
            self.assertEqual(
                opt_compiled.state[p_compiled]["step"],
                opt_eager.state[p_eager]["step"],
            )
            self.assertEqual(opt_compiled.state[p_compiled]["step"], 5.0)
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(mock_finalizer.call_count, 1)

        with self.subTest(case="decline_non_tensor_kwarg"):
            torch._dynamo.reset()
            p_eager = Parameter(torch.ones(4, 4))
            p_compiled = Parameter(torch.ones(4, 4))
            p_eager.grad = torch.ones_like(p_eager)
            p_compiled.grad = torch.ones_like(p_compiled)

            opt_eager = KwargIntStepOptimizer([p_eager])
            opt_compiled = KwargIntStepOptimizer([p_compiled])
            cnts = torch._dynamo.testing.CompileCounter()
            compiled_step = torch.compile(
                opt_compiled.step, backend=cnts, fullgraph=True
            )

            with self._patch_create_finalizer() as mock_finalizer:
                for _ in range(5):
                    opt_eager.step()
                    compiled_step()

            self.assertEqual(p_compiled, p_eager)
            self.assertIs(type(opt_compiled.state[p_compiled]["step"]), int)
            self.assertEqual(opt_compiled.state[p_compiled]["step"], 5)
            self.assertEqual(cnts.frame_count, 3)
            self.assertEqual(mock_finalizer.call_count, 0)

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

    def test_stock_and_subclass_optimizers_keep_fast_path(self):
        torch._dynamo.eval_frame.TorchPatcher.patch()

        class SubclassAdam(torch.optim.Adam):
            def step(self, closure=None):
                return inspect.unwrap(torch.optim.Adam.step)(self, closure)

        cases = [
            ("SGD_momentum", torch.optim.SGD, {"lr": 1e-2, "momentum": 0.9}, (4, 4)),
            ("Adafactor_2d", torch.optim.Adafactor, {"lr": 1e-2}, (4, 4)),
            ("Adafactor_1d", torch.optim.Adafactor, {"lr": 1e-2}, (4,)),
        ]
        for label, opt_cls, kw, shape in cases:
            with self.subTest(case=label):
                torch._dynamo.reset()
                p_eager = Parameter(torch.ones(shape), requires_grad=True)
                p_compiled = Parameter(torch.ones(shape), requires_grad=True)
                opt_eager = opt_cls([p_eager], **kw)
                opt_compiled = opt_cls([p_compiled], **kw)
                cnts = torch._dynamo.testing.CompileCounter()
                step_fn = inspect.unwrap(opt_compiled.step)

                @torch.compile(backend=cnts, fullgraph=True)
                def compiled_step(opt=opt_compiled, fn=step_fn):
                    fn(opt)

                with self._patch_create_finalizer() as mock_finalizer:
                    for _ in range(3):
                        p_eager.grad = torch.ones_like(p_eager)
                        p_compiled.grad = torch.ones_like(p_compiled)
                        opt_eager.step()
                        with torch.no_grad():
                            compiled_step()

                self.assertEqual(p_compiled, p_eager)
                self.assertGreaterEqual(cnts.frame_count, 1)
                self.assertEqual(cnts.frame_count, mock_finalizer.call_count)

        with self.subTest(case="SubclassAdam_non_tensor_state"):
            torch._dynamo.reset()

            p_eager = Parameter(torch.ones(4, 4), requires_grad=True)
            p_compiled = Parameter(torch.ones(4, 4), requires_grad=True)
            opt_eager = SubclassAdam([p_eager], lr=1e-2)
            opt_compiled = SubclassAdam([p_compiled], lr=1e-2)
            for p, opt in ((p_eager, opt_eager), (p_compiled, opt_compiled)):
                opt.state[p]["tag"] = 1
                opt.state[p]["scale"] = 1.5
                opt.state[p]["optional_buf"] = None
                opt.state[p]["step"] = torch.tensor(0.0)
                opt.state[p]["exp_avg"] = torch.zeros_like(p)
                opt.state[p]["exp_avg_sq"] = torch.zeros_like(p)

            cnts = torch._dynamo.testing.CompileCounter()
            sub_step_fn = inspect.unwrap(opt_compiled.step)
            eager_step_fn = inspect.unwrap(opt_eager.step)

            @torch.compile(backend=cnts, fullgraph=True)
            def compiled_sub_step(opt=opt_compiled, fn=sub_step_fn):
                fn(opt)

            with self._patch_create_finalizer() as mock_finalizer:
                for _ in range(3):
                    p_eager.grad = torch.ones_like(p_eager)
                    p_compiled.grad = torch.ones_like(p_compiled)
                    with torch.no_grad():
                        eager_step_fn(opt_eager)
                        compiled_sub_step()

            self.assertEqual(p_compiled, p_eager)
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(cnts.frame_count, mock_finalizer.call_count)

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


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
