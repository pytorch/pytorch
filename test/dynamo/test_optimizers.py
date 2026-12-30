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
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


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


@instantiate_parametrized_tests
class OptimizerMutationTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_append_to_params_in_closure(self):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = torch.optim.SGD([p], lr=0.25, foreach=False)

        def closure():
            opt.param_groups[0]["params"].append(q)
            return p.sum()

        @torch.compile(backend="eager")
        def fn():
            return opt.step(closure)

        fn()
        self.assertEqual(q, torch.full_like(q, 0.75))

    @parametrize("alias_first", (False, True))
    def test_append_to_aliased_params(self, alias_first):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = torch.optim.SGD([p], lr=0.25, foreach=False)
        actual = opt.param_groups[0]["params"]
        # Bypass the step wrapper's graph breaks to exercise _init_group.
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager")
        def fn(params):
            params.append(q)
            step(opt)

        first = actual if alias_first else [p]
        with torch.no_grad():
            fn(first)
            first.pop()
            fn([p] if alias_first else actual)
        self.assertEqual(p, torch.full_like(p, 0.5))
        self.assertEqual(q, torch.full_like(q, 0.75))
        self.assertEqual(len(actual), 1 if alias_first else 2)

    @parametrize("alias_first", (False, True))
    def test_append_after_step_on_cache_hit(self, alias_first):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        opt = torch.optim.SGD([p], lr=0.25, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter)
        def fn(params):
            step(opt)
            params.append(q)
            return len(opt.param_groups[0]["params"])

        actual = opt.param_groups[0]["params"]
        first, second = (actual, [p]) if alias_first else ([p], actual)
        with torch.no_grad():
            self.assertEqual(fn(first), 2 if alias_first else 1)
            first.pop()
            self.assertEqual(fn(second), 1 if alias_first else 2)
        self.assertEqual(len(second), 2)
        self.assertEqual(counter.frame_count, 2)

    def test_alias_after_step_without_gradients(self):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        q.grad = torch.ones_like(q)
        opt = torch.optim.SGD([p], lr=0.25, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager", fullgraph=True)
        def fn(params):
            params.append(q)
            step(opt)

        with torch.no_grad():
            fn([p])  # Only bytecode is cached: p has no gradient.
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "The optimizer would see the parameter groups before your changes take effect",
            ):
                fn(opt.param_groups[0]["params"])
        self.assertEqual(len(opt.param_groups[0]["params"]), 1)

    def test_mutate_later_group_before_first_step(self):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = torch.optim.Adam([{"params": [p]}, {"params": [q]}], foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        def fn():
            opt.param_groups[1]["amsgrad"] = True
            step(opt)

        with torch.no_grad():
            with self.assertRaisesRegex(
                torch._dynamo.exc.Unsupported,
                "The optimizer would see the parameter groups before your changes take effect",
            ):
                torch.compile(fn, backend="eager", fullgraph=True)()
            self.assertEqual(opt.state, {})
            self.assertFalse(opt.param_groups[1]["amsgrad"])
            torch.compile(fn, backend="eager")()
        self.assertNotIn("max_exp_avg_sq", opt.state[p])
        self.assertIn("max_exp_avg_sq", opt.state[q])
        self.assertTrue(opt.param_groups[1]["amsgrad"])

    def test_mutate_state_created_by_first_step(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        opt = torch.optim.Adam([p], foreach=False)
        step = opt.step.__wrapped__.__wrapped__
        replacement = torch.full_like(p, -1)
        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter)
        def fn(state):
            state["exp_avg"] = replacement
            step(opt)

        unrelated = {
            "step": torch.tensor(1.0),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
        }
        with torch.no_grad():
            fn(unrelated)
            fn(unrelated)
            self.assertEqual(counter.frame_count, 1)
            self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 0)
            fn(opt.state[p])
        self.assertEqual(opt.state[p]["exp_avg"], torch.full_like(p, -0.8))

    def test_read_aliased_empty_state(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        opt = torch.optim.Adam([p], foreach=False)
        entry = opt.state[p]
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager")
        def fn():
            before = len(entry)
            step(opt)
            return before, len(entry)

        with torch.no_grad():
            self.assertEqual(fn(), (0, 3))

    def test_read_state_alias_on_cache_hit(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        opt = torch.optim.SGD([p], lr=0.25, momentum=0.9, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter)
        def fn(entry):
            step(opt)
            return "momentum_buffer" in entry

        with torch.no_grad():
            # Membership alone doesn't guard the argument's length.
            self.assertFalse(fn({"aux": 123}))
            opt.state[p].clear()
            self.assertTrue(fn(opt.state[p]))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("preallocate", (False, True))
    def test_read_state_after_initializing_multiple_groups(self, preallocate):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = torch.optim.Adam([{"params": [p]}, {"params": [q]}], foreach=False)
        if preallocate:
            opt.state[p] = {}
            opt.state[q] = {}
        # Bypass the step wrapper's graph breaks so the state read shares the trace.
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager", fullgraph=True)
        def fn():
            step(opt)
            return len(opt.state), "exp_avg" in opt.state[q]

        with torch.no_grad():
            self.assertEqual(fn(), (2, True))
        self.assertIn("exp_avg", opt.state[q])

    @parametrize("momentum", (0.0, 0.9))
    def test_recompile_after_state_change(self, momentum):
        counter = torch._dynamo.testing.CompileCounter()

        def run(compiled):
            p, q = (Parameter(torch.ones(2)) for _ in range(2))
            p.grad = torch.ones_like(p)
            q.grad = torch.ones_like(q)
            opt = torch.optim.SGD(
                [{"params": [p]}, {"params": [q]}],
                lr=0.25,
                momentum=momentum,
                foreach=False,
            )
            step = opt.step.__wrapped__.__wrapped__
            if compiled:
                step = torch.compile(step, backend=counter, fullgraph=True)
            with torch.no_grad():
                step(opt)
                if momentum:
                    # Restore p's initial state so only q invalidates the graph.
                    opt.state[p].clear()
                opt.state[q]["momentum_buffer"] = torch.full_like(q, 4.0)
                step(opt)
            return p, q, opt.state_dict()

        self.assertEqual(run(True), run(False))
        self.assertEqual(counter.frame_count, 2)

    def test_momentum_update_in_previous_group(self):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = torch.optim.SGD(
            [{"params": [p]}, {"params": [q]}], lr=0.25, momentum=0.9, foreach=False
        )
        step = opt.step.__wrapped__.__wrapped__
        with torch.no_grad():
            torch.compile(step, backend="eager", fullgraph=True)(opt)
        self.assertEqual(opt.state[p]["momentum_buffer"], p.grad)
        self.assertEqual(opt.state[q]["momentum_buffer"], q.grad)

    @parametrize("opt_cls", (torch.optim.Adam, torch.optim.SGD, torch.optim.Adamax))
    @parametrize("lr_shape", ((), (1,)))
    def test_shared_tensor_lr(self, opt_cls, lr_shape):
        p, q = (Parameter(torch.ones(2)) for _ in range(2))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        opt = opt_cls([{"params": [p]}, {"params": [q]}], lr=torch.full(lr_shape, 0.01))
        step = opt.step.__wrapped__.__wrapped__
        counter = torch._dynamo.testing.CompileCounter()
        compiled_step = torch.compile(step, backend=counter, fullgraph=True)
        with torch.no_grad():
            compiled_step(opt)
            compiled_step(opt)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("write_lr", (False, True))
    def test_tensor_lr_kwarg(self, write_lr):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        other = torch.tensor(0.5)
        opt = torch.optim.Rprop([{"params": []}, {"params": [p]}], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager", fullgraph=not write_lr)
        def fn():
            opt._init_group(opt.param_groups[0], [], [], [], [], [])
            if write_lr:
                torch.ops.aten.mul.out(other, other, out=lr)
            else:
                torch.ops.aten.div_.Tensor(other, other=lr)
            step(opt)

        with torch.no_grad():
            fn()
        self.assertEqual(p, torch.full_like(p, 0.75 if write_lr else 0.875))

    def test_tensor_lr_storage_rebinding(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        opt = torch.optim.Rprop([p], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager")
        def fn(buf):
            torch.ops.aten.set_.source_Tensor(buf, lr)
            buf.mul_(2.0)
            step(opt)

        with torch.no_grad():
            fn(torch.ones_like(lr))
        self.assertEqual(p, torch.full_like(p, 0.75))

    @parametrize("view", (False, True))
    def test_tensor_lr_method_write(self, view):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        opt = torch.optim.Rprop([{"params": []}, {"params": [p]}], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__
        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter)
        def fn():
            opt._init_group(opt.param_groups[0], [], [], [], [], [])
            if view:
                lr.view(()).mul_(2.0)
            else:
                lr.fill_(0.25)
            step(opt)

        with torch.no_grad():
            fn()
        self.assertEqual(p, torch.full_like(p, 0.75))
        self.assertEqual(counter.frame_count, 2)

    def test_tensor_lr_as_running_mean(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor([0.125])
        opt = torch.optim.Rprop([{"params": []}, {"params": [p]}], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager")
        def fn(x):
            opt._init_group(opt.param_groups[0], [], [], [], [], [])
            torch.ops.aten.instance_norm.default(
                x,
                None,
                None,
                running_mean=lr,
                running_var=torch.ones_like(lr),
                use_input_stats=True,
                momentum=1.0,
                eps=1e-5,
                cudnn_enabled=False,
            )
            step(opt)

        with torch.no_grad():
            fn(torch.tensor([[[0.125, 0.375]]]))
        self.assertEqual(p, torch.full_like(p, 0.75))

    def test_mutate_unannotated_lr_view(self):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        opt = torch.optim.Rprop([{"params": []}, {"params": [p]}], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__
        counter = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=counter)
        def fn():
            opt._init_group(opt.param_groups[0], [], [], [], [], [])
            # The schema doesn't say that this result can alias lr.
            view = torch.ops.aten._unsafe_view.default(lr, [1])
            torch._foreach_mul_([view], 2.0)
            step(opt)

        with torch.no_grad():
            fn()
        self.assertEqual(p, torch.full_like(p, 0.75))
        self.assertEqual(counter.frame_count, 2)

    @parametrize("write_lr", (False, True))
    def test_foreach_tensor_lr_alias(self, write_lr):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        other = torch.tensor(2.0)
        opt = torch.optim.Rprop([{"params": []}, {"params": [p]}], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__

        @torch.compile(backend="eager", fullgraph=not write_lr)
        def fn():
            opt._init_group(opt.param_groups[0], [], [], [], [], [])
            alias = torch.detach(lr)
            if write_lr:
                torch._foreach_mul_([alias], other)
            else:
                torch._foreach_mul_([other], alias)
            step(opt)

        with torch.no_grad():
            fn()
        self.assertEqual(p, torch.full_like(p, 0.75 if write_lr else 0.875))

    @parametrize("static", (False, True))
    @parametrize("opt_cls", (torch.optim.ASGD, torch.optim.Rprop))
    def test_mutate_tensor_learning_rate(self, opt_cls, static):
        p = Parameter(torch.ones(2))
        p.grad = torch.ones_like(p)
        lr = torch.tensor(0.125)
        opt = opt_cls([p], lr=lr, foreach=False)
        step = opt.step.__wrapped__.__wrapped__
        alias = lr.detach()
        if static:
            torch._dynamo.mark_static_address(alias, guard=True)

        @torch.compile(backend="eager")
        def fn():
            torch._foreach_mul_([alias], 2.0)
            step(opt)

        ref = Parameter(torch.ones_like(p))
        ref.grad = torch.ones_like(ref)
        ref_opt = opt_cls([ref], lr=torch.tensor(0.25), foreach=False)
        ref_opt.step()
        with torch.no_grad():
            fn()
        self.assertEqual(p, ref)
        self.assertEqual(opt.state_dict(), ref_opt.state_dict())


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
