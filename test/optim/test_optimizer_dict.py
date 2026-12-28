# Owner(s): ["module: optimizer"]

import copy
import io
import pickle

import torch
import torch._dynamo
from torch import nn
from torch._dynamo.testing import CompileCounter
from torch.optim import Adagrad, Adam, AdamW, LBFGS, Muon, OptimizerDict, RMSprop, SGD
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR, SequentialLR, StepLR
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)
from torch.optim.swa_utils import SWALR
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
    xfailIfTorchDynamo,
)


OPTIMIZERS = {
    "muon_adamw": lambda matrices, rest: {
        "muon": Muon(matrices, lr=0.02),
        "adamw": AdamW(rest, lr=0.01),
    },
    "fused": lambda matrices, rest: {
        "sgd": SGD(matrices, lr=0.02, momentum=0.9, fused=True),
        "adam": Adam(rest, lr=0.01, fused=True),
    },
    "mixed_fused": lambda matrices, rest: {
        "sgd": SGD(matrices, lr=0.02, momentum=0.9, fused=True),
        "adam": Adam(rest, lr=0.01),
    },
    "three": lambda matrices, rest: {
        "sgd": SGD(matrices[:1], lr=0.02),
        "muon": Muon(matrices[1:], lr=0.02, foreach=True),
        "rmsprop": RMSprop(
            [{"params": [p], "lr": 0.01 * (i + 1)} for i, p in enumerate(rest)]
        ),
    },
}

SCHEDULERS = {
    "LambdaLR": lambda opt: LambdaLR(opt, lambda epoch: 0.9**epoch),
    "OneCycleLR": lambda opt: OneCycleLR(
        opt, max_lr=0.1, total_steps=10, cycle_momentum=False
    ),
    "SequentialLR": lambda opt: SequentialLR(
        opt, [LambdaLR(opt, lambda epoch: 0.1), StepLR(opt, 1)], milestones=[2]
    ),
    "SWALR": lambda opt: SWALR(opt, swa_lr=0.05, anneal_epochs=4),
}


def _make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))


def _make_optimizers(model, name="muon_adamw"):
    params = list(model.parameters())
    return OPTIMIZERS[name](
        [p for p in params if p.ndim == 2], [p for p in params if p.ndim != 2]
    )


def _backward(model, step, scale=lambda loss: loss):
    generator = torch.Generator().manual_seed(step)
    loss = model(torch.randn(5, 4, generator=generator)).square().sum()
    scale(loss).backward()
    return loss


class TestOptimizerDict(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _assert_bitwise_equal(self, actual, expected):
        self.assertEqual(actual, expected, rtol=0, atol=0)

    def _assert_matches_separate(self, model, opt, ref_model, ref_opts):
        self._assert_bitwise_equal(model.state_dict(), ref_model.state_dict())
        self._assert_bitwise_equal(
            opt.state_dict(), {name: ref.state_dict() for name, ref in ref_opts.items()}
        )

    @parametrize("optimizers", list(OPTIMIZERS))
    @parametrize("use_closure", [False, True])
    def test_matches_separate_optimizers(self, optimizers, use_closure):
        model, ref_model = _make_model(), _make_model()
        opt = OptimizerDict(_make_optimizers(model, optimizers))
        ref_opts = _make_optimizers(ref_model, optimizers)

        for step in range(5):
            ref_loss = _backward(ref_model, step)
            for ref in ref_opts.values():
                ref.step()
                ref.zero_grad()

            if use_closure:
                loss = opt.step(lambda: _backward(model, step))
                self._assert_bitwise_equal(loss, ref_loss)
            else:
                _backward(model, step)
                self.assertIsNone(opt.step())
            opt.zero_grad()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    @skipIfTorchDynamo("compiles the step itself")
    def test_compiled_step(self):
        model, ref_model = _make_model(), _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        ref_opts = _make_optimizers(ref_model)
        # Optimizer steps have a deliberate graph break, so fullgraph=True is not possible
        counter = CompileCounter()
        step_fn = torch.compile(opt.step, backend=counter)
        ref_step_fns = [
            torch.compile(ref.step, backend="eager") for ref in ref_opts.values()
        ]
        for step in range(3):
            _backward(model, step)
            step_fn()
            opt.zero_grad()
            _backward(ref_model, step)
            for ref, ref_step_fn in zip(ref_opts.values(), ref_step_fns, strict=True):
                ref_step_fn()
                ref.zero_grad()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)
        # One graph for each of the two optimizers. A recompile would add more.
        self.assertEqual(counter.frame_count, 2)

    # With PYTORCH_TEST_WITH_DYNAMO, steps past the limit run in eager and round differently
    @torch._dynamo.config.patch(recompile_limit=32)
    @parametrize("scheduler", list(SCHEDULERS))
    def test_lr_scheduler_and_checkpoint(self, scheduler):
        def make():
            model = _make_model()
            opt = OptimizerDict(_make_optimizers(model))
            return model, opt, SCHEDULERS[scheduler](opt)

        ref_model = _make_model()
        ref_opts = _make_optimizers(ref_model)
        ref_schedulers = [SCHEDULERS[scheduler](ref) for ref in ref_opts.values()]
        model, opt, sched = make()

        for step in range(8):
            if step == 4:
                buffer = io.BytesIO()
                torch.save([obj.state_dict() for obj in (model, opt, sched)], buffer)
                buffer.seek(0)
                model, opt, sched = make()
                saved = torch.load(buffer, weights_only=True)
                for obj, state_dict in zip((model, opt, sched), saved, strict=True):
                    obj.load_state_dict(state_dict)

            _backward(model, step)
            opt.step()
            opt.zero_grad()
            sched.step()

            _backward(ref_model, step)
            for ref, ref_sched in zip(ref_opts.values(), ref_schedulers, strict=True):
                ref.step()
                ref.zero_grad()
                ref_sched.step()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    def test_cycle_momentum_raises(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        with self.assertRaisesRegex(ValueError, "must support momentum or beta1"):
            OneCycleLR(opt, max_lr=0.1, total_steps=10, cycle_momentum=True)

    @parametrize("optimizers", ["muon_adamw", "fused", "mixed_fused"])
    @parametrize("clip", [False, True])
    def test_grad_scaler(self, optimizers, clip):
        model, ref_model = _make_model(), _make_model()
        opt = OptimizerDict(_make_optimizers(model, optimizers))
        ref_opts = _make_optimizers(ref_model, optimizers)
        scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
        ref_scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)

        for step in range(3):
            _backward(model, step, scaler.scale)
            if clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()

            _backward(ref_model, step, ref_scaler.scale)
            if clip:
                for ref in ref_opts.values():
                    ref_scaler.unscale_(ref)
                nn.utils.clip_grad_norm_(ref_model.parameters(), 0.1)
            for ref in ref_opts.values():
                ref_scaler.step(ref)
                ref.zero_grad()
            ref_scaler.update()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

        # An inf in the gradients of one optimizer skips the step of all of them
        _backward(model, 3, scaler.scale)
        model[0].bias.grad[0] = float("inf")
        scaler.step(opt)
        scaler.update()
        self._assert_matches_separate(model, opt, ref_model, ref_opts)
        self.assertEqual(scaler.get_scale(), 512.0)

    @parametrize(
        "optimizer_cls", [Adagrad, Adam, AdamW, SGD], name_fn=lambda cls: cls.__name__
    )
    @parametrize("nested", [False, True])
    def test_grad_scaler_fused_fp16(self, optimizer_cls, nested):
        def make():
            params = [nn.Parameter(torch.ones(3, dtype=torch.half)) for _ in range(2)]
            return params, [optimizer_cls([p], lr=0.1, fused=True) for p in params]

        params, (a, b) = make()
        opt = OptimizerDict({"a": OptimizerDict({"a": a}) if nested else a, "b": b})
        ref_params, ref_opts = make()
        scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
        ref_scaler = torch.amp.GradScaler("cpu", init_scale=8.0)

        def set_grads(params, scaler, step):
            for i, p in enumerate(params):
                p.grad = scaler.scale(torch.full_like(p, 0.1 * (i + step + 1)))

        for step in range(3):
            set_grads(params, scaler, step)
            scaler.step(opt)
            scaler.update()
            set_grads(ref_params, ref_scaler, step)
            for ref in ref_opts:
                ref_scaler.step(ref)
            ref_scaler.update()
            self._assert_bitwise_equal(params, ref_params)

        # An inf in the gradients of one optimizer skips the step of all of them
        set_grads(params, scaler, 3)
        params[1].grad[0] = float("inf")
        scaler.step(opt)
        scaler.update()
        self._assert_bitwise_equal(params, ref_params)
        self.assertEqual(scaler.get_scale(), 4.0)

    def test_grad_scaler_passed_to_step(self):
        class TakesGradScaler(SGD):
            _step_supports_amp_scaling = True

            def step(self, closure=None, *, grad_scaler=None):
                return super().step(closure)

        p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        opt = OptimizerDict(
            {
                "custom": TakesGradScaler([p], lr=1.0),
                "sgd": SGD([q], lr=1.0, fused=True),
            }
        )
        scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
        p.grad, q.grad = scaler.scale([torch.ones(2), torch.ones(2)])
        scaler.step(opt)
        self.assertEqual([p, q], [torch.zeros(2), torch.zeros(2)])

    # Dynamo misses attributes that are set on an optimizer right before its step
    @xfailIfTorchDynamo
    def test_amp_scaling_attributes(self):
        class Failing(SGD):
            def step(self, closure=None):
                raise RuntimeError("failed step")

        p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        opt = OptimizerDict(
            {"a": SGD([p], lr=1.0, fused=True), "b": Failing([q], fused=True)}
        )
        self.assertTrue(opt._step_supports_amp_scaling)
        opt["b"]._step_supports_amp_scaling = False
        self.assertFalse(opt._step_supports_amp_scaling)

        opt.grad_scale, opt.found_inf = torch.tensor(4.0), torch.tensor(0.0)
        opt["a"].grad_scale = torch.tensor(2.0)
        p.grad = torch.full((2,), 8.0)
        with self.assertRaisesRegex(RuntimeError, "failed step"):
            opt.step()
        self.assertEqual(p, torch.zeros(2))
        self.assertEqual(opt["a"].grad_scale, torch.tensor(2.0))
        self.assertFalse(hasattr(opt["a"], "found_inf"))
        self.assertFalse(hasattr(opt["b"], "found_inf"))
        self.assertFalse(hasattr(opt["b"], "grad_scale"))

        # GradScaler adds up the found_inf of each device
        opt.found_inf = torch.tensor(2.0)
        with self.assertRaisesRegex(RuntimeError, "failed step"):
            opt.step()
        self.assertEqual(p, torch.zeros(2))

    @skipIfTorchDynamo("compiles the step itself")
    def test_compiled_step_with_grad_scaler(self):
        p = nn.Parameter(torch.ones(2))
        opt = OptimizerDict({"sgd": SGD([p], lr=1.0, fused=True)})
        opt.step = torch.compile(opt.step, backend="eager")
        scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
        p.grad = scaler.scale(torch.ones(2))
        scaler.step(opt)
        self.assertEqual(p, torch.zeros(2))

    def test_closure_runs_once_with_grad_enabled(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        grad_enabled = []

        def closure():
            grad_enabled.append(torch.is_grad_enabled())
            return 1.5

        with torch.no_grad():
            self.assertEqual(opt.step(closure), 1.5)
        self.assertEqual(grad_enabled, [True])

    def test_zero_grad_calls_each_optimizer(self):
        class KeepGrad(SGD):
            def zero_grad(self, set_to_none=True):
                pass

        p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        opt = OptimizerDict({"keep": KeepGrad([p]), "sgd": SGD([q])})
        p.grad, q.grad = torch.ones(2), torch.ones(2)
        opt.zero_grad(set_to_none=False)
        self.assertEqual(p.grad, torch.ones(2))
        self.assertEqual(q.grad, torch.zeros(2))
        with torch.autograd.profiler.profile() as prof:
            opt.zero_grad()
        self.assertEqual(p.grad, torch.ones(2))
        self.assertIsNone(q.grad)
        self.assertIn(
            "Optimizer.zero_grad#OptimizerDict.zero_grad",
            [event.key for event in prof.key_averages()],
        )

    def test_mapping_access(self):
        optimizers = _make_optimizers(_make_model())
        opt = OptimizerDict(optimizers)
        self.assertIs(opt["muon"], optimizers["muon"])
        self.assertEqual(list(opt), ["muon", "adamw"])
        self.assertEqual(list(opt.values()), list(optimizers.values()))
        self.assertEqual(dict(opt), optimizers)
        self.assertEqual(dict(opt.items()), optimizers)
        self.assertEqual(len(opt), 2)
        self.assertIn("muon", opt)
        self.assertNotIn("sgd", opt)
        self.assertIn("'adamw': AdamW (", repr(opt))

    def test_param_groups_follow_the_optimizers(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        new_param = nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, r"opt\['muon'\]\.add_param_group"):
            opt.add_param_group({"params": [new_param]})
        opt["adamw"].add_param_group({"params": [new_param]})
        # Optimizer.load_state_dict replaces the param group dicts
        opt.load_state_dict(opt.state_dict())

        expected = opt["muon"].param_groups + opt["adamw"].param_groups
        self.assertEqual(len(opt.param_groups), 3)
        for group, expected_group in zip(opt.param_groups, expected, strict=True):
            self.assertIs(group, expected_group)

    def test_state_is_a_read_only_view(self):
        model = _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        param = model[0].bias
        # Unlike the defaultdict of an optimizer, a lookup does not create an entry
        with self.assertRaisesRegex(KeyError, "Parameter containing"):
            opt.state[param]
        self.assertEqual(len(opt["adamw"].state), 0)

        _backward(model, 0)
        opt.step()
        self.assertEqual(len(opt.state), 4)
        self.assertIs(opt.state[param], opt["adamw"].state[param])
        with self.assertRaisesRegex(TypeError, "does not support item assignment"):
            opt.state["key"] = {}

    def test_load_state_dict_checks_names(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        state_dict = opt.state_dict()
        state_dict["sgd"] = state_dict.pop("adamw")
        state_dict["muon"]["param_groups"][0]["lr"] = 123.0
        with self.assertRaisesRegex(
            ValueError, r"missing keys \['adamw'\], unexpected keys \['sgd'\]"
        ):
            opt.load_state_dict(state_dict)
        self.assertEqual(opt["muon"].param_groups[0]["lr"], 0.02)

    def test_state_dict_hooks(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        calls = []

        def save_post(opt, state_dict):
            calls.append("save post")
            return {"muon": state_dict["muon"], "aux": state_dict["adamw"]}

        def load_pre(opt, state_dict):
            calls.append("load pre")
            state_dict["adamw"] = state_dict.pop("aux")

        opt.register_state_dict_pre_hook(lambda opt: calls.append("save pre"))
        opt.register_state_dict_post_hook(save_post)
        opt.register_load_state_dict_pre_hook(load_pre)
        opt.register_load_state_dict_post_hook(lambda opt: calls.append("load post"))

        state_dict = opt.state_dict()
        opt.load_state_dict(state_dict)
        self.assertEqual(list(state_dict), ["muon", "aux"])
        self.assertEqual(calls, ["save pre", "save post", "load pre", "load post"])

    def test_step_hooks(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        calls = []

        def record(label):
            return lambda opt, args, kwargs: calls.append((label, type(opt).__name__))

        opt.register_step_pre_hook(record("pre"))
        opt.register_step_post_hook(record("post"))
        opt.step()
        self.assertEqual(calls, [("pre", "OptimizerDict"), ("post", "OptimizerDict")])

        calls.clear()
        with (
            register_optimizer_step_pre_hook(record("global pre")),
            register_optimizer_step_post_hook(record("global post")),
        ):
            opt.step()
        self.assertEqual(
            calls,
            [
                ("global pre", "OptimizerDict"),
                ("pre", "OptimizerDict"),
                ("global pre", "Muon"),
                ("global post", "Muon"),
                ("global pre", "AdamW"),
                ("global post", "AdamW"),
                ("post", "OptimizerDict"),
                ("global post", "OptimizerDict"),
            ],
        )

    @parametrize("method", ["pickle", "deepcopy"])
    def test_copy(self, method):
        model = _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        _backward(model, 0)
        opt.step()

        if method == "pickle":
            new_model, new_opt = pickle.loads(pickle.dumps((model, opt)))
        else:
            new_model, new_opt = copy.deepcopy((model, opt))
        self.assertIsNot(new_opt["muon"], opt["muon"])
        for m, o in ((model, opt), (new_model, new_opt)):
            o.zero_grad()
            _backward(m, 1)
            o.step()
        self._assert_matches_separate(new_model, new_opt, model, opt)

    def test_constructor_errors(self):
        p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(ValueError, "empty"):
            OptimizerDict({})
        with self.assertRaisesRegex(TypeError, "name 0 is not a string"):
            OptimizerDict({0: SGD([p])})
        for name in ("state", "param_groups"):
            with self.assertRaisesRegex(ValueError, f"can't be named '{name}'"):
                OptimizerDict({name: SGD([p])})
        with self.assertRaisesRegex(TypeError, "'a' is a list, not an Optimizer"):
            OptimizerDict({"a": [p]})
        with self.assertRaisesRegex(ValueError, "does not support LBFGS"):
            OptimizerDict({"a": LBFGS([p])})
        with self.assertRaisesRegex(ValueError, "parameters of 'b' also appear"):
            OptimizerDict({"a": SGD([p]), "b": Adam([q, p])})


instantiate_parametrized_tests(TestOptimizerDict)


if __name__ == "__main__":
    run_tests()
