# Owner(s): ["module: optimizer"]

import copy
import io
import pickle

import torch
from torch import nn
from torch.optim import Adam, AdamW, LBFGS, Muon, OptimizerDict, RMSprop, SGD
from torch.optim.lr_scheduler import (
    LambdaLR,
    OneCycleLR,
    ReduceLROnPlateau,
    SequentialLR,
    StepLR,
)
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
)


OPTIMIZERS = {
    "muon_adamw": lambda matrices, rest: {
        "muon": Muon(matrices, lr=0.02),
        "adamw": AdamW(rest, lr=0.01),
    },
    "foreach": lambda matrices, rest: {
        "muon": Muon(matrices, lr=0.02, foreach=True),
        "adamw": AdamW(rest, lr=0.01, foreach=True, amsgrad=True),
    },
    "fused": lambda matrices, rest: {
        "sgd": SGD(matrices, lr=0.02, momentum=0.9, fused=True),
        "adam": Adam(rest, lr=0.01, fused=True),
    },
    "three": lambda matrices, rest: {
        "sgd": SGD(matrices[:1], lr=0.02),
        "muon": Muon(matrices[1:], lr=0.02),
        "rmsprop": RMSprop(
            [{"params": [p], "lr": 0.01 * (i + 1)} for i, p in enumerate(rest)]
        ),
    },
}

SCHEDULERS = {
    "StepLR": lambda opt: StepLR(opt, step_size=2, gamma=0.5),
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


class TestOptimizerDict(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _backward(self, model, step, scale=lambda loss: loss):
        generator = torch.Generator().manual_seed(step)
        loss = model(torch.randn(5, 4, generator=generator)).square().sum()
        scale(loss).backward()
        return loss

    def _assert_bitwise_equal(self, actual, expected):
        self.assertEqual(actual, expected, rtol=0, atol=0)

    def _assert_matches_separate(self, model, opt, ref_model, ref_opts):
        self._assert_bitwise_equal(model.state_dict(), ref_model.state_dict())
        self._assert_bitwise_equal(
            opt.state_dict(), {name: ref.state_dict() for name, ref in ref_opts.items()}
        )

    @parametrize("optimizers", list(OPTIMIZERS))
    @parametrize("use_closure", [False, True])
    @parametrize("set_to_none", [False, True])
    def test_matches_separate_optimizers(self, optimizers, use_closure, set_to_none):
        model, ref_model = _make_model(), _make_model()
        opt = OptimizerDict(_make_optimizers(model, optimizers))
        ref_opts = _make_optimizers(ref_model, optimizers)

        for step in range(5):
            opt.zero_grad(set_to_none=set_to_none)
            for ref in ref_opts.values():
                ref.zero_grad(set_to_none=set_to_none)
            ref_loss = self._backward(ref_model, step)
            for ref in ref_opts.values():
                ref.step()

            if use_closure:
                loss = opt.step(lambda: self._backward(model, step))
                self._assert_bitwise_equal(loss, ref_loss)
            else:
                self._backward(model, step)
                self.assertIsNone(opt.step())
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    @skipIfTorchDynamo(
        "hits the recompile limit, and compiled and eager steps round differently"
    )
    @parametrize("scheduler", list(SCHEDULERS))
    def test_lr_scheduler_and_checkpoint(self, scheduler):
        def make(model):
            opt = OptimizerDict(_make_optimizers(model))
            return opt, SCHEDULERS[scheduler](opt)

        ref_model = _make_model()
        ref_opts = _make_optimizers(ref_model)
        ref_schedulers = [SCHEDULERS[scheduler](ref) for ref in ref_opts.values()]
        model = _make_model()
        opt, sched = make(model)

        for step in range(8):
            if step == 4:
                buffer = io.BytesIO()
                torch.save(
                    [model.state_dict(), opt.state_dict(), sched.state_dict()], buffer
                )
                buffer.seek(0)
                saved = torch.load(buffer, weights_only=True)
                model = _make_model()
                opt, sched = make(model)
                for obj, state_dict in zip((model, opt, sched), saved, strict=True):
                    obj.load_state_dict(state_dict)

            self._backward(model, step)
            opt.step()
            opt.zero_grad()
            sched.step()

            self._backward(ref_model, step)
            for ref in ref_opts.values():
                ref.step()
                ref.zero_grad()
            for ref in ref_schedulers:
                ref.step()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    def test_reduce_lr_on_plateau(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        scheduler = ReduceLROnPlateau(opt, factor=0.5, patience=0)
        scheduler.step(1.0)
        scheduler.step(1.0)
        self.assertEqual(opt["muon"].param_groups[0]["lr"], 0.01)
        self.assertEqual(opt["adamw"].param_groups[0]["lr"], 0.005)

    def test_cycle_momentum_raises(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        with self.assertRaisesRegex(ValueError, "must support momentum or beta1"):
            OneCycleLR(opt, max_lr=0.1, total_steps=10, cycle_momentum=True)

    @parametrize("fused", [False, True])
    def test_grad_scaler(self, fused):
        def make(model):
            opts = _make_optimizers(model, "fused" if fused else "muon_adamw")
            return opts, torch.amp.GradScaler("cpu", init_scale=1024.0)

        model, ref_model = _make_model(), _make_model()
        opts, scaler = make(model)
        opt = OptimizerDict(opts)
        ref_opts, ref_scaler = make(ref_model)

        for step in range(5):
            self._backward(model, step, scaler.scale)
            self._backward(ref_model, step, ref_scaler.scale)
            if step == 1:
                scaler.unscale_(opt)
                for ref in ref_opts.values():
                    ref_scaler.unscale_(ref)
                for m in (model, ref_model):
                    nn.utils.clip_grad_norm_(m.parameters(), 0.1)
            elif step == 3:
                for m in (model, ref_model):
                    for p in m.parameters():
                        p.grad.view(-1)[0] = float("inf")

            before = copy.deepcopy(model.state_dict())
            scaler.step(opt)
            for ref in ref_opts.values():
                ref_scaler.step(ref)
            scaler.update()
            ref_scaler.update()
            opt.zero_grad()
            for ref in ref_opts.values():
                ref.zero_grad()

            if step == 3:
                self._assert_bitwise_equal(model.state_dict(), before)
            self.assertEqual(scaler.get_scale(), 512.0 if step >= 3 else 1024.0)
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    def test_grad_scaler_inf_in_one_optimizer_skips_all(self):
        model = _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        scaler = torch.amp.GradScaler("cpu")
        self._backward(model, 0, scaler.scale)
        opt["adamw"].param_groups[0]["params"][0].grad[0] = float("inf")
        before = copy.deepcopy(model.state_dict())
        scaler.step(opt)
        self._assert_bitwise_equal(model.state_dict(), before)

    @skipIfTorchDynamo("compiles the step itself")
    def test_compiled_step(self):
        model, ref_model = _make_model(), _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        ref_opts = _make_optimizers(ref_model)
        step_fn = torch.compile(opt.step, backend="eager")
        ref_step_fns = [
            torch.compile(ref.step, backend="eager") for ref in ref_opts.values()
        ]
        for step in range(3):
            self._backward(model, step)
            step_fn()
            opt.zero_grad()
            self._backward(ref_model, step)
            for ref, ref_step_fn in zip(ref_opts.values(), ref_step_fns, strict=True):
                ref_step_fn()
                ref.zero_grad()
            self._assert_matches_separate(model, opt, ref_model, ref_opts)

    def test_differentiable(self):
        x = torch.rand(3, requires_grad=True)
        y = torch.rand(3, requires_grad=True)
        p, q = x.clone(), y.clone()
        p.grad, q.grad = x * 2, torch.ones(3)
        opt = OptimizerDict(
            {
                "sgd": SGD([p], lr=0.1, differentiable=True),
                "adam": Adam([q], differentiable=True),
            }
        )
        opt.step()
        (p.sum() + q.sum()).backward()
        self.assertEqual(x.grad, torch.full((3,), 0.8))
        self.assertEqual(y.grad, torch.ones(3))

    def test_closure_runs_once_with_grad_enabled(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        grad_enabled = []

        def closure():
            grad_enabled.append(torch.is_grad_enabled())
            return 1.5

        with torch.no_grad():
            self.assertEqual(opt.step(closure), 1.5)
        self.assertEqual(grad_enabled, [True])

    def test_mapping_access(self):
        optimizers = _make_optimizers(_make_model())
        opt = OptimizerDict(optimizers)
        self.assertIs(opt["muon"], optimizers["muon"])
        self.assertEqual(list(opt), ["muon", "adamw"])
        self.assertEqual(list(opt.keys()), ["muon", "adamw"])
        self.assertEqual(list(opt.values()), list(optimizers.values()))
        self.assertEqual(dict(opt.items()), optimizers)
        self.assertEqual(len(opt), 2)
        self.assertIn("muon", opt)
        self.assertNotIn("sgd", opt)
        with self.assertRaises(KeyError):
            opt["sgd"]

    def test_param_groups_follow_the_optimizers(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        new_param = nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, r"opt\['muon'\]\.add_param_group"):
            opt.add_param_group({"params": [new_param]})
        opt["adamw"].add_param_group({"params": [new_param]})

        def check():
            expected = opt["muon"].param_groups + opt["adamw"].param_groups
            self.assertEqual(len(opt.param_groups), 3)
            for group, expected_group in zip(opt.param_groups, expected, strict=True):
                self.assertIs(group, expected_group)

        check()
        # Optimizer.load_state_dict replaces the param group dicts
        opt.load_state_dict(opt.state_dict())
        check()

        opt.param_groups[2]["lr"] = 0.5
        self.assertEqual(opt["adamw"].param_groups[1]["lr"], 0.5)

    def test_state_is_a_read_only_view(self):
        model = _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        param = opt["adamw"].param_groups[0]["params"][0]
        with self.assertRaises(KeyError):
            opt.state[param]
        self.assertEqual(len(opt["muon"].state), 0)
        self.assertEqual(len(opt["adamw"].state), 0)

        self._backward(model, 0)
        opt.step()
        self.assertEqual(len(opt.state), 4)
        self.assertIs(opt.state[param], opt["adamw"].state[param])
        with self.assertRaises(TypeError):
            opt.state[param] = {}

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

        def rename(old, new):
            def hook(optimizer, state_dict):
                self.assertIs(optimizer, opt)
                calls.append(f"{old}->{new}")
                return {new if k == old else k: v for k, v in state_dict.items()}

            return hook

        opt.register_state_dict_pre_hook(lambda opt: calls.append("save pre"))
        opt.register_state_dict_post_hook(rename("adamw", "aux"))
        opt.register_load_state_dict_pre_hook(rename("aux", "adamw"))
        opt.register_load_state_dict_post_hook(lambda opt: calls.append("load post"))

        state_dict = opt.state_dict()
        self.assertEqual(list(state_dict), ["muon", "aux"])
        opt.load_state_dict(state_dict)
        self.assertEqual(list(state_dict), ["muon", "aux"])
        self.assertEqual(calls, ["save pre", "adamw->aux", "aux->adamw", "load post"])

    def test_step_hooks(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        calls = []

        def record(label):
            return lambda opt, args, kwargs: calls.append(
                f"{label} {type(opt).__name__}"
            )

        opt.register_step_pre_hook(record("pre"))
        opt.register_step_post_hook(record("post"))
        opt["muon"].register_step_pre_hook(record("pre"))
        opt.step()
        self.assertEqual(calls, ["pre OptimizerDict", "pre Muon", "post OptimizerDict"])

        calls.clear()
        handles = [
            register_optimizer_step_pre_hook(record("global pre")),
            register_optimizer_step_post_hook(record("global post")),
        ]
        try:
            opt.step()
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(
            calls,
            [
                "global pre OptimizerDict",
                "pre OptimizerDict",
                "global pre Muon",
                "pre Muon",
                "global post Muon",
                "global pre AdamW",
                "global post AdamW",
                "post OptimizerDict",
                "global post OptimizerDict",
            ],
        )

    @parametrize("method", ["pickle", "deepcopy"])
    def test_copy(self, method):
        model = _make_model()
        opt = OptimizerDict(_make_optimizers(model))
        self._backward(model, 0)
        opt.step()
        opt.zero_grad()

        if method == "pickle":
            new_model, new_opt = pickle.loads(pickle.dumps((model, opt)))
        else:
            new_model, new_opt = copy.deepcopy((model, opt))
        self.assertIsNot(new_opt["muon"], opt["muon"])
        for step in range(1, 3):
            self._backward(model, step)
            opt.step()
            opt.zero_grad()
            self._backward(new_model, step)
            new_opt.step()
            new_opt.zero_grad()
            self._assert_matches_separate(new_model, new_opt, model, opt)

    def test_repr(self):
        opt = OptimizerDict(_make_optimizers(_make_model()))
        self.assertEqual(
            repr(opt),
            f"OptimizerDict({{'muon': {opt['muon']!r}, 'adamw': {opt['adamw']!r}}})",
        )

    def test_constructor_errors(self):
        p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
        with self.assertRaisesRegex(ValueError, "empty"):
            OptimizerDict({})
        with self.assertRaisesRegex(TypeError, "'a' is a "):
            OptimizerDict({"a": [p]})
        with self.assertRaisesRegex(ValueError, "does not support LBFGS"):
            OptimizerDict({"a": LBFGS([p])})
        with self.assertRaisesRegex(ValueError, "parameters of 'b' also appear"):
            OptimizerDict({"a": SGD([p]), "b": Adam([q, p])})


instantiate_parametrized_tests(TestOptimizerDict)


if __name__ == "__main__":
    run_tests()
