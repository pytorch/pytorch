from copy import deepcopy

from benchmark_normsub import quantize
from model import ModelArgs, RMSNorm, Transformer
from normsub import apply_normsub, NormSubConfig

import torch
from torch import nn
from torch.nn import functional as F
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase


def tiny_model(device):
    config = ModelArgs(
        block_size=16,
        vocab_size=32,
        n_layer=2,
        dim=32,
        n_head=4,
        n_local_heads=2,
        intermediate_size=64,
    )
    return Transformer(config).eval().to(device)


class TestNormSub(TestCase):
    def test_recompute_preserves_int8_input_gradient(self, device):
        linear = quantize(tiny_model(device)).output
        x = torch.randn(2, 3, linear.in_features, device=device, requires_grad=True)
        expected = F.linear(x, linear.weight.float()) * linear.scales
        grad = torch.randn_like(expected)
        (expected_grad,) = torch.autograd.grad(expected, x, grad)
        saved = []

        def pack(tensor):
            saved.append((tensor.dtype, tensor.numel()))
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            actual = linear(x)
        self.assertNotIn((x.dtype, linear.weight.numel()), saved)
        (actual_grad,) = torch.autograd.grad(actual, x, grad)
        self.assertEqual(actual, expected)
        self.assertEqual(actual_grad, expected_grad)

    @parametrize("mode", ["pre", "post", "full"])
    def test_int8_recovery(self, device, mode):
        teacher = tiny_model(device)
        student = quantize(teacher)
        teacher_state = deepcopy(teacher.state_dict())
        initial = deepcopy(student.state_dict())
        batches = [torch.randint(32, (2, 7), device=device) for _ in range(4)]
        transferred = []

        def fresh_ptq(fp):
            self.assertIsNot(fp, teacher)
            for name, value in fp.state_dict().items():
                if name.endswith("norm.weight"):
                    self.assertNotEqual(value, teacher_state[name], rtol=0, atol=0)
                else:
                    self.assertEqual(value, teacher_state[name], rtol=0, atol=0)
            transferred.append(fp.norm.weight.detach().clone())
            return quantize(fp)

        result = apply_normsub(
            student,
            teacher,
            iter(batches),
            NormSubConfig(mode=mode, steps=2),
            quantize=fresh_ptq,
            norm_types=(RMSNorm,),
        )
        self.assertEqual(teacher.state_dict(), teacher_state, rtol=0, atol=0)
        self.assertEqual(len(transferred), int(mode != "post"))
        if mode == "post":
            self.assertIs(result, student)
        else:
            self.assertIsNot(result, student)
            self.assertEqual(student.state_dict(), initial, rtol=0, atol=0)
            self.assertEqual(
                torch.equal(result.norm.weight, transferred[0]), mode == "pre"
            )

        self.assertEqual(result.output.weight.dtype, torch.int8)
        for name, value in result.state_dict().items():
            if name.endswith("norm.weight"):
                self.assertNotEqual(value, initial[name], rtol=0, atol=0)
            else:
                self.assertEqual(value, initial[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in result.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

        restored = quantize(teacher)
        restored.load_state_dict(result.state_dict())
        self.assertEqual(restored(batches[0]), result(batches[0]), rtol=0, atol=0)

    @parametrize("norm", [nn.RMSNorm, nn.LayerNorm])
    def test_matches_manual_update(self, device, norm):
        teacher = nn.Sequential(nn.Embedding(16, 8), norm(8), nn.Linear(8, 16))
        teacher = teacher.to(device).eval()
        student = deepcopy(teacher).requires_grad_(False)
        student[2].weight.mul_(0.25)
        expected = deepcopy(student)
        ids = torch.randint(16, (2, 5), device=device)
        weight = expected[1].weight.requires_grad_()
        opt = torch.optim.AdamW([weight], lr=1e-3, weight_decay=0.0)
        for tokens in [ids, ids.flip(1)]:
            logits = expected(tokens)[:, :-1].reshape(-1, 16)
            with torch.no_grad():
                target = teacher(tokens)[:, :-1].reshape(-1, 16)
            opt.zero_grad()
            ce = F.cross_entropy(logits, tokens[:, 1:].reshape(-1))
            kl = F.kl_div(
                logits.log_softmax(-1), target.softmax(-1), reduction="batchmean"
            )
            (ce + kl).backward()
            nn.utils.clip_grad_norm_([weight], 1.0)
            opt.step()
        apply_normsub(
            student, teacher, [ids, ids.flip(1)], NormSubConfig(steps=2, lr=1e-3)
        )
        self.assertEqual(student.state_dict(), expected.state_dict())
        self.assertFalse(any(p.requires_grad for p in student.parameters()))

    def test_full_uses_fresh_optimizer_and_next_batches(self, device):
        teacher = tiny_model(device).requires_grad_(False)
        batches = [torch.randint(32, (1, 9), device=device) for _ in range(4)]
        kwargs = {"quantize": quantize, "norm_types": (RMSNorm,)}
        full = apply_normsub(
            quantize(teacher), teacher, batches, NormSubConfig("full", 2), **kwargs
        )
        pre = apply_normsub(
            quantize(teacher), teacher, batches[:2], NormSubConfig("pre", 2), **kwargs
        )
        post = apply_normsub(
            pre, teacher, batches[2:], NormSubConfig("post", 2), **kwargs
        )
        self.assertEqual(full.state_dict(), post.state_dict())

    def test_bfloat16_accumulates_small_updates(self, device):
        teacher = tiny_model(device).bfloat16()
        student = quantize(teacher)
        before = student.norm.weight.detach().clone()
        tokens = torch.randint(32, (1, 7), device=device)
        apply_normsub(
            student,
            teacher,
            [tokens] * 12,
            NormSubConfig(steps=12),
            norm_types=(RMSNorm,),
        )
        self.assertEqual(student.norm.weight.dtype, torch.bfloat16)
        self.assertNotEqual(student.norm.weight, before, rtol=0, atol=0)

    @torch.no_grad()
    def test_unchanged_cached_decode(self, device):
        model = quantize(tiny_model(device).to(dtype=torch.bfloat16))
        tokens = torch.randint(32, (1, 7), device=device)
        expected = model(tokens)
        with torch.device(device):
            model.setup_caches(max_batch_size=1, max_seq_length=8)
        prefix = model(tokens[:, :-1], torch.arange(6, device=device))
        state = deepcopy(model.state_dict())
        model(tokens.flip(1))
        self.assertEqual(model.state_dict(), state)
        last = model(tokens[:, -1:], torch.tensor([6], device=device))
        self.assertEqual(
            torch.cat([prefix, last], dim=1), expected, atol=0.03, rtol=0.03
        )

    def test_failed_fit_is_atomic(self, device):
        teacher = tiny_model(device)
        student = quantize(teacher)
        before = deepcopy(student.state_dict())
        tokens = torch.randint(32, (1, 6), device=device)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            apply_normsub(
                student,
                teacher,
                [tokens],
                NormSubConfig(steps=2),
                norm_types=(RMSNorm,),
            )
        self.assertEqual(student.state_dict(), before)

    def test_rejects_shared_norm(self, device):
        teacher = tiny_model(device)
        student = quantize(teacher)
        student.norm.weight = teacher.norm.weight
        before = deepcopy(teacher.state_dict())
        with self.assertRaisesRegex(ValueError, "Shared storage"):
            apply_normsub(
                student,
                teacher,
                [torch.randint(32, (1, 6), device=device)],
                NormSubConfig(steps=1),
                norm_types=(RMSNorm,),
            )
        self.assertEqual(teacher.state_dict(), before)

    def test_rejects_invalid_inputs(self, device):
        teacher = tiny_model(device)
        student = quantize(teacher)
        batch = torch.randint(32, (1, 7), device=device)
        one_step = NormSubConfig(steps=1)
        with self.assertRaisesRegex(ValueError, "quantize callback"):
            apply_normsub(student, teacher, [batch], NormSubConfig("pre", 1))
        with self.assertRaisesRegex(ValueError, "No normalization weights"):
            apply_normsub(student, teacher, [batch], one_step)
        with self.assertRaisesRegex(ValueError, "sequence >= 2"):
            apply_normsub(
                student, teacher, [batch[:, :1]], one_step, norm_types=(RMSNorm,)
            )
        with self.assertRaisesRegex(ValueError, "eval"):
            apply_normsub(student.train(), teacher, [batch], one_step)


instantiate_device_type_tests(TestNormSub, globals(), only_for=("cpu", "cuda"))

if __name__ == "__main__":
    run_tests()
