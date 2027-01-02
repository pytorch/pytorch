from copy import deepcopy
from importlib.util import find_spec
from io import BytesIO
from unittest import mock, skipUnless

from benchmark_normsub import quantize, torchao_config
from model import ModelArgs, RMSNorm, Transformer
from normsub import apply_normsub, calibrate_, NormSubConfig
from normsub.ao import _Int4CalibrationLinear

import torch
from torch import nn
from torch.nn import functional as F
from torch.testing._internal.common_cuda import tf32_off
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

    def test_compile_without_caches(self, device):
        model = tiny_model(device)
        tokens = torch.randint(32, (2, 7), device=device)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        self.assertEqual(compiled(tokens), model(tokens))

    def test_script_int8_inference(self, device):
        layer = quantize(tiny_model(device)).output
        x = torch.randn(2, layer.in_features, device=device)
        self.assertEqual(torch.jit.script(layer)(x), layer(x))

    @parametrize("precision", [torch.bfloat16, torch.float32])
    @torch.no_grad()
    @tf32_off()
    def test_unchanged_cached_decode(self, device, precision):
        model = quantize(tiny_model(device).to(dtype=precision))
        control = deepcopy(model)
        tokens = torch.randint(32, (1, 7), device=device)
        expected = model(tokens)
        with torch.device(device):
            model.setup_caches(max_batch_size=1, max_seq_length=8)
            control.setup_caches(max_batch_size=1, max_seq_length=8)
        positions = torch.arange(7, device=device)
        control(tokens[:, :-1], positions[:-1])
        reference = control(tokens[:, -1:], positions[-1:])
        prefix = model(tokens[:, :-1], positions[:-1])
        state = deepcopy(model.state_dict())
        model(tokens.flip(1))
        self.assertEqual(model.state_dict(), state, atol=0, rtol=0)
        last = model(tokens[:, -1:], positions[-1:])
        self.assertEqual(last, reference, atol=0, rtol=0)
        # Scoring a sequence and decoding one token use different GEMM shapes.
        tol = 0.03 if precision == torch.bfloat16 else 1e-5
        self.assertEqual(torch.cat([prefix, last], dim=1), expected, atol=tol, rtol=tol)

    def test_reject_initialized_cache(self, device):
        teacher = tiny_model(device)
        student = quantize(teacher)
        with torch.device(device):
            student.setup_caches(1, 16)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            apply_normsub(student, teacher, [], norm_types=(RMSNorm,))
        with torch.device(device):
            teacher.setup_caches(1, 16)
        with self.assertRaisesRegex(ValueError, "KV cache"):
            quantize(teacher)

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


@skipUnless(find_spec("torchao") is not None, "TorchAO is optional")
class TestTorchAONormSub(TestCase):
    def backend(self, bits, device, group_size=None):
        if bits == 3:
            from torchao import quantization

            if not hasattr(quantization, "IntxWeightOnlyConfig"):
                self.skipTest("TorchAO does not expose IntxWeightOnlyConfig")
        if bits == 4 and device.startswith("cuda"):
            if torch.cuda.get_device_capability(device)[0] < 8:
                self.skipTest("INT4 tile packing requires SM80 or newer")
        if bits == 4 and device == "cpu":
            from torchao import dtypes
            from torchao.quantization import Int4WeightOnlyConfig

            if not hasattr(dtypes, "Int4CPULayout") or not hasattr(
                Int4WeightOnlyConfig, "layout"
            ):
                self.skipTest("No TorchAO INT4 CPU layout")
        return torchao_config(bits, torch.device(device).type, group_size)

    @parametrize("bits", [3, 4, 8])
    @parametrize("mode", ["pre", "post", "full"])
    def test_pack_and_reload(self, device, bits, mode):
        from torchao.quantization import quantize_

        backend = self.backend(bits, device)
        cfg = NormSubConfig(
            mode=mode, pre_steps=2, post_steps=3, lr=0.01, quant_config=backend
        )
        model = tiny_model(device).bfloat16()
        teacher = tiny_model(device).bfloat16()
        expected = deepcopy(model)
        quantize_(expected, backend)
        old_teacher = deepcopy(teacher.state_dict())
        rows = torch.randint(32, (6, 8), device=device).split(1)
        batches = iter(rows)
        with mock.patch("torchao.quantization.quantize_", wraps=quantize_) as ptq:
            out = calibrate_(
                model, cfg, batches, teacher=teacher, norm_types=(RMSNorm,)
            )
            self.assertEqual(ptq.call_count, 1 if mode == "post" else 2)
        self.assertIs(out, model)
        self.assertIs(next(batches), rows[{"pre": 2, "post": 3, "full": 5}[mode]])
        self.assertEqual(teacher.state_dict(), old_teacher, rtol=0, atol=0)
        self.assertNotEqual(out.norm.weight, expected.norm.weight, rtol=0, atol=0)
        for name, layer in expected.named_modules():
            if isinstance(layer, nn.Linear):
                packed = out.get_submodule(name)
                self.assertIs(type(packed), nn.Linear)
                self.assertIs(type(packed.weight), type(layer.weight))
                self.assertIsNot(type(packed.weight), nn.Parameter)
                self.assertFalse(packed.weight.requires_grad)
                if bits == 3:
                    self.assertEqual(packed.weight.block_size, (1, 32))
                    codes = packed.weight.qdata
                    self.assertEqual(codes.dtype, torch.int8)
                    self.assertGreaterEqual(codes.min().item(), -4)
                    self.assertLessEqual(codes.max().item(), 3)
                probe = torch.randn(
                    4, layer.in_features, dtype=torch.bfloat16, device=device
                )
                self.assertEqual(packed(probe), layer(probe), rtol=0, atol=0)

        buf = BytesIO()
        torch.save(out.state_dict(), buf)
        buf.seek(0)
        restored = tiny_model(device).requires_grad_(False)
        restored.load_state_dict(
            torch.load(buf, weights_only=True), strict=True, assign=True
        )
        with torch.no_grad():
            self.assertEqual(restored(rows[-1]), out(rows[-1]), rtol=0, atol=0)

    @parametrize("bits", list(range(2, 9)))
    def test_intx_widths(self, device, bits):
        from torchao import quantization

        if not hasattr(quantization, "IntxWeightOnlyConfig"):
            self.skipTest("TorchAO does not expose IntxWeightOnlyConfig")
        teacher = tiny_model(device).requires_grad_(False)
        model = deepcopy(teacher)
        backend = torchao_config(bits, torch.device(device).type, 16, intx=True)
        cfg = NormSubConfig(mode="full", steps=1, quant_config=backend)
        rows = torch.randint(32, (2, 8), device=device).split(1)
        calibrate_(model, cfg, rows, teacher=teacher, norm_types=(RMSNorm,))
        weight = model.output.weight
        self.assertEqual(weight.block_size, (1, 16))
        self.assertEqual(weight.target_dtype, getattr(torch, f"int{bits}"))
        self.assertEqual(weight.qdata.dtype, torch.int8)
        limit = 1 << (bits - 1)
        self.assertGreaterEqual(weight.qdata.min().item(), -limit)
        self.assertLess(weight.qdata.max().item(), limit)
        self.assertNotEqual(model.norm.weight, teacher.norm.weight, rtol=0, atol=0)

    def test_intx_post_and_shared_scale(self, device):
        from torchao.quantization import quantize_

        backend = self.backend(3, device)
        teacher = tiny_model(device).requires_grad_(False)
        student = deepcopy(teacher)
        quantize_(student, backend)
        tokens = torch.randint(32, (1, 8), device=device)
        cfg = NormSubConfig(steps=1)
        weight = student.output.weight
        codes = weight.qdata.clone()
        apply_normsub(student, teacher, [tokens], cfg, norm_types=(RMSNorm,))
        self.assertNotEqual(student.norm.weight, teacher.norm.weight)
        self.assertEqual(weight.qdata, codes)
        # A view into the wrapper's scale must not be reachable by calibration.
        student.norm.weight = nn.Parameter(weight.scale.view(-1), requires_grad=False)
        before = deepcopy(student.layers[0].attention_norm.weight)
        with self.assertRaisesRegex(ValueError, "Shared storage"):
            apply_normsub(student, teacher, [tokens], cfg, norm_types=(RMSNorm,))
        self.assertEqual(
            student.layers[0].attention_norm.weight, before, rtol=0, atol=0
        )

    def test_intx_group_size(self, device):
        model = tiny_model(device)
        cfg = NormSubConfig(
            steps=1, quant_config=self.backend(3, device, group_size=64)
        )
        with self.assertRaisesRegex(ValueError, "divisible by 64"):
            calibrate_(model, cfg, [], teacher=deepcopy(model), norm_types=(RMSNorm,))

    def test_reject_prefilled_student(self, device):
        teacher = tiny_model(device).requires_grad_(False)
        student = deepcopy(teacher)
        with torch.device(device):
            student.setup_caches(1, 16)
        ids = torch.randint(32, (1, 7), device=device)
        student(ids, torch.arange(7, device=device))
        before = deepcopy(student.state_dict())
        cfg = NormSubConfig(steps=1, quant_config=self.backend(8, device))
        with self.assertRaisesRegex(ValueError, "KV cache"):
            calibrate_(student, cfg, [ids], teacher=teacher, norm_types=(RMSNorm,))
        self.assertEqual(student.state_dict(), before, rtol=0, atol=0)

    def test_shared_teacher_linear(self, device):
        teacher = tiny_model(device)
        student = deepcopy(teacher)
        student.output = teacher.output
        cfg = NormSubConfig(steps=1, quant_config=self.backend(8, device))
        with self.assertRaisesRegex(ValueError, "Shared linear"):
            calibrate_(student, cfg, [], teacher=teacher, norm_types=(RMSNorm,))

    def test_int4_input_gradient(self, device):
        from torchao.quantization import quantize_

        layer = nn.Linear(32, 32, device=device, dtype=torch.bfloat16)
        quantize_(layer, self.backend(4, device))
        proxy = _Int4CalibrationLinear(layer)
        self.assertEqual(proxy.in_features, layer.in_features)
        self.assertEqual(proxy.out_features, layer.out_features)
        x = torch.randn(
            2, 6, 32, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        grad = torch.randn_like(x)
        self.assertEqual(proxy(x), layer(x), rtol=0, atol=0)
        (dx,) = torch.autograd.grad(proxy(x), x, grad)
        weight = F.linear(torch.eye(32, device=device, dtype=x.dtype), layer.weight).T
        self.assertEqual(dx, grad @ weight)

    def test_groupwise_int8_under_no_grad(self, device):
        teacher = tiny_model(device).requires_grad_(False)
        model = deepcopy(teacher)
        tokens = torch.randint(32, (1, 7), device=device)
        backend = self.backend(8, device, group_size=16)
        cfg = NormSubConfig(mode="full", steps=1, quant_config=backend)
        with (
            torch.inference_mode(),
            self.assertRaisesRegex(RuntimeError, "inference_mode"),
        ):
            calibrate_(
                model, cfg, [tokens, tokens], teacher=teacher, norm_types=(RMSNorm,)
            )
        with torch.no_grad():
            calibrate_(
                model, cfg, [tokens, tokens], teacher=teacher, norm_types=(RMSNorm,)
            )
            self.assertFalse(torch.is_grad_enabled())
        self.assertEqual(tuple(model.output.weight.block_size), (1, 16))
        self.assertNotEqual(model.norm.weight, teacher.norm.weight, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_reject_overlapping_scale_before_commit(self, device):
        teacher = tiny_model(device).requires_grad_(False)
        model = deepcopy(teacher)
        value = torch.ones(1, device=device).expand_as(model.norm.weight)
        model.norm.weight = nn.Parameter(value, requires_grad=False)
        start = deepcopy(model.state_dict())
        cfg = NormSubConfig(steps=1, quant_config=self.backend(8, device))
        tokens = torch.randint(32, (1, 7), device=device)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            calibrate_(model, cfg, [tokens], teacher=teacher, norm_types=(RMSNorm,))
        self.assertEqual(model.state_dict(), start, rtol=0, atol=0)

    def test_rollback_and_selection(self, device):
        model = tiny_model(device)
        teacher = deepcopy(model)
        start = deepcopy(model.state_dict())
        backend = self.backend(8, device)
        cfg = NormSubConfig(mode="full", steps=1, quant_config=backend)
        batch = torch.randint(32, (1, 8), device=device)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            calibrate_(model, cfg, [batch], teacher=teacher, norm_types=(RMSNorm,))
        self.assertEqual(model.state_dict(), start, rtol=0, atol=0)
        with (
            self.assertRaisesRegex(RuntimeError, "did not pack"),
            mock.patch("torchao.quantization.quantize_"),
        ):
            calibrate_(model, cfg, [batch], teacher=teacher, norm_types=(RMSNorm,))
        model.output.weight = model.tok_embeddings.weight
        with self.assertRaisesRegex(ValueError, "Shared weight"):
            calibrate_(model, cfg, [batch], teacher=teacher, norm_types=(RMSNorm,))
        calibrate_(
            model,
            cfg,
            [batch, batch],
            teacher=teacher,
            norm_types=(RMSNorm,),
            filter_fn=lambda mod, name: name != "output",
        )
        self.assertIs(model.output.weight, model.tok_embeddings.weight)


instantiate_device_type_tests(TestNormSub, globals(), only_for=("cpu", "cuda"))
instantiate_device_type_tests(TestTorchAONormSub, globals(), only_for=("cpu", "cuda"))

if __name__ == "__main__":
    run_tests()
