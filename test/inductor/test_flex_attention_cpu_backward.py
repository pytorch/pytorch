# Owner(s): ["module: inductor"]

import math

import torch
from torch._inductor.test_case import TestCase
from torch.nn.attention.flex_attention import (
    AuxRequest,
    create_block_mask,
    flex_attention,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)


@instantiate_parametrized_tests
class TestFlexAttentionCPUBackward(TestCase):
    hw_classification = HardwareClassification.CPU

    @parametrize("backend", ["eager", "aot_eager", "inductor"])
    @parametrize(
        "case",
        ["dense", "causal", "gqa", "broadcast", "strided", "masked_row", "bias", "lse"],
    )
    def test_backward(self, backend, case):
        torch.manual_seed(1234)
        batch, heads, length, width = 2, 4, 32, 16
        kv_batch = 1 if case == "broadcast" else batch
        kv_heads = 2 if case == "gqa" else heads
        inputs = [
            torch.randn(batch, heads, length, width),
            torch.randn(kv_batch, kv_heads, length, width),
            torch.randn(kv_batch, kv_heads, length, width),
        ]
        if case == "strided":
            inputs = [
                x.transpose(-1, -2).contiguous().transpose(-1, -2) for x in inputs
            ]
        inputs = [x.requires_grad_() for x in inputs]
        reference = [x.detach().clone().requires_grad_() for x in inputs]
        bias = torch.randn(heads, requires_grad=True)
        ref_bias = bias.detach().clone().requires_grad_()

        def score_mod(score, b, h, q, k):
            return score + bias[h]

        def mask_mod(b, h, q, k):
            allowed = q >= k
            if case == "masked_row":
                allowed = allowed & (q != 0)
            return allowed

        masked = case in ("causal", "masked_row", "broadcast")
        block_mask = (
            create_block_mask(mask_mod, batch, heads, length, length, device="cpu")
            if masked
            else None
        )
        return_aux = AuxRequest(lse=True) if case == "lse" else None
        fn = (
            flex_attention
            if backend == "eager"
            else torch.compile(flex_attention, backend=backend, fullgraph=True)
        )
        result = fn(
            *inputs,
            score_mod=score_mod if case == "bias" else None,
            block_mask=block_mask,
            enable_gqa=case == "gqa",
            return_aux=return_aux,
        )
        out, aux = result if return_aux else (result, None)
        q, k, v = reference
        if case == "gqa":
            k, v = (x.repeat_interleave(heads // kv_heads, dim=1) for x in (k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(width)
        if case == "bias":
            scores = scores + ref_bias[None, :, None, None]
        if masked:
            positions = torch.arange(length)
            allowed = positions[:, None] >= positions[None, :]
            if case == "masked_row":
                allowed = allowed & (positions[:, None] != 0)
            scores = scores.masked_fill(~allowed, -float("inf"))
        # Avoid undefined softmax derivatives on completely masked rows.
        empty_rows = scores.isneginf().all(-1, keepdim=True)
        probabilities = scores.masked_fill(empty_rows, 0).softmax(-1)
        probabilities = probabilities.masked_fill(empty_rows, 0)
        expected = probabilities @ v
        grad_out = torch.randn_like(out)
        loss = (out * grad_out).sum()
        expected_loss = (expected * grad_out).sum()
        if aux is not None:
            expected_lse = scores.logsumexp(-1)
            self.assertEqual(aux.lse, expected_lse)
            grad_lse = torch.randn_like(aux.lse)
            loss = loss + (aux.lse * grad_lse).sum()
            expected_loss = expected_loss + (expected_lse * grad_lse).sum()
        loss.backward()
        expected_loss.backward()
        self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
        for actual, target in zip(inputs, reference):
            self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)
        if case == "bias":
            self.assertEqual(bias.grad, ref_bias.grad, atol=2e-5, rtol=2e-4)

    @parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
    def test_dtypes(self, dtype):
        torch.manual_seed(42)
        inputs = [
            torch.randn(1, 2, 32, 16, dtype=dtype, requires_grad=True) for _ in range(3)
        ]
        reference = [x.detach().double().requires_grad_() for x in inputs]
        out = torch.compile(flex_attention, fullgraph=True)(*inputs)
        expected = torch.nn.functional.scaled_dot_product_attention(*reference)
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad.double())
        tolerance = (
            3e-2
            if dtype == torch.bfloat16
            else 3e-3
            if dtype == torch.float16
            else 1e-10
        )
        for actual, target in zip(
            [out, *[x.grad for x in inputs]], [expected, *[x.grad for x in reference]]
        ):
            self.assertEqual(actual.double(), target, atol=tolerance, rtol=tolerance)

    @parametrize("masked_row", [False, True])
    def test_lse_only_backward(self, masked_row):
        inputs = [torch.randn(1, 1, 32, 16, requires_grad=True) for _ in range(3)]
        reference = [x.detach().clone().requires_grad_() for x in inputs]

        def mask_mod(b, h, q, k):
            return (q >= k) & ((q != 0) if masked_row else True)

        block_mask = create_block_mask(mask_mod, 1, 1, 32, 32, device="cpu")
        out, aux = torch.compile(flex_attention, fullgraph=True)(
            *inputs,
            block_mask=block_mask,
            return_aux=AuxRequest(lse=True),
        )
        q, k, v = reference
        scores = q @ k.transpose(-2, -1) / 4
        pos = torch.arange(32)
        allowed = pos[:, None] >= pos[None, :]
        if masked_row:
            allowed = allowed & (pos[:, None] != 0)
        scores = scores.masked_fill(~allowed, -float("inf"))
        empty = scores.isneginf().all(-1)
        lse = scores.masked_fill(empty.unsqueeze(-1), 0).logsumexp(-1)
        lse = lse.masked_fill(empty, -float("inf"))
        self.assertEqual(aux.lse, lse)
        aux.lse.sum().backward()
        lse.sum().backward()
        for actual, target in zip(inputs[:2], reference[:2]):
            self.assertEqual(actual.grad, target.grad)
        # AOTAutograd materializes the unused output's value gradient as zero.
        self.assertIsNone(reference[2].grad)
        self.assertEqual(inputs[2].grad, torch.zeros_like(inputs[2]))

    def test_only_captured_bias_requires_grad(self):
        q, k, v = [torch.randn(1, 2, 32, 16) for _ in range(3)]
        bias = torch.randn(32, requires_grad=True)
        reference = bias.detach().clone().requires_grad_()

        def score_mod(score, b, h, q, k):
            return score + bias[k]

        out = torch.compile(flex_attention, fullgraph=True)(
            q, k, v, score_mod=score_mod
        )
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=reference
        )
        out.sum().backward()
        expected.sum().backward()
        self.assertEqual(out, expected)
        self.assertEqual(bias.grad, reference.grad)

    @parametrize("modifier", ["sin", "frozen_bias", "constant", "offset_bias"])
    def test_tiled_score_mod(self, modifier):
        torch.manual_seed(42)
        q = (
            torch.randn(2, 4, 37, 16)
            .transpose(-1, -2)
            .contiguous()
            .transpose(-1, -2)
            .requires_grad_()
        )
        k = torch.randn(1, 2, 73, 16, requires_grad=True)
        v = torch.randn(1, 2, 73, 24, requires_grad=True)
        reference = [x.detach().clone().requires_grad_() for x in (q, k, v)]
        bias = (
            torch.randn(160)[7:153:2] if modifier == "offset_bias" else torch.randn(73)
        )

        def score_mod(score, b, h, q, k):
            if modifier == "sin":
                return score.sin()
            if modifier == "constant":
                return score * 0 + 1
            return score + bias[k]

        def mask_mod(b, h, q, k):
            return q >= k

        block = create_block_mask(mask_mod, 2, 4, 37, 73, device="cpu")
        out = torch.compile(flex_attention, fullgraph=True)(
            q, k, v, score_mod=score_mod, block_mask=block, enable_gqa=True
        )
        qr, kr, vr = reference
        scores = qr @ kr.repeat_interleave(2, 1).transpose(-1, -2) / 4
        if modifier == "sin":
            scores = scores.sin()
        elif modifier == "constant":
            scores = torch.ones_like(scores) + scores * 0
        else:
            scores = scores + bias
        allowed = torch.arange(37)[:, None] >= torch.arange(73)[None, :]
        expected = scores.masked_fill(~allowed, -float("inf")).softmax(
            -1
        ) @ vr.repeat_interleave(2, 1)
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad)
        self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
        for actual, target in zip((q, k, v), reference):
            self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)

    def test_explicit_sparse_metadata(self):
        from torch.nn.attention.flex_attention import BlockMask, noop_mask

        inputs = [
            torch.randn(1, 1, length, 16, requires_grad=True)
            for length in (256, 384, 384)
        ]
        reference = [x.detach().clone().requires_grad_() for x in inputs]
        block = BlockMask.from_kv_blocks(
            torch.tensor([[[1, 1]]], dtype=torch.int32),
            torch.tensor([[[[0, 0, 0], [2, 0, 0]]]], dtype=torch.int32),
            BLOCK_SIZE=128,
            mask_mod=noop_mask,
        )
        out = torch.compile(flex_attention, fullgraph=True)(*inputs, block_mask=block)
        allowed = torch.zeros(256, 384, dtype=torch.bool)
        allowed[:128, :128] = True
        allowed[128:, 256:] = True
        expected = torch.nn.functional.scaled_dot_product_attention(
            *reference, attn_mask=allowed
        )
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad)
        self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
        for actual, target in zip(inputs, reference):
            self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)

    def test_native_kernel_codegen(self):
        from torch._inductor.utils import run_and_get_code

        inputs = [torch.randn(1, 2, 33, 16, requires_grad=True) for _ in range(3)]
        out, forward_code = run_and_get_code(
            torch.compile(flex_attention, fullgraph=True), *inputs
        )
        _, backward_code = run_and_get_code(lambda: out.sum().backward())
        self.assertIn("Pack the key tile across columns", "".join(forward_code))
        self.assertIn("cpublas::brgemm(", "".join(forward_code))
        self.assertIn("dQ and dK/dV have separate owners", "".join(backward_code))

    def test_no_quadratic_tensor_allocation(self):
        length = 1024
        inputs = [torch.randn(1, 2, length, 32, requires_grad=True) for _ in range(3)]
        fn = torch.compile(flex_attention, fullgraph=True)
        fn(*inputs).sum().backward()
        for x in inputs:
            x.grad = None
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
        ) as prof:
            fn(*inputs).sum().backward()
        largest = max(event.cpu_memory_usage for event in prof.events())
        dense_scores_bytes = 2 * length * length * 4
        self.assertLess(largest, dense_scores_bytes // 2)

    def test_shared_qkv_storage(self):
        source = torch.randn(2, 2, 67, 48, requires_grad=True)
        reference = source.detach().clone().requires_grad_()

        def attention(qkv):
            return flex_attention(*qkv.chunk(3, dim=-1))

        out = torch.compile(attention, fullgraph=True)(source)
        expected = torch.nn.functional.scaled_dot_product_attention(
            *reference.chunk(3, dim=-1)
        )
        out.sum().backward()
        expected.sum().backward()
        self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
        self.assertEqual(source.grad, reference.grad, atol=2e-5, rtol=2e-4)

    def test_dynamic_sequence_lengths(self):
        fn = torch.compile(flex_attention, fullgraph=True, dynamic=True)
        for length in (33, 67):
            inputs = [
                torch.randn(1, 2, length, 16, requires_grad=True) for _ in range(3)
            ]
            reference = [x.detach().clone().requires_grad_() for x in inputs]
            out = fn(*inputs)
            expected = torch.nn.functional.scaled_dot_product_attention(*reference)
            out.sum().backward()
            expected.sum().backward()
            self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
            for actual, target in zip(inputs, reference):
                self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_long_causal_reference(self, dtype):
        torch.manual_seed(123)
        inputs = [
            torch.randn(1, 2, 257, 32, dtype=dtype, requires_grad=True)
            for _ in range(3)
        ]
        reference = [x.detach().float().requires_grad_() for x in inputs]

        def causal(b, h, q, k):
            return q >= k

        block = create_block_mask(causal, 1, 2, 257, 257, device="cpu")
        out = torch.compile(flex_attention, fullgraph=True)(*inputs, block_mask=block)
        expected = torch.nn.functional.scaled_dot_product_attention(
            *reference, is_causal=True
        )
        grad = torch.randn_like(out)
        out.backward(grad)
        expected.backward(grad.float())
        tolerance = 3e-2 if dtype == torch.bfloat16 else 2e-5
        for actual, target in zip(
            [out, *[x.grad for x in inputs]], [expected, *[x.grad for x in reference]]
        ):
            self.assertEqual(
                actual.float(),
                target,
                atol=tolerance,
                rtol=3e-2 if dtype == torch.bfloat16 else 2e-4,
            )

    def test_thread_counts_with_gqa_and_broadcast(self):
        previous = torch.get_num_threads()
        torch.manual_seed(314)
        originals = [
            torch.randn(2, 4, 129, 32),
            torch.randn(1, 2, 129, 32),
            torch.randn(1, 2, 129, 32),
        ]

        def causal(b, h, q, k):
            return q >= k

        block = create_block_mask(causal, 2, 4, 129, 129, device="cpu")
        try:
            for threads in (1, 4):
                torch.set_num_threads(threads)
                inputs = [x.detach().clone().requires_grad_() for x in originals]
                reference = [x.detach().clone().requires_grad_() for x in originals]
                out = torch.compile(flex_attention, fullgraph=True)(
                    *inputs, block_mask=block, enable_gqa=True
                )
                qr, kr, vr = reference
                kr, vr = [
                    x.repeat_interleave(2, 1).expand(2, 4, 129, 32) for x in (kr, vr)
                ]
                expected = torch.nn.functional.scaled_dot_product_attention(
                    qr, kr, vr, is_causal=True
                )
                out.sum().backward()
                expected.sum().backward()
                self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
                for actual, target in zip(inputs, reference):
                    self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)
        finally:
            torch.set_num_threads(previous)

    def test_capture_view_created_inside_graph(self):
        inputs = [
            torch.randn(1, 2, length, 16, requires_grad=True) for length in (67, 73, 73)
        ]
        reference = [x.detach().clone().requires_grad_() for x in inputs]
        bias_source = torch.randn(160)

        def attention(q, k, v, source):
            bias = source[7:153:2]

            def score_mod(score, b, h, q, k):
                return score + bias[k]

            return flex_attention(q, k, v, score_mod=score_mod)

        out = torch.compile(attention, fullgraph=True)(*inputs, bias_source)
        expected = torch.nn.functional.scaled_dot_product_attention(
            *reference, attn_mask=bias_source[7:153:2].unsqueeze(0)
        )
        out.sum().backward()
        expected.sum().backward()
        self.assertEqual(out, expected, atol=2e-5, rtol=2e-4)
        for actual, target in zip(inputs, reference):
            self.assertEqual(actual.grad, target.grad, atol=2e-5, rtol=2e-4)


if __name__ == "__main__":
    run_tests()
