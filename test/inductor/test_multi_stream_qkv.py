# Owner(s): ["module: inductor"]
"""Regression tests for the joint three-stream QKV training rewrite."""

import copy
from unittest.mock import patch

import torch

from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes import multi_stream_qkv as fusion
from torch._inductor.pattern_matcher import joint_fwd_bwd
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _qkv(*args, advanced=False, layout="original"):
    def rotate(z, weight, table):
        x = z.float()
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        norm = (x * rstd * weight.float()).bfloat16()
        a, b = norm.float().unflatten(-1, (-1, 2)).unbind(-1)
        if layout == "inline":
            table = table.unsqueeze(1)
        c, s = table.unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    streams = []
    for i, raw in enumerate(args[:3]):
        heads = raw.size(1) // 384
        table = args[i + 9]
        if layout == "packed":
            q, k, v = raw.view(-1, 3, heads, 128).permute(1, 2, 0, 3).unbind(0)
        elif layout == "interleaved":
            # Same sizes, but Q/K/V are adjacent within each head.
            q, k, v = raw.view(-1, heads, 3, 128).unbind(2)
            table = table.unsqueeze(1)
        elif layout == "tokens":
            q, k, v = raw.reshape(raw.size(0), 3, -1, 128).unbind(1)
            table = table.unsqueeze(1)
        elif layout == "inline":
            q, k, v = (x.view(-1, heads, 128) for x in raw.chunk(3, -1))
        else:
            q, k, v = (
                x.unflatten(1, (heads, 128)).transpose(0, 1) for x in raw.chunk(3, -1)
            )
            if layout == "copy":
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        streams.append(
            (rotate(q, args[i + 3], table), rotate(k, args[i + 6], table), v)
        )

    def gather(j):
        parts = [stream[j] for stream in streams]
        if layout not in ("tokens", "inline", "interleaved"):
            parts = [p.transpose(0, 1) for p in parts]
        if layout == "before_cat":
            parts = [p.contiguous() for p in parts]
        x = torch.cat(parts, dim=0)
        return x[args[12]] if advanced else x.index_select(0, args[12])

    return tuple(gather(j) for j in range(3))


def _example(device, heads):
    rng = torch.Generator(device=device).manual_seed(731)
    lengths = (13, 5, 9)
    total = sum(lengths)

    def leaf(*shape):
        return torch.randn(
            *shape,
            device=device,
            dtype=torch.bfloat16,
            generator=rng,
            requires_grad=True,
        )

    def freq(n):
        angle = torch.randn(n, 64, device=device, generator=rng, dtype=torch.float32)
        return torch.stack((angle.cos(), angle.sin()), dim=-1)

    inputs = (
        *(leaf(n, 384 * heads) for n in lengths),
        *(leaf(128) for _ in range(6)),
        *(freq(n) for n in lengths),
        torch.randperm(total, device=device, generator=rng),
    )
    # Sums of up to four of these values are exactly representable in BF16,
    # regardless of the traversal order chosen for repeated destinations.
    grads = tuple(
        torch.randint(
            -8, 9, (total, heads, 128), device=device, generator=rng
        ).bfloat16()
        / 8
        for _ in range(3)
    )
    return inputs, grads


def _collisions(order):
    index = order.clone()
    index[1:4] = order[0]
    return index


def _step(fn, args, grads):
    out = fn(*args)
    return (*out, *torch.autograd.grad(out, args[:9], grads))


@instantiate_parametrized_tests
class TestMultiStreamQKV(TestCase):
    hw_classification = HardwareClassification.CPU

    def test_cpu_gather_vjp(self):
        args, grads = _example("cpu", 8)
        index = _collisions(args[-1])
        got = _step(_qkv, (*args[:12], index), grads)
        # Compare to one transform per source with pre-accumulated gradients.
        identity = torch.arange(index.numel())
        accumulated = tuple(torch.zeros_like(g).index_add_(0, index, g) for g in grads)
        ref = _step(_qkv, (*args[:12], identity), accumulated)
        expected = (*(x[index] for x in ref[:3]), *ref[3:])
        self.assertEqual(got, expected, rtol=0, atol=0)
        self.assertEqual(
            torch.count_nonzero(torch.cat(got[3:6])[args[-1][1:4]]).item(), 0
        )

    def test_cpu_joint_pattern(self):
        # Exercise the actual matcher on a CPU joint graph. Override only
        # the hardware gate, then inspect the graph without launching code.
        args, _ = _example("cpu", 8)
        graph = joint_fwd_bwd(_qkv, args).graph
        self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
        with patch.object(fusion, "_supported_device", return_value=True):
            # The reverse list uses atomic exchange, even for permutations.
            with config.patch(deterministic=True):
                self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
            advanced = joint_fwd_bwd(lambda *v: _qkv(*v, advanced=True), args).graph
            self.assertEqual(fusion.fuse_multi_stream_qkv(advanced), 0)
            unsupported, _ = _example("cpu", 10)
            graph = joint_fwd_bwd(_qkv, unsupported).graph
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)

    @parametrize("layout", ("packed", "tokens", "inline", "copy", "before_cat"))
    def test_layout(self, layout):
        from torch._inductor.kernel.multi_stream_qkv import backward, forward

        def fn(*xs):
            return _qkv(*xs, layout=layout)

        args, grads = _example("cpu", 8)
        args = (*args[:-1], _collisions(args[-1]))
        self.assertEqual(_step(fn, args, grads), _step(_qkv, args, grads))
        graph = joint_fwd_bwd(fn, args).graph
        with patch.object(fusion, "_supported_device", return_value=True):
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
        graph.lint()
        # Anchoring on V must not change the Q/K/V result or tangent order.
        placeholders = [n for n in graph.nodes if n.op == "placeholder"]
        (fw,) = [n for n in graph.nodes if n.target is forward]
        (bw,) = [n for n in graph.nodes if n.target is backward]
        self.assertEqual(fw.args, tuple(placeholders[:13]))
        self.assertEqual(bw.args[-3:], tuple(placeholders[13:]))
        out = next(n for n in graph.nodes if n.op == "output")
        self.assertEqual([n.args for n in out.args[0][:3]], [(fw, i) for i in range(3)])
        self.assertFalse(
            any(n.target is torch.ops.aten.clone.default for n in graph.nodes)
        )

    def test_reordered_rotary_vjp(self):
        # Canonicalizing the forward graph changes autograd's accumulation
        # order for the imaginary component, once per Q/K and stream.
        args, _ = _example("cpu", 8)
        graph = joint_fwd_bwd(_qkv, args).graph
        aten = torch.ops.aten
        adds = []
        for node in graph.nodes:
            if node.target is aten.neg.default:
                (product,) = node.users
                (add,) = product.users
                self.assertIs(add.target, aten.add.Tensor)
                add.args = add.args[::-1]
                adds.append(add)
        self.assertEqual(len(adds), 6)
        with patch.object(fusion, "_supported_device", return_value=True):
            adds[0].kwargs = {"alpha": 2}
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
            adds[0].kwargs = {}
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
        graph.lint()

    @parametrize("bad", ("alpha", "base", "axis", "order"))
    def test_reject_other_reductions(self, bad):
        args, _ = _example("cpu", 8)
        graph = joint_fwd_bwd(_qkv, args).graph
        aten = torch.ops.aten
        scatter = next(n for n in graph.nodes if n.target is aten.index_add.default)
        base, _, index, dy = scatter.args
        if bad == "alpha":
            scatter.kwargs = {"alpha": 2}
        elif bad == "base":
            base.args = (base.args[0], 1)
        elif bad == "axis":
            scatter.args = (base, 1, index, dy)
        else:
            with graph.inserting_before(scatter):
                other = graph.call_function(aten.flip.default, (index, [0]))
            scatter.args = (base, 0, other, dy)
        graph.lint()
        with patch.object(fusion, "_supported_device", return_value=True):
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)

    def test_interleaved_projection(self):
        args, _ = _example("cpu", 8)
        graph = joint_fwd_bwd(lambda *v: _qkv(*v, layout="interleaved"), args).graph
        with patch.object(fusion, "_supported_device", return_value=True):
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)

    def test_gather_provenance(self):
        args, _ = _example("cpu", 8)
        graph = joint_fwd_bwd(_qkv, args).graph
        aten = torch.ops.aten
        with patch.object(fusion, "_supported_device", return_value=True):
            gathers = [n for n in graph.nodes if n.target is aten.index.Tensor]
            self.assertEqual(len(gathers), 3)
            for node in gathers:
                for wrong in (None, aten.index.Tensor, aten.index_select.out):
                    node.meta["original_aten"] = wrong
                    self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
                node.meta["original_aten"] = copy.copy(aten.index_select.default)
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()

    def test_decomposed_index_add(self):
        # Reproduce the SM90+ BF16 decomposition on CPU. Both gathers now
        # have the same ATen targets, but differ in their index semantics.
        from torch._decomp.decompositions import index_add

        from torch._inductor.decomposition import select_decomp_table

        args, _ = _example("cpu", 8)
        fusion._pattern.cache_clear()
        self.addCleanup(fusion._pattern.cache_clear)
        with (
            patch.dict(
                select_decomp_table(), {torch.ops.aten.index_add.default: index_add}
            ),
            patch.object(fusion, "_supported_device", return_value=True),
        ):
            advanced = joint_fwd_bwd(lambda *v: _qkv(*v, advanced=True), args).graph
            self.assertEqual(fusion.fuse_multi_stream_qkv(advanced), 0)
            graph = joint_fwd_bwd(_qkv, args).graph
            scatter = next(
                n for n in graph.nodes if n.target is torch.ops.aten.index_put.default
            )
            args_before = scatter.args
            scatter.args = (*args_before[:3], False)
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
            scatter.args = args_before
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()

    def test_attention_between_forward_and_backward(self):
        args, _ = _example("cpu", 8)

        def attention(*inputs):
            q, k, v = _qkv(*inputs)
            q = torch.nn.functional.dropout(q, p=0.1, training=True)
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            )

        with patch.object(fusion, "_supported_device", return_value=True):
            graph = joint_fwd_bwd(attention, args).graph
            rng = next(
                n for n in graph.nodes if n.target is torch.ops.aten.rand.default
            )
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()
            self.assertIn(rng, graph.nodes)

    def test_side_effect_barriers(self):
        args, _ = _example("cpu", 8)

        def with_dropout(*inputs):
            q, k, v = _qkv(*inputs)
            return torch.nn.functional.dropout(q, p=0.1, training=True), k, v

        for barrier in ("rng_inside_forward", "write", "write_via_alias"):
            with self.subTest(barrier=barrier):
                graph = joint_fwd_bwd(with_dropout, args).graph
                rng = next(
                    n for n in graph.nodes if n.target is torch.ops.aten.rand.default
                )
                if barrier == "rng_inside_forward":
                    cat = next(
                        n for n in graph.nodes if n.target is torch.ops.aten.cat.default
                    )
                    with graph.inserting_before(cat):
                        graph.call_function(rng.target, rng.args, rng.kwargs)
                else:
                    # Backward reads the original packed input again.
                    x = next(n for n in graph.nodes if n.op == "placeholder")
                    with graph.inserting_before(rng):
                        if barrier == "write_via_alias":
                            x = graph.call_function(torch.ops.aten.alias.default, (x,))
                        graph.call_function(torch.ops.aten.zero_.default, (x,))
                graph.lint()
                with patch.object(fusion, "_supported_device", return_value=True):
                    self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)


class TestMultiStreamQKVTraining(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _check(
        self,
        device,
        *,
        heads=8,
        enabled=True,
        advanced=False,
        layout="original",
        expected_hits,
    ):
        if (
            not HAS_CUDA_AND_TRITON
            or torch.version.hip
            or torch.cuda.get_device_capability(device)[0] < 8
        ):
            self.skipTest("Requires CUDA Triton and SM80 or newer")
        args, grads = _example(device, heads)
        order = args[-1]
        indices = (order - order.numel(),) if advanced else (order, _collisions(order))

        def fn(*v):
            return _qkv(*v, advanced=advanced, layout=layout)

        with config.patch(multi_stream_qkv=enabled, force_disable_caches=True):
            before = counters["inductor"]["multi_stream_qkv"]
            compiled = torch.compile(
                fn, fullgraph=True, dynamic=False, backend="inductor"
            )
            for index in indices:
                values = (*args[:12], index)
                ref = _step(fn, values, grads)
                got = _step(compiled, values, grads)
                self.assertEqual(len(got), 12)
                for i, (a, b) in enumerate(zip(got, ref, strict=True)):
                    with self.subTest(output=i, heads=heads, advanced=advanced):
                        # Allow differing FP32 reduction trees and BF16 rounding.
                        self.assertEqual(
                            a, b, rtol=0.025, atol=0.15 if i >= 6 else 0.03
                        )
                        error = (a.float() - b.float()).norm()
                        self.assertLessEqual(
                            error.item(), 0.01 * b.float().norm().item()
                        )
                self.assertEqual(got[2], ref[2], rtol=0, atol=0)
                dx, expected = (torch.cat(group[3:6]) for group in (got, ref))
                if layout == "interleaved":
                    v_grad = dx.view(-1, heads, 3, 128)[:, :, 2]
                    v_ref = expected.view(-1, heads, 3, 128)[:, :, 2]
                else:
                    v_grad, v_ref = dx.chunk(3, -1)[2], expected.chunk(3, -1)[2]
                self.assertEqual(v_grad, v_ref, rtol=0, atol=0)
                if not advanced and index is not order:
                    self.assertEqual(torch.count_nonzero(dx[order[1:4]]).item(), 0)
                self.assertEqual(
                    counters["inductor"]["multi_stream_qkv"] - before, expected_hits
                )

    def test_permutation_and_duplicates(self, device):
        self._check(device, heads=24, expected_hits=1)

    @parametrize("layout", ("packed", "tokens", "inline", "copy", "before_cat"))
    def test_layout(self, device, layout):
        self._check(device, layout=layout, expected_hits=1)

    def test_unsupported_head_count(self, device):
        self._check(device, heads=10, expected_hits=0)

    def test_interleaved_projection(self, device):
        self._check(device, layout="interleaved", expected_hits=0)

    def test_disabled(self, device):
        self._check(device, enabled=False, expected_hits=0)

    def test_negative_advanced_indices(self, device):
        self._check(device, advanced=True, expected_hits=0)


instantiate_device_type_tests(TestMultiStreamQKVTraining, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
