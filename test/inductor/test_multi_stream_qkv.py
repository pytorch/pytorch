# Owner(s): ["module: inductor"]
"""Regression tests for the joint three-stream QKV training rewrite."""

from unittest.mock import patch

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes import multi_stream_qkv as fusion
from torch._inductor.pattern_matcher import joint_fwd_bwd
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _qkv(*args, advanced=False):
    def rotate(z, weight, table):
        x = z.float()
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        norm = (x * rstd * weight.float()).bfloat16()
        a, b = norm.float().unflatten(-1, (-1, 2)).unbind(-1)
        c, s = table.unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    streams = []
    for i, raw in enumerate(args[:3]):
        q, k, v = (
            x.unflatten(1, (raw.size(1) // 384, 128)).transpose(0, 1)
            for x in raw.chunk(3, -1)
        )
        streams.append(
            (
                rotate(q, args[i + 3], args[i + 9]),
                rotate(k, args[i + 6], args[i + 9]),
                v,
            )
        )

    def gather(j):
        x = torch.cat([stream[j].transpose(0, 1) for stream in streams], dim=0)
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
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)
            advanced = joint_fwd_bwd(lambda *v: _qkv(*v, advanced=True), args).graph
            self.assertEqual(fusion.fuse_multi_stream_qkv(advanced), 0)
            unsupported, _ = _example("cpu", 10)
            graph = joint_fwd_bwd(_qkv, unsupported).graph
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 0)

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
            self.assertEqual(fusion.fuse_multi_stream_qkv(graph), 1)
            graph.lint()


class TestMultiStreamQKVTraining(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _check(self, device, *, heads=8, enabled=True, advanced=False, expected_hits):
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
            return _qkv(*v, advanced=advanced)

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
                self.assertEqual(
                    dx.chunk(3, -1)[2], expected.chunk(3, -1)[2], rtol=0, atol=0
                )
                if not advanced and index is not order:
                    self.assertEqual(torch.count_nonzero(dx[order[1:4]]).item(), 0)
                self.assertEqual(
                    counters["inductor"]["multi_stream_qkv"] - before, expected_hits
                )

    def test_permutation_and_duplicates(self, device):
        self._check(device, heads=24, expected_hits=1)

    def test_unsupported_head_count(self, device):
        self._check(device, heads=10, expected_hits=0)

    def test_disabled(self, device):
        self._check(device, enabled=False, expected_hits=0)

    def test_negative_advanced_indices(self, device):
        self._check(device, advanced=True, expected_hits=0)


instantiate_device_type_tests(TestMultiStreamQKVTraining, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
