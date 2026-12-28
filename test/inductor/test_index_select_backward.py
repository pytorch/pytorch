# Owner(s): ["module: inductor"]
"""Tests for source-oriented index_select backward reduction."""

from unittest.mock import patch

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.fx_passes import index_select_backward as opt
from torch._inductor.kernel.index_select_backward import gather_reduce, reverse_index
from torch._inductor.pattern_matcher import joint_fwd_bwd
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _leaf(device="cpu", rows=23, width=1024, dtype=torch.bfloat16):
    return torch.randn(rows, width, device=device, dtype=dtype, requires_grad=True)


def _select(x, i):
    return x.index_select(0, i)


def _rewrite(graph):
    with (
        patch.object(opt, "_supported_device", return_value=True),
        patch.object(opt, "_MIN_ELEMENTS", 0),
    ):
        hits = opt.fuse_index_select_backward(graph)
        graph.lint()
        return hits


@instantiate_parametrized_tests
class TestIndexSelectBackward(TestCase):
    hw_classification = HardwareClassification.CPU

    def test_share_index_across_widths(self):
        def fn(x, y, z, w, i, j):
            return _select(x, i), _select(y, i), _select(z, j), _select(w, i)

        # Equal values in distinct tensors do not imply a shared index.
        i = torch.randperm(23)
        args = (_leaf(), _leaf(width=1057), _leaf(), _leaf(rows=31), i, i.clone())
        g = joint_fwd_bwd(fn, args).graph
        self.assertEqual(opt.fuse_index_select_backward(g), 0)
        with config.patch(deterministic=True):
            self.assertEqual(_rewrite(g), 0)
        self.assertEqual(_rewrite(g), 4)
        self.assertEqual(_rewrite(g), 0)
        builds = [n for n in g.nodes if n.target is reverse_index]
        reductions = [n for n in g.nodes if n.target is gather_reduce]
        self.assertEqual(len(builds), 3)
        self.assertEqual(len(reductions), 4)
        self.assertEqual(sorted(n.args[1] for n in builds), [23, 23, 31])
        wide = next(n for n in reductions if n.meta["val"].size(1) == 1057)
        # Both users share the entire table, but not their gradient inputs.
        peers = [n for n in reductions if n.args[:-1] == wide.args[:-1]]
        self.assertEqual(len(peers), 2)
        self.assertIsNot(peers[0].args[-1], peers[1].args[-1])

    def test_no_reuse_across_alias_write(self):
        def fn(x, y, i):
            return _select(x, i), _select(y, i)

        args = (_leaf(), _leaf(), torch.randperm(23))
        g = joint_fwd_bwd(fn, args).graph
        # Place a write between two otherwise legal forward/backward pairs.
        aten = torch.ops.aten
        first, second = [n for n in g.nodes if n.target is aten.index_add.default]
        forward = next(
            n
            for n in g.nodes
            if n.target is aten.index.Tensor
            and n.meta["seq_nr"] == second.meta["seq_nr"]
        )
        second.prepend(forward)
        with g.inserting_before(forward):
            alias = g.call_function(aten.view.default, (first.args[2], [-1]))
            g.call_function(aten.zero_.default, (alias,))
        g.lint()
        self.assertEqual(_rewrite(g), 2)
        self.assertEqual(sum(n.target is reverse_index for n in g.nodes), 2)

    def test_decomposed_index_add(self):
        from torch._decomp.decompositions import index_add
        from torch._inductor.decomposition import select_decomp_table

        args = (_leaf(), torch.randperm(23))
        with patch.dict(
            select_decomp_table(), {torch.ops.aten.index_add.default: index_add}
        ):
            g = joint_fwd_bwd(_select, args).graph
            scatter = next(
                n for n in g.nodes if n.target is torch.ops.aten.index_put.default
            )
            before = scatter.args
            scatter.args = (*before[:3], False)
            self.assertEqual(_rewrite(g), 0)
            scatter.args = before
            self.assertEqual(_rewrite(g), 1)
            adv = joint_fwd_bwd(lambda x, i: x[i], args).graph
            self.assertEqual(_rewrite(adv), 0)

    @parametrize(
        "bad", ("alpha", "base", "axis", "index", "write", "seq", "provenance")
    )
    def test_guard(self, bad):
        g = joint_fwd_bwd(_select, (_leaf(), torch.randperm(23))).graph
        aten = torch.ops.aten
        sc = next(n for n in g.nodes if n.target is aten.index_add.default)
        x = next(n for n in g.nodes if n.target is aten.index.Tensor)
        zero, _, i, grad = sc.args
        if bad == "alpha":
            sc.kwargs = {"alpha": 2}
        elif bad == "base":
            zero.args = (zero.args[0], 1)
        elif bad == "axis":
            sc.args = (zero, 1, i, grad)
        elif bad == "index":
            with g.inserting_before(sc):
                other = g.call_function(aten.clone.default, (i,))
            sc.args = (zero, 0, other, grad)
        elif bad == "write":
            with g.inserting_before(sc):
                g.call_function(aten.zero_.default, (i,))
        elif bad == "seq":
            sc.meta.pop("seq_nr")
        else:
            x.meta["original_aten"] = aten.index.Tensor
        self.assertEqual(_rewrite(g), 0)

    def test_small_stays_on_default_path(self):
        g = joint_fwd_bwd(_select, (_leaf(), torch.randperm(23))).graph
        with patch.object(opt, "_supported_device", return_value=True):
            self.assertEqual(opt.fuse_index_select_backward(g), 0)
        self.assertEqual(_rewrite(g), 1)

    def test_size_threshold(self):
        with (
            patch.object(opt, "_supported_device", return_value=True),
            patch.object(opt, "_MIN_ELEMENTS", 16 * 1024),
        ):
            for rows, count, hits in ((23, 24, 0), (24, 23, 0), (24, 24, 1)):
                args = (_leaf(rows=rows), torch.arange(count) % rows)
                g = joint_fwd_bwd(_select, args).graph
                self.assertEqual(opt.fuse_index_select_backward(g), hits)
                g.lint()

            # An ineligible second user cannot lower the first user's threshold.
            for width, hits in ((1023, 0), (1024, 2)):
                args = (_leaf(), _leaf(width=width), torch.randperm(23))
                g = joint_fwd_bwd(
                    lambda x, y, i: (_select(x, i), _select(y, i)), args
                ).graph
                self.assertEqual(opt.fuse_index_select_backward(g), hits)
                g.lint()

    def test_out_of_scope(self):
        for x, i in [
            (_leaf(width=1023), torch.randperm(23)),
            (_leaf(dtype=torch.float32), torch.randperm(23)),
            (_leaf(), torch.arange(23, dtype=torch.int32)),
            (_leaf(), torch.empty(0, dtype=torch.long)),
            (_leaf(), torch.arange(47) % 23),
        ]:
            self.assertEqual(_rewrite(joint_fwd_bwd(_select, (x, i)).graph), 0)


class TestReverseIndexCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_mixed_degrees(self, device):
        if (
            not HAS_CUDA_AND_TRITON
            or torch.version.hip
            or torch.cuda.get_device_capability(device)[0] < 9
        ):
            self.skipTest("Requires CUDA Triton and SM90 or newer")
        # Exercise missing rows, full groups and tails in the same launch.
        degrees = (1, 2, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257)
        x = torch.randn(
            769, 3, 353, dtype=torch.bfloat16, device=device, requires_grad=True
        )
        rows = torch.arange(len(degrees)) * 59
        index = torch.repeat_interleave(rows, torch.tensor(degrees))
        index = index[torch.randperm(index.numel())].to(device)
        with (
            patch.object(opt, "_MIN_ELEMENTS", 0),
            config.patch(reverse_index_select_backward=True, force_disable_caches=True),
        ):
            before = _counts()
            y = torch.compile(_select, fullgraph=True, dynamic=False)(x, index)
            grad = torch.randn_like(y)
            (dx,) = torch.autograd.grad(y, x, grad)
            self.assertEqual(_counts(), (before[0] + 1, before[1] + 1))
            ref = torch.zeros_like(x, dtype=torch.float32).index_add_(
                0, index, grad.float()
            )
            rel_error = (dx.float() - ref).norm() / ref.norm().clamp(min=1e-20)
            self.assertLess(rel_error.item(), 0.004)
            self.assertEqual(dx[1:59], torch.zeros_like(dx[1:59]))

    def test_hot_row_accumulation(self, device):
        if (
            not HAS_CUDA_AND_TRITON
            or torch.version.hip
            or torch.cuda.get_device_capability(device)[0] < 9
        ):
            self.skipTest("Requires CUDA Triton and SM90 or newer")
        x = _leaf(device, rows=512)
        i = torch.zeros(512, dtype=torch.long, device=device)
        with (
            patch.object(opt, "_MIN_ELEMENTS", 0),
            config.patch(reverse_index_select_backward=True, force_disable_caches=True),
        ):
            before = _counts()
            y = torch.compile(_select, fullgraph=True, dynamic=False)(x, i)
            (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
            self.assertEqual(_counts(), (before[0] + 1, before[1] + 1))
            expected = torch.zeros_like(x)
            expected[0].fill_(512)
            self.assertEqual(dx, expected, rtol=0, atol=0)

    @parametrize(
        "mode", ("single", "shared", "separate", "epilogue", "disabled", "negative")
    )
    def test_gradients(self, device, mode):
        if (
            not HAS_CUDA_AND_TRITON
            or torch.version.hip
            or torch.cuda.get_device_capability(device)[0] < 9
        ):
            self.skipTest("Requires CUDA Triton and SM90 or newer")
        shared = mode == "shared"
        separate = mode == "separate"
        count = 3 if shared or separate else 1
        rows = 37
        xs = tuple(_leaf(device, rows, 1057 if j == 0 else 2048) for j in range(count))
        index = torch.randperm(rows, device=device)[:-3]
        if mode == "negative":
            index = index - rows
        indices = tuple(index.roll(j) for j in range(count if separate else 1))
        grads = tuple(
            torch.randint(-8, 9, (index.numel(), x.shape[1]), device=device).bfloat16()
            / 8
            for x in xs
        )

        def fn(*args):
            out = []
            for j, x in enumerate(args[:count]):
                i = args[count + (j if separate else 0)]
                if mode == "epilogue":
                    x = x * 0.5
                out.append(x[i] if mode == "negative" else x.index_select(0, i))
            return tuple(out)

        def step(f, orders):
            outputs = f(*xs, *orders)
            return (*outputs, *torch.autograd.grad(outputs, xs, grads))

        # Exercise both algorithms on small tensors in CI.
        with (
            patch.object(opt, "_MIN_ELEMENTS", 0),
            config.patch(
                reverse_index_select_backward=mode != "disabled",
                force_disable_caches=True,
            ),
        ):
            builds, reductions = _counts()
            compiled = torch.compile(
                fn, backend="inductor", dynamic=False, fullgraph=True
            )
            for duplicate in (1, 4, 16, 17, 31, 32, 33, 34):
                orders = tuple(i.clone() for i in indices)
                if duplicate > 1:
                    for i in orders:
                        i[1:duplicate] = i[0].clone()
                ref = step(fn, orders)
                got = step(compiled, orders)
                self.assertEqual(got, ref, rtol=0, atol=0)
                b, r = _counts()
                matched = mode not in ("disabled", "negative")
                self.assertEqual(b - builds, len(indices) if matched else 0)
                self.assertEqual(r - reductions, count if matched else 0)


def _counts():
    c = counters["inductor"]
    return c["index_select_reverse_builds"], c["index_select_reverse_reductions"]


instantiate_device_type_tests(TestReverseIndexCUDA, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
