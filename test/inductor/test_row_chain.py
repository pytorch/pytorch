# Owner(s): ["module: inductor"]

"""Row-chained kernels: see Note [Row-chained kernels] in torch/_inductor/row_chain.py."""

import torch
import torch._inductor.config as inductor_config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.inductor_utils import HAS_GPU


_CHAIN_MARKER = "XBLOCK_1: tl.constexpr = XBLOCK *"


def _compile(fn, *args, row_chain, dynamic=False):
    """Run ``fn`` compiled and return (outputs, generated code)."""
    torch._dynamo.reset()
    with inductor_config.patch({"triton.row_chain_kernels": row_chain}):
        out, codes = run_and_get_code(
            torch.compile(fn, fullgraph=True, dynamic=dynamic), *args
        )
    return out, "\n".join(codes)


def _compile_and_count(fn, *args, row_chain, dynamic=False):
    """Run ``fn`` compiled and return (outputs, kernel launches, chain kernels)."""
    out, code = _compile(fn, *args, row_chain=row_chain, dynamic=dynamic)
    return out, code.count(".run("), code.count(_CHAIN_MARKER)


def _kernel_sources(code):
    """The body of every Triton kernel in ``code``."""
    return [src.split("\n\n\n")[0] for src in code.split("\ndef triton_")[1:]]


def _group_limited_routing(gate, bias, G, L, K):
    """Group-limited top-k routing, written with plain torch ops."""
    scores = gate.sigmoid()
    biased = scores + bias
    grouped = biased.unflatten(-1, (G, -1))
    group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    groups = group_scores.topk(L, dim=-1, sorted=False).indices
    unselected = torch.ones_like(group_scores, dtype=torch.bool).scatter_(
        -1, groups, False
    )
    masked = grouped.masked_fill(unselected.unsqueeze(-1), float("-inf")).flatten(-2)
    ids = masked.topk(K, dim=-1, sorted=False).indices
    weights = scores.gather(-1, ids)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    routing_map = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
    return weights, ids, routing_map


class RowChainTest(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_group_limited_routing_is_one_kernel(self, device):
        # Reductions over P (group top-2), G (group top-k), E (masked top-k)
        # and K (normalizer), plus row scatters, share only the token row.
        T, E, G, L, K = 512, 64, 8, 4, 4
        gate = torch.randn(T, E, device=device)
        bias = torch.randn(E, device=device) * 0.01
        args = (gate, bias, G, L, K)
        expected = _group_limited_routing(*args)
        (w, ids, m), launches, chains = _compile_and_count(
            _group_limited_routing, *args, row_chain=True
        )
        _, base_launches, base_chains = _compile_and_count(
            _group_limited_routing, *args, row_chain=False
        )
        self.assertEqual(
            launches, 1, msg=f"expected one chained kernel, got {launches}"
        )
        self.assertEqual(chains, 1)
        # triton.row_chain_kernels=False leaves the kernels unchained.
        self.assertEqual(base_chains, 0, msg="row chain formed with the config off")
        self.assertGreater(base_launches, 1)
        # topk(sorted=False) may order the selected experts differently.
        self.assertEqual(ids.sort(-1).values, expected[1].sort(-1).values)
        self.assertEqual(m, expected[2])
        dense = torch.zeros_like(gate).scatter(-1, ids, w)
        self.assertEqual(dense, torch.zeros_like(gate).scatter(-1, *expected[1::-1]))

    def test_scatter_along_row_uses_coarser_rows(self, device):
        # gcd(T * E, T * K) = 2 * T: the scatter reaches across those rows, so
        # the chain must fall back to token rows.
        T, E, K = 256, 64, 2

        def fn(x):
            ids = x.topk(K, dim=-1).indices
            return torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)

        x = torch.randn(T, E, device=device)
        out, launches, chains = _compile_and_count(fn, x, row_chain=True)
        self.assertEqual(chains, 1)
        self.assertEqual(launches, 1)
        self.assertEqual(out, fn(x))

    def test_barriers_and_hint(self, device):
        # fill -> scatter into the fill -> row sum of it: each member touches
        # the storage the previous member wrote, so each needs a barrier. Only
        # a chain with a reducing member is tuned as an inner reduction.
        T, E, K = 256, 64, 4
        x = torch.randn(T, E, device=device)
        ids = torch.rand(T, E, device=device).topk(K, dim=-1).indices

        def row_sum(x, ids):
            m = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)
            return torch.where(m, x, 0).sum(-1)

        def routing_map(x, ids):
            return torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)

        out, code = _compile(row_sum, x, ids, row_chain=True)
        FileCheck().check_count(_CHAIN_MARKER, 1, exactly=True).check(
            "XBLOCK_2: tl.constexpr"
        ).run(code)
        FileCheck().check_count("tl.debug_barrier()", 2, exactly=True).run(code)
        FileCheck().check("reduction_hint=ReductionHint.INNER").run(code)
        self.assertEqual(out, row_sum(x, ids))

        out, code = _compile(routing_map, x, ids, row_chain=True)
        FileCheck().check("reduction_hint=ReductionHint.DEFAULT").run(code)
        FileCheck().check_count("tl.debug_barrier()", 1, exactly=True).run(code)
        self.assertEqual(out, routing_map(x, ids))

    def test_input_mutation(self, device):
        # A graph input written in place along each row is row-local: the
        # scatter into it and the row sum that reads it back chain. Writing rows
        # chosen by an index tensor is not, so the same consumer stays separate.
        T, E, K = 256, 64, 4
        x = torch.randn(T, E, device=device)
        ids = torch.rand(T, E, device=device).topk(K, dim=-1).indices
        v = torch.randn(T, K, device=device)
        rows = torch.randperm(T, device=device)

        def along_row(x, ids, v):
            x.scatter_(-1, ids, v)
            return x.sum(-1)

        def across_rows(x, rows, v):
            x.index_copy_(0, rows, v.sigmoid())
            return x.sum(-1)

        for fn, index, src, expected_chains in (
            (along_row, ids, v, 1),
            (across_rows, rows, x * 2, 0),
        ):
            ref_x = x.clone()
            expected = fn(ref_x, index, src)
            act_x = x.clone()
            out, _, chains = _compile_and_count(fn, act_x, index, src, row_chain=True)
            self.assertEqual(chains, expected_chains, msg=fn.__name__)
            self.assertEqual(out, expected, msg=fn.__name__)
            self.assertEqual(act_x, ref_x, msg=f"{fn.__name__}: mutated input")

    def test_dynamic_shapes_are_not_chained(self, device):
        # Row locality is proved for static sizes only.
        T, E, K = 256, 64, 4

        def fn(x):
            ids = x.topk(K, dim=-1).indices
            return torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)

        x = torch.randn(T, E, device=device)
        out, _, chains = _compile_and_count(fn, x, row_chain=True, dynamic=True)
        self.assertEqual(chains, 0)
        self.assertEqual(out, fn(x))

    def test_looped_and_tiled_kernels_are_not_members(self, device):
        # A row sum over more than the persistent limit is a looped reduction
        # and a transpose copy uses a 2-D tiling; their codegen differs from a
        # chain member's flat persistent tile, so they are not members even
        # where their accesses are row-local. The row kernels after them chain.
        T, E, K, D = 256, 64, 4, 4096

        def fn(small, big, other):
            s = big.sum(-1, keepdim=True)
            ids = (small * s).topk(K, dim=-1).indices
            m = torch.zeros_like(small, dtype=torch.bool).scatter_(-1, ids, True)
            return m, s, other.t().contiguous()

        args = (
            torch.randn(T, E, device=device),
            torch.randn(T, D, device=device),
            torch.randn(2 * T, T, device=device),
        )
        out, code = _compile(fn, *args, row_chain=True)
        sources = _kernel_sources(code)
        chains = [src for src in sources if _CHAIN_MARKER in src]
        self.assertEqual(len(chains), 1)
        self.assertNotIn("for r0_offset in", chains[0], msg="looped member")
        self.assertNotIn("YBLOCK", chains[0], msg="2-D tiled member")
        self.assertTrue(
            any("for r0_offset in" in src for src in sources),
            msg="expected a looped reduction kernel",
        )
        self.assertTrue(
            any("YBLOCK" in src for src in sources), msg="expected a 2-D tiled kernel"
        )
        # Eager may sum the 4096-wide rows in another order, which can change
        # the top-k; compare with the unchained compiled code.
        self.assertEqual(out, _compile(fn, *args, row_chain=False)[0])

    def test_cross_row_gather_is_not_chained(self, device):
        # The gather reads rows chosen by an index tensor, which another
        # program may own, so the producer and the gather stay separate.
        T, E = 256, 64

        def fn(x, rows):
            return x.sigmoid().gather(0, rows) * 2

        x = torch.randn(T, E, device=device)
        rows = torch.randint(0, T, (T, E), device=device)
        out, launches, chains = _compile_and_count(fn, x, rows, row_chain=True)
        _, base_launches, _ = _compile_and_count(fn, x, rows, row_chain=False)
        self.assertEqual(chains, 0)
        self.assertEqual(launches, base_launches)
        self.assertEqual(out, fn(x, rows))

    def test_column_reduction_ends_chain(self, device):
        # A column sum reads every row, so it is not a chain member; the row
        # kernels before it still chain.
        T, E, K = 256, 64, 4

        def fn(x):
            ids = x.sigmoid().topk(K, dim=-1).indices
            m = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)
            return m, m.float().sum(0)

        x = torch.randn(T, E, device=device)
        (m, counts), _, chains = _compile_and_count(fn, x, row_chain=True)
        ref_m, ref_counts = fn(x)
        self.assertEqual(chains, 1)
        self.assertEqual(m, ref_m)
        self.assertEqual(counts, ref_counts)

    def test_backward_of_gather_is_chained(self, device):
        # gather's backward is new_zeros + scatter_add along the row.
        T, E, K = 256, 64, 4
        x = torch.randn(T, E, device=device, requires_grad=True)
        ids = torch.rand(T, E, device=device).topk(K, dim=-1).indices
        g = torch.randn(T, K, device=device)

        def fn(x):
            return x.sigmoid().gather(-1, ids)

        expected = torch.autograd.grad(fn(x), x, g)[0]
        torch._dynamo.reset()
        with inductor_config.patch({"triton.row_chain_kernels": True}):
            compiled = torch.compile(fn, fullgraph=True)
            out, codes = run_and_get_code(
                lambda: torch.autograd.grad(compiled(x), x, g)[0]
            )
        backward_code = codes[-1]
        self.assertIn("XBLOCK_1: tl.constexpr = XBLOCK *", backward_code)
        self.assertEqual(backward_code.count(".run("), 1)
        self.assertEqual(out, expected)

    @inductor_config.patch({"test_configs.runtime_triton_dtype_assert": True})
    def test_members_get_distinct_helper_names(self, device):
        # Two members each scan, with an int64 and a float32 add. The dtype
        # asserts make their combine helpers differ, so the chain must give
        # them distinct names or the later definition replaces the earlier.
        T, E, K = 256, 64, 4
        x = torch.randn(T, E, device=device)
        ids = torch.rand(T, E, device=device).topk(K, dim=-1).indices

        def fn(x, ids):
            m = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, ids, True)
            z = torch.zeros_like(x).scatter_(-1, ids, x.gather(-1, ids))
            return m.cumsum(-1), z.cumsum(-1)

        out, code = _compile(fn, x, ids, row_chain=True)
        self.assertEqual(code.count(_CHAIN_MARKER), 1)
        helpers = [
            line.split("(")[0]
            for line in code.splitlines()
            if line.startswith("def _triton_helper_fn")
        ]
        self.assertEqual(len(helpers), 2)
        self.assertEqual(len(set(helpers)), 2, msg=f"helper names collide: {helpers}")
        self.assertEqual(out, fn(x, ids))


# Row chains form only in Triton kernels on GPU devices.
instantiate_device_type_tests(RowChainTest, globals(), allow_xpu=True, except_for="cpu")

if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
