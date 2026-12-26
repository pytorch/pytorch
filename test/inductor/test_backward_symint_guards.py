# Owner(s): ["module: inductor"]
import torch
import torch._functorch.config as functorch_config
import torch._inductor.config as inductor_config
from torch import Tensor
from torch._dynamo.utils import counters
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import clear_caches, fresh_cache


# A minimal opaque op pair modeling fbgemm.dense_to_jagged (fwd) /
# jagged_to_padded_dense (bwd). The backward reconstructs the dense shape
# *inside* the op from the (B_RO + 1)-sized offsets tensor, so the batch symbol
# B_RO only ever reaches the backward graph inside the compound expression
# `B_RO + 1` -- it is never a standalone SymInt input. This is the structure
# that triggers the bug; see test below.
@torch.library.custom_op("test_bro::d2j", mutates_args=())
def _d2j(dense: Tensor, offsets: Tensor, nnz: int) -> Tensor:
    b, length, d = dense.shape
    return dense.reshape(b * length, d)[:nnz].contiguous()


@_d2j.register_fake
def _(dense, offsets, nnz):
    return dense.new_empty((nnz, dense.shape[2]))


@torch.library.custom_op("test_bro::j2d", mutates_args=())
def _j2d(grad: Tensor, offsets: Tensor, length: int, nnz: int) -> Tensor:
    b = offsets.shape[0] - 1
    out = grad.new_zeros(b * length, grad.shape[1])
    out[:nnz] = grad
    return out.reshape(b, length, grad.shape[1])


@_j2d.register_fake
def _(grad, offsets, length, nnz):
    b = offsets.shape[0] - 1
    return grad.new_empty((b, length, grad.shape[1]))


def _d2j_setup(ctx, inputs, output):
    dense, offsets, nnz = inputs
    ctx.save_for_backward(offsets)
    ctx.length = dense.shape[1]
    ctx.nnz = nnz


def _d2j_backward(ctx, grad):
    (offsets,) = ctx.saved_tensors
    return torch.ops.test_bro.j2d(grad, offsets, ctx.length, ctx.nnz), None, None


torch.library.register_autograd(
    "test_bro::d2j", _d2j_backward, setup_context=_d2j_setup
)


class TestBackwardSymIntGuardBinding(TestCase):
    @inductor_config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "compile_threads": 1,
        }
    )
    @functorch_config.patch({"enable_autograd_cache": False})
    def test_backward_compound_symint_guard_is_bindable(self):
        # Regression test for the partitioner passing a raw (compound) SymInt
        # binding to the backward: a dynamic scalar int `B_RO` (Dynamo source
        # L['B_RO']) is used as pos.expand(B_RO, -1, -1) and its only backward
        # relevance is the saved offsets tensor of size B_RO + 1. The backward
        # then references B_RO only through `B_RO + 1`, so FxGraphCache's stored
        # guards_expr renders it via the var_to_sources fallback as L['B_RO'].
        # On a later cache lookup, find_guarded_entry ->
        # evaluate_guards_expression evaluates that expression with args named
        # t0, t1, ... and raises KeyError: 'B_RO'.
        length, dim = 64, 8

        def model(pos, b_ro, offsets, nnz):
            x = pos.view(1, length, dim).expand(b_ro, -1, -1)
            return torch.ops.test_bro.d2j(x, offsets, nnz).sum()

        def make(b_ro):
            pos = torch.randn(length * dim, requires_grad=True)
            offsets = torch.arange(b_ro + 1, dtype=torch.int64) * 3
            return pos, b_ro, offsets, b_ro * 3

        def run(fn, b_ro):
            pos, b, offsets, nnz = make(b_ro)
            fn(pos, b, offsets, nnz).sum().backward()
            return pos.grad

        with fresh_cache():
            compiled = torch.compile(model)
            # First value specializes B_RO; the second promotes it to dynamic
            # (automatic dynamic) and stores the dynamic backward entry.
            run(compiled, 7)
            run(compiled, 5)

            # Drop in-memory caches so the next compile re-looks-up the stored
            # dynamic backward via find_guarded_entry (mirrors a second rank
            # reading the shared cache).
            clear_caches()
            torch._dynamo.reset()

            # This lookup must not raise KeyError, and must match eager grads.
            run(compiled, 7)
            self.assertEqual(run(compiled, 5), run(model, 5))

    @inductor_config.patch(
        {
            "fx_graph_cache": True,
            "fx_graph_remote_cache": False,
            "compile_threads": 1,
        }
    )
    @functorch_config.patch({"enable_autograd_cache": False})
    def test_backward_saved_symint_placeholder_replaced_by_compound_expr(self):
        # Regression test for #208307: a saved SymInt placeholder (`n_plus_1`)
        # whose raw symbol is replaced by `depth.shape[0] + 1` (e.g. s11 -> s26 + 1)
        # ends up in `saved_sym_nodes_binding` in `_extract_fwd_bwd_modules`.
        # The partitioner must still scan `saved_sym_nodes_binding` for replaced
        # free symbols so the base symbol (`s26`) is passed to the backward;
        # otherwise backward execution hits `NameError` on a fresh cache and
        # `FxGraphCache` lookup hits `KeyError: 'depth'` on a warm cache.
        class M(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.empty = torch.nn.Parameter(weight.clone())

            def forward(self, depth, n_plus_1):
                assert depth.shape[0] + 1 == n_plus_1  # noqa: S101
                y = self.empty * n_plus_1
                return (y * y).sum()

        base_weight = torch.randn(1, 4)

        def run_eager(n):
            m_eager = M(base_weight)
            depth = torch.randn(n)
            out = m_eager(depth, n + 1)
            out.backward()
            return m_eager.empty.grad

        # Case 1: Fresh cache with backward directly (previously NameError).
        with fresh_cache():
            torch._dynamo.reset()
            m = M(base_weight)
            compiled = torch.compile(m)
            for n in (10, 17, 23):
                m.empty.grad = None
                depth = torch.randn(n)
                out = compiled(depth, n + 1)
                out.backward()
                self.assertEqual(m.empty.grad, run_eager(n))

        # Case 2: Populate FxGraphCache with forward-only run (which eagerly
        # compiles and caches the dynamic backward), then clear in-memory caches
        # and run backward so lookup hits find_guarded_entry (previously KeyError).
        with fresh_cache():
            torch._dynamo.reset()
            m = M(base_weight)
            compiled = torch.compile(m)
            for n in (10, 17, 23):
                depth = torch.randn(n)
                compiled(depth, n + 1)

            clear_caches()
            torch._dynamo.reset()
            counters.clear()

            m2 = M(base_weight)
            compiled2 = torch.compile(m2)
            for n in (10, 17, 23):
                m2.empty.grad = None
                depth = torch.randn(n)
                out = compiled2(depth, n + 1)
                out.backward()
                self.assertEqual(m2.empty.grad, run_eager(n))
            self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], 0)


if __name__ == "__main__":
    run_tests()
