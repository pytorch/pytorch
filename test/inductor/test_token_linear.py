# Owner(s): ["module: inductor"]
import unittest

import torch
import torch._inductor.fx_passes.token_linear as token_linear_pass
import torch.nn.functional as F
from torch import nn
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_utils import get_storage
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.common_cuda import tf32_off, tf32_on
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing import FileCheck
from torch.testing._internal.common_utils import HardwareClassification, parametrize


B, N, D, M = 4, 40, 64, 24
TOL = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=2e-2, rtol=2e-2),
    torch.float16: dict(atol=2e-3, rtol=2e-3),
}


def token_linear(x, w, b=None):
    """Linear over dim 1 of x [B, N, D], transposed back: [B, M, D]."""
    return F.linear(x.transpose(1, 2).contiguous(), w, b).transpose(1, 2)


def consume(y):
    # A consumer that writes [B, M, D] contiguously. Graph outputs that keep the transposed layout
    # are not rewritten (test_transposed_back_into_output).
    return (y * 2).contiguous()


class TokenMixer(nn.Module):
    # ResMLP / gMLP token mixing. With a weight that requires grad, matmul folds the batch into one
    # mm even under no_grad, which needs the transpose copy of x.
    def __init__(self, n, m, bias):
        super().__init__()
        self.lin = nn.Linear(n, m, bias=bias)

    def forward(self, x):
        return consume(self.lin(x.transpose(1, 2)).transpose(1, 2))


class TestTokenLinearBmm(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    def check(
        self, fn, *args, rewrites, copies_removed=0, dtype=torch.float32, tol=None
    ):
        with (
            torch.no_grad(),
            config.patch(token_linear_bmm_rewrite=True, fx_graph_cache=False),
        ):
            actual, code = run_and_get_code(torch.compile(fn), *args)
            expected = fn(*args)
        self.assertEqual(actual, expected, **(tol or TOL[dtype]))
        for a, e in zip(
            *(o if isinstance(o, tuple) else (o,) for o in (actual, expected))
        ):
            self.assertEqual(a.stride(), e.stride())
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], rewrites)
        self.assertEqual(
            counters["inductor"]["token_linear_copy_removed"], copies_removed
        )
        return "\n".join(code)

    def inputs(self, device, dtype=torch.float32, n=N, d=D):
        x = torch.randn(B, n, d, device=device, dtype=dtype)
        w = torch.randn(M, n, device=device, dtype=dtype) / n**0.5
        b = torch.randn(M, device=device, dtype=dtype)
        return x, w, b

    @parametrize("bias", [False, True])
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_nn_linear(self, device, bias, dtype):
        mod = TokenMixer(N, M, bias).to(device, dtype).eval()
        x = torch.randn(B, N, D, device=device, dtype=dtype)
        code = self.check(mod, x, rewrites=1, dtype=dtype)
        self.assertNotIn("extern_kernels.mm(", code)
        # the bmm reads the weight through a stride-0 view; no [B, M, N] buffer is materialized
        FileCheck().check(f"({B}, {M}, {N}), (0, {N}, 1)").check_not(
            f"empty_strided_cuda(({B}, {M}, {N})"
        ).run(code)

    def test_training_does_not_fire(self, device):
        mod = TokenMixer(N, M, bias=True).to(device)
        x = torch.randn(B, N, D, device=device, requires_grad=True)
        with config.patch(token_linear_bmm_rewrite=True, force_disable_caches=True):
            torch.compile(mod)(x).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 0)

    @config.patch(freezing=True)
    def test_freezing(self, device):
        mod = TokenMixer(N, M, bias=True).to(device).eval()
        self.check(mod, torch.randn(B, N, D, device=device), rewrites=1)

    def test_aoti(self, device):
        mod = TokenMixer(N, M, bias=True).to(device).eval()
        x = torch.randn(B, N, D, device=device)
        with (
            torch.no_grad(),
            config.patch(token_linear_bmm_rewrite=True, force_disable_caches=True),
        ):
            ep = torch.export.export(mod, (x,))
            path = torch._inductor.aoti_compile_and_package(ep)
            actual = torch._inductor.aoti_load_package(path)(x)
            self.assertEqual(actual, mod(x), **TOL[x.dtype])
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 1)

    @parametrize("m", [1000, 1100])
    def test_byte_model_weight_reads(self, device, m):
        # Without a bias the byte model fires when the weight re-reads, 2 * N * M / C, cost less than the
        # copy of x, 2 * N * D, i.e. M < C * D = 1024 here
        dtype = torch.bfloat16
        x, _, _ = self.inputs(device, dtype, d=32)
        w = torch.randn(m, N, device=device, dtype=dtype) / N**0.5
        fn = lambda x, w: consume(token_linear(x, w))  # noqa: E731
        self.check(fn, x, w, rewrites=int(m < 1024), dtype=dtype)

    @parametrize("bias", [False, True])
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_contiguous_linear(self, device, bias, dtype):
        x, w, b = self.inputs(device, dtype)
        fn = lambda x, w, b: token_linear(x, w, b if bias else None).relu().contiguous()  # noqa: E731
        code = self.check(fn, x, w, b, rewrites=1, dtype=dtype)
        # fp32 unfuses the baddbmm bias into its pointwise user, like addmm
        self.assertRegex(code, r"extern_kernels\.(bmm|baddbmm)\(")
        self.assertNotIn("extern_kernels.mm(", code)

    @parametrize("bias_shape", [(M,), (1, M)])
    def test_addmm(self, device, bias_shape):
        x, w, _ = self.inputs(device)
        b = torch.randn(bias_shape, device=device)

        def fn(x, w, b):
            t = x.permute(0, 2, 1).reshape(B * D, N)
            return consume(torch.addmm(b, t, w.t()).view(B, D, M).permute(0, 2, 1))

        self.check(fn, x, w, b, rewrites=1)

    @parametrize("layout", ["sliced", "permuted", "offset"])
    def test_non_contiguous_input(self, device, layout):
        _, w, b = self.inputs(device)
        if layout == "sliced":
            x = torch.randn(B, N, D + 8, device=device)[:, :, :D]
        elif layout == "permuted":
            x = torch.randn(N, B, D, device=device).transpose(0, 1)
        else:
            x = torch.randn(B + 1, N, D, device=device)[1:]
        self.check(lambda x, w, b: consume(token_linear(x, w, b)), x, w, b, rewrites=1)

    def test_dynamic_batch(self, device):
        # Production exports a symbolic batch; the rewrite must not guard on it.
        def fn(x, w, b):
            return consume(token_linear(x, w, b))

        x, w, b = self.inputs(device)
        torch._dynamo.mark_dynamic(x, 0)
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=cnt)
        with (
            torch.no_grad(),
            config.patch(token_linear_bmm_rewrite=True, force_disable_caches=True),
        ):
            for xi in (x, torch.randn(B + 3, N, D, device=device)):
                self.assertEqual(compiled(xi, w, b), fn(xi, w, b), **TOL[x.dtype])
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 1)

    @parametrize("bias", [False, True])
    def test_dynamic_out_features(self, device, bias):
        # A symbolic M would need a guard for the bias gate (M <= N) and raw SymInts in the new
        # nodes' args; the rewrite bails instead, and adds no guard
        def fn(x, w, b):
            return consume(token_linear(x, w, b if bias else None))

        x = torch.randn(B, N, D, device=device)
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=cnt)
        with (
            torch.no_grad(),
            config.patch(token_linear_bmm_rewrite=True, force_disable_caches=True),
        ):
            for m in (M, N + 8):
                w = torch.randn(m, N, device=device) / N**0.5
                b = torch.randn(m, device=device)
                torch._dynamo.mark_dynamic(w, 0)
                torch._dynamo.mark_dynamic(b, 0)
                self.assertEqual(compiled(x, w, b), fn(x, w, b), **TOL[x.dtype])
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 0)

    def test_dynamic_token_dim(self, device):
        x, w, b = self.inputs(device)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(w, 1)
        self.check(lambda x, w, b: consume(token_linear(x, w, b)), x, w, b, rewrites=0)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_pointwise_producer(self, device, dtype):
        # The copy of x fuses into the kernel computing x, so the rewrite saves no bytes
        x, w, b = self.inputs(device, dtype)
        fn = lambda x, w, b: consume(token_linear(F.gelu(x), w, b))  # noqa: E731
        self.check(fn, x, w, b, rewrites=0, dtype=dtype)

    def test_pointwise_producer_behind_view(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            x = F.gelu(x.reshape(B, N * D)).view(B, N, D)
            return consume(token_linear(x, w, b))

        self.check(fn, x, w, b, rewrites=0)

    def test_reduction_producer(self, device):
        # Unlike a pointwise producer, a reduction doesn't absorb the copy for free
        _, w, b = self.inputs(device)
        x = torch.randn(B, N, D, 8, device=device)
        fn = lambda x, w, b: consume(token_linear(x.sum(-1), w, b))  # noqa: E731
        self.check(fn, x, w, b, rewrites=1)

    @parametrize("bias", [False, True])
    def test_shared_pointwise_producer(self, device, bias):
        # x also feeds a GEMM, so it is written either way; the fused copy costs its write, N * D.
        # N * D > 2 * N * M / C holds without a bias, but not with its 1.5 * M * D on top (bf16 keeps
        # the baddbmm's bias fused).
        dtype = torch.bfloat16
        x, _, _ = self.inputs(device, dtype)
        w = torch.randn(N, N, device=device, dtype=dtype) / N**0.5
        b = torch.randn(N, device=device, dtype=dtype)
        w2 = torch.randn(D, D, device=device, dtype=dtype)

        def fn(x, w, b, w2):
            x = F.gelu(x)
            return consume(token_linear(x, w, b if bias else None)), x @ w2

        self.check(fn, x, w, b, w2, rewrites=int(not bias), dtype=dtype)

    def test_flag_off(self, device):
        x, w, b = self.inputs(device)
        with torch.no_grad(), config.patch(token_linear_bmm_rewrite=False):
            torch.compile(lambda x, w, b: token_linear(x, w, b) * 2)(x, w, b)
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 0)

    def test_chained_linear(self, device):
        # token linear -> transpose back -> feature linear; both copies go away
        x, w, b = self.inputs(device)
        w2 = torch.randn(32, D, device=device)

        def fn(x, w, b, w2):
            return F.linear(token_linear(x, w, b).contiguous(), w2)

        code = self.check(fn, x, w, b, w2, rewrites=1, copies_removed=1)
        self.assertNotIn("clone", code)

    def test_two_linears_share_copy(self, device):
        # two token linears read one copy, and one of them has K padded by pad_mm
        x, w, b = self.inputs(device)
        w2 = torch.randn(8, N + 2, device=device)
        w3 = torch.randn(8, N, device=device)

        def fn(x, w, w2, w3):
            t = x.transpose(1, 2).contiguous().view(B * D, N)
            y = torch.mm(t, w.t()).view(B, D, M).transpose(1, 2)
            z = torch.mm(F.pad(t, (0, 2)), w2.t()).view(B, D, 8).transpose(1, 2)
            z3 = torch.mm(F.pad(t, (0, 2)), F.pad(w3.t(), (0, 0, 0, 2)))
            z3 = z3.view(B, D, 8).transpose(1, 2).sigmoid()
            return (y + 1).contiguous(), (z - 1).contiguous(), z3.contiguous()

        self.check(fn, x, w, w2, w3, rewrites=3)

    def test_cat_weight(self, device):
        # the weight and bias are cats of parameters
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            h = M // 2
            wc = torch.cat([w[:h], 2 * w[:h]], 0)
            bc = torch.cat([b[:h], b[:h]], 0)
            return token_linear(x, wc, bc)[:, :h].sigmoid().contiguous()

        self.check(fn, x, w, b, rewrites=1)

    def test_multi_head_view_chain(self, device):
        # the transposed-back result is split into heads by views and copied into graph
        # outputs, and one head also feeds a GEMM. The output copies must stay.
        x, w, b = self.inputs(device)
        w2 = torch.randn(32, 8 * D, device=device)

        def fn(x, w, b, w2):
            y = F.linear(x.transpose(1, 2).contiguous(), w, b)
            h1 = y[:, :, :8].transpose(1, 2).reshape(B, 1, 8, D).permute(1, 0, 2, 3)
            h2 = y[:, :, 8:16].transpose(1, 2).reshape(B, 1, 8, D).permute(1, 0, 2, 3)
            h1 = h1.contiguous().reshape(1, B, 8 * D)
            return h1, h2.contiguous().reshape(1, B, 8 * D), F.linear(h1, w2)

        self.check(fn, x, w, b, w2, rewrites=1)

    def test_copy_kept_when_view_breaks(self, device):
        # Without the copy, the reshape feeding the second GEMM would itself have to copy
        x, w, b = self.inputs(device)
        w2 = torch.randn(32, D, device=device)

        def fn(x, w, b, w2):
            y = token_linear(x, w, b)[:, : M // 2]
            return torch.mm(y.contiguous().reshape(B * M // 2, D), w2.t())

        self.check(fn, x, w, b, w2, rewrites=1, copies_removed=0)

    def test_copy_with_other_users(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            t = x.transpose(1, 2).contiguous()
            return consume(F.linear(t, w, b).transpose(1, 2)), t * 2

        self.check(fn, x, w, b, rewrites=0)

    def test_not_transposed_back(self, device):
        # MLP-Mixer style: the token linear feeds an activation in [B, D, M] layout
        x, w, b = self.inputs(device)
        w2 = torch.randn(N, M, device=device)

        def fn(x, w, b, w2):
            y = F.gelu(F.linear(x.transpose(1, 2).contiguous(), w, b))
            return F.linear(y, w2).transpose(1, 2)

        self.check(fn, x, w, b, w2, rewrites=0)

    @parametrize("case", ["no_sites", "dry_run_rejects"])
    def test_pattern_count_without_rewrite(self, device, case):
        # Transpose copies that are not token linears, or whose rewrite the dry run rejects (here: the
        # result is a graph output), must not show up as pattern matches
        x, w, b = self.inputs(device)
        if case == "no_sites":
            fn = lambda x, w, b: F.gelu(token_linear(x, w, b).transpose(1, 2))  # noqa: E731
        else:
            fn = token_linear
        matches = []
        for flag in (False, True):
            counters.clear()
            torch._dynamo.reset()
            with torch.no_grad(), config.patch(token_linear_bmm_rewrite=flag):
                torch.compile(fn)(x, w, b)
            matches.append(counters["inductor"]["pattern_matcher_count"])
        self.assertEqual(matches[0], matches[1])
        self.assertEqual(counters["inductor"]["token_linear_bmm_rewrite"], 0)

    @parametrize("consumer", ["view", "pointwise"])
    def test_transposed_back_into_output(self, device, consumer):
        # The output keeps its original (transposed) strides, so the rewrite would only move the
        # transpose into the output kernel
        fn = (
            token_linear
            if consumer == "view"
            else lambda x, w, b: token_linear(x, w, b) * 2
        )
        self.check(fn, *self.inputs(device), rewrites=0)

    @parametrize("d", [16, 31, 32])
    def test_thin_feature_dim(self, device, d):
        def fn(x, w):
            return consume((x.transpose(1, 2).contiguous() @ w.t()).transpose(1, 2))

        x, w, _ = self.inputs(device, torch.bfloat16, d=d)
        self.check(fn, x, w, rewrites=int(d >= 32), dtype=torch.bfloat16)

    @parametrize("tf32", [False, True])
    def test_fp32_cuda_core_feature_dim(self, device, tf32):
        # Without TF32 an fp32 site needs D to be a multiple of the 64-wide CUDA-core GEMM tile
        x, w, _ = self.inputs(device, d=96)
        fn = lambda x, w: consume(token_linear(x, w))  # noqa: E731
        with tf32_on(self) if tf32 else tf32_off():
            self.check(fn, x, w, rewrites=int(tf32), tol=TOL[torch.float16])

    @parametrize("bias", [False, True])
    @parametrize("m", [48, 56])
    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_byte_model_bias(self, device, bias, m, dtype):
        # Where Inductor keeps the baddbmm's bias fused (16-bit), the bias written and re-read over its
        # [B, M, D] output counts as 1.5 * M * D: 2 * N * D > 2 * N * M / C + 1.5 * M * D holds for
        # M < 52 here. In fp32 Inductor moves the bias into the pointwise consumer, so it costs nothing.
        x, _, _ = self.inputs(device, dtype)
        w = torch.randn(m, N, device=device, dtype=dtype) / N**0.5
        b = torch.randn(m, device=device, dtype=dtype)
        fn = lambda x, w, b: consume(token_linear(x, w, b if bias else None))  # noqa: E731
        fires = not bias or m < 52 or dtype == torch.float32
        self.check(fn, x, w, b, rewrites=int(fires), dtype=dtype)

    @parametrize("m", [48, 56])
    def test_fp32_bias_without_pointwise_consumer(self, device, m):
        # The result feeds a reduction, so Inductor keeps the fp32 baddbmm's bias fused, and it counts
        x, _, _ = self.inputs(device)
        w = torch.randn(m, N, device=device) / N**0.5
        b = torch.randn(m, device=device)
        fn = lambda x, w, b: token_linear(x, w, b).sum(-1)  # noqa: E731
        self.check(fn, x, w, b, rewrites=int(m < 52))

    def test_views_alias_rewritten_storage(self, device):
        # y[:, 0, 0] keeps its strides after the rewrite but now views the bmm result. Its fake tensor
        # must alias the bmm's storage, not the erased mm's: reinplacing decides by storage identity.
        x, w, _ = self.inputs(device)
        stale = []

        def check_views(graph):
            for n in graph.nodes:
                schema = getattr(n.target, "_schema", None)
                if schema is None or schema.is_mutable or not schema.returns:
                    continue
                if schema.returns[0].alias_info is None:
                    continue
                if get_storage(n.meta["val"]) != get_storage(n.args[0].meta["val"]):
                    stale.append(n.format_node())

        def fn(x, w):
            y = token_linear(x, w)
            return y[:, 0, 0] + 1, consume(y)

        with config.patch(post_grad_custom_post_pass=check_views):
            self.check(fn, x, w, rewrites=1)
        self.assertEqual(stale, [])

    def test_as_strided_user(self, device):
        # as_strided reads the storage of its input, whose layout the rewrite would change
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            return torch.as_strided(token_linear(x, w, b), (B, M, D), (M * D, D, 1)) + 1

        self.check(fn, x, w, b, rewrites=0)

    def test_bias_add_with_alpha(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            y = torch.matmul(x.transpose(1, 2).contiguous(), w.t())
            return consume(torch.add(y, b, alpha=3).transpose(1, 2))

        self.check(fn, x, w, b, rewrites=0)

    @torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
    def test_data_dependent_consumer(self, device):
        # Re-running y[mask] in the dry run would allocate a fresh unbacked size that the graph's
        # unbacked_bindings don't name, so the rewrite is skipped
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            y = token_linear(x, w, b)
            return y[y > 0].sum()

        self.check(fn, x, w, b, rewrites=0)

    def test_bias_defined_after_gemm(self, device):
        # The bias of the add after the reshape is computed after the mm; the new nodes must not
        # use it before its definition (pattern passes run before the graph is re-sorted)
        x, w, b = self.inputs(device)
        use_before_def = []

        def check_order(graph):
            seen = set()
            for n in graph.nodes:
                use_before_def.extend(a for a in n.all_input_nodes if a not in seen)
                seen.add(n)

        def fn(x, w, b):
            y = x.transpose(1, 2).contiguous() @ w.t()
            return consume((y + b * 2).transpose(1, 2))

        with config.patch(post_grad_custom_post_pass=check_order):
            self.check(fn, x, w, b, rewrites=1)
        self.assertEqual(use_before_def, [])

    def test_negative_k_pad(self, device):
        # A negative pad crops K; it is not pad_mm's zero padding
        x, w, _ = self.inputs(device)

        def fn(x, w):
            t = x.transpose(1, 2).contiguous().view(B * D, N)
            y = torch.mm(F.pad(t, (0, -2)), w[:, :-2].t())
            return consume(y.view(B, D, M).transpose(1, 2))

        self.check(fn, x, w, rewrites=0)


class TestTokenLinearBmmGates(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    @unittest.skipIf(not torch.backends.cuda.is_built(), "needs fake CUDA tensors")
    def test_only_cuda_fires(self):
        # MTIA, XPU and MPS count as GPUs in Inductor (is_gpu) but are unmeasured. Trace with fake
        # CUDA tensors, then relabel the device, since those backends aren't built here.
        def fn(x, w):
            return consume(token_linear(x, w))

        fired = {}
        for device in ("cuda", "xpu", "mtia", "mps", "cpu"):
            counters.clear()
            with FakeTensorMode():
                x = torch.randn(B, N, D, device="cuda")
                w = torch.randn(M, N, device="cuda")
            gm = make_fx(fn, decomposition_table=select_decomp_table())(x, w)
            for n in gm.graph.nodes:
                if isinstance(n.meta.get("val"), torch.Tensor):
                    n.meta["val"].fake_device = torch.device(device)
            token_linear_pass.TOKEN_LINEAR_PASS.apply(gm.graph)
            fired[device] = counters["inductor"]["token_linear_bmm_rewrite"]
        self.assertEqual(fired, {"cuda": 1, "xpu": 0, "mtia": 0, "mps": 0, "cpu": 0})

    def test_dry_run_rejects_mutating_op(self):
        def f(x):
            y = x.t()
            y.unsqueeze_(0)
            return (y + 1).sum()

        gm = make_fx(f, tracing_mode="fake")(torch.randn(4, 8))
        t = next(n for n in gm.graph.nodes if n.target is torch.ops.aten.t.default)
        # the same values in a different layout, as after the rewrite
        new_t = t.meta["val"].contiguous()
        self.assertIsNone(token_linear_pass._propagate({t: new_t}))


instantiate_device_type_tests(TestTokenLinearBmm, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
