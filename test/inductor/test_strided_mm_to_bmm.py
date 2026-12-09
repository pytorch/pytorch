# Owner(s): ["module: inductor"]
import unittest
from unittest import mock

import torch
import torch._inductor.fx_passes.post_grad as post_grad
import torch._inductor.fx_passes.strided_mm_to_bmm as strided_mm_to_bmm_pass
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
from torch.testing._internal.common_utils import HardwareClassification, parametrize


B, N, D, M = 4, 40, 64, 24
TOL = {
    torch.float32: dict(atol=1e-4, rtol=1e-4),
    torch.bfloat16: dict(atol=2e-2, rtol=2e-2),
    torch.float16: dict(atol=2e-3, rtol=2e-3),
}


def token_linear(x, w, b=None):
    """Linear over dim 1 of x [B, N, D], transposed back: [B, M, D]."""
    return F.linear(x.transpose(1, 2), w, b).transpose(1, 2)


def param(t):
    # With a weight that requires grad, matmul folds the batch of a 3D input into the rows of one mm
    # even under no_grad, which needs a copy of a non-contiguous input; otherwise it emits a bmm.
    return t.requires_grad_()


class TokenMixer(nn.Module):
    # ResMLP / gMLP token mixing with a residual
    def __init__(self, n, m, bias):
        super().__init__()
        self.lin = nn.Linear(n, m, bias=bias)

    def forward(self, x):
        y = self.lin(x.transpose(1, 2)).transpose(1, 2)
        return x[:, : self.lin.out_features] + y


class TestStridedMmToBmm(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    def check(self, fn, *args, rewrites, dtype=torch.float32, tol=None):
        with (
            torch.no_grad(),
            config.patch(strided_mm_to_bmm=True, fx_graph_cache=False),
        ):
            actual, code = run_and_get_code(torch.compile(fn), *args)
            expected = fn(*args)
        self.assertEqual(actual, expected, **(tol or TOL[dtype]))
        for a, e in zip(
            *(o if isinstance(o, tuple) else (o,) for o in (actual, expected))
        ):
            self.assertEqual(a.stride(), e.stride())
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], rewrites)
        return "\n".join(code)

    def inputs(self, device, dtype=torch.float32, n=N, d=D, m=M):
        x = torch.randn(B, n, d, device=device, dtype=dtype)
        w = torch.randn(m, n, device=device, dtype=dtype) / n**0.5
        b = torch.randn(m, device=device, dtype=dtype)
        return x, param(w), param(b)

    @parametrize("bias", [False, True])
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_nn_linear(self, device, bias, dtype):
        mod = TokenMixer(N, M, bias).to(device, dtype).eval()
        x = torch.randn(B, N, D, device=device, dtype=dtype)
        code = self.check(mod, x, rewrites=1, dtype=dtype)
        # x is read in place and the weight through a stride-0 view; the bias add (nn.Linear adds it
        # after the reshape) and the residual stay one pointwise kernel after the bmm
        self.assertIn("extern_kernels.bmm(", code)
        self.assertNotIn("extern_kernels.mm(", code)
        self.assertIn(f"({B}, {N}, {M}), (0, 1, {N})", code)
        self.assertNotIn(f"empty_strided_cuda(({B}, {N}, {M})", code)
        self.assertEqual(code.count("@triton.jit"), 1)

    def check_training(self, fn, x, params, *, rewrites):
        inputs = (x.requires_grad_(), *params)
        with config.patch(strided_mm_to_bmm=True, force_disable_caches=True):
            actual = torch.autograd.grad(torch.compile(fn)(x).sum(), inputs)
        expected = torch.autograd.grad(fn(x).sum(), inputs)
        self.assertEqual(actual, expected, **TOL[x.dtype])
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], rewrites)

    def test_training_copy_saved_for_backward(self, device):
        # The copy is also the weight gradient's operand, so it stays; the grad copy feeding dy @ W
        # is used by the weight gradient too
        mod = TokenMixer(N, M, bias=True).to(device)
        matched = []
        match_gemms = strided_mm_to_bmm_pass._match_gemms

        def spy(clone, K):
            gemms = match_gemms(clone, K)
            matched.append(gemms is not None)
            return gemms

        with mock.patch.object(strided_mm_to_bmm_pass, "_match_gemms", spy):
            x = torch.randn(B, N, D, device=device)
            self.check_training(mod, x, list(mod.parameters()), rewrites=0)
        self.assertEqual(matched, [False, False])

    def test_training_frozen_weight_backward(self, device):
        # A frozen channel linear before a token linear: in the backward only dx = dy @ W reads the copy
        # of dy, the token linear's input gradient transposed back, which comes from an mm. R = 64
        # passes the fp32 CUDA-core guard.
        x, w, b = self.inputs(device, n=D)
        fc = nn.Linear(D, D, device=device).requires_grad_(False)
        fn = lambda x: token_linear(fc(x), w, b)  # noqa: E731
        self.check_training(fn, x, [w, b], rewrites=1)

    def test_strict_numerics_does_not_fire(self, device):
        # The bmm gets a different cuBLAS kernel than eager's mm, so fp32 would differ in the last bits
        fc = nn.Linear(512, 512, device=device)
        x = torch.randn(32, 512, 128, device=device)
        fn = lambda t: t + fc(t.transpose(1, 2)).transpose(1, 2)  # noqa: E731
        with (
            torch.no_grad(),
            config.patch(numerics="strict", strided_mm_to_bmm=True),
        ):
            self.assertEqual(torch.compile(fn)(x), fn(x), atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 0)

    @config.patch(freezing=True)
    def test_freezing(self, device):
        mod = TokenMixer(N, M, bias=True).to(device).eval()
        self.check(mod, torch.randn(B, N, D, device=device), rewrites=1)

    def test_aoti(self, device):
        mod = TokenMixer(N, M, bias=True).to(device).eval()
        x = torch.randn(B, N, D, device=device)
        with (
            torch.no_grad(),
            config.patch(strided_mm_to_bmm=True, force_disable_caches=True),
        ):
            ep = torch.export.export(mod, (x,))
            path = torch._inductor.aoti_compile_and_package(ep)
            actual = torch._inductor.aoti_load_package(path)(x)
            self.assertEqual(actual, mod(x), **TOL[x.dtype])
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 1)

    def test_slice(self, device):
        # fc(h[:, :-1]): the batch and the rows don't merge into one stride
        dtype = torch.bfloat16
        h = torch.randn(B, N + 1, D, device=device, dtype=dtype)
        w = param(torch.randn(M, D, device=device, dtype=dtype))
        self.check(lambda h, w: F.linear(h[:, :-1], w), h, w, rewrites=1, dtype=dtype)

    def test_transpose_batch(self, device):
        dtype = torch.bfloat16
        x = torch.randn(N, B, D, device=device, dtype=dtype)
        w = param(torch.randn(M, D, device=device, dtype=dtype))
        b = param(torch.randn(M, device=device, dtype=dtype))
        fn = lambda x, w, b: F.linear(x.transpose(0, 1), w, b)  # noqa: E731
        self.check(fn, x, w, b, rewrites=1, dtype=dtype)

    def test_head_split(self, device):
        # token mixing per head: the rows are (heads, head dim), which merge into one stride
        x, w, b = self.inputs(device, d=2 * D)

        def fn(x, w, b):
            return F.linear(x.view(B, N, 2, D).permute(0, 2, 3, 1), w, b).sum(-2)

        self.check(fn, x, w, b, rewrites=1)

    @parametrize("bias", [False, True])
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_addmm(self, device, bias, dtype):
        # A bias inside the GEMM stays inside it (baddbmm) only where Inductor doesn't move it into
        # the pointwise consumer, i.e. for 16-bit dtypes
        x, w, b = self.inputs(device, dtype)

        def fn(x, w, b):
            t = x.transpose(1, 2).contiguous()
            return F.linear(t, w, b).relu()

        code = self.check(fn, x, w, b if bias else None, rewrites=1, dtype=dtype)
        op = "baddbmm" if bias and dtype != torch.float32 else "bmm"
        self.assertIn(f"extern_kernels.{op}(", code)
        self.assertNotIn("extern_kernels.mm(", code)

    @parametrize("bias_shape", [(M,), (1, M)])
    def test_explicit_addmm(self, device, bias_shape):
        x, w, _ = self.inputs(device, torch.bfloat16)
        b = torch.randn(bias_shape, device=device, dtype=torch.bfloat16)

        def fn(x, w, b):
            t = x.permute(0, 2, 1).reshape(B * D, N)
            return torch.addmm(b, t, w.t()).view(B, D, M).permute(0, 2, 1)

        code = self.check(fn, x, w, b, rewrites=1, dtype=torch.bfloat16)
        self.assertIn("extern_kernels.baddbmm(", code)

    def test_bias_add_with_alpha(self, device):
        # the add after the reshape is left alone
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            y = torch.matmul(x.transpose(1, 2), w.t())
            return torch.add(y, b, alpha=3).transpose(1, 2)

        code = self.check(fn, x, w, b, rewrites=1)
        self.assertIn("extern_kernels.bmm(", code)

    @parametrize("layout", ["sliced", "permuted", "offset"])
    def test_non_contiguous_input(self, device, layout):
        _, w, b = self.inputs(device)
        if layout == "sliced":
            x = torch.randn(B, N, D + 8, device=device)[:, :, :D]
        elif layout == "permuted":
            x = torch.randn(N, B, D, device=device).transpose(0, 1)
        else:
            x = torch.randn(B + 1, N, D, device=device)[1:]
        # permuted: x.transpose(1, 2) folds into a [B * D, N] view, so there is no copy to remove
        self.check(token_linear, x, w, b, rewrites=int(layout != "permuted"))

    def test_strided_k(self, device):
        # T views as [B, R, K], but with K not unit-stride the bmm would copy it anyway
        dtype = torch.bfloat16
        h = torch.randn(B, N + 1, 2 * D, device=device, dtype=dtype)
        w = param(torch.randn(M, D, device=device, dtype=dtype))
        fn = lambda h, w: F.linear(h[:, :-1, ::2], w)  # noqa: E731
        self.check(fn, h, w, rewrites=0, dtype=dtype)

    def test_dynamic_batch(self, device):
        # Production exports a symbolic batch; the rewrite must not guard on it
        x, w, b = self.inputs(device)
        torch._dynamo.mark_dynamic(x, 0)
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(token_linear, backend=cnt)
        with (
            torch.no_grad(),
            config.patch(strided_mm_to_bmm=True, force_disable_caches=True),
        ):
            for xi in (x, torch.randn(B + 3, N, D, device=device)):
                expected = token_linear(xi, w, b)
                self.assertEqual(compiled(xi, w, b), expected, **TOL[x.dtype])
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 1)

    def test_dynamic_out_features(self, device):
        # A symbolic M would need sym_size nodes for the new view sizes; the rewrite bails instead
        x = torch.randn(B, N, D, device=device)
        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(token_linear, backend=cnt)
        with (
            torch.no_grad(),
            config.patch(strided_mm_to_bmm=True, force_disable_caches=True),
        ):
            for m in (M, N + 8):
                w = param(torch.randn(m, N, device=device) / N**0.5)
                b = param(torch.randn(m, device=device))
                torch._dynamo.mark_dynamic(w, 0)
                torch._dynamo.mark_dynamic(b, 0)
                expected = token_linear(x, w, b)
                self.assertEqual(compiled(x, w, b), expected, **TOL[x.dtype])
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 0)

    def test_dynamic_token_dim(self, device):
        x, w, b = self.inputs(device)
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(w, 1)
        self.check(token_linear, x, w, b, rewrites=0)

    @parametrize("m", [500, 520])
    def test_byte_model_weight_reads(self, device, m):
        # The rewrite fires when the weight re-reads, 2 * K * M / C, cost less than the copy of x,
        # 2 * R * K, i.e. M < C * R = 512 here
        dtype = torch.bfloat16
        x, w, _ = self.inputs(device, dtype, d=32, m=m)
        self.check(token_linear, x, w, rewrites=int(m < 512), dtype=dtype)

    @parametrize("form", ["addmm", "add"])
    @parametrize("m", [48, 56])
    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_byte_model_bias(self, device, form, m, dtype):
        # An addmm whose bias post_grad keeps in the GEMM (16-bit) becomes a baddbmm that keeps it,
        # which writes the broadcast bias and reads it back: 1.5 * R * M on top of the weight re-reads,
        # so 2 * R * K > 2 * K * M / C + 1.5 * R * M holds for M < 51 here. nn.Linear on the transposed
        # input adds the bias after the GEMM; that add stays as it is and costs nothing.
        x, w, b = self.inputs(device, dtype, m=m)
        if form == "addmm":
            t = lambda x: x.transpose(1, 2).contiguous()  # noqa: E731
        else:
            t = lambda x: x.transpose(1, 2)  # noqa: E731
        fn = lambda x, w, b: F.linear(t(x), w, b).relu()  # noqa: E731
        fires = form == "add" or dtype == torch.float32 or m < 51
        self.check(fn, x, w, b, rewrites=int(fires), dtype=dtype)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_pointwise_producer(self, device, dtype):
        # The copy of x fuses into the kernel computing x, so the rewrite saves no bytes
        x, w, b = self.inputs(device, dtype)
        fn = lambda x, w, b: token_linear(F.gelu(x), w, b)  # noqa: E731
        self.check(fn, x, w, b, rewrites=0, dtype=dtype)

    @parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_addmm_producer(self, device, dtype):
        # post_grad moves an fp32 addmm's bias into a pointwise add, which absorbs the copy
        x, w, b = self.inputs(device, dtype)
        w0 = torch.randn(D, D, device=device, dtype=dtype)
        b0 = torch.randn(D, device=device, dtype=dtype)
        fn = lambda x, w, b: token_linear(F.linear(x, w0, b0), w, b)  # noqa: E731
        self.check(fn, x, w, b, rewrites=int(dtype == torch.bfloat16), dtype=dtype)

    def test_pointwise_producer_behind_view(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            return token_linear(F.gelu(x.reshape(B, N * D)).view(B, N, D), w, b)

        self.check(fn, x, w, b, rewrites=0)

    def test_reduction_producer(self, device):
        # Unlike a pointwise producer, a reduction doesn't absorb the copy for free
        _, w, b = self.inputs(device)
        x = torch.randn(B, N, D, 8, device=device)
        self.check(lambda x, w, b: token_linear(x.sum(-1), w, b), x, w, b, rewrites=1)

    def test_shared_pointwise_producer(self, device):
        # x also feeds a GEMM, so it is written either way; the fused copy costs its write, R * K
        x, w, b = self.inputs(device, torch.bfloat16)
        w2 = torch.randn(D, D, device=device, dtype=torch.bfloat16)

        def fn(x, w, b, w2):
            x = F.gelu(x)
            return token_linear(x, w, b), x @ w2

        self.check(fn, x, w, b, w2, rewrites=1, dtype=torch.bfloat16)

    def test_flag_off(self, device):
        x, w, b = self.inputs(device)
        with torch.no_grad(), config.patch(strided_mm_to_bmm=False):
            torch.compile(token_linear)(x, w, b)
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 0)

    def test_stacked_blocks(self, device):
        # token mixing then channel mixing, twice: x of the second block is a residual add with two
        # users, so its copy costs a write, and both token linears fire
        x, w, b = self.inputs(device, m=N)
        w2 = param(torch.randn(D, D, device=device) / D**0.5)

        def fn(x, w, b, w2):
            for _ in range(2):
                x = x + token_linear(x, w, b)
                x = x + F.linear(x, w2)
            return x

        self.check(fn, x, w, b, w2, rewrites=2)

    def test_two_linears_share_copy(self, device):
        x, w, b = self.inputs(device)
        w2 = torch.randn(8, N, device=device)

        def fn(x, w, w2):
            t = x.transpose(1, 2).contiguous().view(B * D, N)
            y = torch.mm(t, w.t()).view(B, D, M)
            z = torch.mm(t, w2.t()).view(B, D, 8)
            return y + 1, z.sigmoid()

        self.check(fn, x, w, w2, rewrites=2)

    @config.patch(force_shape_pad=True)
    def test_pad_mm_pads_bmm(self, device):
        # The pass runs before pad_mm, which pads K of the bmm as it would have padded the mm's
        x, w, b = self.inputs(device, n=N + 1)
        code = self.check(token_linear, x, w, b, rewrites=1)
        self.assertIn("extern_kernels.bmm(", code)
        self.assertIn(f"({B}, {D}, {N + 4})", code)

    def test_copy_with_other_users(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            t = x.transpose(1, 2).contiguous()
            return F.linear(t, w, b), t * 2

        self.check(fn, x, w, b, rewrites=0)

    @parametrize("d", [16, 31, 32])
    def test_few_rows_per_batch(self, device, d):
        x, w, _ = self.inputs(device, torch.bfloat16, d=d)
        self.check(token_linear, x, w, rewrites=int(d >= 32), dtype=torch.bfloat16)

    @parametrize("tf32", [False, True])
    def test_fp32_cuda_core_rows(self, device, tf32):
        # Without TF32 an fp32 site needs R to be a multiple of the 64-wide CUDA-core GEMM tile
        x, w, _ = self.inputs(device, d=96)
        with tf32_on(self) if tf32 else tf32_off():
            self.check(token_linear, x, w, rewrites=int(tf32), tol=TOL[torch.float16])

    def test_views_alias_rewritten_storage(self, device):
        # Views of the mm's result keep their strides, but must alias the bmm's storage by the time
        # reinplacing (which decides by storage identity) runs; post_grad's FakeTensorUpdater does that
        x, w, _ = self.inputs(device)
        stale = []
        reinplace = post_grad.reinplace_inplaceable_ops

        def check_views(fake_tensor_updater, graph):
            for n in graph.nodes:
                schema = getattr(n.target, "_schema", None)
                if schema is None or schema.is_mutable or not schema.returns:
                    continue
                if schema.returns[0].alias_info is None:
                    continue
                if get_storage(n.meta["val"]) != get_storage(n.args[0].meta["val"]):
                    stale.append(n.format_node())
            return reinplace(fake_tensor_updater, graph)

        def fn(x, w):
            y = token_linear(x, w)
            return y[:, 0, 0] + 1, y * 2

        with mock.patch.object(post_grad, "reinplace_inplaceable_ops", check_views):
            self.check(fn, x, w, rewrites=1)
        self.assertEqual(stale, [])


class TestStridedMmToBmmGates(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    @unittest.skipIf(not torch.backends.cuda.is_built(), "needs fake CUDA tensors")
    def test_only_cuda_fires(self):
        # MTIA, XPU and MPS count as GPUs in Inductor (is_gpu) but are unmeasured. Trace with fake
        # CUDA tensors, then relabel the device, since those backends aren't built here.
        fired = {}
        for device in ("cuda", "xpu", "mtia", "mps", "cpu"):
            counters.clear()
            with FakeTensorMode():
                x = torch.randn(B, N, D, device="cuda")
                w = torch.randn(M, N, device="cuda", requires_grad=True)
            fn = lambda x, w: token_linear(x, w)  # noqa: E731
            gm = make_fx(fn, decomposition_table=select_decomp_table())(x, w)
            for n in gm.graph.nodes:
                if isinstance(n.meta.get("val"), torch.Tensor):
                    n.meta["val"].fake_device = torch.device(device)
            strided_mm_to_bmm_pass.strided_mm_to_bmm_pass(gm.graph)
            fired[device] = counters["inductor"]["strided_mm_to_bmm"]
        self.assertEqual(fired, {"cuda": 1, "xpu": 0, "mtia": 0, "mps": 0, "cpu": 0})


instantiate_device_type_tests(TestStridedMmToBmm, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
