# Owner(s): ["module: inductor"]
import unittest
from unittest import mock

import torch
import torch._inductor.fx_passes.post_grad as post_grad
import torch._inductor.fx_passes.strided_mm_to_bmm as strided_mm_to_bmm
import torch.nn.functional as F
from torch import nn
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.custom_graph_pass import CustomGraphPass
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
        # is used by the weight gradient too. Both GEMMs match and bail on the copy's other user.
        mod = TokenMixer(N, M, bias=True).to(device)
        spy = mock.Mock(wraps=strided_mm_to_bmm._gemms_on_copy)
        with mock.patch.object(strided_mm_to_bmm, "_gemms_on_copy", spy):
            x = torch.randn(B, N, D, device=device)
            self.check_training(mod, x, list(mod.parameters()), rewrites=0)
        self.assertEqual(spy.call_count, 2)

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

    def test_custom_post_grad_pass_sees_traced_gemm(self, device):
        # post_grad_custom_post_pass matchers (e.g. an out-of-tree out_proj fold over
        # out_proj(q[:, 32 * i : 32 * (i + 1)].contiguous())) see the GEMM as traced, and it is still
        # rewritten: addmm(bias, view(clone(q slice), [B * R, K]), permute(W)).
        dtype = torch.float16
        lin = nn.Linear(256, 128, device=device, dtype=dtype).eval()
        fn = lambda q: lin(q[:, 32:64].contiguous())  # noqa: E731
        q = torch.randn(B, 150, 256, device=device, dtype=dtype)
        seen = []
        aten = torch.ops.aten
        views = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)

        class Spy(CustomGraphPass):
            def __call__(self, graph):
                # a copy: later passes may erase these nodes, which clears their args
                g = torch.fx.Graph()
                g.graph_copy(graph, {})
                seen.extend(
                    n
                    for n in g.nodes
                    if n.target in (aten.addmm.default, aten.baddbmm.default)
                )

            def uuid(self):
                return None

        with config.patch(post_grad_custom_post_pass=Spy()):
            self.check(fn, q, rewrites=1, dtype=dtype)
        (gemm,) = seen
        bias, x, w = gemm.args
        self.assertEqual(bias.op, "placeholder")
        self.assertEqual(gemm.target, aten.addmm.default)
        self.assertIn(x.target, views)
        self.assertEqual(x.args[0].target, aten.clone.default)
        self.assertEqual(x.args[0].args[0].target, aten.slice.Tensor)
        self.assertEqual(w.target, aten.permute.default)
        self.assertEqual(w.args[0].op, "placeholder")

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

    @parametrize("bias_shape", [None, (M,), (1, M)])
    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_addmm(self, device, bias_shape, dtype):
        # A bias inside the GEMM stays inside it (baddbmm) only where Inductor doesn't move it into
        # the pointwise consumer, i.e. for 16-bit dtypes
        x, w, _ = self.inputs(device, dtype)
        b = bias_shape and torch.randn(bias_shape, device=device, dtype=dtype)

        def fn(x, w, b):
            t = x.transpose(1, 2).reshape(B * D, N)
            y = torch.mm(t, w.t()) if b is None else torch.addmm(b, t, w.t())
            return y.relu()

        code = self.check(fn, x, w, b, rewrites=1, dtype=dtype)
        op = "baddbmm" if b is not None and dtype != torch.float32 else "bmm"
        self.assertIn(f"extern_kernels.{op}(", code)
        self.assertNotIn("extern_kernels.mm(", code)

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

    @parametrize("form", ["col_stride_2", "scalar_expand"])
    def test_strided_weight(self, device, form):
        # with no unit stride in w, ATen's bmm would copy w.expand(B, K, M): B copies of the weight
        x, _, b = self.inputs(device)
        if form == "col_stride_2":
            w = param(torch.randn(M, 2 * N, device=device))
            fn = lambda x, w, b: token_linear(x, w[:, ::2], b)  # noqa: E731
        else:
            w = param(torch.tensor(0.1, device=device))
            fn = lambda x, w, b: token_linear(x, w.expand(M, N), b)  # noqa: E731
        self.check(fn, x, w, b, rewrites=0)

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
        # The byte model needs a static M; the rewrite bails without guarding on it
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
    @parametrize("producer", ["gelu", "gelu_view", "addmm", "sum", "shared"])
    def test_producer(self, device, producer, dtype):
        # The copy fuses into a pointwise kernel producing x and saves nothing: a gelu, also behind a
        # view, and an fp32 addmm, whose bias post_grad moves into a pointwise add. A reduction doesn't
        # absorb the copy. A producer with another user is written anyway, so its copy still saves its
        # write.
        x, w, b = self.inputs(device, dtype)
        w0 = torch.randn(D, D, device=device, dtype=dtype)
        b0 = torch.randn(D, device=device, dtype=dtype)
        if producer == "sum":
            x = torch.randn(B, N, D, 8, device=device, dtype=dtype)
        pre = {
            "gelu": F.gelu,
            "gelu_view": lambda x: F.gelu(x.reshape(B, N * D)).view(B, N, D),
            "addmm": lambda x: F.linear(x, w0, b0),
            "sum": lambda x: x.sum(-1),
            "shared": F.gelu,
        }[producer]
        fires = {"addmm": int(dtype == torch.bfloat16), "sum": 1, "shared": 1}

        def fn(x, w, b):
            t = pre(x)
            y = token_linear(t, w, b)
            return (y, t @ w0) if producer == "shared" else y

        self.check(fn, x, w, b, rewrites=fires.get(producer, 0), dtype=dtype)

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
    def test_pad_mm_pads_mm(self, device):
        # pad_mm runs first and pads K of the mm, which hides the copy: the GEMM stays a padded mm and
        # the weight is never expanded per batch
        x, w, b = self.inputs(device, n=N + 1)
        code = self.check(token_linear, x, w, b, rewrites=0)
        self.assertIn("extern_kernels.mm(", code)
        self.assertNotIn("extern_kernels.bmm(", code)
        self.assertIn(f"({B * D}, {N + 4})", code)

    def test_copy_with_other_users(self, device):
        x, w, b = self.inputs(device)

        def fn(x, w, b):
            t = x.transpose(1, 2).contiguous()
            return F.linear(t, w, b), t * 2

        self.check(fn, x, w, b, rewrites=0)

    @parametrize("bias", [False, True])
    def test_empty_out_features(self, device, bias):
        # M = 0: nothing to save, and the rewrite's view(-1, 0) would be ambiguous
        x, _, _ = self.inputs(device)
        w, b = (
            param(torch.randn(N, 0, device=device)),
            param(torch.randn(0, device=device)),
        )

        def fn(x, w, b):
            t = x.transpose(1, 2).reshape(B * D, N)
            return torch.addmm(b, t, w) if bias else torch.mm(t, w)

        self.check(fn, x, w, b, rewrites=0)

    @parametrize("d", [132, 136])
    def test_unaligned_rows_stride(self, device, d):
        # In the transposed layout the bmm reads T with a stride of R elements between columns, which
        # cuBLAS wants 16-byte aligned (H100, bf16, R = 132: a 264-byte stride loses 1.3-3.1x)
        x, w, _ = self.inputs(device, torch.bfloat16, d=d)
        self.check(token_linear, x, w, rewrites=int(d % 8 == 0), dtype=torch.bfloat16)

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

        def check_views(fake_tensor_updater, graph, **kwargs):
            for n in graph.nodes:
                schema = getattr(n.target, "_schema", None)
                if schema is None or schema.is_mutable or not schema.returns:
                    continue
                if schema.returns[0].alias_info is None:
                    continue
                if get_storage(n.meta["val"]) != get_storage(n.args[0].meta["val"]):
                    stale.append(n.format_node())
            return reinplace(fake_tensor_updater, graph, **kwargs)

        def fn(x, w):
            y = token_linear(x, w)
            return y[:, 0, 0] + 1, y * 2

        with mock.patch.object(post_grad, "reinplace_inplaceable_ops", check_views):
            self.check(fn, x, w, rewrites=1)
        self.assertEqual(stale, [])


class TestStridedMmToBmmXPU(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()

    def check(
        self, fn, *args, rewrites, dtype=torch.bfloat16, tol=None, extra_cfg=None
    ):
        cfg = dict(strided_mm_to_bmm=True, fx_graph_cache=False)
        if extra_cfg:
            cfg.update(extra_cfg)
        with torch.no_grad(), config.patch(**cfg):
            actual, code = run_and_get_code(torch.compile(fn), *args)
            expected = fn(*args)
        self.assertEqual(actual, expected, **(tol or TOL[dtype]))
        for a, e in zip(
            *(o if isinstance(o, tuple) else (o,) for o in (actual, expected))
        ):
            self.assertEqual(a.stride(), e.stride())
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], rewrites)
        return "\n".join(code)

    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_slice_default(self, device, dtype):
        # Row-major A (slice) @ col-major B fires on XPU default (oneDNN) for all float dtypes
        r, k = 64, 48
        h = torch.randn(B, r + 1, k, device=device, dtype=dtype)
        w = param(torch.randn(M, k, device=device, dtype=dtype) / k**0.5)
        code = self.check(
            lambda h, w: F.linear(h[:, :-1], w), h, w, rewrites=1, dtype=dtype
        )
        self.assertIn("extern_kernels.bmm(", code)
        self.assertNotIn("extern_kernels.mm(", code)
        self.assertIn(f"({B}, {k}, {M}), (0, 1, {k})", code)
        self.assertEqual(code.count("empty_strided_xpu("), 1)

    def test_transpose_batch_default(self, device):
        dtype = torch.bfloat16
        r = 64
        x = torch.randn(r, B, D, device=device, dtype=dtype)
        w = param(torch.randn(M, D, device=device, dtype=dtype) / D**0.5)
        b = param(torch.randn(M, device=device, dtype=dtype))
        fn = lambda x, w, b: F.linear(x.transpose(0, 1), w, b)  # noqa: E731
        code = self.check(fn, x, w, b, rewrites=1, dtype=dtype)
        self.assertIn("extern_kernels.bmm(", code)

    def test_transpose12_row_major_weight_default(self, device):
        # Col-major A @ row-major B avoids oneDNN's col-col slowdown and fires in default mode
        dtype = torch.bfloat16
        x = torch.randn(B, N, D, device=device, dtype=dtype)
        w = param(torch.randn(N, M, device=device, dtype=dtype) / N**0.5)
        fn = lambda x, w: torch.mm(x.transpose(1, 2).contiguous().view(-1, N), w)  # noqa: E731
        code = self.check(fn, x, w, rewrites=1, dtype=dtype)
        self.assertIn("extern_kernels.bmm(", code)

    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_col_col_skipped_in_default(self, device, dtype):
        # Col-major A (transpose(1, 2)) @ col-major B (F.linear weight) hits a 1.8-6.5x slower
        # oneDNN bmm kernel, so XPU default mode skips it
        mod = TokenMixer(N, M, bias=True).to(device, dtype).eval()
        x = torch.randn(B, N, D, device=device, dtype=dtype)
        self.check(mod, x, rewrites=0, dtype=dtype)

    @parametrize("m", [250, 260])
    def test_byte_model_weight_reads_default(self, device, m):
        # XPU default uses C = 8: 2 * R * K > 2 * K * M / 8 iff M < 8 * R = 256 (R = 32)
        dtype = torch.bfloat16
        h = torch.randn(B, 33, D, device=device, dtype=dtype)
        w = param(torch.randn(m, D, device=device, dtype=dtype) / D**0.5)
        self.check(
            lambda h, w: F.linear(h[:, :-1], w),
            h,
            w,
            rewrites=int(m < 256),
            dtype=dtype,
        )

    @parametrize("k,m,expected", [(64, 64, 0), (128, 64, 1)])
    def test_byte_model_addmm_bias_default(self, device, k, m, expected):
        # XPU default uses ADDMM_BIAS_COST = 2.0: 2 * R * K > 2 * K * M / 8 + 2.0 * R * M.
        # At R = 64, M = 64: K = 64 skips (8192 <= 1024 + 8192); K = 128 fires (16384 > 2048 + 8192).
        dtype = torch.bfloat16
        r = 64
        h = torch.randn(B, r + 1, k, device=device, dtype=dtype)
        w = param(torch.randn(m, k, device=device, dtype=dtype) / k**0.5)
        b = param(torch.randn(m, device=device, dtype=dtype))
        fn = lambda h, w, b: torch.addmm(b, h[:, :-1].contiguous().view(-1, k), w.t())  # noqa: E731
        self.check(fn, h, w, b, rewrites=expected, dtype=dtype)

    @parametrize("tf32", [False, True])
    def test_fp32_tf32_gate(self, device, tf32):
        # Without TF32 (mkldnn.allow_tf32=False), fp32 needs R % 64 == 0; R = 96 fires only with TF32
        r = 96
        h = torch.randn(B, r + 1, D, device=device, dtype=torch.float32)
        w = param(torch.randn(M, D, device=device, dtype=torch.float32) / D**0.5)
        with torch.backends.mkldnn.flags(enabled=True, allow_tf32=tf32):
            self.check(
                lambda h, w: F.linear(h[:, :-1], w),
                h,
                w,
                rewrites=int(tf32),
                dtype=torch.float32,
                tol=TOL[torch.float16],
            )

    def test_dynamic_batch(self, device):
        dtype = torch.bfloat16
        r = 64
        h = torch.randn(B, r + 1, D, device=device, dtype=dtype)
        w = param(torch.randn(M, D, device=device, dtype=dtype) / D**0.5)
        torch._dynamo.mark_dynamic(h, 0)
        cnt = CompileCounterWithBackend("inductor")
        fn = lambda h, w: F.linear(h[:, :-1], w)  # noqa: E731
        compiled = torch.compile(fn, backend=cnt)
        with (
            torch.no_grad(),
            config.patch(strided_mm_to_bmm=True, force_disable_caches=True),
        ):
            for hi in (h, torch.randn(B + 3, r + 1, D, device=device, dtype=dtype)):
                self.assertEqual(compiled(hi, w), fn(hi, w), **TOL[dtype])
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["strided_mm_to_bmm"], 1)

    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_max_autotune_col_col_and_addmm(self, device, dtype):
        # Under max-autotune with TRITON, XPU BMM templates handle col-major @ col-major natively
        # and fuse the 1D bias in the epilogue (addmm_bias_cost = 0.0).
        r, k, m = 64, 64, 64
        x = torch.randn(B, k, r, device=device, dtype=dtype)
        w = param(torch.randn(m, k, device=device, dtype=dtype) / k**0.5)
        b = param(torch.randn(m, device=device, dtype=dtype))

        def fn(x, w, b):
            return torch.addmm(b, x.transpose(1, 2).contiguous().view(-1, k), w.t())

        self.check(
            fn,
            x,
            w,
            b,
            rewrites=1,
            dtype=dtype,
            extra_cfg=dict(
                max_autotune_gemm=True, max_autotune_gemm_backends="TRITON,ATEN"
            ),
        )

    def test_max_autotune_fp32_col_col_still_skipped(self, device):
        # XPU descriptor BMM templates are bf16/fp16 only; fp32 col-col stays skipped even under
        # max-autotune to avoid oneDNN's 6.5x TF32 col-col slowdown.
        mod = TokenMixer(N, M, bias=False).to(device, torch.float32).eval()
        x = torch.randn(B, N, D, device=device, dtype=torch.float32)
        self.check(
            mod,
            x,
            rewrites=0,
            dtype=torch.float32,
            extra_cfg=dict(
                max_autotune_gemm=True, max_autotune_gemm_backends="TRITON,ATEN"
            ),
        )


class TestStridedMmToBmmGates(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @unittest.skipIf(
        not (torch.backends.cuda.is_built() or torch.xpu.is_available()),
        "needs fake CUDA or XPU tensors",
    )
    def test_supported_gpu_devices(self):
        # CUDA (including ROCm) and XPU fire; MTIA, MPS and CPU stay off.
        # Use a row-major A slice (R = 64, fp32) so both CUDA and XPU default cost models admit it.
        base_dev = "cuda" if torch.backends.cuda.is_built() else "xpu"
        fired = {}
        for device in ("cuda", "xpu", "mtia", "mps", "cpu"):
            counters.clear()
            with FakeTensorMode():
                h = torch.randn(B, 65, D, device=base_dev)
                w = torch.randn(M, D, device=base_dev, requires_grad=True)
            fn = lambda h, w: F.linear(h[:, :-1], w)  # noqa: E731
            gm = make_fx(fn, decomposition_table=select_decomp_table())(h, w)
            for n in gm.graph.nodes:
                if isinstance(n.meta.get("val"), torch.Tensor):
                    n.meta["val"].fake_device = torch.device(device)
            strided_mm_to_bmm.patterns.apply(gm)
            fired[device] = counters["inductor"]["strided_mm_to_bmm"]
        self.assertEqual(fired, {"cuda": 1, "xpu": 1, "mtia": 0, "mps": 0, "cpu": 0})


instantiate_device_type_tests(TestStridedMmToBmm, globals(), only_for="cuda")
instantiate_device_type_tests(
    TestStridedMmToBmmXPU, globals(), only_for="xpu", allow_xpu=True
)

if __name__ == "__main__":
    run_tests()
