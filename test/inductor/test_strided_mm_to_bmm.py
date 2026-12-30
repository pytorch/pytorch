# Owner(s): ["module: inductor"]
import contextlib
import unittest
from unittest import mock

import torch
import torch._inductor.fx_passes.post_grad as post_grad
import torch._inductor.fx_passes.strided_mm_to_bmm as strided_mm_to_bmm
import torch.nn.functional as F
from torch import nn
from torch._dynamo.device_interface import get_interface_for_device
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
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)
from torch.testing._internal.inductor_utils import IS_BIG_GPU


_ORIG_COST_MODEL = strided_mm_to_bmm._cost_model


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
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self):
        super().setUp()
        counters.clear()
        torch._dynamo.reset()
        # Exercise the end-to-end rewrite under one uniform cost model across accelerators;
        # XPU's backend-specific thresholds are covered in TestStridedMmToBmmGates.
        self.enterContext(
            mock.patch.object(
                strided_mm_to_bmm,
                "_cost_model",
                return_value=strided_mm_to_bmm._CUDA_COST_MODEL,
            )
        )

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
        self.assertNotIn(f"empty_strided_{self.device_type}(({B}, {N}, {M})", code)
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

    @unittest.skipIf(not IS_BIG_GPU, "templates require a big GPU")
    @config.patch(max_autotune_gemm=True, max_autotune_gemm_backends="TRITON")
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_max_autotune_col_col_and_addmm(self, device, dtype):
        r, k, m = 64, 64, 64
        x = torch.randn(B, k, r, device=device, dtype=dtype)
        w = param(torch.randn(m, k, device=device, dtype=dtype) / k**0.5)
        b = param(torch.randn(m, device=device, dtype=dtype))

        def fn(x, w, b):
            return torch.addmm(b, x.transpose(1, 2).contiguous().view(-1, k), w.t())

        # Restore the real _cost_model so XPU exercises _XPU_TRITON_COST_MODEL end to end
        # (at r = k = m = 64, _XPU_DEFAULT_COST_MODEL would reject both col-col and bias cost).
        with mock.patch.object(strided_mm_to_bmm, "_cost_model", _ORIG_COST_MODEL):
            code = self.check(fn, x, w, b, rewrites=1, dtype=dtype)
        self.assertIn("triton_tem_fused_baddbmm", code)
        self.assertNotIn("extern_kernels", code)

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

    # XPU enables batch_linear_lhs by default, which fuses the two mms before this pass runs
    @config.patch(post_grad_fusion_options={})
    def test_two_linears_share_copy(self, device):
        x, w, _ = self.inputs(device)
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
        mkldnn_ctx = (
            torch.backends.mkldnn.flags(
                enabled=None,
                deterministic=None,
                allow_tf32=tf32,
                fp32_precision=None,
            )
            if torch.backends.mkldnn.allow_tf32 is not None
            else contextlib.nullcontext()
        )
        with tf32_on(self) if tf32 else tf32_off(), mkldnn_ctx:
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


@instantiate_parametrized_tests
class TestStridedMmToBmmGates(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _apply(self, fn, make_inputs, target_device="xpu", cfg=None, big_gpu=True):
        counters.clear()
        with FakeTensorMode():
            args = make_inputs()
        gm = make_fx(fn, decomposition_table=select_decomp_table())(*args)
        gm.graph.eliminate_dead_code()
        for n in gm.graph.nodes:
            if isinstance(n.meta.get("val"), torch.Tensor):
                n.meta["val"].fake_device = torch.device(target_device)
        with (
            mock.patch.object(strided_mm_to_bmm, "is_big_gpu", return_value=big_gpu),
            config.patch({"strided_mm_to_bmm": True, **(cfg or {})}),
        ):
            strided_mm_to_bmm.patterns.apply(gm)
        return counters["inductor"]["strided_mm_to_bmm"]

    def test_supported_gpu_devices(self):
        # CUDA (including ROCm) and XPU fire; MTIA, MPS and CPU stay off.
        # Use a row-major A slice (R = 64, fp32) so both CUDA and XPU default cost models admit it.
        fired = {
            dev: self._apply(
                lambda h, w: F.linear(h[:, :-1], w),
                lambda: (
                    torch.randn(B, 65, D),
                    torch.randn(M, D, requires_grad=True),
                ),
                target_device=dev,
            )
            for dev in ("cuda", "xpu", "mtia", "mps", "cpu")
        }
        self.assertEqual(fired, {"cuda": 1, "xpu": 1, "mtia": 0, "mps": 0, "cpu": 0})

    @parametrize(
        "kind,dtype,r,k,m,tf32,cfg,expected",
        [
            # Row-major A (slice) @ col-major B fires on XPU default
            subtest(
                ("row_col", torch.bfloat16, 64, D, M, False, {}, 1),
                name="row_col_default",
            ),
            # Col-major A @ row-major B avoids oneDNN's col-col slowdown and fires
            subtest(
                ("col_row", torch.bfloat16, D, N, M, False, {}, 1),
                name="col_row_default",
            ),
            # Col-major A @ col-major B is skipped in XPU default mode (allow_col_col=False)
            subtest(
                ("col_col", torch.bfloat16, D, N, M, False, {}, 0),
                name="col_col_default_bf16",
            ),
            subtest(
                ("col_col", torch.float32, D, N, M, True, {}, 0),
                name="col_col_default_fp32",
            ),
            # XPU default C = 8: at R = 32, M < 8 * R = 256 fires (250) and >= 256 skips (260)
            subtest(
                ("row_col", torch.bfloat16, 32, D, 250, False, {}, 1),
                name="weight_reread_c8_fires",
            ),
            subtest(
                ("row_col", torch.bfloat16, 32, D, 260, False, {}, 0),
                name="weight_reread_c8_skips",
            ),
            # XPU default addmm_bias_cost = 2.0: 2*R*K > 2*K*M/8 + 2.0*R*M at R=64, M=64
            subtest(
                ("row_col_addmm", torch.bfloat16, 64, 64, 64, False, {}, 0),
                name="bias_cost_2_skips",
            ),
            subtest(
                ("row_col_addmm", torch.bfloat16, 64, 128, 64, False, {}, 1),
                name="bias_cost_2_fires",
            ),
            # FP32 without mkldnn.allow_tf32 needs R % 64 == 0; R = 96 fires only with TF32
            subtest(
                ("row_col", torch.float32, 96, D, M, False, {}, 0),
                name="fp32_tf32_off",
            ),
            subtest(
                ("row_col", torch.float32, 96, D, M, True, {}, 1),
                name="fp32_tf32_on",
            ),
            # Under max-autotune with TRITON, bf16/fp16 use _XPU_TRITON_COST_MODEL
            # (allow_col_col=True, C=16, addmm_bias_cost=0.0: M=96 at R=64, K=64 fires)
            subtest(
                (
                    "col_col_addmm",
                    torch.bfloat16,
                    64,
                    64,
                    96,
                    False,
                    {"max_autotune_gemm": True, "max_autotune_gemm_backends": "TRITON"},
                    1,
                ),
                name="max_autotune_triton_bf16_col_col_addmm",
            ),
            # ATEN-only max-autotune stays on _XPU_DEFAULT_COST_MODEL
            subtest(
                (
                    "col_col",
                    torch.bfloat16,
                    64,
                    N,
                    M,
                    False,
                    {"max_autotune_gemm": True, "max_autotune_gemm_backends": "ATEN"},
                    0,
                ),
                name="max_autotune_aten_only_skips_col_col",
            ),
            # Small XPUs (< 16 Xe cores) and deterministic mode do not use Triton GEMM templates
            subtest(
                (
                    "col_col",
                    torch.bfloat16,
                    64,
                    N,
                    M,
                    False,
                    {
                        "max_autotune_gemm": True,
                        "max_autotune_gemm_backends": "TRITON",
                        "_big_gpu": False,
                    },
                    0,
                ),
                name="max_autotune_small_gpu_skips_col_col",
            ),
            subtest(
                (
                    "col_col",
                    torch.bfloat16,
                    64,
                    N,
                    M,
                    False,
                    {
                        "max_autotune_gemm": True,
                        "max_autotune_gemm_backends": "TRITON",
                        "_deterministic": True,
                    },
                    0,
                ),
                name="max_autotune_deterministic_skips_col_col",
            ),
            # XPU descriptor BMM templates are bf16/fp16 only; fp32 col-col stays skipped
            subtest(
                (
                    "col_col",
                    torch.float32,
                    64,
                    N,
                    M,
                    True,
                    {"max_autotune_gemm": True, "max_autotune_gemm_backends": "TRITON"},
                    0,
                ),
                name="max_autotune_triton_fp32_skips_col_col",
            ),
            # native_matmul lowers through Triton for all dtypes
            subtest(
                (
                    "col_col",
                    torch.float32,
                    64,
                    N,
                    M,
                    True,
                    {"triton.native_matmul": True},
                    1,
                ),
                name="native_matmul_fp32_col_col_fires",
            ),
        ],
    )
    def test_xpu_cost_model_gates(self, kind, dtype, r, k, m, tf32, cfg, expected):
        def make_inputs():
            if kind == "row_col":
                return (
                    torch.randn(B, r + 1, k, dtype=dtype),
                    torch.randn(m, k, dtype=dtype, requires_grad=True),
                )
            if kind == "row_col_addmm":
                return (
                    torch.randn(B, r + 1, k, dtype=dtype),
                    torch.randn(m, k, dtype=dtype, requires_grad=True),
                    torch.randn(m, dtype=dtype, requires_grad=True),
                )
            if kind == "col_row":
                return (
                    torch.randn(B, k, r, dtype=dtype),
                    torch.randn(k, m, dtype=dtype, requires_grad=True),
                )
            if kind == "col_col":
                return (
                    torch.randn(B, k, r, dtype=dtype),
                    torch.randn(m, k, dtype=dtype, requires_grad=True),
                )
            return (
                torch.randn(B, k, r, dtype=dtype),
                torch.randn(m, k, dtype=dtype, requires_grad=True),
                torch.randn(m, dtype=dtype, requires_grad=True),
            )

        fns = {
            "row_col": lambda h, w: F.linear(h[:, :-1], w),
            "row_col_addmm": lambda h, w, b: torch.addmm(
                b, h[:, :-1].contiguous().view(-1, k), w.t()
            ),
            "col_row": lambda x, w: torch.mm(
                x.transpose(1, 2).contiguous().view(-1, k), w
            ),
            "col_col": lambda x, w: token_linear(x, w),
            "col_col_addmm": lambda x, w, b: torch.addmm(
                b, x.transpose(1, 2).contiguous().view(-1, k), w.t()
            ),
        }
        cfg = dict(cfg)
        big_gpu = cfg.pop("_big_gpu", True)
        deterministic = cfg.pop("_deterministic", False)
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(deterministic)
        try:
            with mock.patch.object(
                get_interface_for_device("xpu"), "allow_tf32", return_value=tf32
            ):
                actual = self._apply(
                    fns[kind],
                    make_inputs,
                    target_device="xpu",
                    cfg=cfg,
                    big_gpu=big_gpu,
                )
        finally:
            torch.use_deterministic_algorithms(prev_det)
        self.assertEqual(actual, expected)


instantiate_device_type_tests(
    TestStridedMmToBmm,
    globals(),
    except_for=("cpu", "mps", "hpu", "mtia", "privateuse1"),
    allow_xpu=True,
)

if __name__ == "__main__":
    run_tests()
