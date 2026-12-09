# Owner(s): ["module: inductor"]

import unittest

import torch
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import clear_caches, fresh_cache, run_and_get_code
from torch.testing._internal.common_cuda import SM90OrLater
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


fp32, bf16, fp16 = torch.float32, torch.bfloat16, torch.float16


def _index(n, r, hot, seed=0, dtype=torch.int64, tail_only=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    idx = torch.randint(0, r, (n,), generator=g, device="cuda")
    if hot > 0:
        mask = torch.rand(n, generator=g, device="cuda") < hot
        if tail_only:
            mask[: n // 2] = False
        idx = torch.where(mask, torch.full_like(idx, r // 3), idx)
    return idx.to(dtype)


def _index_add(src, idx, r, out_dtype):
    out = torch.zeros(r, src.shape[1], device=src.device, dtype=out_dtype)
    return out.index_add(0, idx, src.to(out_dtype))


def _index_put(src, idx, r, out_dtype):
    out = src.new_zeros(r, src.shape[1], dtype=out_dtype)
    return out.index_put((idx,), src.to(out_dtype), accumulate=True)


def _scatter_add(src, idx, r, out_dtype):
    out = torch.zeros(r, src.shape[1], device=src.device, dtype=out_dtype)
    index = idx.long().unsqueeze(-1).expand(-1, src.shape[1])
    return out.scatter_add(0, index, src.to(out_dtype))


OPS = {"index_add": _index_add, "index_put": _index_put, "scatter_add": _scatter_add}


@unittest.skipIf(not HAS_CUDA_AND_TRITON, "needs CUDA/ROCm and Triton")
@config.patch(
    partitioned_scatter_enabled=False,
    partitioned_scatter_hot_row=True,
    partitioned_scatter_hot_row_min_index_size=1024,
)
@instantiate_parametrized_tests
class HotRowScatterTest(TestCase):
    hw_classification = HardwareClassification.CUDA

    def _reset(self):
        PyCodeCache.cache_clear(purge=True)
        torch._dynamo.reset()
        clear_caches()
        counters["inductor"].clear()

    def _assert_close(self, got, src, idx, r, base=None):
        out = torch.zeros(r, src.shape[1], device="cuda") if base is None else base
        norm_idx = torch.where(idx < 0, idx + r, idx)
        ref = out.double().index_add(0, norm_idx, src.double())
        eager = (
            (out.index_add(0, norm_idx, src.float()).double() - ref).abs().max().item()
        )
        self.assertLessEqual((got.double() - ref).abs().max().item(), 2 * eager + 1e-4)

    def _errors(self, fn, src, idx, r, out_dtype):
        truth = fn(src.double(), idx, r, torch.float64)
        with config.patch(partitioned_scatter_hot_row=False):
            ref = torch.compile(fn, dynamic=False)(src, idx, r, out_dtype)
        self._reset()
        compiled = torch.compile(fn, dynamic=False)
        got, (code,) = run_and_get_code(compiled, src, idx, r, out_dtype)
        return (ref.double() - truth).abs(), (got.double() - truth).abs(), code

    def _check(self, op, n, r, d, hot, src_dtype, out_dtype, idx_dtype=torch.int64):
        idx = _index(n, r, hot, dtype=idx_dtype)
        src = torch.randn(n, d + 8, device="cuda", dtype=src_dtype)[:, :d]
        ref_err, got_err, code = self._errors(OPS[op], src, idx, r, out_dtype)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self.assertIn("_probe_hot_rows_kernel", code)
        self.assertIn("_flat_when_cold_kernel", code)
        self.assertIn("_hot_when_skewed_kernel", code)
        self.assertNotIn("hot_row_scatter_zeros", code)
        self.assertNotIn("clone", code)
        tol = 1e-3 if out_dtype == fp32 else 3e-2
        bound = max(2 * ref_err.max().item(), tol * max(1.0, hot * n / 100))
        self.assertLessEqual(got_err.max().item(), bound)
        self.assertLessEqual(got_err.mean().item(), max(2 * ref_err.mean().item(), tol))

    @parametrize("op", list(OPS))
    @parametrize("hot", [0.0, 0.06, 0.5])
    def test_fp32(self, op, hot):
        self._check(op, 200_000, 5000, 64, hot, fp32, fp32)

    @parametrize("op", list(OPS))
    def test_bf16_src_fp32_out_cast_folded(self, op):
        self._check(op, 300_000, 40_000, 64, 0.5, bf16, fp32)

    def test_zipf_and_tail_hot_row(self):
        n, r, d = 300_000, 20_000, 64
        src = torch.randn(n, d, device="cuda")
        # Hot row concentrated in the second half of index only.
        idx_tail = _index(n, r, 0.3, tail_only=True)
        self._reset()
        got = torch.compile(_index_add, dynamic=False)(src, idx_tail, r, fp32)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self._assert_close(got, src, idx_tail, r)

        # Zipf(1.1) with multiple frequent rows.
        g = torch.Generator(device="cuda").manual_seed(0)
        p = torch.arange(1, r + 1, device="cuda", dtype=torch.float64).pow(-1.1)
        idx_zipf = torch.multinomial(p, n, replacement=True, generator=g)
        self._reset()
        got_z = torch.compile(_index_add, dynamic=False)(src, idx_zipf, r, fp32)
        self._assert_close(got_z, src, idx_zipf, r)

    def test_negative_indices_and_wide_rows(self):
        n, r, d = 150_000, 3000, 256
        idx = _index(n, r, 0.4, dtype=torch.int32) - r
        src = torch.randn(n, d, device="cuda")
        self._reset()
        got = torch.compile(_index_put, dynamic=False)(src, idx, r, fp32)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self._assert_close(got, src, idx, r)

    @unittest.skipIf(
        not SM90OrLater and not torch.version.hip, "bf16 atomic_add needs sm90/ROCm"
    )
    def test_bf16_out_large_destination_left_to_inductor(self):
        self._reset()
        idx = _index(100_000, 200_000, 0.3)
        src = torch.randn(100_000, 128, device="cuda", dtype=bf16)
        torch.compile(_index_add)(src, idx, 200_000, bf16)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)

    def test_fp16_out_when_fp32_acc_fits(self):
        self._check("index_put", 200_000, 50_000, 64, 0.3, fp16, fp16)

    def test_nonzero_base(self):
        self._reset()
        n, r, d = 200_000, 3000, 64
        idx = _index(n, r, 0.5)
        src = torch.randn(n, d, device="cuda")
        base = torch.randn(r, d, device="cuda")
        base_copy = base.clone()
        fn = torch.compile(lambda b, s, i: b.index_add(0, i, s))
        got, (code,) = run_and_get_code(fn, base, src, idx)
        self.assertIn("_hot_when_skewed_kernel", code)
        self._assert_close(got, src, idx, r, base)
        self.assertEqual(base, base_copy)

    def test_backward_of_index_select(self):
        self._reset()
        n, r, d = 200_000, 3000, 64
        idx = _index(n, r, 0.5)
        w = torch.randn(r, d, device="cuda", requires_grad=True)
        g = torch.randn(n, d, device="cuda")
        torch.compile(lambda w, i: w.index_select(0, i))(w, idx).backward(g)
        self.assertGreaterEqual(
            counters["inductor"]["partitioned_scatter_hot_row_applied"], 1
        )
        self._assert_close(w.grad, g, idx, r)

    def test_dynamic_shapes_use_custom_op(self):
        self._reset()
        fn = torch.compile(_index_add, dynamic=True)
        for n in (100_000, 150_000):
            idx = _index(n, 4000, 0.5)
            src = torch.randn(n, 32, device="cuda")
            got, (code,) = run_and_get_code(fn, src, idx, 4000, fp32)
            self._assert_close(got, src, idx, 4000)
            self.assertIn("hot_row_scatter_zeros", code)
        self.assertGreaterEqual(
            counters["inductor"]["partitioned_scatter_hot_row_applied"], 1
        )

    @config.patch(cpp_wrapper=True)
    def test_cpp_wrapper(self):
        self._reset()
        r = 5000
        idx = _index(200_000, r, 0.5)
        src = torch.randn(200_000, 64, device="cuda", dtype=bf16)
        got = torch.compile(_index_put)(src, idx, r, fp32)
        truth = _index_put(src.double(), idx, r, torch.float64)
        self.assertLessEqual((got.double() - truth).abs().max().item(), 1e-2)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)

    def test_aot_inductor(self):
        self._reset()
        r = 5000

        class M(torch.nn.Module):
            def forward(self, src, idx):
                return _index_add(src, idx, r, fp32)

        idx = _index(200_000, r, 0.5)
        src = torch.randn(200_000, 64, device="cuda")
        ep = torch.export.export(M(), (src, idx))
        path = torch._inductor.aoti_compile_and_package(ep)
        self._assert_close(
            torch._inductor.aoti_load_package(path)(src, idx), src, idx, r
        )
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)

    def test_cudagraphs(self):
        self._reset()
        fn = torch.compile(_index_add, mode="reduce-overhead", dynamic=False)
        src = torch.randn(200_000, 64, device="cuda")
        for hot in (0.0, 0.5, 0.0):
            idx = _index(200_000, 5000, hot)
            self._assert_close(fn(src, idx, 5000, fp32), src, idx, 5000)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)

    def test_switches_between_uniform_and_hot_without_recompile(self):
        from torch._inductor.kernel.hot_row_scatter import _K, _probe_hot_rows_kernel
        from torch.library import wrap_triton

        n, r, d = 200_000, 50_000, 64
        src = torch.randn(n, d, device="cuda")
        uni = _index(n, r, 0.0, seed=1)
        hot = _index(n, r, 0.25, seed=2)

        # Verify probe output directly on both distributions.
        buf = torch.empty((_K + 1,), dtype=torch.int64, device="cuda")
        probe_kw = dict(
            S=1024,
            C=64,
            K=_K,
            MIN_COUNT=44,
            PEAK_WIDE=85,
            PEAK_MULTI_NARROW=96,
            PEAK_ROCM=90,
            WIDE_D=False,
            NARROW_D=True,
            IS_ROCM=torch.version.hip is not None,
            WRAP_NEG=False,
            num_warps=4,
        )
        wrap_triton(_probe_hot_rows_kernel)[(1,)](
            uni, buf, n, r, 1, n // 1024, n // 64, **probe_kw
        )
        self.assertEqual(buf[0].item(), 0)
        wrap_triton(_probe_hot_rows_kernel)[(1,)](
            hot, buf, n, r, 1, n // 1024, n // 64, **probe_kw
        )
        self.assertEqual(buf[0].item(), 1)
        self.assertEqual(buf[1].item(), r // 3)

        self._reset()
        fn = torch.compile(_index_add, dynamic=False)
        self._assert_close(fn(src, uni, r, fp32), src, uni, r)
        with torch.compiler.set_stance("fail_on_recompile"):
            self._assert_close(fn(src, hot, r, fp32), src, hot, r)
            self._assert_close(fn(src, uni, r, fp32), src, uni, r)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)

    def test_coexists_with_partitioned_scatter(self):
        # One graph containing both a small high-contention scatter (taken by
        # partitioned_scatter) and a large/low-density scatter (taken by hot_row).
        n = 200_000
        src_small = torch.randn(n, 16, device="cuda")
        idx_small = _index(n, 256, 0.5, seed=3)
        src_large = torch.randn(n, 64, device="cuda")
        idx_large = _index(n, 50_000, 0.5, seed=4)

        def both(s1, i1, s2, i2):
            return _index_add(s1, i1, 256, fp32), _index_add(s2, i2, 50_000, fp32)

        self._reset()
        with config.patch(
            partitioned_scatter_enabled=True,
            partitioned_scatter_min_contention_ratio=128.0,
            partitioned_scatter_hot_row=True,
        ):
            out1, out2 = torch.compile(both, dynamic=False)(
                src_small, idx_small, src_large, idx_large
            )
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 1)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self._assert_close(out1, src_small, idx_small, 256)
        self._assert_close(out2, src_large, idx_large, 50_000)

    def test_memory_cap_spillover_goes_to_hot_row(self):
        n, r, d = 300_000, 2000, 128
        src = torch.randn(n, d, device="cuda")
        idx = _index(n, r, 0.5)
        total_mem = torch.cuda.get_device_properties("cuda").total_memory
        self._reset()
        with config.patch(
            partitioned_scatter_enabled=True,
            partitioned_scatter_non_model_floor_bytes=total_mem,
            partitioned_scatter_hot_row=True,
        ):
            got = torch.compile(_index_add, dynamic=False)(src, idx, r, fp32)
        self.assertEqual(counters["inductor"]["partitioned_scatter_applied"], 0)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self._assert_close(got, src, idx, r)

    def test_fused_src_is_left_to_inductor(self):
        self._reset()
        idx = _index(200_000, 5000, 0.5)
        src = torch.randn(200_000, 64, device="cuda")
        got = torch.compile(lambda s, i: _index_add(s * 2, i, 5000, fp32))(src, idx)
        self._assert_close(got, src * 2, idx, 5000)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)

    def test_strided_index_and_broadcast_or_partial_expand(self):
        n, r, d = 100_000, 4000, 64
        idx_full = _index(2 * n, r, 0.5)
        src = torch.randn(n, d, device="cuda")

        # Strided 1-D index slice is rewritten accurately via stride_idx.
        self._reset()
        got = torch.compile(lambda s, i: _index_add(s, i[::2], r, fp32))(src, idx_full)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 1)
        self._assert_close(got, src, idx_full[::2], r)

        # Broadcast values (1, D) in index_put must not be read as (N, D).
        idx = idx_full[:n].contiguous()
        vals_1d = torch.randn(1, d, device="cuda")
        self._reset()
        got_b = torch.compile(
            lambda i, v: v.new_zeros(r, d).index_put((i,), v, accumulate=True)
        )(idx, vals_1d)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)
        ref_b = vals_1d.new_zeros(r, d).index_put((idx,), vals_1d, accumulate=True)
        self.assertEqual(got_b, ref_b, atol=1e-3, rtol=1e-3)

        # Partial column expand in scatter_add must be left to Inductor.
        self._reset()
        got_p = torch.compile(
            lambda s, i: s.new_zeros(r, d).scatter_add(
                0, i.unsqueeze(-1).expand(-1, d // 2), s
            )
        )(src, idx)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)
        ref_p = src.new_zeros(r, d).scatter_add(
            0, idx.unsqueeze(-1).expand(-1, d // 2), src
        )
        self.assertEqual(got_p, ref_p, atol=1e-3, rtol=1e-3)

    def test_gates_and_fx_cache(self):
        idx = _index(2000, 100, 0.5)
        src = torch.randn(2000, 16, device="cuda")
        self._reset()
        with config.patch(partitioned_scatter_hot_row_min_index_size=4096):
            torch.compile(_index_add)(src, idx, 100, fp32)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)

        self._reset()
        with config.patch(partitioned_scatter_hot_row=False):
            torch.compile(_index_put)(src, idx, 100, fp32)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)

        self._reset()
        src3 = torch.randn(2000, 4, 4, device="cuda")
        torch.compile(lambda s, i: s.new_zeros(100, 4, 4).index_add(0, i, s))(src3, idx)
        self.assertEqual(counters["inductor"]["partitioned_scatter_hot_row_applied"], 0)

        with (
            fresh_cache(),
            config.patch(
                force_disable_caches=False,
                fx_graph_cache=True,
                fx_graph_remote_cache=False,
            ),
        ):
            n, r, d = 100_000, 5000, 64
            s = torch.randn(n, d, device="cuda")
            i = _index(n, r, 0.5)
            self._reset()
            torch.compile(_index_add, dynamic=False)(s, i, r, fp32)
            self._reset()
            got = torch.compile(_index_add, dynamic=False)(s, i, r, fp32)
            self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 1)
            self._assert_close(got, s, i, r)


if __name__ == "__main__":
    run_tests()
