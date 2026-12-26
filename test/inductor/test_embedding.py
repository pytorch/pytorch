# Owner(s): ["module: inductor"]

import unittest

import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._inductor import config
from torch._inductor.shape_propagation import get_broadcasted_shape
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache, run_and_get_code, run_fw_bw_and_get_code
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_BF16
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def _embedding_bwd(grad, indices, num_weights, padding_idx=-1, scale_by_freq=False):
    return torch.ops.aten.embedding_dense_backward.default(
        grad, indices, num_weights, padding_idx, scale_by_freq
    )


@instantiate_parametrized_tests
class TestEmbedding(TestCase):
    @config.patch({"assert_indirect_indexing": True})
    def test_embedding_negative_index_errors(self):
        def fn(weight, indices):
            return torch.embedding(weight, indices)

        weight = torch.arange(8, dtype=torch.float32).reshape(8, 1)
        indices = torch.tensor([-1, 0])
        opt_fn = torch.compile(fn, backend="inductor")

        with self.assertRaisesRegex(IndexError, "index out of range"):
            fn(weight, indices)
        with self.assertRaisesRegex(RuntimeError, "index out of bounds"):
            opt_fn(weight, indices)

    def test_embedding_dense_backward_negative_index_no_wrap(self):
        def fn(grad_output, indices):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, indices, 8, -1, False
            )

        grad_output = torch.ones(8, 1)
        indices = torch.arange(8) - 4
        opt_fn = torch.compile(fn, backend="inductor")

        expected = fn(grad_output, indices)
        actual = opt_fn(grad_output, indices)

        self.assertEqual(expected, actual)
        self.assertEqual(actual, torch.cat((torch.ones(4, 1), torch.zeros(4, 1))))

    def test_embedding_block_shape_assert_accepts_list_shape(self):
        self.assertEqual(
            get_broadcasted_shape(["XBLOCK", "1"], ("1", "RBLOCK")),
            ("XBLOCK", "RBLOCK"),
        )

    def _check_bwd(
        self, grad, indices, num_weights, *, expect_fallback, tol=None, **bwd_kwargs
    ):
        def fn(g, idx):
            return _embedding_bwd(g, idx, num_weights, **bwd_kwargs)

        expected = fn(grad, indices)
        torch._dynamo.reset()
        with fresh_cache():
            actual, (code,) = run_and_get_code(torch.compile(fn), grad, indices)
        (self.assertIn if expect_fallback else self.assertNotIn)(
            "embedding_dense_backward.default(", code
        )
        self.assertEqual(actual, expected, **(tol or {}))

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @skipIfRocm
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cuda_embedding_dense_backward_avoids_fp32_table_alloc(self, dtype):
        if dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bfloat16 is not supported on this CUDA device")

        torch.manual_seed(0)
        # Output in fp16/bf16 is 64 MiB; an fp32 full table would add 128 MiB.
        num_weights, dim = 32768, 1024

        emb_ref = torch.nn.Embedding(num_weights, dim, device="cuda", dtype=dtype)
        emb_opt = torch.nn.Embedding(num_weights, dim, device="cuda", dtype=dtype)
        emb_opt.load_state_dict(emb_ref.state_dict())

        indices = torch.randint(0, num_weights, (2, 256), device="cuda")
        scale = torch.randn(2, 256, dim, device="cuda", dtype=dtype)
        (emb_ref(indices) * scale).sum().backward()

        compiled = torch.compile(lambda idx, s: emb_opt(idx) * s)
        torch._dynamo.reset()
        with fresh_cache():
            _, (_, bw_code) = run_fw_bw_and_get_code(lambda: compiled(indices, scale))
        self.assertIn("embedding_dense_backward.default(", bw_code)
        self.assertEqual(emb_opt.weight.grad, emb_ref.weight.grad)

        def bwd(g, idx):
            return _embedding_bwd(g, idx, num_weights)

        fp32_table_bytes = num_weights * dim * 4
        # Verify fallback, parity, and peak VRAM savings on both short and long paths.
        for shape in ((2, 256), (4, 1024)):
            with self.subTest(num_indices=shape[0] * shape[1]):
                idx = torch.randint(0, num_weights, shape, device="cuda")
                grad = torch.randn(*shape, dim, device="cuda", dtype=dtype)
                torch._dynamo.reset()
                compiled_bwd = torch.compile(bwd)
                with fresh_cache():
                    warmup, (code,) = run_and_get_code(compiled_bwd, grad, idx)
                    self.assertIn("embedding_dense_backward.default(", code)
                    del warmup
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base_mem = torch.cuda.memory_allocated()
                    out = compiled_bwd(grad, idx)
                    torch.cuda.synchronize()
                    peak_delta = torch.cuda.max_memory_allocated() - base_mem
                self.assertEqual(out, bwd(grad, idx))
                del out
                self.assertLess(peak_delta, fp32_table_bytes)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @skipIfRocm
    @parametrize("num_indices", [512, 4096])
    def test_cuda_embedding_dense_backward_cudagraphs(self, num_indices):
        torch.manual_seed(0)
        num_weights, dim = 32768, 512

        def fn(g, idx):
            return _embedding_bwd(g, idx, num_weights)

        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(fn, mode="reduce-overhead")
        with fresh_cache():
            for step in range(3):
                grad = torch.randn(num_indices, dim, device="cuda", dtype=torch.float16)
                indices = torch.randint(0, num_weights, (num_indices,), device="cuda")
                expected = fn(grad, indices)
                torch.compiler.cudagraph_mark_step_begin()
                if step == 0:
                    actual, (code,) = run_and_get_code(compiled, grad, indices)
                    self.assertIn("embedding_dense_backward.default(", code)
                else:
                    actual = compiled(grad, indices)
                self.assertEqual(actual, expected)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], 0)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    def test_cuda_embedding_dense_backward_keeps_decomp(self):
        torch.manual_seed(0)
        cases = [
            # fp32, small (< 32 MiB), dense (N > 2/3 V), and narrow (D < 32) tables.
            ("fp32_large", 32768, 512, 512, torch.float32),
            ("fp16_small", 1024, 512, 512, torch.float16),
            ("fp16_dense", 32768, 1024, 24576, torch.float16),
            ("fp16_narrow", 1_000_000, 16, 65_536, torch.float16),
        ]
        for name, num_weights, dim, num_indices, dtype in cases:
            with self.subTest(case=name):
                grad = torch.randn(num_indices, dim, device="cuda", dtype=dtype)
                indices = torch.randint(0, num_weights, (num_indices,), device="cuda")
                # Eager's short-path kernel rounds fp16 per chunk; decomp rounds once.
                tol = {"atol": 1e-2, "rtol": 1e-2} if dtype == torch.float16 else None
                self._check_bwd(
                    grad, indices, num_weights, expect_fallback=False, tol=tol
                )

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @skipIfRocm
    def test_cuda_embedding_dense_backward_low_precision_options(self):
        torch.manual_seed(0)
        num_weights, dim = 32768, 512
        kw = {"device": "cuda", "dtype": torch.float16}
        cases = [
            ("2d_padding_scale", (4, 128), torch.int64, 3, True, False),
            ("3d_int32_noncontig", (2, 4, 64), torch.int32, -1, False, True),
            ("empty_indices", (0,), torch.int64, -1, False, False),
        ]
        for name, shape, idx_dtype, pad, scale, non_contig in cases:
            with self.subTest(case=name):
                if non_contig:
                    grad = torch.randn(dim, *shape, **kw).movedim(0, -1)
                else:
                    grad = torch.randn(*shape, dim, **kw)
                indices = torch.randint(0, 64, shape, device="cuda", dtype=idx_dtype)
                if pad >= 0 and indices.numel() > 0:
                    indices.view(-1)[::7] = pad
                self._check_bwd(
                    grad,
                    indices,
                    num_weights,
                    expect_fallback=True,
                    padding_idx=pad,
                    scale_by_freq=scale,
                )

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @skipIfRocm
    def test_cuda_embedding_dense_backward_low_precision_dynamic_shapes(self):
        torch.manual_seed(0)
        num_weights, dim = 32768, 512
        kw = {"device": "cuda", "dtype": torch.float16}

        def check_no_recompile(fn, arg_iter, **compile_kwargs):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("inductor")
            compiled = torch.compile(
                fn, backend=counter, fullgraph=True, **compile_kwargs
            )
            with fresh_cache():
                for i, args in enumerate(arg_iter):
                    if i == 0:
                        actual, (code,) = run_and_get_code(compiled, *args)
                        self.assertIn("embedding_dense_backward.default(", code)
                    else:
                        actual = compiled(*args)
                    self.assertEqual(actual, fn(*args))
            self.assertEqual(counter.frame_count, 1)

        # Dynamic indices crossing the sparsity threshold must not guard/recompile.
        dyn_idx = [
            (
                torch.randn(*s, dim, **kw),
                torch.randint(0, num_weights, s, device="cuda"),
            )
            for s in ((2, 128), (4, 1024), (16, 2048))
        ]
        check_no_recompile(
            lambda g, idx: _embedding_bwd(g, idx, num_weights), dyn_idx, dynamic=True
        )

        # Dynamic num_weights crossing 32 MiB must not guard/recompile.
        def weight_args():
            for v in (32768, 4096):
                w = torch.empty(v, dim, **kw)
                torch._dynamo.mark_dynamic(w, 0)
                g = torch.randn(256, dim, **kw)
                yield w, g, torch.randint(0, v, (256,), device="cuda")

        check_no_recompile(
            lambda w, g, idx: _embedding_bwd(g, idx, w.shape[0]), weight_args()
        )

        # Unbacked SymInt from nonzero() must not raise GuardOnDataDependentSymNode.
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):

            def fn_unbacked(grad_pool, mask):
                indices = mask.nonzero().squeeze(-1)
                return _embedding_bwd(grad_pool[indices], indices, num_weights)

            grad_pool = torch.randn(1024, dim, **kw)
            arange = torch.arange(1024, device="cuda")
            check_no_recompile(
                fn_unbacked,
                [(grad_pool, arange % 2 == 0), (grad_pool, arange % 4 == 0)],
            )


if __name__ == "__main__":
    run_tests()
