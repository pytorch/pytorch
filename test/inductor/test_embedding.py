# Owner(s): ["module: inductor"]

import unittest

import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config
from torch._inductor.shape_propagation import get_broadcasted_shape
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import (
    fresh_cache,
    run_and_get_code,
    run_fw_bw_and_get_code,
)
from torch.testing._internal.common_cuda import PLATFORM_SUPPORTS_BF16
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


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

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("num_indices", [512, 4096])
    def test_cuda_embedding_dense_backward_low_precision_fallback(
        self, dtype, num_indices
    ):
        if dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bfloat16 is not supported on this CUDA device")

        torch.manual_seed(0)
        num_weights, dim = 32768, 512

        def fn(grad_output, indices):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, indices, num_weights, -1, False
            )

        grad = torch.randn(num_indices, dim, device="cuda", dtype=dtype)
        indices = torch.randint(0, num_weights, (num_indices,), device="cuda")

        expected = fn(grad, indices)
        torch._dynamo.reset()
        with fresh_cache():
            actual, (code,) = run_and_get_code(torch.compile(fn), grad, indices)

        self.assertIn("embedding_dense_backward.default(", code)
        self.assertEqual(actual, expected)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_cuda_embedding_dense_backward_avoids_fp32_table_alloc(self, dtype):
        if dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bfloat16 is not supported on this CUDA device")

        torch.manual_seed(0)
        # Output in fp16/bf16 is 64 MiB; an fp32 full table would add 128 MiB.
        num_weights, dim, batch, seq_len = 32768, 1024, 2, 256

        emb_ref = torch.nn.Embedding(num_weights, dim, device="cuda", dtype=dtype)
        emb_opt = torch.nn.Embedding(num_weights, dim, device="cuda", dtype=dtype)
        emb_opt.load_state_dict(emb_ref.state_dict())

        indices = torch.randint(0, num_weights, (batch, seq_len), device="cuda")
        scale = torch.randn(batch, seq_len, dim, device="cuda", dtype=dtype)

        (emb_ref(indices) * scale).sum().backward()

        compiled = torch.compile(lambda idx, s: emb_opt(idx) * s)
        torch._dynamo.reset()
        with fresh_cache():
            _, (_, bw_code) = run_fw_bw_and_get_code(lambda: compiled(indices, scale))

        self.assertIn("embedding_dense_backward.default(", bw_code)
        self.assertEqual(emb_opt.weight.grad, emb_ref.weight.grad)

        def bwd(grad_output, idx):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, idx, num_weights, -1, False
            )

        fp32_table_bytes = num_weights * dim * 4
        # Verify peak memory savings on both the short path (<= 3072 indices)
        # and the long CUB sort path (> 3072 indices).
        for mem_batch, mem_seq_len in ((2, 256), (4, 1024)):
            with self.subTest(num_indices=mem_batch * mem_seq_len):
                mem_indices = torch.randint(
                    0, num_weights, (mem_batch, mem_seq_len), device="cuda"
                )
                grad = torch.randn(
                    mem_batch, mem_seq_len, dim, device="cuda", dtype=dtype
                )
                torch._dynamo.reset()
                compiled_bwd = torch.compile(bwd)
                warmup = compiled_bwd(grad, mem_indices)
                del warmup
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
                out = compiled_bwd(grad, mem_indices)
                torch.cuda.synchronize()
                peak_delta = torch.cuda.max_memory_allocated() - base_mem
                del out

                self.assertLess(peak_delta, fp32_table_bytes)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("num_indices", [512, 4096])
    def test_cuda_embedding_dense_backward_cudagraphs(self, dtype, num_indices):
        if dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
            self.skipTest("bfloat16 is not supported on this CUDA device")

        torch.manual_seed(0)
        num_weights, dim = 32768, 512

        def fn(grad_output, indices):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, indices, num_weights, -1, False
            )

        torch._dynamo.reset()
        compiled = torch.compile(fn, mode="reduce-overhead")
        with fresh_cache():
            for step in range(3):
                grad = torch.randn(num_indices, dim, device="cuda", dtype=dtype)
                indices = torch.randint(0, num_weights, (num_indices,), device="cuda")
                expected = fn(grad, indices)
                torch.compiler.cudagraph_mark_step_begin()
                if step == 0:
                    actual, (code,) = run_and_get_code(compiled, grad, indices)
                    self.assertIn("embedding_dense_backward.default(", code)
                else:
                    actual = compiled(grad, indices)
                self.assertEqual(actual, expected)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    def test_cuda_embedding_dense_backward_keeps_decomp(self):
        torch.manual_seed(0)
        cases = [
            # Large fp32 table: no upcast or extra cast buffer.
            ("fp32_large", 32768, 512, 512, torch.float32),
            # Small fp16 table (< 32 MiB fp32 table).
            ("fp16_small", 1024, 512, 512, torch.float16),
            # Densely updated fp16 table where ATen partials exceed the fp32 table.
            ("fp16_dense", 16384, 512, 16384, torch.float16),
            # Narrow-dim huge table where ATen O(N) index scratch erodes savings.
            ("fp16_narrow", 4_000_000, 4, 500_000, torch.float16),
        ]

        for name, num_weights, dim, num_indices, dtype in cases:
            with self.subTest(case=name):

                def fn(grad_output, indices):
                    return torch.ops.aten.embedding_dense_backward.default(
                        grad_output, indices, num_weights, -1, False
                    )

                grad = torch.randn(num_indices, dim, device="cuda", dtype=dtype)
                indices = torch.randint(0, num_weights, (num_indices,), device="cuda")

                expected = fn(grad, indices)
                torch._dynamo.reset()
                with fresh_cache():
                    actual, (code,) = run_and_get_code(torch.compile(fn), grad, indices)

                self.assertNotIn("embedding_dense_backward.default(", code)
                # Eager's short-path kernel rounds fp16 per 32-index chunk, while
                # the decomposition rounds once from fp32.
                if dtype == torch.float16:
                    self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
                else:
                    self.assertEqual(actual, expected)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    def test_cuda_embedding_dense_backward_low_precision_options(self):
        torch.manual_seed(0)
        num_weights, dim = 32768, 512

        cases = [
            ("padding_idx", (512,), torch.int64, 3, False, False),
            ("scale_grad_by_freq", (512,), torch.int64, -1, True, False),
            ("indices_2d", (4, 128), torch.int64, 0, True, False),
            ("indices_3d", (2, 4, 64), torch.int64, -1, False, False),
            ("int32_indices", (512,), torch.int32, -1, False, False),
            ("non_contiguous_grad", (512,), torch.int64, -1, False, True),
            ("empty_indices", (0,), torch.int64, -1, False, False),
            ("empty_indices_scale_by_freq", (0,), torch.int64, -1, True, False),
        ]

        for (
            name,
            idx_shape,
            idx_dtype,
            padding_idx,
            scale_grad_by_freq,
            non_contig,
        ) in cases:
            with self.subTest(case=name):

                def fn(grad_output, indices):
                    return torch.ops.aten.embedding_dense_backward.default(
                        grad_output,
                        indices,
                        num_weights,
                        padding_idx,
                        scale_grad_by_freq,
                    )

                if non_contig:
                    grad = torch.randn(
                        dim, idx_shape[0], device="cuda", dtype=torch.float16
                    ).transpose(0, 1)
                else:
                    grad = torch.randn(
                        *idx_shape, dim, device="cuda", dtype=torch.float16
                    )
                indices = torch.randint(
                    0, 64, idx_shape, device="cuda", dtype=idx_dtype
                )
                if padding_idx >= 0 and indices.numel() > 0:
                    indices.view(-1)[::7] = padding_idx

                expected = fn(grad, indices)
                torch._dynamo.reset()
                with fresh_cache():
                    actual, (code,) = run_and_get_code(torch.compile(fn), grad, indices)

                self.assertIn("embedding_dense_backward.default(", code)
                self.assertEqual(actual, expected)

    @unittest.skipUnless(HAS_CUDA_AND_TRITON, "requires CUDA + Triton")
    def test_cuda_embedding_dense_backward_low_precision_dynamic_shapes(self):
        torch.manual_seed(0)
        num_weights, dim = 32768, 512

        # Dynamic indices shape: crossing the 3072 short-path threshold must not
        # install a guard or trigger recompilation.
        def fn_dyn_indices(grad_output, indices):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, indices, num_weights, -1, False
            )

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            fn_dyn_indices, backend=counter, dynamic=True, fullgraph=True
        )
        with fresh_cache():
            for i, idx_shape in enumerate(((2, 128), (4, 1024), (3, 64))):
                grad = torch.randn(*idx_shape, dim, device="cuda", dtype=torch.float16)
                indices = torch.randint(0, num_weights, idx_shape, device="cuda")
                if i == 0:
                    actual, (code,) = run_and_get_code(compiled, grad, indices)
                    self.assertIn("embedding_dense_backward.default(", code)
                else:
                    actual = compiled(grad, indices)
                self.assertEqual(actual, fn_dyn_indices(grad, indices))
        self.assertEqual(counter.frame_count, 1)

        # Dynamic num_weights: crossing the 32 MiB threshold at runtime must not
        # guard or recompile.
        def fn_dyn_weights(weight, grad_output, indices):
            return torch.ops.aten.embedding_dense_backward.default(
                grad_output, indices, weight.shape[0], -1, False
            )

        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled_w = torch.compile(fn_dyn_weights, backend=counter, fullgraph=True)
        with fresh_cache():
            for i, v in enumerate((32768, 4096)):
                weight = torch.empty(v, dim, device="cuda", dtype=torch.float16)
                torch._dynamo.mark_dynamic(weight, 0)
                grad = torch.randn(256, dim, device="cuda", dtype=torch.float16)
                indices = torch.randint(0, v, (256,), device="cuda")
                if i == 0:
                    actual, (code,) = run_and_get_code(
                        compiled_w, weight, grad, indices
                    )
                    self.assertIn("embedding_dense_backward.default(", code)
                else:
                    actual = compiled_w(weight, grad, indices)
                self.assertEqual(actual, fn_dyn_weights(weight, grad, indices))
        self.assertEqual(counter.frame_count, 1)

        # Unbacked SymInt from nonzero() must not raise GuardOnDataDependentSymNode.
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):

            def fn_unbacked(grad_pool, mask):
                indices = mask.nonzero().squeeze(-1)
                grad = grad_pool[indices]
                return torch.ops.aten.embedding_dense_backward.default(
                    grad, indices, num_weights, -1, False
                )

            grad_pool = torch.randn(1024, dim, device="cuda", dtype=torch.float16)
            mask = torch.arange(1024, device="cuda") % 2 == 0
            torch._dynamo.reset()
            with fresh_cache():
                actual, (code,) = run_and_get_code(
                    torch.compile(fn_unbacked, fullgraph=True), grad_pool, mask
                )
            self.assertIn("embedding_dense_backward.default(", code)
            self.assertEqual(actual, fn_unbacked(grad_pool, mask))


if __name__ == "__main__":
    run_tests()
