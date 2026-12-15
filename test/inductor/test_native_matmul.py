# Owner(s): ["module: inductor"]


from collections.abc import Callable

import torch
from torch._dynamo.testing import rand_strided
from torch._dynamo.utils import same
from torch._inductor import config as inductor_config, metrics
from torch._inductor.choices import InductorChoices
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import (
    fresh_inductor_cache,
    run_and_get_code,
    run_and_get_triton_code,
)
from torch._inductor.virtualized import V
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    TEST_WITH_ROCM,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


aten = torch.ops.aten


# These tests check codegen and numerics. Benchmarking every reduction config of
# their matmul kernels takes most of this file's runtime, so they use one config.
@inductor_config.patch(
    {
        "triton.native_matmul": True,
        "test_configs.force_filter_reduction_configs": True,
    }
)
class TestTritonDotReduction(TestCase):
    def _check_equal(
        self, f: Callable, example_inputs: tuple[torch.Tensor], tol: float = 1e-4
    ):
        compiled = torch.compile(f)
        actual = compiled(*example_inputs)
        expect = f(*example_inputs)
        self.assertTrue(same(expect, actual, tol=tol))

    def _check_code(
        self,
        f: Callable,
        example_inputs: tuple[torch.Tensor],
        kernel_count: int,
        dot_count: int,
    ):
        f = torch.compile(f)
        code = run_and_get_triton_code(f, *example_inputs)
        FileCheck().check_regex(r"triton.*mm.*\.run\(").run(code)

        FileCheck().check_count("@triton.jit", kernel_count, exactly=True).check_count(
            "tl.dot", dot_count, exactly=True
        ).run(code)

    def test_matmul(self):
        def f(x, y):
            z = x @ y
            return z

        M, K, N = 128, 128, 128
        x = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y))
        self._check_code(f, (x, y), 1, 1)

    def test_mm_1d_expand(self):
        def f(x, y, M, K):
            z = x[:, None].expand(M, K) @ y
            return z

        M, K, N = 128, 128, 128
        x = rand_strided((M,), (1,), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y, M, K))
        self._check_code(f, (x, y, M, K), 1, 1)

    def test_mm_2_expand(self):
        def f(x, y, M, K):
            z = x[:, None].expand(M, K) @ y
            return z

        M, K, N = 128, 128, 128
        x = rand_strided((1,), (0,), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y, M, K))
        self._check_code(f, (x, y, M, K), 1, 1)

    def test_matmul_fp16(self):
        def f(x, y):
            z = x @ y.to(x.dtype)
            return z

        M, K, N = 128, 128, 128
        x = rand_strided((M, K), (K, 1), dtype=torch.float16, device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), dtype=torch.float32, device=GPU_TYPE)

        # _check_equal calls torch._dynamo.utils.same with kwarg tol=1e-4.
        # For fp16 dtype, torch.allclose() defaults to atol=1e-3 rtol=1e-5,
        # but same() uses the single value to assign both, resulting in
        # Accuracy failed: allclose not within tol=0.0001.
        self._check_equal(f, (x, y), tol=1e-3)
        self._check_code(f, (x, y), 1, 1)

    def test_reduction_mask_zeroout(self):
        def f(x, y):
            return (x + 1) @ (y - 2)

        M, K, N = 62, 62, 62
        x = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y))
        self._check_code(f, (x, y), 1, 1)

    # force_filter_reduction_configs compiles one config, XBLOCK=64, YBLOCK=128,
    # R0_BLOCK=64. On MI350 this kernel's second K loop,
    #     for r0_offset in tl.range(0, r0_numel, R0_BLOCK, num_stages = 2):
    #         ... tl.dot(tmp10, tmp11, ...) ... tl.dot(tmp18, tmp19, ...)
    # then fails with "out of resource: triton_red_fused_add_mm_0 Required: 196608
    # Hardware limit: 163840". The num_stages=1 retry does not help, because the
    # loop's num_stages = 2 wins. Autotuning skips the configs that do not fit.
    @inductor_config.patch({"test_configs.force_filter_reduction_configs": False})
    def test_3mm_add(self):
        def f(x, y, z, w, r, t):
            return x @ y + z @ w + r @ t

        M, K, N = 128, 128, 128
        x = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)
        w = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        z = rand_strided((K, N), (N, 1), device=GPU_TYPE)
        r = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        t = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y, z, w, r, t))
        self._check_code(f, (x, y, z, w, r, t), 1, 3)

    def test_mm_complex(self):
        def f(x, y, z, w):
            return x[z] @ y + w + 3

        M, K, N = 128, 128, 128
        x = rand_strided((M, K), (K, 1), device=GPU_TYPE)
        y = rand_strided((K, N), (N, 1), device=GPU_TYPE)

        z = torch.randint(M, (M, K), dtype=torch.long, device=GPU_TYPE)
        w = rand_strided((M, N), (N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y, z, w))
        self._check_code(f, (x, y, z, w), 1, 1)

    def test_batchmatmul(self):
        def f(x, y):
            z = torch.bmm(x, y)
            return z

        B, M, K, N = 256, 128, 128, 128
        x = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        y = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y))
        self._check_code(f, (x, y), 1, 1)

    def test_bmm_vertical_fusion(self):
        def f(x, y):
            z = torch.bmm(x, y)
            w = torch.nn.functional.relu(z)
            v = w + z * z
            return v

        B, M, K, N = 128, 16, 128, 16
        x = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        y = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y))
        self._check_code(f, (x, y), 1, 1)

    def test_bmm_horizontal_fusion(self):
        def f(x, y, z, w):
            bmm1 = torch.bmm(x, y)
            bmm2 = torch.bmm(z, w)
            return bmm1 - bmm2 + bmm1 * bmm2

        B, M, K, N = 128, 16, 128, 16
        x = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        y = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)
        z = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        w = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)

        self._check_equal(f, (x, y, z, w))
        self._check_code(f, (x, y, z, w), 1, 2)

    def test_mm_bmm_not_fused(self):
        # Both read x and have equal numel and K, but no tiling reads the bmm's
        # y operand, y[b, k, n] with b = m // 20, by the mm's [40, 136] tiles.
        def f(x, w, y):
            return x @ w, torch.bmm(x.view(2, 20, 72), y)

        x = torch.randn(40, 72, device=GPU_TYPE)
        w = torch.randn(72, 136, device=GPU_TYPE)
        y = torch.randn(2, 72, 136, device=GPU_TYPE)

        self._check_equal(f, (x, w, y))
        code = run_and_get_triton_code(torch.compile(f), x, w, y)
        self.assertEqual(code.count("@triton.jit"), 2)
        self.assertEqual(code.count("tl.dot("), 2)

    def test_bmm_fusion_complex1(self):
        # Out[O[b,i],j] += Input[I[b,i],r] * Weight[W[b],r,j] * Val[b,i]
        def f(inp, weight, val, I_idx, W_idx, O_idx, out):
            x = inp[I_idx]  # [B,I,R]
            y = weight[W_idx]  # [B,R,J]
            t = torch.einsum("bir,brj,bi->bij", x, y, val)
            out.index_add_(0, O_idx.reshape(-1), t.reshape(-1, J))
            return out

        B, I, R, J = 32, 16, 128, 16
        N_in = 128
        N_w = 64
        N_out = 128

        inp = rand_strided((N_in, R), (R, 1), device=GPU_TYPE)
        weight = rand_strided((N_w, R, J), (R * J, J, 1), device=GPU_TYPE)
        val = rand_strided((B, I), (I, 1), device=GPU_TYPE)

        I_idx = torch.randint(0, N_in, (B, I), device=GPU_TYPE, dtype=torch.int64)
        W_idx = torch.randint(0, N_w, (B,), device=GPU_TYPE, dtype=torch.int64)
        O_idx = torch.randint(0, N_out, (B, I), device=GPU_TYPE, dtype=torch.int64)

        out = torch.zeros((N_out, J), device=GPU_TYPE)

        self._check_equal(f, (inp, weight, val, I_idx, W_idx, O_idx, out))
        self._check_code(f, (inp, weight, val, I_idx, W_idx, O_idx, out), 1, 1)

    def test_bmm_fusion_complex2(self):
        # out[Ai[g],m,n] += Av[g,m,k,p] * B[Ak[g,p],k,n]
        def f(Av, B, Ai, Ak, out):
            Bg = B[Ak]  # [G,P,K,N]
            Cg = torch.einsum("gmkp,gpkn->gmn", Av, Bg)  # [G,M,N]
            out.index_add_(0, Ai, Cg)
            return out

        G, M, K, P, N = 128, 16, 64, 8, 16
        NB = 128
        NA = 128

        Av = rand_strided((G, M, K, P), (M * K * P, K * P, P, 1), device=GPU_TYPE)
        B = rand_strided((NB, K, N), (K * N, N, 1), device=GPU_TYPE)

        Ai = torch.randint(0, NA, (G,), device=GPU_TYPE, dtype=torch.int64)
        Ak = torch.randint(0, NB, (G, P), device=GPU_TYPE, dtype=torch.int64)

        out = torch.zeros((NA, M, N), device=GPU_TYPE)

        self._check_equal(f, (Av, B, Ai, Ak, out))
        self._check_code(f, (Av, B, Ai, Ak, out), 1, 1)

    def test_bmm_large_batch_reversed_pid(self):
        def f(x, y):
            z = torch.bmm(x, y)
            return z

        B, M, K, N = 65537, 16, 16, 16
        x = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        y = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)

        f = torch.compile(f)
        code = run_and_get_triton_code(f, x, y)

        FileCheck().check("z0_offset = tl.program_id(0)").check(
            "yoffset = tl.program_id(1)"
        ).check("xoffset = tl.program_id(2)").run(code)

    def test_bmm_no_z_broadcast(self):
        def f(x, y):
            z = torch.bmm(x, y)
            return z

        B, M, K, N = 128, 16, 128, 16
        x = rand_strided((B, M, K), (M * K, K, 1), device=GPU_TYPE)
        y = rand_strided((B, K, N), (K * N, N, 1), device=GPU_TYPE)

        f = torch.compile(f)
        code = run_and_get_triton_code(f, x, y)

        check = FileCheck().check_not("tl.arange(0, Z0_BLOCK)[:, None, None, None]")
        check.check("tl.arange(0, Z0_BLOCK)").check(
            "tl.arange(0, YBLOCK)[None, :, None, None]"
        ).check("tl.arange(0, XBLOCK)[None, None, :, None]").check(
            "tl.arange(0, R0_BLOCK)[None, None, None, :]"
        ).run(code)

    def test_out_dtype(self):
        x = torch.randn(40, 72, device=GPU_TYPE, dtype=torch.bfloat16)
        y = torch.randn(72, 136, device=GPU_TYPE, dtype=torch.bfloat16)
        for f, args in [
            (lambda x, y: torch.mm(x, y, out_dtype=torch.float32), (x, y)),
            (
                lambda x, y: torch.bmm(x, y, out_dtype=torch.float32),
                (x.expand(3, 40, 72), y.expand(3, 72, 136)),
            ),
        ]:
            with self.subTest(len(args[0].shape)):
                torch._dynamo.reset()
                actual, (code,) = run_and_get_code(torch.compile(f), *args)
                self.assertIn("tl.dot", code)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual(actual, f(*args), atol=1e-4, rtol=1e-4)

    def test_zero_alpha_beta(self):
        M, K, N = 40, 72, 136
        cases = {
            "addmm_alpha0": (
                lambda c, x, y: torch.addmm(c, x, y, alpha=0),
                [(N,), (M, K), (K, N)],
            ),
            "addmm_beta0": (
                lambda c, x, y: torch.addmm(c, x, y, beta=0),
                [(N,), (M, K), (K, N)],
            ),
            "baddbmm_alpha0": (
                lambda c, x, y: torch.baddbmm(c, x, y, alpha=0),
                [(N,), (3, M, K), (3, K, N)],
            ),
            "baddbmm_alpha0_beta0": (
                lambda c, x, y: torch.baddbmm(c, x, y, alpha=0, beta=0),
                [(3, M, N), (3, M, K), (3, K, N)],
            ),
        }
        for name, (f, shapes) in cases.items():
            with self.subTest(name):
                args = [torch.randn(shape, device=GPU_TYPE) for shape in shapes]
                torch._dynamo.reset()
                actual, (code,) = run_and_get_code(torch.compile(f), *args)
                # The native lowering, not an extern kernel.
                self.assertNotRegex(code, r"extern_kernels\.\w+\(")
                self.assertEqual(actual, f(*args), atol=1e-4, rtol=1e-4)


@instantiate_parametrized_tests
class TestNativeMatmulChoices(TestCase):
    @parametrize("native_matmul", [False, True])
    def test_choices_use_native_matmul(self, native_matmul):
        # V.choices decides which matmuls are lowered natively, whatever
        # triton.native_matmul says.
        asked = []

        class Choices(InductorChoices):
            def use_native_matmul(self, mat1, mat2):
                asked.append(mat1.get_dtype())
                return mat1.get_dtype() == torch.float32

        dtypes = {torch.float32: True, torch.bfloat16: False, torch.float64: False}
        with (
            inductor_config.patch(
                {
                    "triton.native_matmul": native_matmul,
                    "max_autotune": False,
                    "force_disable_caches": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
            V.set_choices_handler(Choices()),
        ):
            for dtype, native in dtypes.items():
                with self.subTest(dtype=dtype):
                    a = torch.randn(40, 72, device=GPU_TYPE, dtype=dtype)
                    b = torch.randn(72, 136, device=GPU_TYPE, dtype=dtype)
                    torch._dynamo.reset()
                    actual, (code,) = run_and_get_code(torch.compile(torch.mm), a, b)
                    self.assertEqual("tl.dot" in code, native)
                    self.assertEqual("extern_kernels.mm(" in code, not native)
                    self.assertEqual(actual, a @ b, atol=1e-4, rtol=1e-4)
        # V.choices is asked about fp64 too, which only the default declines:
        # tl.dot takes no fp64.
        self.assertEqual(set(asked), {torch.float32, torch.bfloat16, torch.float64})


@inductor_config.patch({"triton.native_matmul": True})
@instantiate_parametrized_tests
class TestNativeMatmulRowReduction(TestCase):
    """[M, N] -> [M] reductions of a native matmul fuse into the matmul kernel."""

    def check(self, f, args, *, fused, tol=5e-2):
        metrics.reset()
        torch._dynamo.reset()
        actual, code = run_and_get_code(torch.compile(f), *args)
        self.assertEqual(actual, f(*args), atol=tol, rtol=tol)
        self.assertEqual(metrics.generated_kernel_count == 1, fused)
        return code[0]

    @parametrize(
        "shape",
        (
            (256, 128, 16),
            (256, 2048, 64),
            (256, 1024, 128),
            (256, 128, 62),
            (512, 4096, 64),
            (128, 64, 64),
        ),
    )
    def test_output_reduction(self, shape):
        def f(x, w1, bias1, w2, bias2):
            hidden = torch.relu(x @ w1 + bias1)
            return (hidden * w2).sum(dim=-1) + bias2

        m, k, n = shape
        args = (
            torch.randn(m, k, dtype=torch.float16),
            torch.randn(k, n, dtype=torch.float16),
            torch.randn(n, dtype=torch.float16),
            torch.randn(n, dtype=torch.float16),
            torch.randn(1, dtype=torch.float16),
        )
        self.check(f, args, fused=k <= 512, tol=5e-1)

    def test_reduced_epilogue(self):
        def f(x, weight, scale):
            return torch.sqrt((x @ weight).sum(-1).abs()) * scale

        args = (
            torch.randn(100, 64, dtype=torch.float16),
            torch.randn(64, 100, dtype=torch.float16),
            torch.randn(100, dtype=torch.float16),
        )
        code = self.check(f, args, fused=True)
        # The row stage is rank 2, so [M] stores are not repeated across a row.
        FileCheck().check("tl.sum(").check("tl.store(").check_same(
            "local_xindex_mask)"
        ).run(code)

    def test_matmul_output_precision(self):
        def f(x, weight):
            return (x @ weight).sum(-1)

        x = torch.ones((16, 16), dtype=torch.float16)
        weight = torch.empty((16, 8), dtype=torch.float16)
        weight[:, 0::2] = 5000
        weight[:, 1::2] = -5000
        code = self.check(f, (x, weight), fused=True, tol=0)
        FileCheck().check("Original ATen: [aten.mm, aten.sum]").check("tl.dot").check(
            ".to(tl.float16)"
        ).check("tl.sum").run(code)

    def test_row_reduction_output_precision(self):
        def f(x, weight):
            reduced = (x @ weight).sum(-1)
            return (reduced - 4.3984375) * 1000

        x = torch.zeros((16, 16), dtype=torch.float16)
        x[:, 0] = 1
        weight = torch.zeros((16, 8), dtype=torch.float16)
        weight[0, ::2] = 1
        weight[0, 1::2] = 0.1
        code = self.check(f, (x, weight), fused=True, tol=0)
        FileCheck().check("tl.dot").check("tl.sum").check(".to(tl.float16)").run(code)

    def test_indirect_index_from_row_reduction_not_fused(self):
        def f(x, weight, table):
            index = (x @ weight).amax(-1).clamp(0, 15).long()
            return table[index] * 2

        args = (
            torch.rand(100, 64, dtype=torch.float16),
            torch.rand(64, 48, dtype=torch.float16) * 0.01,
            torch.randn(16),
        )
        self.check(f, args, fused=False, tol=0)

    @parametrize("reduction_type", ("prod", "any"))
    def test_additional_reduction_types(self, reduction_type):
        def f(x, weight):
            output = x @ weight
            return output.prod(-1) if reduction_type == "prod" else output.any(-1)

        args = (
            torch.eye(16, dtype=torch.float16).repeat(2, 1),
            torch.full((16, 8), 0.5, dtype=torch.float16),
        )
        self.check(f, args, fused=True, tol=1e-3)

    @parametrize("reduction_type", ("amax", "amin"))
    def test_padded_lanes(self, reduction_type):
        def f(x, weight):
            output = x @ weight
            if reduction_type == "amax":
                return output.amax(dim=-1)
            return output.amin(dim=-1)

        sign = -1 if reduction_type == "amax" else 1
        args = (
            torch.ones(16, 16, dtype=torch.float16),
            torch.full((16, 8), sign, dtype=torch.float16),
        )
        code = self.check(f, args, fused=True, tol=0)
        FileCheck().check("tl.where(local_r0_index_mask").run(code)

    def test_atomic_add(self):
        def f(x, weight, index, out):
            return out.index_add_(0, index, (x @ weight).sum(dim=-1))

        torch.manual_seed(6928)
        args = (
            torch.randn(16, 16, dtype=torch.float16),
            torch.randn(16, 8, dtype=torch.float16),
            torch.zeros(16, dtype=torch.int64),
        )
        out = torch.zeros(1, dtype=torch.float16)
        expected = f(*args, out.clone())
        with (
            fresh_inductor_cache(),
            inductor_config.patch(epilogue_fusion_with_atomic_add=True),
        ):
            actual, code = run_and_get_code(torch.compile(f), *args, out.clone())
        self.assertEqual(actual, expected, atol=5e-2, rtol=5e-2)
        FileCheck().check_count("@triton.jit", 1, exactly=True).check(
            "tl.atomic_add"
        ).run(code[0])
        FileCheck().check_not("'mutated_arg_names': []").run(code[0])

    @largeTensorTest("3GB", device=GPU_TYPE, inductor=True)
    def test_index_dtype(self):
        def f(x, weight, scale):
            return ((x @ weight) * scale).sum(dim=-1)

        # Only the row stage reads scale, and its storage spans > 2**31
        # elements, so the fused kernel must use 64-bit indexing.
        stride = 2**27 + 2**24
        scale_storage = torch.ones(15 * stride + 1, dtype=torch.uint8)
        args = (
            torch.randn(16, 16, dtype=torch.float16),
            torch.randn(16, 16, dtype=torch.float16),
            scale_storage[::stride],
        )
        code = self.check(f, args, fused=True)
        if not TEST_WITH_ROCM:
            FileCheck().check(".to(tl.int64)").run(code)

    def test_reused_prologue(self):
        # K == N, so the [M, K] prologue and [M, N] output share a numel.
        def f(x, weight):
            prologue = x + 1
            output = prologue @ weight
            return (output + prologue).sum(dim=-1)

        args = (
            torch.randn(64, 64, dtype=torch.float16),
            torch.randn(64, 64, dtype=torch.float16),
        )
        self.check(f, args, fused=True)

    def test_column_reduction_not_fused(self):
        def f(x, weight):
            return (x @ weight).sum(dim=0)

        args = (
            torch.randn(16, 32, dtype=torch.float16),
            torch.randn(32, 16, dtype=torch.float16),
        )
        self.check(f, args, fused=False)

    def test_mismatched_row_reduction_not_fused(self):
        def f(x, weight, other):
            return (x @ weight).sum(-1) + other.sum(-1)

        args = (
            torch.randn(16, 16, dtype=torch.float16),
            torch.randn(16, 16, dtype=torch.float16),
            torch.randn(16, 32, dtype=torch.float16),
        )
        self.check(f, args, fused=False)

    def test_transposed_pointwise_not_fused(self):
        def f(x, weight):
            output = torch.ops._inductor_test.realize((x @ weight).T + 1)
            return output.sum(dim=-1)

        args = (
            torch.randn(64, 32, dtype=torch.float16),
            torch.randn(32, 64, dtype=torch.float16),
        )
        self.check(f, args, fused=False)

    @parametrize("case", ("flattened", "reshaped"))
    def test_partial_row_reduction_not_fused(self, case):
        def f(x, weight):
            output = x @ weight
            if case == "flattened":
                return output.reshape(1, -1).expand(64, -1).sum(-1)
            return output.reshape(32, 1, 8).expand(32, 32, 8).amax(-1)

        m, n = (4, 8) if case == "flattened" else (16, 16)
        args = (
            torch.randn(m, 64, dtype=torch.float16),
            torch.randn(64, n, dtype=torch.float16),
        )
        self.check(f, args, fused=False)

    @parametrize("op", ("sort", "cumsum"))
    def test_sort_scan_not_fused(self, op):
        def f(x, weight):
            output = x @ weight
            return output.sort(-1).values if op == "sort" else output.cumsum(-1)

        args = (torch.randn(64, 32), torch.randn(32, 16))
        self.check(f, args, fused=False, tol=1e-4)

    def test_broadcast_consumer_not_fused(self):
        def f(x, weight):
            hidden = x @ weight
            return hidden - hidden.sum(-1, keepdim=True)

        args = (
            torch.randn(256, 128, dtype=torch.float16),
            torch.randn(128, 16, dtype=torch.float16),
        )
        self.check(f, args, fused=False)


class TestNativeMatmulRowReductionScheduling(TestCase):
    @parametrize("coalesce", (False, True))
    def test_benchmark_fusion(self, device, coalesce):
        def f(x, weight):
            return (x @ weight).sum(-1)

        args = (
            torch.randn(16, 16, device=device, dtype=torch.float16),
            torch.randn(16, 8, device=device, dtype=torch.float16),
        )
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "benchmark_fusion": True,
                    "triton.coalesce_tiling_analysis": coalesce,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), *args)
        self.assertEqual(actual, f(*args), atol=5e-2, rtol=5e-2)
        FileCheck().check_count("@triton.jit", 1, exactly=True).check("tl.dot").check(
            "tl.sum"
        ).run(code[0])

    @parametrize("per_subkernel_blocks", (False, True))
    @parametrize("autotune", (0, 1))
    def test_combo_kernel(self, device, per_subkernel_blocks, autotune):
        def f(x, weight, z):
            return (x @ weight).sum(-1), z.sin()

        args = (
            torch.randn(16, 16, device=device, dtype=torch.float16),
            torch.randn(16, 8, device=device, dtype=torch.float16),
            torch.randn(137, device=device),
        )
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "combo_kernels": True,
                    "combo_kernels_autotune": autotune,
                    "combo_kernel_peak_memory_pct_threshold": None,
                    "combo_kernel_per_subkernel_blocks": per_subkernel_blocks,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), *args)
        self.assertEqual(actual, f(*args), atol=5e-2, rtol=5e-2)
        FileCheck().check("tl.dot").check("tl.sum").run(code[0])

    @parametrize("n", (8, 128))
    @parametrize("per_subkernel_blocks", (False, True))
    @parametrize("autotune", (0, 1))
    def test_combo_kernel_complete_rows(
        self, device, n, per_subkernel_blocks, autotune
    ):
        def f(x, weight, z):
            return (x @ weight).sum(-1), (z @ weight).sum(-1)

        args = (
            torch.randn(16, 16, device=device, dtype=torch.float16),
            torch.randn(16, n, device=device, dtype=torch.float16),
            torch.randn(32, 16, device=device, dtype=torch.float16),
        )
        metrics.reset()
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "combo_kernels": True,
                    "combo_kernels_autotune": autotune,
                    "combo_kernel_peak_memory_pct_threshold": None,
                    "combo_kernel_per_subkernel_blocks": per_subkernel_blocks,
                    "triton.coalesce_tiling_analysis": True,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), *args)
        self.assertEqual(actual, f(*args), atol=5e-2, rtol=5e-2)
        self.assertEqual(metrics.generated_kernel_count, 2)
        source = "\n".join(code)
        FileCheck().check_count("@triton.jit", 2, exactly=True).run(source)
        FileCheck().check_count("tl.dot", 2, exactly=True).run(source)
        FileCheck().check_count("tl.sum", 2, exactly=True).run(source)
        FileCheck().check_not("combo_grid_meta").run(source)


instantiate_device_type_tests(
    TestNativeMatmulRowReductionScheduling, globals(), only_for=GPU_TYPE
)


class TestNativeMatmulRowReductionHeuristic(TestCase):
    @parametrize("k", (511, 512, 513, 1024))
    @parametrize("m,n", ((256, 128), (4096, 64)))
    def test_matvec_k_limit(self, device, k, m, n):
        def f(x, weight, z):
            return (x @ weight) @ z

        x = torch.ones(m, k, device=device, dtype=torch.float16)
        weight = torch.full((k, n), 1 / k, device=device, dtype=torch.float16)
        z = torch.ones(n, device=device, dtype=torch.float16)
        metrics.reset()
        torch._dynamo.reset()
        with inductor_config.patch({"triton.native_matmul": True}):
            actual, _ = run_and_get_code(torch.compile(f), x, weight, z)
        self.assertEqual(actual, f(x, weight, z))
        self.assertEqual(metrics.generated_kernel_count, 1 if k <= 512 else 2)


instantiate_device_type_tests(
    TestNativeMatmulRowReductionHeuristic, globals(), only_for=GPU_TYPE
)


class TestXPUNativeMatmul(TestCase):
    @staticmethod
    def _is_xe2_or_newer(device) -> bool:
        from torch.xpu._utils import get_xpu_arch, XPUArch

        return get_xpu_arch(torch.device(device)) >= XPUArch.Xe2

    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_xpu_descriptor_mm_codegen_and_numerics(self, device, dtype):
        def f(a, b):
            return a @ b

        a = torch.randn(256, 256, device=device, dtype=dtype)
        b = torch.randn(256, 256, device=device, dtype=dtype)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), a, b)
        self.assertTrue(same(f(a, b), actual, tol=2e-2))
        source = "\n".join(code)
        FileCheck().check("_nm_group_size = 8 * _nm_num_pid_n").check("tl.dot").run(
            source
        )
        if self._is_xe2_or_newer(device):
            FileCheck().check("tl.make_tensor_descriptor(").check(
                "r0_offset = (r0_iter * R0_BLOCK)"
            ).run(source)

    def test_xpu_large_mnk_keeps_32bit_descriptor(self, device):
        if not self._is_xe2_or_newer(device):
            self.skipTest("Xe2+ tensor descriptors required")

        # M * N * K = 2048 * 2048 * 1024 = 2^32 > int32 max, while each buffer
        # has <= 4M elements and fits comfortably in int32 coordinates.
        def f(a, b):
            return a @ b

        a = torch.randn(2048, 1024, device=device, dtype=torch.bfloat16)
        b = torch.randn(1024, 2048, device=device, dtype=torch.bfloat16)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), a, b)
        self.assertTrue(same(f(a, b), actual, tol=5e-2))
        FileCheck().check("tl.make_tensor_descriptor(").check("tl.dot").run(
            "\n".join(code)
        )

    def test_xpu_bmm_grid3d_and_sliced_2d_descriptor(self, device):
        # [M, B, K] transposed A and [M, B, N] transposed C: batch dim would
        # sit in the middle of a rank-3 descriptor ([YBLOCK, Z0_BLOCK, R0_BLOCK]),
        # so XPU slices Z0_BLOCK into the base pointer to emit native rank-2
        # descriptors and uses Grid3D (batch on program_id(2)).
        def f(x, w):
            return torch.bmm(x.transpose(0, 1), w).transpose(0, 1).contiguous()

        x = torch.randn(128, 8, 128, device=device, dtype=torch.float16)
        w = torch.randn(8, 128, 128, device=device, dtype=torch.float16)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual, code = run_and_get_code(torch.compile(f), x, w)
        self.assertTrue(same(f(x, w), actual, tol=2e-2))
        source = "\n".join(code)
        FileCheck().check("'grid_type': 'Grid3D'").check(
            "z0_offset = tl.program_id(2) * Z0_BLOCK"
        ).run(source)
        if self._is_xe2_or_newer(device):
            FileCheck().check("tl.make_tensor_descriptor(").check(
                "shape=[128, 128]"
            ).check("block_shape=[YBLOCK, R0_BLOCK]").run(source)

    def test_xpu_expensive_prologue_realized(self, device):
        def f_heavy(x0, x1, bias, w):
            a = (x0 * torch.tanh(x1 + bias)).transpose(0, 1)
            return torch.bmm(a, w)

        def f_light(x, w):
            return (x + 1.0) @ w

        x0 = torch.randn(64, 4, 64, device=device, dtype=torch.float16)
        x1 = torch.randn(64, 4, 64, device=device, dtype=torch.float16)
        bias = torch.randn(4, 64, device=device, dtype=torch.float16)
        w = torch.randn(4, 64, 256, device=device, dtype=torch.float16)

        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual_heavy, code_heavy = run_and_get_code(
                torch.compile(f_heavy), x0, x1, bias, w
            )
        self.assertTrue(same(f_heavy(x0, x1, bias, w), actual_heavy, tol=5e-2))
        # Expensive tanh prologue is realized into its own pointwise kernel
        # rather than recomputed per N-tile inside the BMM K-loop.
        FileCheck().check_count("@triton.jit", 2, exactly=True).run(
            "\n".join(code_heavy)
        )

        a = torch.randn(64, 64, device=device, dtype=torch.float16)
        b = torch.randn(64, 256, device=device, dtype=torch.float16)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual_light, code_light = run_and_get_code(torch.compile(f_light), a, b)
        self.assertTrue(same(f_light(a, b), actual_light, tol=5e-2))
        # Lightweight prologue stays fused into a single kernel.
        FileCheck().check_count("@triton.jit", 1, exactly=True).run(
            "\n".join(code_light)
        )

    @parametrize("shape", ((64, 63, 64), (64, 64, 16)))
    def test_xpu_unaligned_and_narrow_pitch_fallback(self, device, shape):
        m, k, n = shape

        def f(a, b):
            return a @ b

        a = torch.randn(m, k, device=device, dtype=torch.float16)
        b = torch.randn(k, n, device=device, dtype=torch.float16)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual = torch.compile(f)(a, b)
        self.assertTrue(same(f(a, b), actual, tol=2e-2))

    def test_xpu_reduction_heuristic_configs(self, device):
        from torch._inductor.heuristics.triton_codegen.reduction import (
            XPUReductionHeuristic,
        )

        heuristic = XPUReductionHeuristic()
        mm_cfgs = heuristic._get_native_matmul_configs(
            size_hints={"y": 512, "x": 1024, "r0_": 1024},
            rnumel=1024,
            inductor_meta={},
            triton_meta={"native_matmul": True},
            persistent=False,
        )
        self.assertGreater(len(mm_cfgs), 0)
        self.assertTrue(any(c.num_warps >= 16 for c in mm_cfgs))
        self.assertTrue(all(c.num_stages <= 3 for c in mm_cfgs))

        bmm_cfgs = heuristic._get_native_matmul_configs(
            size_hints={"z0_": 64, "y": 256, "x": 512, "r0_": 512},
            rnumel=512,
            inductor_meta={},
            triton_meta={"native_matmul": True},
            persistent=False,
        )
        self.assertGreater(len(bmm_cfgs), 0)
        self.assertTrue(all(c.kwargs.get("Z0_BLOCK") == 1 for c in bmm_cfgs))

        small_mm_cfgs = heuristic._get_native_matmul_configs(
            size_hints={"y": 16, "x": 128, "r0_": 64},
            rnumel=64,
            inductor_meta={},
            triton_meta={"native_matmul": True},
            persistent=False,
        )
        self.assertGreater(len(small_mm_cfgs), 0)
        self.assertTrue(all(c.kwargs["YBLOCK"] <= 32 for c in small_mm_cfgs))

    def test_xpu_fused_transposed_reduction_axis_fallback(self, device):
        # Fusing attn_output.transpose(1, 2).contiguous() with power-of-2
        # head_dim into o_proj yields a ModularIndexing reduction load that
        # match_mod_div_block splits into a rank-3 descriptor with more dims
        # than the kernel's range trees; native_matmul must fall back to
        # regular loads instead of broadcasting XBLOCK into the left operand.
        def f(attn_out, weight):
            x = attn_out.transpose(1, 2).contiguous().reshape(26, 1792)
            return x @ weight.t()

        attn_out = torch.randn(1, 14, 26, 128, device=device, dtype=torch.bfloat16)
        weight = torch.randn(1792, 1792, device=device, dtype=torch.bfloat16)
        torch._dynamo.reset()
        with (
            fresh_inductor_cache(),
            inductor_config.patch(
                {
                    "triton.native_matmul": True,
                    "test_configs.force_filter_reduction_configs": True,
                }
            ),
        ):
            actual = torch.compile(f)(attn_out, weight)
        self.assertTrue(same(f(attn_out, weight), actual, tol=5e-2))


instantiate_device_type_tests(
    TestXPUNativeMatmul, globals(), only_for="xpu", allow_xpu=True
)


if HAS_GPU:
    torch.set_default_device(GPU_TYPE)

if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
