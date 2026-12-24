# Owner(s): ["module: inductor"]
import contextlib
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import torch
import torch._inductor.config as inductor_config
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    skipIf,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    IS_FBCODE,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    HAS_TRITON,
    IS_BIG_GPU,
    requires_triton,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


class DeterministicTestGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        self._exit_stack = contextlib.ExitStack()
        self._exit_stack.enter_context(fresh_cache())
        # Start both independent settings disabled and restore them after each test.
        self._exit_stack.enter_context(inductor_config.patch(deterministic=False))
        self._exit_stack.enter_context(DeterministicGuard(False))

    def tearDown(self) -> None:
        self._exit_stack.close()
        super().tearDown()

    def test_use_deterministic_algorithsm(self):
        old_val = torch.are_deterministic_algorithms_enabled()
        try:
            for new_val in [True, False, True]:
                torch.use_deterministic_algorithms(new_val, warn_only=True)
                self.assertEqual(inductor_config.deterministic_mode_enabled(), new_val)
        finally:
            torch.use_deterministic_algorithms(old_val, warn_only=True)

    def test_reorder_for_locality_preserves_randint_order(self):
        with inductor_config.patch(fallback_random=True):

            def fn():
                torch.manual_seed(0)
                out = torch.randint(0, 100, (4, 1), dtype=torch.int64)
                _ = torch.randint(0, 100, (2, 1), dtype=torch.int64)
                return out

            compiled = torch.compile(fn, backend="inductor")

            torch.manual_seed(0)
            eager = fn()

            torch.manual_seed(0)
            compiled_out = compiled()

            torch.testing.assert_close(eager, compiled_out)

    def test_compile_does_not_leak_deterministic_mode(self):
        def backend(gm, example_inputs):
            torch.use_deterministic_algorithms(True)
            inductor_config.deterministic = True
            return gm.forward

        torch.compile(lambda x: x + 1, backend=backend)(torch.randn(4))
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(inductor_config.deterministic)


@requires_triton()
class DeterministicTestRun2Run(TestCase):
    hw_classification = HardwareClassification.CUDA

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/180681")
    @skipIf(IS_FBCODE, "Skipping run2run determinism test in fbcode")
    @parametrize("model_name", ["GoogleFnet", "BertForMaskedLM", "DistillGPT2"])
    @parametrize("training_or_inference", ["training", "inference"])
    @parametrize("precision", ["float32", "bfloat16", "float16", "amp"])
    def test_run2run_determinism(self, model_name, training_or_inference, precision):
        """
        Test run2run determinism for a few huggingface models.

        The test assumes benchmarks/dynamo/huggingface.py can be found from
        the current working directory.
        """

        def _setup_env(env):
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"  # disable autotune cache
            env["TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE"] = "0"
            env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
            if enable_determinism:
                env["TORCHINDUCTOR_DETERMINISTIC"] = "1"

        # set to false if you want to check how the test fails without
        # the deterministic mode
        enable_determinism = True
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_pkl = os.path.join(tmpdir, "saved.pkl")
            cmd = (
                f"{sys.executable} {REPO_ROOT}/benchmarks/dynamo/huggingface.py --inductor"
                + f" --{precision} --accuracy --only {model_name} --{training_or_inference}"
                + f" --disable-cudagraphs --save-model-outputs-to={saved_pkl}"
            )
            print("Command", cmd)
            env = os.environ.copy()
            _setup_env(env)
            out = subprocess.run(cmd.split(), capture_output=True, env=env)

            # We don't check the accuracy against eager here because some
            # of the combination between model and precision can not
            # pass that accuracy test. But it's still valuable to make
            # sure we generate bitwise equivalent result from run to run.
            # self.assertTrue("pass" in out.stdout.decode())

            cmd = (
                f"{sys.executable} {REPO_ROOT}/benchmarks/dynamo/huggingface.py --inductor"
                + f" --{precision} --accuracy --only {model_name} --{training_or_inference}"
                + f" --disable-cudagraphs --compare-model-outputs-with={saved_pkl}"
            )
            print("Command", cmd)

            # distort benchmarking results
            env["TORCHINDUCTOR_DISTORT_BENCHMARKING_RESULT"] = "inverse"
            out = subprocess.run(cmd.split(), capture_output=True, env=env)
            self.assertTrue(
                "The result is bitwise equivalent to the previously saved result"
                in out.stdout.decode(),
                lambda msg: (
                    f"{msg}\nstdout: {out.stdout.decode()}, stderr: {out.stderr.decode()}"
                ),
            )


@requires_triton()
class DeterministicTestAccelerator(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def setUp(self) -> None:
        super().setUp()
        self._exit_stack = contextlib.ExitStack()
        self._exit_stack.enter_context(fresh_cache())
        self._exit_stack.enter_context(inductor_config.patch(deterministic=False))
        self._exit_stack.enter_context(DeterministicGuard(False))

    def tearDown(self) -> None:
        self._exit_stack.close()
        super().tearDown()

    @parametrize("deterministic", [False, True])
    def test_mm_padding(self, device, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2049, 2049], device=device) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] > 0)

    @parametrize("deterministic", [False, True])
    @inductor_config.patch(max_autotune=True)
    @skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_max_autotune(self, device, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2048, 2048], device=device) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] == 0)
            else:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] > 0)

    def test_pointwise_coordesc_tuning(self, device):
        @torch.compile(mode="max-autotune")
        def f(x):
            return x + 1

        x = torch.randn(2048, device=device)
        self.assertEqual(f(x), x + 1)

        self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("deterministic", [False, True])
    def test_reduction_coordesc_tuning(self, device, deterministic):
        with inductor_config.patch(
            deterministic=deterministic, coordinate_descent_tuning=True
        ):

            @torch.compile()
            def foo(x):
                return x.sum(dim=-1)

            inp = torch.rand([2048, 2048], device=device)

            out = foo(inp)
            self.assertEqual(out, inp.sum(dim=-1))

            if deterministic:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("fp_fusion", [True, False])
    @parametrize("deterministic", [False, True])
    def test_fp_fusion(self, device, deterministic, fp_fusion):
        from torch._inductor.utils import run_and_get_code

        with inductor_config.patch(
            {"deterministic": deterministic, "triton.enable_fp_fusion": fp_fusion}
        ):
            x = torch.randn(16, device=device)
            _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2 + 1), x)
        # Deterministic mode alone keeps FMA contraction.
        self.assertIn(f"'enable_fp_fusion': {fp_fusion}", code)

    @inductor_config.patch({"deterministic": True, "triton.enable_fp_fusion": False})
    def test_pointwise_config_numerics(self, device):
        # XBLOCK=128 and XBLOCK=256 contract different products into an FMA here.
        def fn(x, buf):
            return x / x.shape[0] * 0.01 + buf * 0.99

        x = torch.randn(16384, device=device)
        buf = torch.randn(16384, device=device)
        xblocks, outs = [], []
        # Force opposite timing winners (smallest vs largest XBLOCK).
        for prefer_small in (True, False):
            seen = set()

            def bench(self, launcher, *args, **kwargs):
                xblock = launcher.config.kwargs["XBLOCK"]
                seen.add(xblock)
                return float(xblock) if prefer_small else 1.0 / xblock

            torch._dynamo.reset()
            with (
                fresh_cache(),
                unittest.mock.patch.object(CachingAutotuner, "bench", bench),
            ):
                outs.append(torch.compile(fn, dynamic=True)(x, buf))
            xblocks.append(min(seen) if prefer_small else max(seen))

        self.assertNotEqual(xblocks[0], xblocks[1])
        self.assertEqual(outs[0].view(torch.int32), outs[1].view(torch.int32))

    def test_persistent_reduction_batch_invariance(self, device):
        H = 768
        FULL = 1024

        def fn(x, w, b):
            return torch.nn.functional.layer_norm(x, (H,), weight=w, bias=b)

        torch.manual_seed(0)
        w = torch.randn(H, device=device, dtype=torch.bfloat16)
        b = torch.randn(H, device=device, dtype=torch.bfloat16)
        x_full = torch.randn(FULL, H, device=device, dtype=torch.bfloat16)

        compiled = torch.compile(fn)
        torch._dynamo.reset()
        out_full = compiled(x_full, w, b)
        self.assertEqual(out_full, fn(x_full, w, b))

        # Halving sweep, matching what the benchmark harness does.
        size = FULL // 2
        while size >= 1:
            torch._dynamo.reset()
            out = compiled(x_full[:size].contiguous(), w, b)
            ref = out_full[:size].contiguous()
            self.assertTrue(
                torch.equal(ref, out),
                lambda msg: (
                    f"{msg}\npersistent reduction diverged at size={size} (FULL={FULL})"
                ),
            )
            size //= 2

    def test_cumsum_deterministic(self, device):
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(1_000_003, device=device, dtype=torch.float32)
        compiled = torch.compile(lambda v: torch.cumsum(v, dim=0))

        torch.use_deterministic_algorithms(True, warn_only=False)
        eager = torch.cumsum(x, dim=0)
        result, (_,) = run_and_get_code(compiled, x)
        for _ in range(5):
            self.assertEqual(result.view(torch.int32), compiled(x).view(torch.int32))
        self.assertEqual(result.view(torch.int32), eager.view(torch.int32))

    def test_embedding_dense_backward_deterministic_matches_eager(self, device):
        from torch._inductor.utils import run_and_get_code

        def fn(grad, indices):
            return torch.ops.aten.embedding_dense_backward(grad, indices, 8, -1, False)

        # Many indices into few rows: outside deterministic mode, both eager and
        # the decomposition accumulate with atomics here.
        grad = torch.randn(65536, 64, device=device)
        indices = torch.randint(0, 8, (65536,), device=device)

        _, (code,) = run_and_get_code(torch.compile(fn), grad, indices)
        if device == "cuda":
            self.assertNotIn("embedding_dense_backward.default(", code)

        torch._dynamo.reset()
        torch.use_deterministic_algorithms(True, warn_only=False)
        eager = fn(grad, indices)
        compiled = torch.compile(fn)
        result, (code,) = run_and_get_code(compiled, grad, indices)
        self.assertIn("embedding_dense_backward.default(", code)
        for _ in range(5):
            self.assertEqual(
                result.view(torch.int32), compiled(grad, indices).view(torch.int32)
            )
        self.assertEqual(result.view(torch.int32), eager.view(torch.int32))

    @contextlib.contextmanager
    def _capture_persistent_reduction_configs(self):
        from torch._inductor.runtime.hints import HeuristicType

        launched = []
        orig_run = CachingAutotuner.run

        def spy_run(self_tuner, *args, **kwargs):
            num_configs = len(self_tuner.configs or self_tuner.compile_results)
            res = orig_run(self_tuner, *args, **kwargs)
            if self_tuner.heuristic_type == HeuristicType.PERSISTENT_REDUCTION:
                cfg = self_tuner.launchers[0].config
                x_hint = (self_tuner.size_hints or {}).get("x", 0)
                launched.append((num_configs, dict(cfg.kwargs), cfg.num_warps, x_hint))
            return res

        with unittest.mock.patch.object(CachingAutotuner, "run", spy_run):
            yield launched

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_persistent_reduction_deterministic_avoids_xblock_1(self):
        from torch._inductor.utils import run_and_get_code

        # Strided slices with contiguous reduction dim (indexing r + stride * x)
        # produce ReductionHint.DEFAULT persistent reductions (pytorch#207862).
        def rms_rstd_slice0(t):
            sub = t[:, :32].float()
            return torch.rsqrt((sub * sub).mean(dim=-1) + 1e-6)

        def rms_rstd_slice32(t):
            sub = t[:, 32:64].float()
            return torch.rsqrt((sub * sub).mean(dim=-1) + 1e-6)

        def rms_rstd_r24_nonpow2(t):
            sub = t[:, :24].float()
            return torch.rsqrt((sub * sub).mean(dim=-1) + 1e-6)

        def rms_rstd_r8(t):
            sub = t[:, :8].float()
            return torch.rsqrt((sub * sub).mean(dim=-1) + 1e-6)

        dtype = (
            torch.bfloat16
            if get_interface_for_device(GPU_TYPE).is_bf16_supported(
                including_emulation=False
            )
            else torch.float16
        )
        cases = [
            (
                "r32_slice0",
                rms_rstd_slice0,
                lambda: (torch.randn(16384, 128, device=GPU_TYPE, dtype=dtype),),
            ),
            (
                "r32_slice32",
                rms_rstd_slice32,
                lambda: (torch.randn(16384, 128, device=GPU_TYPE, dtype=dtype),),
            ),
            (
                "r24_nonpow2",
                rms_rstd_r24_nonpow2,
                lambda: (torch.randn(16384, 128, device=GPU_TYPE, dtype=dtype),),
            ),
            (
                "r8_slice0",
                rms_rstd_r8,
                lambda: (torch.randn(16384, 64, device=GPU_TYPE, dtype=dtype),),
            ),
        ]
        for label, fn, make_args in cases:
            with self.subTest(case=label):
                torch.manual_seed(0)
                args = make_args()
                eager = fn(*args)

                torch._dynamo.reset()
                with (
                    fresh_cache(),
                    DeterministicGuard(True),
                    self._capture_persistent_reduction_configs() as launched,
                ):
                    compiled = torch.compile(fn)
                    out, (code,) = run_and_get_code(compiled, *args)
                    self.assertIn("@triton_heuristics.persistent_reduction", code)
                    self.assertIn("ReductionHint.DEFAULT", code)
                    self.assertIn("'has_loadstore_with_contiguous_rdim': True", code)
                    self.assertTrue(launched)
                    for num_configs, cfg_kwargs, num_warps, _ in launched:
                        xblock = cfg_kwargs["XBLOCK"]
                        self.assertEqual(num_configs, 1)
                        self.assertGreater(xblock, 1)
                        if GPU_TYPE == "cuda" and not torch.version.hip:
                            if label == "r8_slice0":
                                self.assertEqual((xblock, num_warps), (32, 2))
                            else:
                                self.assertEqual((xblock, num_warps), (32, 8))
                    torch.testing.assert_close(out, eager)
                    for _ in range(5):
                        self.assertTrue(torch.equal(out, compiled(*args)))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_persistent_reduction_3d_tiled_deterministic(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b):
            return (a + b.transpose(1, 2)).sum(0)

        torch.manual_seed(0)
        dtype = (
            torch.bfloat16
            if get_interface_for_device(GPU_TYPE).is_bf16_supported(
                including_emulation=False
            )
            else torch.float16
        )
        a = torch.randn(32, 4096, 8, device=GPU_TYPE, dtype=dtype)
        b = torch.randn(32, 8, 4096, device=GPU_TYPE, dtype=dtype)
        ref = fn(a.float(), b.float()).to(dtype)

        torch._dynamo.reset()
        with (
            fresh_cache(),
            DeterministicGuard(True),
            self._capture_persistent_reduction_configs() as launched,
        ):
            compiled = torch.compile(fn)
            out, (code,) = run_and_get_code(compiled, a, b)
            self.assertIn("@triton_heuristics.persistent_reduction", code)
            self.assertEqual(len(launched), 1)
            num_configs, cfg_kwargs, num_warps, _ = launched[0]
            self.assertEqual(num_configs, 1)
            self.assertIn("YBLOCK", cfg_kwargs)
            xblock, yblock = cfg_kwargs["XBLOCK"], cfg_kwargs["YBLOCK"]
            self.assertGreater(xblock * yblock, 8)
            if GPU_TYPE == "cuda" and not torch.version.hip:
                self.assertEqual((xblock, yblock, num_warps), (8, 4, 4))
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
            for _ in range(5):
                self.assertTrue(torch.equal(out, compiled(a, b)))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_strided_rms_norm_fwd_bwd_deterministic(self):
        def fn(t, weight):
            return torch.nn.functional.rms_norm(t[:, :32], (32,), weight)

        def run_fwd_bwd(callable_fn, x_base, w_base, grad_out):
            x_leaf = x_base.detach().requires_grad_(True)
            w_leaf = w_base.detach().requires_grad_(True)
            y = callable_fn(x_leaf, w_leaf)
            y.backward(grad_out)
            return y, x_leaf.grad, w_leaf.grad

        torch.manual_seed(0)
        dtype = (
            torch.bfloat16
            if get_interface_for_device(GPU_TYPE).is_bf16_supported(
                including_emulation=False
            )
            else torch.float16
        )
        x = torch.randn(16384, 128, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(32, device=GPU_TYPE, dtype=dtype)
        dy = torch.randn(16384, 32, device=GPU_TYPE, dtype=dtype)
        eager_out = run_fwd_bwd(fn, x, w, dy)

        torch._dynamo.reset()
        with (
            fresh_cache(),
            DeterministicGuard(True),
            self._capture_persistent_reduction_configs() as launched,
        ):
            compiled = torch.compile(fn)
            out = run_fwd_bwd(compiled, x, w, dy)
            self.assertTrue(launched)
            for num_configs, _, _, _ in launched:
                self.assertEqual(num_configs, 1)
            row_kernels = [entry for entry in launched if entry[3] >= 16384]
            self.assertTrue(row_kernels)
            for _, cfg_kwargs, _, _ in row_kernels:
                self.assertGreater(cfg_kwargs["XBLOCK"], 1)
            for got, ref in zip(out, eager_out):
                torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
            for _ in range(5):
                rep = run_fwd_bwd(compiled, x, w, dy)
                for a, b in zip(out, rep):
                    self.assertTrue(torch.equal(a, b))

        # A second fresh compile must produce bit-exact outputs and gradients.
        torch._dynamo.reset()
        with (
            fresh_cache(),
            DeterministicGuard(True),
        ):
            compiled2 = torch.compile(fn)
            out2 = run_fwd_bwd(compiled2, x, w, dy)
            for a, b in zip(out, out2):
                self.assertTrue(torch.equal(a, b))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True)
    def test_persistent_reduction_small_rnumel_batch_invariance(self):
        FULL = 1024

        def strided_fn(x):
            sub = x[:, :32].float()
            return (sub * sub).mean(dim=-1)

        def contig_rms_norm(x, w):
            return torch.nn.functional.rms_norm(x, (32,), w)

        torch.manual_seed(0)
        dtype = (
            torch.bfloat16
            if get_interface_for_device(GPU_TYPE).is_bf16_supported(
                including_emulation=False
            )
            else torch.float16
        )
        x_strided = torch.randn(FULL, 128, device=GPU_TYPE, dtype=dtype)
        x_contig = torch.randn(FULL, 32, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(32, device=GPU_TYPE, dtype=dtype)

        with self._capture_persistent_reduction_configs() as launched:
            # 1. Strided ReductionHint.DEFAULT persistent reduction (rnumel=32).
            # Stop at size=8 because below 8, compute_tiling_strategy scales the
            # x tiling score by size/8 and upgrades the hint to INNER.
            compiled_strided = torch.compile(strided_fn)
            launched.clear()
            torch._dynamo.reset()
            out_full = compiled_strided(x_strided)
            torch.testing.assert_close(out_full, strided_fn(x_strided))
            self.assertEqual(len(launched), 1)
            _, strided_kwargs, strided_warps, _ = launched[0]
            strided_xblock = strided_kwargs["XBLOCK"]
            strided_cfg = (strided_xblock, strided_warps)
            self.assertGreater(strided_xblock, 1)

            size = FULL // 2
            while size >= 8:
                launched.clear()
                torch._dynamo.reset()
                out = compiled_strided(x_strided[:size].contiguous())
                ref = out_full[:size].contiguous()
                self.assertEqual(len(launched), 1)
                self.assertEqual(
                    (launched[0][1]["XBLOCK"], launched[0][2]), strided_cfg
                )
                self.assertTrue(
                    torch.equal(ref, out),
                    f"persistent reduction diverged at size={size} (FULL={FULL})",
                )
                size //= 2

            # 2. Contiguous RMSNorm (rnumel=32, ReductionHint.INNER non-regression
            # guard) stays batch-invariant down to size=1.
            compiled_contig = torch.compile(contig_rms_norm)
            launched.clear()
            torch._dynamo.reset()
            out_full_c = compiled_contig(x_contig, w)
            torch.testing.assert_close(out_full_c, contig_rms_norm(x_contig, w))
            self.assertEqual(len(launched), 1)
            _, contig_kwargs, contig_warps, _ = launched[0]
            contig_xblock = contig_kwargs["XBLOCK"]
            contig_cfg = (contig_xblock, contig_warps)
            self.assertGreater(contig_xblock, 1)

            size = FULL // 2
            while size >= 1:
                launched.clear()
                torch._dynamo.reset()
                out = compiled_contig(x_contig[:size].contiguous(), w)
                ref = out_full_c[:size].contiguous()
                self.assertEqual(len(launched), 1)
                self.assertEqual((launched[0][1]["XBLOCK"], launched[0][2]), contig_cfg)
                self.assertTrue(
                    torch.equal(ref, out),
                    f"contiguous rms_norm diverged at size={size} (FULL={FULL})",
                )
                size //= 2

    @inductor_config.patch(deterministic=True)
    def test_deterministic_flag_survives_compile(self, device):
        # Dynamo restores the deterministic-algorithms state after each frame;
        # that must not turn off Inductor's deterministic mode.
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(16, device=device)
        for fn in (lambda x: x + 1, lambda x: x * 2):
            torch._dynamo.reset()
            _, (code,) = run_and_get_code(torch.compile(fn), x)
            self.assertIn("'deterministic': True", code)
        self.assertTrue(inductor_config.deterministic)


instantiate_device_type_tests(
    DeterministicTestRun2Run,
    globals(),
    only_for="cuda",
)

instantiate_device_type_tests(
    DeterministicTestAccelerator,
    globals(),
    except_for="cpu",
    allow_xpu=True,
)


if __name__ == "__main__":
    if HAS_TRITON:
        run_tests()
