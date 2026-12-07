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
from torch._dynamo.utils import counters
from torch._inductor import metrics
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    IS_BIG_GPU,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


@instantiate_parametrized_tests
class DeterministicTest(TestCase):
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

    @inductor_config.patch(deterministic=True)
    def test_deterministic_flag_survives_compile(self):
        # Dynamo restores the deterministic-algorithms state after each frame;
        # that must not turn off Inductor's deterministic mode.
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(16, device=GPU_TYPE)
        for fn in (lambda x: x + 1, lambda x: x * 2):
            torch._dynamo.reset()
            _, (code,) = run_and_get_code(torch.compile(fn), x)
            self.assertIn("'deterministic': True", code)
        self.assertTrue(inductor_config.deterministic)

    def test_compile_does_not_leak_deterministic_mode(self):
        def backend(gm, example_inputs):
            torch.use_deterministic_algorithms(True)
            inductor_config.deterministic = True
            return gm.forward

        torch.compile(lambda x: x + 1, backend=backend)(torch.randn(4))
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(inductor_config.deterministic)

    @parametrize("deterministic", [False, True])
    def test_mm_padding(self, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2049, 2049], device=GPU_TYPE) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] > 0)

    @parametrize("deterministic", [False, True])
    @inductor_config.patch(max_autotune=True)
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_max_autotune(self, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2048, 2048], device=GPU_TYPE) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] == 0)
            else:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] > 0)

    def test_pointwise_coordesc_tuning(self):
        @torch.compile(mode="max-autotune")
        def f(x):
            return x + 1

        x = torch.randn(2048, device=GPU_TYPE)
        self.assertEqual(f(x), x + 1)

        self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("deterministic", [False, True])
    def test_reduction_coordesc_tuning(self, deterministic):
        with inductor_config.patch(
            deterministic=deterministic, coordinate_descent_tuning=True
        ):

            @torch.compile()
            def foo(x):
                return x.sum(dim=-1)

            inp = torch.rand([2048, 2048], device=GPU_TYPE)

            out = foo(inp)
            self.assertEqual(out, inp.sum(dim=-1))

            if deterministic:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("fp_fusion", [None, True, False])
    @parametrize("deterministic", [False, True])
    def test_fp_fusion(self, deterministic, fp_fusion):
        from torch._inductor.utils import run_and_get_code

        with inductor_config.patch(
            {"deterministic": deterministic, "triton.enable_fp_fusion": fp_fusion}
        ):
            x = torch.randn(16, device=GPU_TYPE)
            _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2 + 1), x)
        # By default deterministic mode turns off Triton's contraction; setting
        # enable_fp_fusion explicitly wins.
        triton_fusion = (not deterministic) if fp_fusion is None else fp_fusion
        self.assertIn(f"'enable_fp_fusion': {triton_fusion}", code)

    @parametrize("fp_fusion", [None, True])
    def test_fp_fusion_deterministic_algorithms(self, fp_fusion):
        from torch._inductor.utils import run_and_get_code

        # Deterministic algorithms enabled for this thread count as deterministic
        # mode, even with config.deterministic unset.
        with (
            inductor_config.patch({"triton.enable_fp_fusion": fp_fusion}),
            DeterministicGuard(True),
        ):
            x = torch.randn(16, device=GPU_TYPE)
            _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2 + 1), x)
        self.assertIn(f"'enable_fp_fusion': {bool(fp_fusion)}", code)

    @parametrize(
        "deterministic,fp_fusion",
        [(True, None), (False, False)],
        name_fn=lambda d, f: "deterministic" if d else "fp_fusion_off",
    )
    def test_pointwise_config_numerics(self, deterministic, fp_fusion):
        # XBLOCK=128 and XBLOCK=256 contract different products into an FMA here.
        def fn(x, buf):
            return x / x.shape[0] * 0.01 + buf * 0.99

        x = torch.randn(16384, device=GPU_TYPE)
        buf = torch.randn(16384, device=GPU_TYPE)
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
                inductor_config.patch(
                    {
                        "deterministic": deterministic,
                        "triton.enable_fp_fusion": fp_fusion,
                    }
                ),
                fresh_cache(),
                unittest.mock.patch.object(CachingAutotuner, "bench", bench),
            ):
                outs.append(torch.compile(fn, dynamic=True)(x, buf))
            xblocks.append(min(seen) if prefer_small else max(seen))

        self.assertNotEqual(xblocks[0], xblocks[1])
        self.assertEqual(outs[0].view(torch.int32), outs[1].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True)
    def test_persistent_reduction_batch_invariance(self):
        H = 768
        FULL = 1024

        def fn(x, w, b):
            return torch.nn.functional.layer_norm(x, (H,), weight=w, bias=b)

        torch.manual_seed(0)
        w = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        x_full = torch.randn(FULL, H, device=GPU_TYPE, dtype=torch.bfloat16)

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
                lambda msg: f"{msg}\npersistent reduction diverged at size={size} (FULL={FULL})",
            )
            size //= 2

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @parametrize("dtype", [torch.bfloat16, torch.float16])
    @parametrize("dynamic", [False, True])
    @inductor_config.patch(batch_invariant=True, emulate_precision_casts=True)
    def test_batch_invariant_grad_matches_no_grad(self, dtype, dynamic):
        # Backward saves `score`, so the grad graph rounds it to dtype. Under no_grad,
        # `score` fuses into `gate`, and emulate_precision_casts rounds it the same way.
        def fn(x, w1, w2):
            score = (x.float() * w1.float()).sum(-1, keepdim=True).to(x.dtype)
            gate = torch.sigmoid(score.float().abs().sqrt()).to(x.dtype)
            return (x.float() * gate.float() * w2.float()).to(x.dtype)

        torch.manual_seed(0)
        x = torch.randn(1024, 2560, device=GPU_TYPE, dtype=dtype)
        w1 = torch.randn(2560, device=GPU_TYPE, dtype=dtype, requires_grad=True)
        w2 = torch.randn(2560, device=GPU_TYPE, dtype=dtype, requires_grad=True)
        compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)

        out_grad = compiled(x.clone().requires_grad_(), w1, w2)
        out_grad.sum().backward()
        out_grad = out_grad.detach()
        with torch.no_grad():
            out_no_grad = compiled(x, w1, w2)
            out_no_grad_8_rows = compiled(x[:8].clone(), w1, w2)
        self.assertEqual(out_grad.view(torch.int16), out_no_grad.view(torch.int16))
        self.assertEqual(
            out_grad[:8].view(torch.int16), out_no_grad_8_rows.view(torch.int16)
        )

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, emulate_precision_casts=True)
    def test_batch_invariant_emulate_casts_keep_fusion(self):
        # emulate_precision_casts rounds each bf16 load in registers. Those casts must not make
        # the no_grad graph realize `keys * score_weight`: the grad graph fuses it into the sum,
        # and a separate sum gives different bits at this shape.
        def fn(block_residual, partial_block, norm_weight, proj_weight):
            values = torch.cat((block_residual, partial_block.unsqueeze(1)), dim=1)
            values = values.float()
            keys = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + 1e-6)
            score_weight = norm_weight.float() * proj_weight.float()
            probs = torch.softmax((keys * score_weight).sum(-1), dim=-1)
            return (probs.unsqueeze(-1) * values).sum(1).to(block_residual.dtype)

        torch.manual_seed(0)
        inputs = [
            torch.randn(256, 7, 7168, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(256, 7168, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(7168, device=GPU_TYPE, dtype=torch.bfloat16),
            torch.randn(7168, device=GPU_TYPE, dtype=torch.bfloat16),
        ]
        compiled = torch.compile(fn, dynamic=True)

        out_grad = compiled(*[t.clone().requires_grad_() for t in inputs]).detach()
        with torch.no_grad():
            out_no_grad = compiled(*inputs)
        self.assertEqual(out_grad.view(torch.int16), out_no_grad.view(torch.int16))

        # The no_grad graph compiles the same kernels as without the rounding casts.
        kernel_counts = {}
        for emulate_precision_casts in (True, False):
            torch._dynamo.reset()
            metrics.reset()
            with (
                inductor_config.patch(
                    emulate_precision_casts=emulate_precision_casts,
                    force_disable_caches=True,
                ),
                torch.no_grad(),
            ):
                torch.compile(fn, dynamic=True)(*inputs)
            kernel_counts[emulate_precision_casts] = metrics.generated_kernel_count
        self.assertEqual(kernel_counts[True], kernel_counts[False])

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_cumsum_deterministic(self):
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(1_000_003, device=GPU_TYPE, dtype=torch.float32)
        compiled = torch.compile(lambda v: torch.cumsum(v, dim=0))

        torch.use_deterministic_algorithms(True, warn_only=False)
        eager = torch.cumsum(x, dim=0)
        result, (_,) = run_and_get_code(compiled, x)
        for _ in range(5):
            self.assertEqual(result.view(torch.int32), compiled(x).view(torch.int32))
        self.assertEqual(result.view(torch.int32), eager.view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_embedding_dense_backward_deterministic_matches_eager(self):
        from torch._inductor.utils import run_and_get_code

        def fn(grad, indices):
            return torch.ops.aten.embedding_dense_backward(grad, indices, 8, -1, False)

        # Many indices into few rows: outside deterministic mode, both eager and
        # the decomposition accumulate with atomics here.
        grad = torch.randn(65536, 64, device=GPU_TYPE)
        indices = torch.randint(0, 8, (65536,), device=GPU_TYPE)

        _, (code,) = run_and_get_code(torch.compile(fn), grad, indices)
        if GPU_TYPE == "cuda":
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

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/180681")
    @unittest.skipIf(IS_FBCODE, "Skipping run2run determinism test in fbcode")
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
                lambda msg: f"{msg}\nstdout: {out.stdout.decode()}, stderr: {out.stderr.decode()}",
            )


if __name__ == "__main__":
    if HAS_GPU_AND_TRITON:
        run_tests()
