# Owner(s): ["module: inductor"]
import contextlib
import os
import pathlib
import re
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
from torch._inductor.utils import fresh_cache, run_and_get_code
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

    @parametrize("fp_fusion", [True, False])
    @parametrize("deterministic", [False, True])
    def test_fp_fusion(self, deterministic, fp_fusion):
        from torch._inductor.utils import run_and_get_code

        with inductor_config.patch(
            {"deterministic": deterministic, "triton.enable_fp_fusion": fp_fusion}
        ):
            x = torch.randn(16, device=GPU_TYPE)
            _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2 + 1), x)
        # Deterministic mode alone keeps FMA contraction.
        self.assertIn(f"'enable_fp_fusion': {fp_fusion}", code)

    @inductor_config.patch({"deterministic": True, "triton.enable_fp_fusion": False})
    def test_pointwise_config_numerics(self):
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
                launched.append(
                    (num_configs, cfg.kwargs["XBLOCK"], cfg.num_warps, x_hint)
                )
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
                    for num_configs, xblock, num_warps, _ in launched:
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
            for _, xblock, _, _ in row_kernels:
                self.assertGreater(xblock, 1)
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
            _, strided_xblock, strided_warps, _ = launched[0]
            strided_cfg = (strided_xblock, strided_warps)
            self.assertGreater(strided_xblock, 1)

            size = FULL // 2
            while size >= 8:
                launched.clear()
                torch._dynamo.reset()
                out = compiled_strided(x_strided[:size].contiguous())
                ref = out_full[:size].contiguous()
                self.assertEqual(len(launched), 1)
                self.assertEqual((launched[0][1], launched[0][2]), strided_cfg)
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
            _, contig_xblock, contig_warps, _ = launched[0]
            contig_cfg = (contig_xblock, contig_warps)
            self.assertGreater(contig_xblock, 1)

            size = FULL // 2
            while size >= 1:
                launched.clear()
                torch._dynamo.reset()
                out = compiled_contig(x_contig[:size].contiguous(), w)
                ref = out_full_c[:size].contiguous()
                self.assertEqual(len(launched), 1)
                self.assertEqual((launched[0][1], launched[0][2]), contig_cfg)
                self.assertTrue(
                    torch.equal(ref, out),
                    f"contiguous rms_norm diverged at size={size} (FULL={FULL})",
                )
                size //= 2

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_batch_invariant_saved_tensors_keep_reduction_config(self):
        """Saved backward tensors must not change a reduction's hint or config."""

        def router(x, idx):
            picked = torch.softmax(x, dim=-1).gather(-1, idx)
            return picked / picked.sum(dim=-1, keepdim=True)

        def sigmoid_of_slice(x):
            # The grad graph saves sigmoid(x[:, :8]) in a contiguous buffer.
            picked = torch.sigmoid(x[:, :8])
            return picked / (picked.sum(dim=-1, keepdim=True) + 1.0)

        torch.manual_seed(0)
        x = torch.randn(16384, 128, device=GPU_TYPE)
        idx = torch.rand(16384, 128, device=GPU_TYPE).argsort(dim=-1)[:, :8]

        for fn, args in ((router, (x, idx)), (sigmoid_of_slice, (x,))):
            torch._dynamo.reset()
            compiled = torch.compile(fn)
            with torch.no_grad():
                no_grad_out, no_grad_code = run_and_get_code(compiled, *args)

            torch._dynamo.reset()
            grad_out, grad_code = run_and_get_code(
                compiled, args[0].clone().requires_grad_(), *args[1:]
            )

            self.assertEqual(
                grad_out.detach().view(torch.int32),
                no_grad_out.view(torch.int32),
                msg=fn.__name__,
            )

            grad_hints = re.findall(
                r"reduction_hint=ReductionHint\.\w+", " ".join(grad_code)
            )
            no_grad_hints = re.findall(
                r"reduction_hint=ReductionHint\.\w+", " ".join(no_grad_code)
            )
            self.assertTrue(grad_hints)
            self.assertEqual(grad_hints, no_grad_hints, msg=fn.__name__)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_batch_invariant_small_reduction_hint_one_row(self):
        """Small batches keep the full-batch reduction hint on a <=32-element slice sum."""

        def sum_r32(x):
            return x[:, :32].sum(dim=-1)

        torch.manual_seed(0)
        x = torch.randn(512, 128, device=GPU_TYPE, dtype=torch.float32)

        torch._dynamo.reset()
        ref_full, full_code = run_and_get_code(torch.compile(sum_r32), x)

        torch._dynamo.reset()
        out_two, two_code = run_and_get_code(torch.compile(sum_r32), x[:2].contiguous())

        torch._dynamo.reset()
        out_one, one_code = run_and_get_code(torch.compile(sum_r32), x[:1].contiguous())

        # B=2 vs B=512 stays bitwise identical; B=1 keeps the same ReductionHint
        # (B=1 folds x out of tl.load and broadcasts [1, R0_BLOCK] -> [XBLOCK, R0_BLOCK]
        # when XBLOCK > 1, tracked in TritonKernel.load's batch_invariant TODO).
        self.assertEqual(ref_full[:2].view(torch.int32), out_two.view(torch.int32))
        self.assertEqual(ref_full[:1], out_one)

        full_hints = re.findall(
            r"reduction_hint=ReductionHint\.\w+", " ".join(full_code)
        )
        two_hints = re.findall(r"reduction_hint=ReductionHint\.\w+", " ".join(two_code))
        one_hints = re.findall(r"reduction_hint=ReductionHint\.\w+", " ".join(one_code))
        self.assertTrue(full_hints)
        self.assertEqual(full_hints, two_hints)
        self.assertEqual(full_hints, one_hints)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_non_persistent_reduction_batch_invariance(self):
        """Inner, outer, dynamic-batch, and cooperative-enabled reductions stay bitwise identical across batch sizes."""

        def _bits(tensor):
            return tensor.view(
                torch.int32 if tensor.dtype == torch.float32 else torch.int16
            )

        torch.manual_seed(0)
        x_inner = torch.randn(512, 151936, device=GPU_TYPE, dtype=torch.float32)
        for name, fn in [
            ("sum_fp32", lambda x: x.sum(dim=-1)),
            ("sum_r2048_fp32", lambda x: x[:, :2048].sum(dim=-1)),
            ("log_softmax_fp32", lambda x: torch.log_softmax(x, dim=-1)),
            ("softmax_bf16", lambda x: torch.softmax(x.to(torch.bfloat16), dim=-1)),
        ]:
            torch._dynamo.reset()
            compiled = torch.compile(fn)
            ref_full = compiled(x_inner)
            for batch_size in (1, 16, 256):
                torch._dynamo.reset()
                actual = compiled(x_inner[:batch_size].contiguous())
                self.assertEqual(
                    _bits(ref_full[:batch_size]),
                    _bits(actual),
                    msg=f"{name} diverged at batch_size={batch_size}",
                )

            # Dynamic batch dim vs static batch dim.
            torch._dynamo.reset()
            x_dyn = x_inner[:16].contiguous()
            torch._dynamo.mark_dynamic(x_dyn, 0)
            out_dyn = compiled(x_dyn)
            self.assertEqual(
                _bits(ref_full[:16]),
                _bits(out_dyn),
                msg=f"{name} diverged dynamic-B vs static-B",
            )

        # Outer reduction: [4096, 128, 16].sum(dim=1) crosses x=36864 (x=65536
        # at full batch vs x=16 at B=1), pinning _outer_config_opt.
        x_outer = torch.randn(4096, 128, 16, device=GPU_TYPE, dtype=torch.float32)
        torch._dynamo.reset()
        compiled_outer = torch.compile(lambda x: x.sum(dim=1))
        ref_outer = compiled_outer(x_outer)
        for batch_size in (1, 16, 256):
            torch._dynamo.reset()
            actual = compiled_outer(x_outer[:batch_size].contiguous())
            self.assertEqual(
                _bits(ref_outer[:batch_size]),
                _bits(actual),
                msg=f"outer sum(dim=1) diverged at batch_size={batch_size}",
            )

        # Cooperative reductions are disabled under batch_invariant so batch
        # size cannot toggle cooperative vs non-cooperative reduction trees.
        x_coop = torch.randn(64, 131072, device=GPU_TYPE, dtype=torch.float32)
        with inductor_config.patch({"triton.cooperative_reductions": True}):
            torch._dynamo.reset()
            compiled_coop = torch.compile(lambda x: x.sum(dim=-1))
            ref_coop = compiled_coop(x_coop)
            for batch_size in (1, 4, 16):
                torch._dynamo.reset()
                actual = compiled_coop(x_coop[:batch_size].contiguous())
                self.assertEqual(
                    _bits(ref_coop[:batch_size]),
                    _bits(actual),
                    msg=f"cooperative sum diverged at batch_size={batch_size}",
                )

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_batch_invariant_one_row_store_and_atomic_masks(self):
        """B=1 reductions with XBLOCK > 1 keep xmask on both tl.atomic_add and tl.store."""
        from torch._inductor.utils import run_and_get_code

        indices = torch.zeros(1, device=GPU_TYPE, dtype=torch.int64)
        out_buf = torch.zeros(4, device=GPU_TYPE, dtype=torch.float32)
        x_inner = torch.ones(1, 2048, device=GPU_TYPE, dtype=torch.float32)
        x_outer = torch.ones(1, 2048, 32, device=GPU_TYPE, dtype=torch.float32)

        def inner_atomic(buf, idx, x):
            return buf.scatter_add(0, idx, x.sum(dim=-1))

        def outer_atomic(buf, idx, x):
            return buf.scatter_add(0, idx, x[:, :, :1].sum(dim=1).view(-1))

        for fn, x in ((inner_atomic, x_inner), (outer_atomic, x_outer)):
            torch._dynamo.reset()
            actual, codes = run_and_get_code(
                torch.compile(fn), out_buf.clone(), indices, x
            )
            expected = fn(out_buf.clone(), indices, x)
            self.assertEqual(actual, expected)
            atomics = [
                line for line in codes[0].splitlines() if "tl.atomic_add(" in line
            ]
            self.assertTrue(atomics and all("xmask" in line for line in atomics))

        for fn, x in (
            (lambda x: x.sum(dim=-1), x_inner),
            (lambda x: x.amax(dim=-1), x_inner),
            (lambda x: x[:, :, :1].sum(dim=1), x_outer),
            (lambda x: x.amax(dim=-1), torch.ones(1, 256, device=GPU_TYPE)),
        ):
            torch._dynamo.reset()
            actual, codes = run_and_get_code(torch.compile(fn), x)
            self.assertEqual(actual, fn(x))
            stores = [line for line in codes[0].splitlines() if "tl.store(" in line]
            self.assertTrue(stores and all("xmask" in line for line in stores))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_batch_invariant_scalar_reduction_keeps_split(self):
        """Full reductions (0-D and keepdim=True over all dims) keep 2-stage split reductions."""
        import re

        from torch._inductor.utils import run_and_get_code

        x_scalar = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.float32)
        for case, fn in (
            ("0d_sum", lambda x: x.sum()),
            ("keepdim_amax", lambda x: x.abs().amax(dim=(0, 1), keepdim=True)),
            ("keepdim_var", lambda x: x.var(dim=None, keepdim=True)),
            ("1d_softmax", lambda x: torch.softmax(x.reshape(-1), dim=0)),
        ):
            with self.subTest(case=case):
                torch._dynamo.reset()
                out, codes = run_and_get_code(torch.compile(fn), x_scalar)
                self.assertEqual(out, fn(x_scalar))
                reduction_kernels = re.findall(r"def triton_(?:red|per)_", codes[0])
                self.assertGreaterEqual(len(reduction_kernels), 2)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_batch_invariant_online_softmax_with_fused_output(self):
        """Online softmax keeps scalar accumulators even when B=1 fuses an extra [V] output."""
        from torch._inductor.utils import run_and_get_code

        torch.manual_seed(0)
        x = torch.randn(8, 32768, device=GPU_TYPE, dtype=torch.float32) * 5
        bias = torch.randn(32768, device=GPU_TYPE, dtype=torch.float32)

        def fn(x, bias):
            return torch.log_softmax(x + bias, dim=-1), x.sum(dim=0)

        torch._dynamo.reset()
        (out_full, _), codes_full = run_and_get_code(torch.compile(fn), x, bias)
        torch._dynamo.reset()
        (out_one, _), codes_one = run_and_get_code(
            torch.compile(fn), x[:1].contiguous(), bias
        )

        self.assertEqual(out_full[:1].view(torch.int32), out_one.view(torch.int32))
        if GPU_TYPE == "cuda" and not torch.version.hip:
            self.assertIn("SCALAR_ACCUMULATORS", codes_full[0])
            self.assertIn("SCALAR_ACCUMULATORS", codes_one[0])

        # Broadcast non-contiguous operand: B=1, B=2, and B=16 must pick the same
        # reduction hint (B=2 vs B=16 stays bitwise identical; B=1 hits the
        # TritonKernel.load 1-row broadcast TODO when XBLOCK > 1).
        import re

        for r_size in (512, 2048):
            with self.subTest(case="broadcast_strided_operand", r_size=r_size):
                x_s = torch.randn(16, r_size, device=GPU_TYPE, dtype=torch.float32)
                w_big = torch.randn(r_size * 2, device=GPU_TYPE, dtype=torch.float32)

                def strided_fn(inp, w):
                    return (inp * w[::2]).sum(dim=-1)

                torch._dynamo.reset()
                y_full, c_full = run_and_get_code(torch.compile(strided_fn), x_s, w_big)
                torch._dynamo.reset()
                y_two, c_two = run_and_get_code(
                    torch.compile(strided_fn), x_s[:2].contiguous(), w_big
                )
                torch._dynamo.reset()
                y_one, c_one = run_and_get_code(
                    torch.compile(strided_fn), x_s[:1].contiguous(), w_big
                )
                self.assertEqual(y_full[:2].view(torch.int32), y_two.view(torch.int32))
                self.assertEqual(y_full[:1], y_one)
                h_full = re.findall(r"reduction_hint=ReductionHint\.\w+", c_full[0])
                h_two = re.findall(r"reduction_hint=ReductionHint\.\w+", c_two[0])
                h_one = re.findall(r"reduction_hint=ReductionHint\.\w+", c_one[0])
                self.assertTrue(h_full)
                self.assertEqual(h_full, h_two)
                self.assertEqual(h_full, h_one)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_rms_norm_backward_batch_invariance(self):
        # At T=1 the weight grad's sum over T becomes pointwise and fuses into the
        # per-row dx kernel, so that kernel has more loads than at T=7.
        def fn(x, w):
            return torch.nn.functional.rms_norm(x, (8192,), w, 1e-6)

        torch.manual_seed(0)
        x_full = torch.randn(7, 8192, device=GPU_TYPE)
        w = torch.randn(8192, device=GPU_TYPE)
        grad_out = torch.randn(7, 8192, device=GPU_TYPE)
        grad_x = {}
        for size in (1, 7):
            torch._dynamo.reset()
            x = x_full[:size].clone().requires_grad_()
            torch.compile(fn)(x, w.clone().requires_grad_()).backward(grad_out[:size])
            grad_x[size] = x.grad
        self.assertEqual(grad_x[1].view(torch.int32), grad_x[7][:1].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True)
    @torch.fx.experimental._config.patch(backed_size_oblivious=True)
    def test_batch_invariant_reduction_on_guarded_one_row(self):
        # Lowering unsqueeze on a transposed T=1 input adds the guard T == 1, so the
        # sum's store index x0 folds to 0 while batch_invariant runs XBLOCK > 1.
        def fn(x):
            return x.unsqueeze(-1).sum(1)

        x = torch.randn(8, 1, device=GPU_TYPE).t()
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, dynamic=True)(x), fn(x))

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
