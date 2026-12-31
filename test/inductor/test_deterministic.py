# Owner(s): ["module: inductor"]
import contextlib
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import warnings

import torch
import torch._dynamo.testing
import torch._inductor.config as inductor_config
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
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

        def static(t):
            # mark_static keeps Dynamo from auto-marking dim 0, so each size
            # compiles static: this checks the persistent-reduction size-hint
            # floor, not the unbacked batch dim.
            torch._dynamo.mark_static(t, 0)
            return t

        static(w)
        static(b)
        compiled = torch.compile(fn)
        torch._dynamo.reset()
        out_full = compiled(static(x_full), w, b)
        self.assertEqual(out_full, fn(x_full, w, b))

        # Halving sweep, matching what the benchmark harness does.
        size = FULL // 2
        while size >= 1:
            torch._dynamo.reset()
            out = compiled(static(x_full[:size].contiguous()), w, b)
            ref = out_full[:size].contiguous()
            self.assertTrue(
                torch.equal(ref, out),
                lambda msg: f"{msg}\npersistent reduction diverged at size={size} (FULL={FULL})",
            )
            size //= 2

    def test_mark_batch_invariant_input_validation(self):
        x = torch.randn(8, 16, 32)
        torch._dynamo.mark_batch_invariant(x, dim=-1, optimization_size=2048)
        self.assertEqual(x._dynamo_batch_invariant_dims, {2})
        self.assertEqual(x._dynamo_batch_invariant_hints, {2: 2048})

        x2 = torch.randn(8, 16, 32)
        torch._dynamo.mark_batch_invariant(x2, dim=(0, 2), optimization_size=1024)
        self.assertEqual(x2._dynamo_batch_invariant_dims, {0, 2})
        self.assertEqual(x2._dynamo_batch_invariant_hints, {0: 1024, 2: 1024})

        with self.assertRaises(IndexError):
            torch._dynamo.mark_batch_invariant(x, dim=5)
        with self.assertRaises(IndexError):
            torch._dynamo.mark_batch_invariant(x, dim=-5)
        with self.assertRaises(TypeError):
            torch._dynamo.mark_batch_invariant(x, dim=True)
        with self.assertRaises(ValueError):
            torch._dynamo.mark_batch_invariant(x, dim=())
        with self.assertRaises(TypeError):
            torch._dynamo.mark_batch_invariant(x, dim="0")  # type: ignore[arg-type]
        for bad_opt in (0, -1):
            with self.assertRaises(ValueError):
                torch._dynamo.mark_batch_invariant(x, dim=0, optimization_size=bad_opt)
        for bad_opt_type in (True, "4096"):
            with self.assertRaises(TypeError):
                torch._dynamo.mark_batch_invariant(
                    x,
                    dim=0,
                    optimization_size=bad_opt_type,  # type: ignore[arg-type]
                )

        linear = torch.nn.Linear(16, 16)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            torch._dynamo.mark_batch_invariant(linear.weight, dim=0)
            self.assertTrue(any("nn.Parameter" in str(w.message) for w in ws))

    @parametrize("dynamic", [False, True])
    def test_batch_invariant_auto_marks_dim0_unbacked(self, dynamic):
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        x = torch.randn(8, 64)
        with inductor_config.patch(batch_invariant=True):
            compiled = torch.compile(
                lambda a: a.sum(-1), backend=cnt, dynamic=dynamic, fullgraph=True
            )
            o8 = compiled(x)
            o1 = compiled(x[:1].clone())
            o3 = compiled(x[:3])
        self.assertEqual(cnt.frame_count, 1)
        self.assertTrue(torch.equal(o1, o8[:1]))
        self.assertTrue(torch.equal(o3, o8[:3]))
        self.assertFalse(hasattr(x, "_dynamo_hint_overrides"))
        self.assertFalse(hasattr(x, "_dynamo_unbacked_indices"))

    def test_batch_invariant_size_one_broadcast_error(self):
        a, b = torch.randn(8, 64), torch.randn(1, 64)
        torch._dynamo.reset()
        with inductor_config.patch(batch_invariant=True):
            with self.assertRaisesRegex(Exception, r"mark_static\(t, 0\)"):
                torch.compile(lambda x, y: x + y, backend="eager")(a, b)

    def test_batch_invariant_mark_static_opt_out(self):
        a = torch.randn(8, 64)
        b = torch.randn(1, 64)
        torch._dynamo.mark_static(b, 0)
        with inductor_config.patch(batch_invariant=True):
            out = torch.compile(
                lambda x, y: (x + y).sum(-1), dynamic=False, fullgraph=True
            )(a, b)
        self.assertEqual(out, (a + b).sum(-1))

    def test_batch_invariant_graph_break_and_user_inputs_only(self):
        def capture(fn, inp, *, bi_flag=True, manual_dim=None, opt_size=None):
            torch._dynamo.reset()
            shapes_and_hints = []

            def cap(gm, ex):
                fm = torch._guards.detect_fake_mode(ex)
                phs = []
                for n in gm.graph.nodes:
                    if n.op == "placeholder":
                        val = n.meta.get("example_value", n.meta.get("val"))
                        if isinstance(val, torch.Tensor):
                            phs.append(tuple(val.shape))
                shapes_and_hints.append((phs, dict(fm.shape_env.var_to_hint_override)))
                return gm.forward

            if manual_dim is not None:
                torch._dynamo.mark_batch_invariant(
                    inp, dim=manual_dim, optimization_size=opt_size
                )
            with inductor_config.patch(batch_invariant=bi_flag):
                torch.compile(fn, backend=cap, dynamic=False)(inp)
            return shapes_and_hints

        # Under global config.batch_invariant, resume frames naturally re-mark dim 0.
        def plain_gb(a):
            t = a + 1.0
            torch._dynamo.graph_break()
            return t.sum(-1)

        sgs = capture(plain_gb, torch.randn(8, 64))
        self.assertEqual(len(sgs), 2)
        self.assertIsInstance(sgs[0][0][0][0], torch.SymInt)
        self.assertIsInstance(sgs[1][0][0][0], torch.SymInt)
        self.assertEqual(list(sgs[1][1].values()), [4096])

        # Closed-over (non-user-input) tensors stay static under batch_invariant=True.
        closed_bias = torch.ones(1, 64)

        def with_closure(a):
            return (a + closed_bias).sum(-1)

        sgs_c = capture(with_closure, torch.randn(8, 64))
        self.assertEqual(len(sgs_c), 1)
        tensor_shapes = sgs_c[0][0]
        self.assertTrue(
            any(isinstance(sh[0], int) and sh == (1, 64) for sh in tensor_shapes)
        )
        self.assertTrue(any(isinstance(sh[0], torch.SymInt) for sh in tensor_shapes))

        # Manual mark_batch_invariant(dim=1, optimization_size=2048) without global flag.
        sgs_m = capture(
            lambda a: a.sum(-1),
            torch.randn(16, 8, 64),
            bi_flag=False,
            manual_dim=1,
            opt_size=2048,
        )
        self.assertEqual(len(sgs_m), 1)
        self.assertEqual(sgs_m[0][0][0][0], 16)
        self.assertIsInstance(sgs_m[0][0][0][1], torch.SymInt)
        self.assertEqual(list(sgs_m[0][1].values()), [2048])

    def test_batch_invariant_min1_and_mark_static_opt_out(self):
        with inductor_config.patch(batch_invariant=True):
            # Zero-size / >=1 lower bound cases enabled by min=1 on non-empty dim 0
            for fn, args in [
                (torch.nn.BatchNorm2d(8).eval(), (torch.randn(4, 8, 4, 4),)),
                (
                    lambda x: (torch.logsumexp(x, -1), torch.logsumexp(x, 0)),
                    (torch.randn(4, 8),),
                ),
                (lambda x: torch.roll(x, [-1, 2], [1, 2]), (torch.randn(4, 8, 8),)),
                (lambda x: x.cummin(0), (torch.randn(4, 8),)),
                (lambda x: torch.fft.fftn(x), (torch.randn(4, 8),)),
            ]:
                torch._dynamo.reset()
                compiled = torch.compile(fn, fullgraph=True)
                self.assertEqual(compiled(*args), fn(*args))

            # cumprod backward (512*u0 <= 1 is statically False with min=1)
            torch._dynamo.reset()
            x = torch.randn(4, 512, requires_grad=True)
            xr = x.detach().clone().requires_grad_(True)
            xr.cumprod(-1).sum().backward()
            torch.compile(lambda t: t.cumprod(-1).sum(), fullgraph=True)(x).backward()
            self.assertEqual(x.grad, xr.grad)

            # Empty tensor dim 0 == 0 does not crash with min=1
            torch._dynamo.reset()
            e0 = torch.empty(0, 8)
            self.assertEqual(
                torch.compile(lambda t: torch.cat([t, t], dim=0))(e0).shape, (0, 8)
            )

            # mark_static(x, 0) opt-out unblocks structural dim-0 ops (split/unbind/chunk/resize)
            for fn_s, shape_s in [
                (lambda t: t.split(2, dim=0), (4, 8)),
                (lambda t: t.unbind(0), (4, 8)),
                (lambda t: t.chunk(2, dim=0), (4, 8)),
                (lambda t: torch.ops.aten.resize(t, (4, 8)), (4, 8)),
            ]:
                torch._dynamo.reset()
                xs = torch.randn(shape_s)
                torch._dynamo.mark_static(xs, 0)
                self.assertEqual(torch.compile(fn_s, fullgraph=True)(xs), fn_s(xs))

    def test_batch_invariant_unbacked_skips_mm_and_var_mean_batch1_branches(self):
        from torch._inductor.utils import run_and_get_code

        with inductor_config.patch(batch_invariant=True):
            for rows in (1, 2):
                torch._dynamo.reset()
                a, b = torch.randn(rows, 1), torch.randn(1, 16)
                _, codes = run_and_get_code(
                    torch.compile(torch.mm, dynamic=False), a, b
                )
                self.assertIn("extern_kernels.mm", "\n".join(codes))
            for rows in (1, 8):
                torch._dynamo.reset()
                a = torch.randn(rows, 768)
                _, codes = run_and_get_code(
                    torch.compile(lambda t: torch.var_mean(t, -1), dynamic=False), a
                )
                self.assertNotIn("welford", "\n".join(codes).lower())

    def test_batch_invariant_plain_module_attr(self):
        class ModPlainAttr(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.ones(1, 64)

            def forward(self, x):
                return (x * self.scale).sum(-1)

        mod = ModPlainAttr().eval()
        x = torch.randn(8, 64)
        with inductor_config.patch(batch_invariant=True):
            out = torch.compile(mod, dynamic=False, fullgraph=True)(x)
            self.assertEqual(out, mod(x))

    def test_mark_batch_invariant_size_wins_over_hint_override(self):
        hints = []

        def cap(gm, ex):
            fm = torch._guards.detect_fake_mode(ex)
            hints.append(sorted(fm.shape_env.var_to_hint_override.values()))
            return gm.forward

        x = torch.randn(8, 64)
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=16)
        torch._dynamo.mark_batch_invariant(x, dim=0, optimization_size=1024)
        torch._dynamo.reset()
        torch.compile(lambda a: a.sum(-1), backend=cap)(x)
        self.assertEqual(hints, [[1024]])

    def test_mark_batch_invariant_guards_dims_not_hints(self):
        cnt = torch._dynamo.testing.CompileCounter()

        def fn_gb(a):
            t = a + 1.0
            torch._dynamo.graph_break()
            return t.sum(-1)

        compiled = torch.compile(fn_gb, backend=cnt, dynamic=False)
        x1 = torch.randn(8, 64)
        torch._dynamo.decorators.mark_unbacked(x1, 0)
        compiled(x1)
        fc1 = cnt.frame_count

        x2 = torch.randn(8, 64)
        torch._dynamo.mark_batch_invariant(x2, dim=0, optimization_size=2048)
        compiled(x2)
        fc2 = cnt.frame_count
        self.assertGreater(fc2, fc1)

        # The optimization-size hint is perf-only, as for mark_unbacked and
        # mark_dynamic: changing it does not recompile.
        torch._dynamo.mark_batch_invariant(x2, dim=0, optimization_size=1024)
        compiled(x2)
        self.assertEqual(cnt.frame_count, fc2)

        # Subset dim marking must not spuriously recompile against a tensor
        # marked via mark_dynamic + mark_static.
        torch._dynamo.reset()
        cnt_sub = torch._dynamo.testing.CompileCounter()
        compiled_sub = torch.compile(lambda a: a + 1.0, backend=cnt_sub)
        a1 = torch.randn(8, 16)
        torch._dynamo.mark_dynamic(a1, 0)
        torch._dynamo.mark_static(a1, 1)
        compiled_sub(a1)
        a2 = torch.randn(10, 16)
        torch._dynamo.mark_static(a2, 1)
        compiled_sub(a2)
        self.assertEqual(cnt_sub.frame_count, 1)

    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    @inductor_config.patch(batch_invariant=True, max_autotune=True)
    def test_batch_invariant_max_autotune_kv_cache_memory(self):
        device = getattr(torch, GPU_TYPE)
        q = torch.randn(2, 8, 1, 128, dtype=torch.half, device=GPU_TYPE)
        k = torch.randn(2, 8, 4096, 128, dtype=torch.half, device=GPU_TYPE)
        device.reset_peak_memory_stats()
        out = torch.compile(lambda q, k: q @ k.transpose(-1, -2))(q, k)
        self.assertLess(device.max_memory_allocated(), 4 << 30)
        self.assertEqual(out, q @ k.transpose(-1, -2))

    def _flex_decode_inputs(self, q_len, hkv, batch=8, hq=8, kernel_options=None):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        bm = create_block_mask(
            lambda b, h, q_idx, kv_idx: kv_idx >= 0,
            None,
            None,
            q_len,
            2048,
            device=GPU_TYPE,
        )

        def fn(xq, xk, xv):
            return flex_attention(
                xq,
                xk,
                xv,
                block_mask=bm,
                enable_gqa=hkv != hq,
                kernel_options=kernel_options,
            )

        q = torch.randn(batch, hq, q_len, 64, device=GPU_TYPE)
        k = torch.randn(batch, hkv, 2048, 64, device=GPU_TYPE)
        v = torch.randn(batch, hkv, 2048, 64, device=GPU_TYPE)
        return fn, (q, k, v)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @parametrize("hkv", [8, 1])
    @parametrize("q_len", [1, 16, 64])
    def test_batch_invariant_flex_decoding(self, hkv, q_len):
        from torch._inductor.utils import run_and_get_code

        fn, args = self._flex_decode_inputs(q_len, hkv)
        cnt = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        with inductor_config.patch(batch_invariant=True):
            compiled = torch.compile(fn, backend=cnt, fullgraph=True)
            o8, codes = run_and_get_code(compiled, *args)
            outs = [compiled(*(t[:b].clone() for t in args)) for b in (5, 2, 1)]

        # The auto-marked batch is dynamic: it takes flex_decoding only for
        # single-token decode, and the general flex_attention kernel otherwise.
        self.assertEqual("BLOCK_M_PER_HQ" in "\n".join(codes), q_len == 1)
        self.assertEqual(cnt.frame_count, 1)
        for o in outs:
            self.assertEqual(o.view(torch.int32), o8[: len(o)].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @parametrize("q_len", [1, 16, 64])
    def test_batch_invariant_flex_decoding_static_batch(self, q_len):
        import torch._inductor.kernel.flex.flex_decoding as flex_decoding
        from torch._inductor.utils import run_and_get_code

        fn, args = self._flex_decode_inputs(q_len, hkv=1)
        get_split_k = flex_decoding.get_split_k
        split_batches = []

        def spy(B, H, Mk, device):
            split_batches.append(B)
            return get_split_k(B, H, Mk, device)

        outs, used_decode = {}, []
        # Per-batch static split-KV combine kernels can contract different
        # multiply-adds into FMAs (the template keeps FMA either way); #209852 turns
        # that off under batch_invariant by default.
        fp_fusion_off = {"triton.enable_fp_fusion": False}
        with (
            inductor_config.patch(batch_invariant=True, **fp_fusion_off),
            unittest.mock.patch.object(flex_decoding, "get_split_k", spy),
        ):
            for b in (8, 5):
                torch._dynamo.reset()
                sliced = [t[:b].clone() for t in args]
                for t in sliced:
                    torch._dynamo.mark_static(t, 0)
                outs[b], codes = run_and_get_code(torch.compile(fn), *sliced)
                used_decode.append("BLOCK_M_PER_HQ" in "\n".join(codes))

        # A static batch, too, takes flex_decoding only for single-token decode,
        # which splits KV as for B=1; longer queries take the general kernel.
        self.assertEqual(used_decode, [q_len == 1] * 2)
        self.assertEqual(split_batches, [1, 1] if q_len == 1 else [])
        self.assertEqual(outs[5].view(torch.int32), outs[8][:5].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_batch_invariant_flex_decoding_static_batch_pinned_tile(self):
        from torch._inductor.utils import run_and_get_code

        # fwd_BLOCK_M=256 suits flex_decoding (16 query heads per kv head) but not
        # the general kernel's 128-row query blocks, so a static batch keeps
        # main's flex_decoding route instead of failing to compile.
        fn, args = self._flex_decode_inputs(
            32, hkv=1, hq=16, kernel_options={"fwd_BLOCK_M": 256}
        )
        for t in args:
            torch._dynamo.mark_static(t, 0)
        with inductor_config.patch(batch_invariant=True):
            out, codes = run_and_get_code(torch.compile(fn), *args)
        self.assertIn("BLOCK_M_PER_HQ", "\n".join(codes))
        self.assertEqual(out, fn(*args), atol=1e-4, rtol=1e-4)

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

        # Each size compiles static, as without batch_invariant's auto-mark, so this
        # checks the persistent-reduction floor and tie-break.
        def static(t):
            torch._dynamo.mark_static(t, 0)
            return t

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
            out_full = compiled_strided(static(x_strided))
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
                out = compiled_strided(static(x_strided[:size].contiguous()))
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
            out_full_c = compiled_contig(static(x_contig), static(w))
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
                xs = static(x_contig[:size].contiguous())
                out = compiled_contig(xs, static(w))
                ref = out_full_c[:size].contiguous()
                self.assertEqual(len(launched), 1)
                self.assertEqual((launched[0][1]["XBLOCK"], launched[0][2]), contig_cfg)
                self.assertTrue(
                    torch.equal(ref, out),
                    f"contiguous rms_norm diverged at size={size} (FULL={FULL})",
                )
                size //= 2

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
