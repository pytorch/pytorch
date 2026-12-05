# Owner(s): ["module: dsl-native-ops"]

import unittest
from unittest import mock

import torch
import torch.backends.python_native as pn
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


EPS = 1e-5
DISPATCH_M = 8192
DISPATCH_N = 4096
DISPATCH_DTYPE = torch.float16
BACKWARD_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# A shape the small-N kernel serves through the override in every dtype.
SMALL_N_M = 24576
SMALL_N_N = 256
# One shape per kernel, each inside the gate in every dtype.
DISPATCH_SHAPES = ((DISPATCH_M, DISPATCH_N), (SMALL_N_M, SMALL_N_N))
# One row width per kernel for tests that call rmsnorm_fwd directly.
DIRECT_NS = (128, 4096)
# Covers every path of the one-row kernel at every block-size tier. Two entries
# carry a reason of their own. 2056 is the only entry that takes the generic
# path with more than one vector step and no tail. 8192 is the band-2 boundary.
KERNEL_PATH_NS = (
    2056,
    4096,
    8192,
    12288,
    24576,
    114688,
    4097,
    4103,
    8193,
    16385,
    32769,
    98305,
)
# Row widths around the small-N kernel. 1 and 7 are narrower than one 16-bit
# vector, 100 and 513 leave a scalar tail, 257 has one more vector than a row
# has threads. 512 is the last width with 32 rows per block. 960 and 1920 are
# the widest float32 and 16-bit rows the kernel takes; 961 and 1921 check that
# the one-row kernel takes over without a gap.
SMALL_N_NS = (1, 7, 8, 64, 100, 256, 257, 512, 513, 960, 961, 1920, 1921)
# Around one block of each geometry (16 and 32 rows), and many blocks with a
# partial last one.
SMALL_N_MS = (1, 15, 16, 17, 31, 32, 33, 1000)
# (N, minimum rows M) for each band _fused_rms_norm_fwd_perf_wins admits for
# DISPATCH_DTYPE.
BAND_MINIMUMS = (
    (512, 24576),
    (513, 16384),
    (2048, 8192),
    (4096, 8192),
    (8192, 4096),
    (16384, 2048),
)
UPPER_BOUND_N = 114688
# Cycles torch.cuda._sleep keeps a side stream busy, so a launch that lands on
# another stream runs before the work queued behind the sleep.
SLEEP_CYCLES = 100_000_000


def _unsupported_environment_reason() -> str | None:
    """Why this machine cannot exercise the override, or None if it can.

    Only environmental facts belong here. Whether the override actually
    registered on a machine that satisfies all of them is a property of the
    gate and the registry, so it is asserted by a test rather than folded in
    here -- a regression there must fail, not quietly skip this whole class.
    """
    if not TEST_CUDA or torch.version.hip is None:
        return "ROCm required"

    from torch._native import flydsl_utils as fu

    if fu.check_native_jit_disabled():
        return "native DSL overrides are disabled via TORCH_DISABLE_NATIVE_JIT"
    if not fu.runtime_available():
        return "FlyDSL runtime is not installed"
    if not fu._version_is_ok():
        return f"FlyDSL {fu.runtime_version()} is outside the supported release"

    from torch._native.ops.norm.flydsl_rmsnorm_impl import _SUPPORTED_ARCHES

    if not fu._is_supported_arch(torch.cuda.current_device(), _SUPPORTED_ARCHES):
        return "FlyDSL RMSNorm override requires gfx950"
    return None


_UNSUPPORTED_REASON = _unsupported_environment_reason()


class TestFlyDSLRMSNormHelpers(TestCase):
    """Helpers that touch neither flydsl nor a device.

    These run everywhere, including the machines where the kernel tests below
    are skipped for lack of a gfx950 device.
    """

    @parametrize(
        "normalized_shape,expected",
        (
            (128, 128),
            ([128], 128),
            ((128,), 128),
            # More than one normalized dimension: the kernel flattens only the
            # last one, so these decline rather than guess.
            ([2, 64], None),
            ([], None),
            # Not a sequence, and a one-element sequence that is not an int.
            (None, None),
            (["n"], None),
        ),
    )
    def test_normalized_shape_1d(self, normalized_shape, expected):
        from torch._native.ops.norm.flydsl_rmsnorm_utils import normalized_shape_1d

        self.assertEqual(normalized_shape_1d(normalized_shape), expected)

    @parametrize(
        "rows,n,itemsize,expected",
        (
            # Up to 512 elements per row: every dtype, from 24576 rows.
            (24575, 512, 2, False),
            (24576, 512, 2, True),
            (24575, 512, 4, False),
            (24576, 512, 4, True),
            (24576, 1, 4, True),
            # 513 to 2047 elements: 16-bit dtypes only, from 16384 rows.
            (16383, 513, 2, False),
            (16384, 513, 2, True),
            (16383, 2047, 2, False),
            (16384, 2047, 2, True),
            (1 << 20, 513, 4, False),
            # 2048 to 4095 elements: 16-bit dtypes only, from 8192 rows.
            (8191, 2048, 2, False),
            (8192, 2048, 2, True),
            (8192, 4095, 2, True),
            (1 << 20, 4095, 4, False),
            # From 4096 elements the dtype no longer matters.
            (8191, 4096, 4, False),
            (8192, 4096, 4, True),
        ),
    )
    def test_fwd_perf_gate(self, rows, n, itemsize, expected):
        from torch._native.ops.norm.flydsl_rmsnorm_impl import (
            _fused_rms_norm_fwd_perf_wins,
        )

        self.assertEqual(_fused_rms_norm_fwd_perf_wins(rows, n, itemsize), expected)

    def test_impl_without_weight_raises(self):
        # The predicate declines weight=None, so reaching the impl means a
        # caller bypassed it. The error has to name the missing argument
        # instead of surfacing from somewhere inside the kernel wrapper.
        from torch._native.ops.norm.flydsl_rmsnorm_impl import _fused_rms_norm_impl

        x = make_tensor((8, 128), device="cpu", dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "requires an explicit weight"):
            _fused_rms_norm_impl(x, [128], None, EPS)

    def test_cond_declines_degenerate_shapes_without_raising(self):
        # The eager router does not swallow predicate exceptions, so the size
        # check must not divide by a zero normalized size.
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        for x, normalized_shape in (
            (torch.zeros(0, 0), [0]),
            (torch.zeros(4, 0), [0]),
            (torch.zeros(()), [1]),
            (torch.zeros(8, 128), [-1]),
        ):
            with self.subTest(shape=tuple(x.shape), normalized_shape=normalized_shape):
                self.assertFalse(
                    impl._fused_rms_norm_cond(x, normalized_shape, None, EPS)
                )


@unittest.skipIf(_UNSUPPORTED_REASON is not None, str(_UNSUPPORTED_REASON))
class TestFlyDSLRMSNorm(TestCase):
    def setUp(self):
        super().setUp()
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import clear_rmsnorm_caches

        clear_rmsnorm_caches()
        torch.manual_seed(0)

    def _make_inputs(self, m, n, dtype, *, requires_grad=False):
        x = make_tensor((m, n), device="cuda", dtype=dtype, requires_grad=requires_grad)
        weight = make_tensor(
            (n,), device="cuda", dtype=dtype, requires_grad=requires_grad
        )
        return x, weight

    def _make_dispatch_inputs(self, m=DISPATCH_M, n=DISPATCH_N):
        return self._make_inputs(m, n, DISPATCH_DTYPE)

    def _assert_no_flydsl_compiles(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 0)

    def _assert_nonfinite_matches(self, actual, expected):
        self.assertEqual(torch.isnan(actual), torch.isnan(expected))
        self.assertEqual(torch.isinf(actual), torch.isinf(expected))
        finite = torch.isfinite(expected)
        self.assertEqual(actual[finite], expected[finite])

    @parametrize(
        "m,n,dtype,contiguous,expected",
        (
            # Each band's boundary, one row either side.
            (8191, 4096, torch.float16, True, False),
            (8192, 4096, torch.float16, True, True),
            (4095, 8192, torch.float16, True, False),
            (4096, 8192, torch.float16, True, True),
            (2047, 16384, torch.bfloat16, True, False),
            (2048, 16384, torch.bfloat16, True, True),
            # The upper N bound is inclusive.
            (2048, UPPER_BOUND_N, torch.float16, True, True),
            (2047, UPPER_BOUND_N, torch.float16, True, False),
            (2048, UPPER_BOUND_N + 1, torch.float16, True, False),
            # Below the smallest band, and empty inputs.
            (8, 128, torch.float16, True, False),
            (1, 512, torch.float16, True, False),
            (0, 4096, torch.float16, True, False),
            # Below 4096 elements per row the gate depends on the dtype.
            (16384, 1024, torch.bfloat16, True, True),
            (16384, 1024, torch.float32, True, False),
            (24576, 512, torch.float32, True, True),
            # Inside a band, but declined for dtype or layout.
            (8192, 4096, torch.float32, True, True),
            (8192, 4096, torch.float64, True, False),
            (8192, 4096, torch.float16, False, False),
        ),
    )
    def test_cond_decisions(self, m, n, dtype, contiguous, expected):
        # Storage is uninitialized: the predicate reads metadata only.
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        if contiguous:
            x = torch.empty((m, n), device="cuda", dtype=dtype)
        else:
            x = torch.empty((n, m), device="cuda", dtype=dtype).t()
            self.assertFalse(x.is_contiguous())
        weight = torch.empty((n,), device="cuda", dtype=dtype)
        self.assertEqual(impl._fused_rms_norm_cond(x, [n], weight, EPS), expected)

    def test_cond_declines_missing_weight(self):
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        x = torch.empty((DISPATCH_M, DISPATCH_N), device="cuda", dtype=DISPATCH_DTYPE)
        self.assertFalse(impl._fused_rms_norm_cond(x, [DISPATCH_N], None, EPS))

    def test_override_is_registered(self):
        self.assertIn("_fused_rms_norm", pn.get_dsl_operations("flydsl"))

    @parametrize("dtype", BACKWARD_DTYPES)
    @parametrize("m,n", DISPATCH_SHAPES)
    def test_backward_through_override_matches_aten(self, dtype, m, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
            clear_rmsnorm_caches,
            rmsnorm_cache_info,
        )

        clear_rmsnorm_caches()
        x, weight = self._make_inputs(m, n, dtype, requires_grad=True)
        grad_out = make_tensor(x.shape, device=x.device, dtype=x.dtype)

        def grads():
            out = torch.rms_norm(x, (n,), weight, EPS)
            return torch.autograd.grad(out, (x, weight), grad_out)

        with pn.flydsl.disabled():
            ref_dx, ref_dw = grads()
        self._assert_no_flydsl_compiles()

        # Only the forward is under test: the rstd it saves feeds ATen's
        # backward. test_flydsl_rmsnorm_bwd.py covers the FlyDSL backward,
        # which sums dweight in another order and is not bitwise comparable.
        with pn.operations_disabled("_fused_rms_norm_backward"):
            got_dx, got_dw = grads()
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(got_dx, ref_dx)
        if dtype == torch.float32 and n == SMALL_N_N:
            # The small-N kernel adds a row's squares in another order than
            # ATen, so its rstd can differ in the last bit. dweight sums terms
            # of both signs over the rows, which magnifies that difference.
            # Allow two ulp of the terms' total magnitude.
            x_data = x.detach()
            rstd = torch.rsqrt(x_data.square().mean(-1, keepdim=True) + EPS)
            terms = (grad_out * x_data * rstd).abs().sum(0)
            slack = 2 * torch.finfo(dtype).eps * terms
            self.assertTrue(((got_dw - ref_dw).abs() <= slack).all())
        else:
            self.assertEqual(got_dw, ref_dw)

    @parametrize("eps_kind", ("negative", "nan"))
    def test_invalid_eps_falls_back_without_compiling(self, eps_kind):
        m, n = 2048, 16384
        x, weight = self._make_inputs(m, n, torch.float32)
        eps = -1.0 if eps_kind == "negative" else float("nan")

        torch.ops.aten._fused_rms_norm(x, [n], weight, eps)
        self._assert_no_flydsl_compiles()

    def test_zero_eps_dispatches(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        m, n = 2048, 16384
        x, weight = self._make_inputs(m, n, torch.float32)
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, 0.0)
        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, 0.0)

        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)

    def test_direct_forward_matches_aten_and_reuses_cache(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
            rmsnorm_cache_info,
            rmsnorm_fwd,
        )

        x, weight = self._make_inputs(16, 128, torch.float16)
        with pn.flydsl.disabled():
            ref_out, _ = torch.ops.aten._fused_rms_norm(x, [128], weight, EPS)

        out, _ = rmsnorm_fwd(x, [128], weight, EPS)
        self.assertEqual(out, ref_out)

        # A 3-D input with the same N/dtype/device must hit the same dynamic-M
        # specialization instead of compiling a second kernel.
        x3 = make_tensor((2, 16, 128), device="cuda", dtype=x.dtype)
        with pn.flydsl.disabled():
            ref_out3, ref_rstd3 = torch.ops.aten._fused_rms_norm(x3, [128], weight, EPS)
        out3, rstd3 = rmsnorm_fwd(x3, [128], weight, EPS)
        self.assertEqual(out3.shape, x3.shape)
        self.assertEqual(rstd3.shape, (2, 16, 1))
        self.assertEqual(out3, ref_out3)
        self.assertEqual(rstd3, ref_rstd3)

        info = rmsnorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)
        self.assertEqual(info.currsize, 1)

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_each_device_gets_its_own_specialization(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
            rmsnorm_cache_info,
            rmsnorm_fwd,
        )

        n = 128
        for index in (0, 1):
            device = torch.device("cuda", index)
            x = make_tensor((16, n), device=device, dtype=torch.float16)
            weight = make_tensor((n,), device=device, dtype=x.dtype)
            with pn.flydsl.disabled():
                ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
            got, got_rstd = rmsnorm_fwd(x, [n], weight, EPS)

            self.assertEqual(got.device, device)
            self.assertEqual(got, ref)
            self.assertEqual(got_rstd, ref_rstd)

        info = rmsnorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 2)
        self.assertEqual(info.currsize, 2)

    @parametrize("mismatch", ("shape", "dtype", "device", "noncontiguous"))
    def test_weight_mismatch_is_declined(self, mismatch):
        from torch._native.ops.norm.flydsl_rmsnorm_impl import _common_supported

        n = DISPATCH_N
        x, weight = self._make_dispatch_inputs()
        self.assertTrue(_common_supported(x, n, weight))

        if mismatch == "shape":
            weight = make_tensor((n + 1,), device=x.device, dtype=x.dtype)
        elif mismatch == "dtype":
            weight = weight.to(torch.float32)
        elif mismatch == "device":
            weight = weight.cpu()
        else:
            weight = make_tensor((2 * n,), device=x.device, dtype=x.dtype)[::2]
            self.assertFalse(weight.is_contiguous())

        self.assertFalse(_common_supported(x, n, weight))

    def test_noncontiguous_weight_falls_back_to_aten(self):
        x, _ = self._make_dispatch_inputs()
        weight = make_tensor((2 * DISPATCH_N,), device=x.device, dtype=x.dtype)[::2]

        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        got = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)

        self.assertEqual(got, ref)
        self._assert_no_flydsl_compiles()

    @parametrize("n", DIRECT_NS)
    def test_nondefault_stream_reuses_specialization(self, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import (
            rmsnorm_cache_info,
            rmsnorm_fwd,
        )

        x, weight = self._make_inputs(16, n, torch.float16)
        new_x, _ = self._make_inputs(16, n, torch.float16)
        with pn.flydsl.disabled():
            ref_out, ref_rstd = torch.ops.aten._fused_rms_norm(new_x, [n], weight, EPS)

        rmsnorm_fwd(x, [n], weight, EPS)  # compile on the default stream
        torch.cuda.synchronize()

        # The input is overwritten on the side stream, behind a sleep. A launch
        # that went to any other stream would run first and read the old input.
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLEEP_CYCLES)
            x.copy_(new_x)
            out, rstd = rmsnorm_fwd(x, [n], weight, EPS)
            done = torch.cuda.Event()
            done.record(stream)
        done.synchronize()

        self.assertEqual(out, ref_out)
        self.assertEqual(rstd, ref_rstd)
        info = rmsnorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)
        self.assertEqual(info.currsize, 1)

    @parametrize("dtype", BACKWARD_DTYPES)
    @parametrize("n", KERNEL_PATH_NS)
    def test_numerics_across_kernel_paths(self, dtype, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        rows = 8
        x, weight = self._make_inputs(rows, n, dtype)
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        got, got_rstd = rmsnorm_fwd(x, [n], weight, EPS)

        self.assertEqual(got, ref)
        self.assertEqual(got_rstd.dtype, torch.float32)
        self.assertEqual(got_rstd.shape, (rows, 1))
        self.assertEqual(got_rstd, ref_rstd)

    @parametrize("dtype", BACKWARD_DTYPES)
    @parametrize("n", SMALL_N_NS)
    def test_numerics_around_small_n_kernel(self, dtype, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        weight = make_tensor((n,), device="cuda", dtype=dtype)
        for rows in SMALL_N_MS:
            with self.subTest(rows=rows):
                x = make_tensor((rows, n), device="cuda", dtype=dtype)
                with pn.flydsl.disabled():
                    ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
                got, got_rstd = rmsnorm_fwd(x, [n], weight, EPS)

                self.assertEqual(got, ref)
                self.assertEqual(got_rstd.dtype, torch.float32)
                self.assertEqual(got_rstd.shape, (rows, 1))
                self.assertEqual(got_rstd, ref_rstd)

    def test_kernel_choice_follows_row_bytes(self):
        # Both kernels are correct at every width, so only the builder that ran
        # tells which one a width got.
        from torch._native.ops.norm import flydsl_rmsnorm_fwd as fwd

        for dtype, n, small_n in (
            (torch.float32, 960, True),
            (torch.float32, 961, False),
            (torch.bfloat16, 1920, True),
            (torch.float16, 1921, False),
        ):
            with self.subTest(dtype=dtype, n=n):
                x, weight = self._make_inputs(8, n, dtype)
                with (
                    mock.patch.object(
                        fwd,
                        "_build_rmsnorm_small_n_module",
                        wraps=fwd._build_rmsnorm_small_n_module,
                    ) as small_n_builder,
                    mock.patch.object(
                        fwd, "_build_rmsnorm_module", wraps=fwd._build_rmsnorm_module
                    ) as one_row_builder,
                ):
                    fwd.rmsnorm_fwd(x, [n], weight, EPS)
                self.assertEqual(small_n_builder.call_count, int(small_n))
                self.assertEqual(one_row_builder.call_count, int(not small_n))

    @parametrize("dtype", BACKWARD_DTYPES)
    @parametrize("n", DIRECT_NS)
    def test_eps_decides_rows_near_zero(self, dtype, n):
        # Random inputs have a mean square far above eps, so a kernel that
        # dropped eps would still pass every other comparison here.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        x, weight = self._make_inputs(4, n, dtype)
        x[0] = 0
        x[1] *= 1e-4
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        got, got_rstd = rmsnorm_fwd(x, [n], weight, EPS)

        self.assertEqual(got_rstd[0].item(), EPS**-0.5, rtol=1e-6, atol=0)
        self.assertEqual(got[0], torch.zeros_like(got[0]))
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)

    @parametrize("dtype", BACKWARD_DTYPES)
    @parametrize("n", DIRECT_NS)
    def test_nonfinite_input_matches_aten(self, dtype, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        x, weight = self._make_inputs(2, n, dtype)
        x[0, 0] = float("nan")
        x[1, 0] = float("inf")
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        got, got_rstd = rmsnorm_fwd(x, [n], weight, EPS)

        self._assert_nonfinite_matches(got, ref)
        self._assert_nonfinite_matches(got_rstd, ref_rstd)

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_public_rms_norm_dispatches_to_flydsl(self, m, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_dispatch_inputs(m, n)
        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (n,), weight, EPS)
        got = torch.rms_norm(x, (n,), weight, EPS)

        self.assertEqual(got, ref)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_cold_cuda_graph_capture_dispatches_and_replays(self, m, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_dispatch_inputs(m, n)
        self._assert_no_flydsl_compiles()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = torch.rms_norm(x, (n,), weight, EPS)

        x.neg_()
        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (n,), weight, EPS)
        got.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(got, ref)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_warm_cuda_graph_capture_reuses_specialization(self, m, n):
        # Cold capture exercises the compile miss path. A warm capture must
        # reuse the same specialization on the raw-stream hit path.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_dispatch_inputs(m, n)
        torch.rms_norm(x, (n,), weight, EPS)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = torch.rms_norm(x, (n,), weight, EPS)

        x.neg_()
        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (n,), weight, EPS)
        got.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(got, ref)
        info = rmsnorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)

    @parametrize("n,min_rows", BAND_MINIMUMS)
    def test_band_minimum_dispatches(self, n, min_rows):
        # The numerics tests below drive the kernel directly at rows=8. M is
        # dynamic in the compiled kernel, so the shape that actually reaches
        # production -- thousands of blocks rather than one wave of them --
        # only gets compared against aten here.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_inputs(min_rows, n, DISPATCH_DTYPE)
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self._assert_no_flydsl_compiles()

        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)

    @parametrize("n,min_rows", BAND_MINIMUMS)
    def test_one_row_below_band_minimum_falls_back(self, n, min_rows):
        # Pins the >= in each band. Without this, widening or narrowing a row
        # threshold by one changes which shapes dispatch and nothing goes red.
        x, weight = self._make_inputs(min_rows - 1, n, DISPATCH_DTYPE)
        torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self._assert_no_flydsl_compiles()

    @parametrize("n,dispatches", ((UPPER_BOUND_N, True), (UPPER_BOUND_N + 1, False)))
    def test_upper_bound_is_inclusive(self, n, dispatches):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_inputs(2048, n, DISPATCH_DTYPE)
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self._assert_no_flydsl_compiles()

        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1 if dispatches else 0)
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)

    @parametrize("m,n", ((8192, 114688), (1835008, 512)))
    @largeTensorTest("9GB", device="cuda")  # 3.5 GiB in and out
    def test_large_span_matches_aten(self, m, n):
        # Nothing else here clears 0.5 GiB, so if FlyDSL ever indexed in signed
        # 32-bit bytes, rows past the crossover would read out of bounds unseen.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_inputs(m, n, torch.float32)
        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

        # rms_norm is row-independent, so only rows around the crossover need a
        # reference; comparing the whole tensor would hide a broken tail.
        crossover = ((1 << 31) - 1) // (n * x.element_size())
        self.assertLess(crossover, m)
        rows = torch.tensor(
            [0, crossover - 1, crossover, crossover + 1, m - 1], device=x.device
        )
        probe = x[rows].contiguous()
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(probe, [n], weight, EPS)

        self.assertEqual(got[rows], ref)
        self.assertEqual(got_rstd[rows], ref_rstd)

    @parametrize("shape", ((4, 2048, DISPATCH_N), (4, 8192, SMALL_N_N)))
    def test_nd_input_dispatches_and_matches_aten(self, shape):
        # rmsnorm_fwd flattens to (M, N) and rebuilds a different stat_shape for
        # ndim != 2, and (batch, seq, hidden) is what a model actually passes --
        # but every other dispatching test here, and every OpInfo sample, is 2-D.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        n = shape[-1]
        x = make_tensor(shape, device="cuda", dtype=DISPATCH_DTYPE)
        weight = make_tensor((n,), device="cuda", dtype=DISPATCH_DTYPE)

        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self._assert_no_flydsl_compiles()

        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(got.shape, shape)
        self.assertEqual(got_rstd.shape, (*shape[:-1], 1))
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)

    def test_nn_rmsnorm_default_eps_dispatches(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        module = torch.nn.RMSNorm(DISPATCH_N, device="cuda", dtype=DISPATCH_DTYPE)
        self.assertIsNone(module.eps)
        with torch.no_grad():
            module.weight.copy_(
                make_tensor((DISPATCH_N,), device="cuda", dtype=DISPATCH_DTYPE)
            )
        x = make_tensor((DISPATCH_M, DISPATCH_N), device="cuda", dtype=DISPATCH_DTYPE)

        with pn.flydsl.disabled():
            ref = module(x)
        got = module(x)

        self.assertEqual(got, ref)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

    def test_multi_dim_normalized_shape_raises(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        x, weight = self._make_inputs(8, 128, torch.float16)
        with self.assertRaisesRegex(ValueError, "one normalized dimension"):
            rmsnorm_fwd(x.view(8, 8, 16), [8, 16], weight, EPS)

    def test_unsupported_dtype_raises(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_fwd

        x, weight = self._make_inputs(8, 128, torch.float64)
        with self.assertRaisesRegex(TypeError, "unsupported RMSNorm dtype"):
            rmsnorm_fwd(x, [128], weight, EPS)

    def test_dtype_tables_agree(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import FLYDSL_DTYPE_CONFIGS
        from torch._native.ops.norm.flydsl_rmsnorm_utils import SUPPORTED_DTYPES

        self.assertEqual(set(SUPPORTED_DTYPES.values()), set(FLYDSL_DTYPE_CONFIGS))

    def test_fused_aten_noncontiguous_input_falls_back_without_compiling(self):
        base = make_tensor(
            (DISPATCH_N, DISPATCH_M), device="cuda", dtype=DISPATCH_DTYPE
        )
        x = base.transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        weight = make_tensor((DISPATCH_N,), device="cuda", dtype=x.dtype)

        torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        self._assert_no_flydsl_compiles()

    @parametrize("dtype", (torch.float16, torch.float32))
    @parametrize("m,n", DISPATCH_SHAPES)
    def test_misaligned_base_dispatches_and_matches_aten(self, dtype, m, n):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        storage = make_tensor((m * n + 1,), device="cuda", dtype=dtype)
        weight_storage = make_tensor((n + 1,), device="cuda", dtype=dtype)
        x = storage[1:].view(m, n)
        weight = weight_storage[1:]
        self.assertTrue(x.is_contiguous())
        self.assertNotEqual(x.data_ptr() % 16, 0)
        self.assertNotEqual(weight.data_ptr() % 16, 0)

        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (n,), weight, EPS)
        got = torch.rms_norm(x, (n,), weight, EPS)

        self.assertEqual(got, ref)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)

    @parametrize("cow_arg", ("input", "weight"))
    def test_cow_inputs_dispatch_and_remain_cow(self, cow_arg):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_dispatch_inputs()
        with pn.flydsl.disabled():
            ref, ref_rstd = torch.ops.aten._fused_rms_norm(x, [DISPATCH_N], weight, EPS)

        if cow_arg == "input":
            x = x._lazy_clone()
            cow = x
        else:
            weight = weight._lazy_clone()
            cow = weight
        if not torch._C._is_cow_tensor(cow):
            self.skipTest("allocator does not support COW sharing")
        self.assertTrue(torch._C._is_cow_tensor(cow))
        data_ptr = cow.const_data_ptr()

        got, got_rstd = torch.ops.aten._fused_rms_norm(x, [DISPATCH_N], weight, EPS)

        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(got, ref)
        self.assertEqual(got_rstd, ref_rstd)
        self.assertTrue(torch._C._is_cow_tensor(cow))
        self.assertEqual(cow.const_data_ptr(), data_ptr)

    def test_user_disable_falls_back_and_restores(self):
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        x, weight = self._make_dispatch_inputs()

        with pn.flydsl.disabled():
            ref = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
            self._assert_no_flydsl_compiles()

        got = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        self.assertEqual(got, ref)
        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)


instantiate_parametrized_tests(TestFlyDSLRMSNormHelpers)
instantiate_parametrized_tests(TestFlyDSLRMSNorm)


if __name__ == "__main__":
    run_tests()
