# Owner(s): ["module: dsl-native-ops"]

import unittest
from unittest import mock

import torch
import torch.backends.python_native as pn
import torch.nn.functional as F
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
DISPATCH_M = 4096
DISPATCH_N = 4096
DISPATCH_DTYPE = torch.float16
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# A shape the small-N kernel serves through the override.
SMALL_N_M = 24576
SMALL_N_N = 256
# One shape per kernel, each inside the gate.
DISPATCH_SHAPES = ((DISPATCH_M, DISPATCH_N), (SMALL_N_M, SMALL_N_N))
# One row width per kernel for tests that call layernorm_fwd directly.
DIRECT_NS = (128, 4096)
# The one-row kernel at each block size (256, 512 and 1024 threads), with and
# without a scalar tail. 4104 has more vectors than threads and no tail in
# every dtype. 65536 is the widest row the gate admits.
KERNEL_PATH_NS = (
    4096,
    4104,
    8192,
    12288,
    24576,
    65536,
    4097,
    4103,
    8193,
    16385,
    32769,
)
# Row widths around the small-N kernel. 1 and 7 are narrower than one 16-bit
# vector, 100 and 513 leave a scalar tail, 257 has one more vector than a row
# has threads. 512 is the last width with 32 rows per block. 1408 and 2816 are
# the widest float32 and 16-bit rows the kernel takes; 1409 and 2817 check
# that the one-row kernel takes over without a gap.
SMALL_N_NS = (1, 7, 8, 64, 100, 256, 257, 512, 513, 1408, 1409, 2816, 2817)
# Around one block of each geometry (16 and 32 rows), and many blocks with a
# partial last one.
SMALL_N_MS = (1, 15, 16, 17, 31, 32, 33, 1000)
# (N, minimum rows M) for each band _native_layer_norm_perf_wins admits.
BAND_MINIMUMS = (
    (383, 24576),
    (384, 16384),
    (1535, 16384),
    (1536, 8192),
    (4095, 8192),
    (4096, 4096),
    (16383, 4096),
    (16384, 1024),
    (24575, 1024),
    (24576, 512),
    (65536, 512),
)
UPPER_BOUND_N = 65536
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
        return "FlyDSL LayerNorm override requires gfx950"
    return None


_UNSUPPORTED_REASON = _unsupported_environment_reason()


class TestFlyDSLLayerNormHelpers(TestCase):
    """Helpers that touch neither flydsl nor a device.

    These run everywhere, including the machines where the kernel tests below
    are skipped for lack of a gfx950 device.
    """

    @parametrize(
        "rows,n,expected",
        (
            # Fewer than 384 elements per row: from 24576 rows.
            (24575, 1, False),
            (24576, 1, True),
            (24575, 383, False),
            (24576, 383, True),
            # 384 to 1535 elements: from 16384 rows.
            (16383, 384, False),
            (16384, 384, True),
            (16383, 1535, False),
            (16384, 1535, True),
            # 1536 to 4095 elements: from 8192 rows.
            (8191, 1536, False),
            (8192, 1536, True),
            (8191, 4095, False),
            (8192, 4095, True),
            # 4096 to 16383 elements: from 4096 rows.
            (4095, 4096, False),
            (4096, 4096, True),
            (4095, 16383, False),
            (4096, 16383, True),
            # 16384 to 24575 elements: from 1024 rows.
            (1023, 16384, False),
            (1024, 16384, True),
            (1023, 24575, False),
            (1024, 24575, True),
            # 24576 to 65536 elements: from 512 rows.
            (511, 24576, False),
            (512, 24576, True),
            (511, 65536, False),
            (512, 65536, True),
            # Wider rows stay on ATen whatever the row count.
            (512, 65537, False),
            (1 << 20, 65537, False),
        ),
    )
    def test_fwd_perf_gate(self, rows, n, expected):
        from torch._native.ops.norm.flydsl_layernorm_impl import (
            _native_layer_norm_perf_wins,
        )

        self.assertEqual(_native_layer_norm_perf_wins(rows, n), expected)

    @parametrize("missing", ("weight", "bias"))
    def test_impl_without_affine_raises(self, missing):
        # The predicate declines a missing weight or bias, so reaching the impl
        # means a caller bypassed it. The error has to name what is missing
        # instead of surfacing from somewhere inside the kernel wrapper.
        from torch._native.ops.norm.flydsl_layernorm_impl import _native_layer_norm_impl

        x = make_tensor((8, 128), device="cpu", dtype=torch.float32)
        weight = None if missing == "weight" else torch.ones(128)
        bias = None if missing == "bias" else torch.zeros(128)
        with self.assertRaisesRegex(RuntimeError, "requires an explicit weight and"):
            _native_layer_norm_impl(x, [128], weight, bias, EPS)

    def test_cond_declines_degenerate_shapes_without_raising(self):
        # The eager router does not swallow predicate exceptions, so the size
        # check must not divide by a zero normalized size. The last four are
        # what the layer_norm OpInfo samples pass.
        from torch._native.ops.norm import flydsl_layernorm_impl as impl

        for x, normalized_shape, eps in (
            (torch.zeros(0, 0), [0], EPS),
            (torch.zeros(4, 0), [0], EPS),
            (torch.zeros(()), [1], EPS),
            (torch.zeros(8, 128), [-1], EPS),
            (torch.zeros(1, 2, 3), [1, 2, 3], EPS),
            (torch.zeros(2, 2, 3), [2, 3], -0.5),
            (torch.zeros(1), [1], EPS),
            (torch.zeros(0, 1), [1], EPS),
        ):
            with self.subTest(shape=tuple(x.shape), normalized_shape=normalized_shape):
                self.assertFalse(
                    impl._native_layer_norm_cond(x, normalized_shape, None, None, eps)
                )


@unittest.skipIf(_UNSUPPORTED_REASON is not None, str(_UNSUPPORTED_REASON))
class TestFlyDSLLayerNorm(TestCase):
    def setUp(self):
        super().setUp()
        from torch._native.ops.norm.flydsl_layernorm_fwd import clear_layernorm_caches

        clear_layernorm_caches()
        torch.manual_seed(0)

    def _make_inputs(self, m, n, dtype, *, requires_grad=False):
        x = make_tensor((m, n), device="cuda", dtype=dtype, requires_grad=requires_grad)
        weight = make_tensor(
            (n,), device="cuda", dtype=dtype, requires_grad=requires_grad
        )
        bias = make_tensor(
            (n,), device="cuda", dtype=dtype, requires_grad=requires_grad
        )
        return x, weight, bias

    def _make_dispatch_inputs(self, m=DISPATCH_M, n=DISPATCH_N):
        return self._make_inputs(m, n, DISPATCH_DTYPE)

    def _misses(self):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_cache_info

        return layernorm_cache_info()["fwd"].misses

    def _assert_no_flydsl_compiles(self):
        self.assertEqual(self._misses(), 0)

    def _aten(self, x, n, weight, bias, eps=EPS):
        with pn.flydsl.disabled():
            return torch.ops.aten.native_layer_norm(x, [n], weight, bias, eps)

    def _assert_matches_aten(self, got, ref, stat_shape):
        out, mean, rstd = got
        ref_out, ref_mean, ref_rstd = ref
        self.assertEqual(out, ref_out)
        for stat, ref_stat in ((mean, ref_mean), (rstd, ref_rstd)):
            self.assertEqual(stat.dtype, torch.float32)
            self.assertEqual(stat.shape, stat_shape)
            self.assertEqual(stat, ref_stat)

    @parametrize(
        "m,n,dtype,contiguous,expected",
        (
            # A band boundary, one row either side.
            (4095, 4096, torch.float16, True, False),
            (4096, 4096, torch.float16, True, True),
            (1023, 16384, torch.bfloat16, True, False),
            (1024, 16384, torch.bfloat16, True, True),
            # The upper N bound is inclusive.
            (512, UPPER_BOUND_N, torch.float16, True, True),
            (512, UPPER_BOUND_N + 1, torch.float16, True, False),
            # Below the smallest band, and empty inputs.
            (8, 128, torch.float16, True, False),
            (1, 512, torch.float16, True, False),
            (0, 4096, torch.float16, True, False),
            # The gate is the same for every supported dtype.
            (16384, 1024, torch.bfloat16, True, True),
            (16384, 1024, torch.float32, True, True),
            (24576, 64, torch.float32, True, True),
            # Inside a band, but declined for dtype or layout.
            (4096, 4096, torch.float64, True, False),
            (4096, 4096, torch.float16, False, False),
        ),
    )
    def test_cond_decisions(self, m, n, dtype, contiguous, expected):
        # Storage is uninitialized: the predicate reads metadata only.
        from torch._native.ops.norm import flydsl_layernorm_impl as impl

        if contiguous:
            x = torch.empty((m, n), device="cuda", dtype=dtype)
        else:
            x = torch.empty((n, m), device="cuda", dtype=dtype).t()
            self.assertFalse(x.is_contiguous())
        weight = torch.empty((n,), device="cuda", dtype=dtype)
        bias = torch.empty((n,), device="cuda", dtype=dtype)
        self.assertEqual(
            impl._native_layer_norm_cond(x, [n], weight, bias, EPS), expected
        )

    @parametrize("missing", ("weight", "bias", "both"))
    def test_cond_declines_missing_affine(self, missing):
        from torch._native.ops.norm import flydsl_layernorm_impl as impl

        x, weight, bias = self._make_dispatch_inputs()
        self.assertTrue(
            impl._native_layer_norm_cond(x, [DISPATCH_N], weight, bias, EPS)
        )
        if missing != "bias":
            weight = None
        if missing != "weight":
            bias = None
        self.assertFalse(
            impl._native_layer_norm_cond(x, [DISPATCH_N], weight, bias, EPS)
        )

    def test_override_is_registered(self):
        self.assertIn("native_layer_norm", pn.get_dsl_operations("flydsl"))

    @parametrize("which", ("weight", "bias"))
    @parametrize("mismatch", ("shape", "dtype", "device", "noncontiguous"))
    def test_affine_mismatch_is_declined(self, which, mismatch):
        from torch._native.ops.norm import flydsl_layernorm_impl as impl

        n = DISPATCH_N
        x, weight, bias = self._make_dispatch_inputs()
        self.assertTrue(impl._native_layer_norm_cond(x, [n], weight, bias, EPS))

        param = weight if which == "weight" else bias
        if mismatch == "shape":
            param = make_tensor((n + 1,), device=x.device, dtype=x.dtype)
        elif mismatch == "dtype":
            param = param.to(torch.float32)
        elif mismatch == "device":
            param = param.cpu()
        else:
            param = make_tensor((2 * n,), device=x.device, dtype=x.dtype)[::2]
            self.assertFalse(param.is_contiguous())
        if which == "weight":
            weight = param
        else:
            bias = param

        self.assertFalse(impl._native_layer_norm_cond(x, [n], weight, bias, EPS))

    @parametrize("which", ("weight", "bias"))
    def test_noncontiguous_affine_falls_back_to_aten(self, which):
        x, weight, bias = self._make_dispatch_inputs()
        strided = make_tensor((2 * DISPATCH_N,), device=x.device, dtype=x.dtype)[::2]
        if which == "weight":
            weight = strided
        else:
            bias = strided

        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
        got = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)

        # The same ATen kernel ran both times.
        self.assertEqual(got, ref, rtol=0, atol=0)
        self._assert_no_flydsl_compiles()

    def test_affine_dtype_mismatch_raises_the_aten_error(self):
        # ATen rejects an affine pair of another dtype. The override declines
        # the call, so the caller sees the error ATen raises without it.
        x, weight, bias = self._make_dispatch_inputs()
        weight, bias = weight.float(), bias.float()

        messages = []
        for disabled in (True, False):
            with self.assertRaises(RuntimeError) as caught:
                if disabled:
                    with pn.flydsl.disabled():
                        F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
                else:
                    F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
            messages.append(str(caught.exception))

        self.assertEqual(messages[0], messages[1])
        self._assert_no_flydsl_compiles()

    @parametrize("dtype", DTYPES)
    @parametrize("m,n", DISPATCH_SHAPES)
    def test_backward_through_override_matches_aten(self, dtype, m, n):
        # The backward is ATen's on both sides. It reads the mean and rstd the
        # forward returned, so this is where a wrong statistic would show.
        x, weight, bias = self._make_inputs(m, n, dtype, requires_grad=True)
        grad_out = make_tensor(x.shape, device=x.device, dtype=x.dtype)

        def grads():
            out = F.layer_norm(x, (n,), weight, bias, EPS)
            return torch.autograd.grad(out, (x, weight, bias), grad_out)

        with pn.flydsl.disabled():
            ref_dx, ref_dw, ref_db = grads()
        self._assert_no_flydsl_compiles()

        got_dx, got_dw, got_db = grads()
        self.assertEqual(self._misses(), 1)
        self.assertEqual(got_dx, ref_dx)
        # The bias gradient is a column sum of grad_out and does not depend on
        # the forward at all.
        self.assertEqual(got_db, ref_db, rtol=0, atol=0)
        if dtype == torch.float32:
            # The kernel adds a row in another order than ATen, so mean and
            # rstd can differ in the last bit. dweight sums terms of both signs
            # over the rows, which magnifies that difference. Allow four ulp
            # of the terms' total magnitude.
            x_data = x.detach()
            centered = x_data - x_data.mean(-1, keepdim=True)
            rstd = torch.rsqrt(centered.square().mean(-1, keepdim=True) + EPS)
            terms = (grad_out * centered * rstd).abs().sum(0)
            slack = 4 * torch.finfo(dtype).eps * terms
            self.assertTrue(((got_dw - ref_dw).abs() <= slack).all())
        else:
            self.assertEqual(got_dw, ref_dw)

    @parametrize("eps_kind", ("negative", "nan"))
    def test_invalid_eps_falls_back_without_compiling(self, eps_kind):
        x, weight, bias = self._make_dispatch_inputs()
        eps = -1.0 if eps_kind == "negative" else float("nan")

        torch.ops.aten.native_layer_norm(x, [DISPATCH_N], weight, bias, eps)
        self._assert_no_flydsl_compiles()

    def test_zero_eps_dispatches(self):
        x, weight, bias = self._make_inputs(DISPATCH_M, DISPATCH_N, torch.float32)
        ref = self._aten(x, DISPATCH_N, weight, bias, 0.0)
        got = torch.ops.aten.native_layer_norm(x, [DISPATCH_N], weight, bias, 0.0)

        self.assertEqual(self._misses(), 1)
        self._assert_matches_aten(got, ref, (DISPATCH_M, 1))

    def test_direct_forward_matches_aten_and_reuses_cache(self):
        from torch._native.ops.norm.flydsl_layernorm_fwd import (
            layernorm_cache_info,
            layernorm_fwd,
        )

        x, weight, bias = self._make_inputs(16, 128, torch.float16)
        ref = self._aten(x, 128, weight, bias)
        self._assert_matches_aten(
            layernorm_fwd(x, [128], weight, bias, EPS), ref, (16, 1)
        )

        # A 3-D input with the same N/dtype/device must hit the same dynamic-M
        # specialization instead of compiling a second kernel.
        x3 = make_tensor((2, 16, 128), device="cuda", dtype=x.dtype)
        ref3 = self._aten(x3, 128, weight, bias)
        got3 = layernorm_fwd(x3, [128], weight, bias, EPS)
        self.assertEqual(got3[0].shape, x3.shape)
        self._assert_matches_aten(got3, ref3, (2, 16, 1))

        info = layernorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)
        self.assertEqual(info.currsize, 1)

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_each_device_gets_its_own_specialization(self):
        from torch._native.ops.norm.flydsl_layernorm_fwd import (
            layernorm_cache_info,
            layernorm_fwd,
        )

        n = 128
        for index in (0, 1):
            device = torch.device("cuda", index)
            x = make_tensor((16, n), device=device, dtype=torch.float16)
            weight = make_tensor((n,), device=device, dtype=x.dtype)
            bias = make_tensor((n,), device=device, dtype=x.dtype)
            ref = self._aten(x, n, weight, bias)
            got = layernorm_fwd(x, [n], weight, bias, EPS)

            for tensor in got:
                self.assertEqual(tensor.device, device)
            self._assert_matches_aten(got, ref, (16, 1))

        info = layernorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 2)
        self.assertEqual(info.currsize, 2)

    @parametrize("n", DIRECT_NS)
    def test_nondefault_stream_reuses_specialization(self, n):
        from torch._native.ops.norm.flydsl_layernorm_fwd import (
            layernorm_cache_info,
            layernorm_fwd,
        )

        x, weight, bias = self._make_inputs(16, n, torch.float16)
        new_x, _, _ = self._make_inputs(16, n, torch.float16)
        ref = self._aten(new_x, n, weight, bias)

        layernorm_fwd(x, [n], weight, bias, EPS)  # compile on the default stream
        torch.cuda.synchronize()

        # The input is overwritten on the side stream, behind a sleep. A launch
        # that went to any other stream would run first and read the old input.
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLEEP_CYCLES)
            x.copy_(new_x)
            got = layernorm_fwd(x, [n], weight, bias, EPS)
            done = torch.cuda.Event()
            done.record(stream)
        done.synchronize()

        self._assert_matches_aten(got, ref, (16, 1))
        info = layernorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)
        self.assertEqual(info.currsize, 1)

    @parametrize("dtype", DTYPES)
    @parametrize("n", KERNEL_PATH_NS)
    def test_numerics_across_kernel_paths(self, dtype, n):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        rows = 8
        x, weight, bias = self._make_inputs(rows, n, dtype)
        ref = self._aten(x, n, weight, bias)
        got = layernorm_fwd(x, [n], weight, bias, EPS)

        self._assert_matches_aten(got, ref, (rows, 1))

    @parametrize("dtype", DTYPES)
    @parametrize("n", SMALL_N_NS)
    def test_numerics_around_small_n_kernel(self, dtype, n):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        weight = make_tensor((n,), device="cuda", dtype=dtype)
        bias = make_tensor((n,), device="cuda", dtype=dtype)
        for rows in SMALL_N_MS:
            with self.subTest(rows=rows):
                x = make_tensor((rows, n), device="cuda", dtype=dtype)
                ref = self._aten(x, n, weight, bias)
                got = layernorm_fwd(x, [n], weight, bias, EPS)

                self._assert_matches_aten(got, ref, (rows, 1))

    def test_kernel_choice_follows_row_bytes(self):
        # Both kernels are correct at every width, so only the builder that ran
        # tells which one a width got.
        from torch._native.ops.norm import flydsl_layernorm_fwd as fwd

        for dtype, n, small_n in (
            (torch.float32, 1408, True),
            (torch.float32, 1409, False),
            (torch.bfloat16, 2816, True),
            (torch.float16, 2817, False),
        ):
            with self.subTest(dtype=dtype, n=n):
                x, weight, bias = self._make_inputs(8, n, dtype)
                with (
                    mock.patch.object(
                        fwd,
                        "_build_layernorm_small_n_module",
                        wraps=fwd._build_layernorm_small_n_module,
                    ) as small_n_builder,
                    mock.patch.object(
                        fwd,
                        "_build_layernorm_module",
                        wraps=fwd._build_layernorm_module,
                    ) as one_row_builder,
                ):
                    fwd.layernorm_fwd(x, [n], weight, bias, EPS)
                self.assertEqual(small_n_builder.call_count, int(small_n))
                self.assertEqual(one_row_builder.call_count, int(not small_n))

    @parametrize("dtype", DTYPES)
    @parametrize("n", DIRECT_NS)
    def test_eps_decides_rows_without_spread(self, dtype, n):
        # Random inputs have a variance far above eps, so a kernel that dropped
        # eps would still pass every other comparison here.
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        x, weight, bias = self._make_inputs(4, n, dtype)
        x[0] = 0
        x[1] = 3
        x[2] *= 1e-4
        ref = self._aten(x, n, weight, bias)
        got, got_mean, got_rstd = layernorm_fwd(x, [n], weight, bias, EPS)

        for row in (0, 1):
            self.assertEqual(got_rstd[row].item(), EPS**-0.5, rtol=1e-6, atol=0)
            # A row of equal elements has nothing left after centering.
            self.assertEqual(got[row], bias, rtol=0, atol=0)
        self.assertEqual(got_mean[:2].flatten().tolist(), [0.0, 3.0])
        self._assert_matches_aten((got, got_mean, got_rstd), ref, (4, 1))

    @parametrize("dtype", DTYPES)
    @parametrize("n", (100, 128, 4096, 4097))
    def test_rows_far_from_zero_keep_their_variance(self, dtype, n):
        # Rows a thousand standard deviations away from zero. Their variance
        # is a millionth of their mean square, so taking it as E[x^2] - mean^2
        # in float32 would leave rounding noise: rstd off by several percent.
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        rows = 64
        spread = torch.randn(rows, n, device="cuda", dtype=torch.float64)
        x = (1000 + spread).to(dtype)
        weight = make_tensor((n,), device="cuda", dtype=dtype, low=-2, high=2)
        bias = make_tensor((n,), device="cuda", dtype=dtype, low=-2, high=2)
        # The reference normalizes the values the kernel was given, after
        # their rounding to dtype.
        ref, ref_mean, ref_rstd = torch.ops.aten.native_layer_norm(
            x.double(), [n], weight.double(), bias.double(), EPS
        )
        got, got_mean, got_rstd = layernorm_fwd(x, [n], weight, bias, EPS)

        self.assertEqual(got_rstd.double(), ref_rstd, rtol=1e-5, atol=0)
        self.assertEqual(got_mean.double(), ref_mean, rtol=1e-6, atol=0)
        # float32 resolves 6e-5 at 1000, a little less than that of a unit
        # spread, and the 16-bit dtypes round the output besides.
        tolerance = 2e-3 if dtype == torch.float32 else 5e-2
        self.assertEqual(got.double(), ref, rtol=tolerance, atol=tolerance)

    @parametrize("dtype", DTYPES)
    @parametrize("n", DIRECT_NS)
    def test_nonfinite_input_matches_aten(self, dtype, n):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        x, weight, bias = self._make_inputs(3, n, dtype)
        x[0, 0] = float("nan")
        x[1, 0] = float("inf")
        ref, ref_mean, ref_rstd = self._aten(x, n, weight, bias)
        got, got_mean, got_rstd = layernorm_fwd(x, [n], weight, bias, EPS)

        # Both rows come out as NaN, and the untouched row is unaffected.
        self.assertTrue(torch.isnan(got[:2]).all())
        self.assertEqual(torch.isnan(got), torch.isnan(ref))
        self.assertEqual(torch.isnan(got_rstd), torch.isnan(ref_rstd))
        self.assertEqual(got[2], ref[2])
        # ATen's running mean of a row holding one infinity is NaN. The kernel
        # sums the row and returns the infinity. Neither is finite.
        self.assertEqual(torch.isfinite(got_mean), torch.isfinite(ref_mean))
        self.assertEqual(got_mean[1].item(), float("inf"))

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_public_layer_norm_dispatches_to_flydsl(self, m, n):
        x, weight, bias = self._make_dispatch_inputs(m, n)
        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (n,), weight, bias, EPS)
        got = F.layer_norm(x, (n,), weight, bias, EPS)

        self.assertEqual(got, ref)
        self.assertEqual(self._misses(), 1)

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_cold_cuda_graph_capture_dispatches_and_replays(self, m, n):
        x, weight, bias = self._make_dispatch_inputs(m, n)
        self._assert_no_flydsl_compiles()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = F.layer_norm(x, (n,), weight, bias, EPS)

        x.neg_()
        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (n,), weight, bias, EPS)
        got.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(got, ref)
        self.assertEqual(self._misses(), 1)

    @parametrize("m,n", DISPATCH_SHAPES)
    def test_warm_cuda_graph_capture_reuses_specialization(self, m, n):
        # Cold capture exercises the compile miss path. A warm capture must
        # reuse the same specialization on the raw-stream hit path.
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_cache_info

        x, weight, bias = self._make_dispatch_inputs(m, n)
        F.layer_norm(x, (n,), weight, bias, EPS)
        self.assertEqual(self._misses(), 1)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = F.layer_norm(x, (n,), weight, bias, EPS)

        x.neg_()
        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (n,), weight, bias, EPS)
        got.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(got, ref)
        info = layernorm_cache_info()["fwd"]
        self.assertEqual(info.misses, 1)
        self.assertGreaterEqual(info.hits, 1)

    @parametrize("n,min_rows", BAND_MINIMUMS)
    def test_band_minimum_dispatches(self, n, min_rows):
        # The numerics tests above drive the kernel directly with a few rows.
        # M is dynamic in the compiled kernel, so the shape that actually
        # reaches production -- thousands of blocks rather than one wave of
        # them -- only gets compared against aten here.
        x, weight, bias = self._make_inputs(min_rows, n, DISPATCH_DTYPE)
        ref = self._aten(x, n, weight, bias)
        self._assert_no_flydsl_compiles()

        got = torch.ops.aten.native_layer_norm(x, [n], weight, bias, EPS)
        self.assertEqual(self._misses(), 1)
        self._assert_matches_aten(got, ref, (min_rows, 1))

    @parametrize("n,min_rows", BAND_MINIMUMS)
    def test_one_row_below_band_minimum_falls_back(self, n, min_rows):
        # Pins the >= in each band. Without this, widening or narrowing a row
        # threshold by one changes which shapes dispatch and nothing goes red.
        x, weight, bias = self._make_inputs(min_rows - 1, n, DISPATCH_DTYPE)
        torch.ops.aten.native_layer_norm(x, [n], weight, bias, EPS)
        self._assert_no_flydsl_compiles()

    @parametrize("n,dispatches", ((UPPER_BOUND_N, True), (UPPER_BOUND_N + 1, False)))
    def test_upper_bound_is_inclusive(self, n, dispatches):
        x, weight, bias = self._make_inputs(512, n, DISPATCH_DTYPE)
        ref = self._aten(x, n, weight, bias)
        self._assert_no_flydsl_compiles()

        got = torch.ops.aten.native_layer_norm(x, [n], weight, bias, EPS)
        self.assertEqual(self._misses(), 1 if dispatches else 0)
        self._assert_matches_aten(got, ref, (512, 1))

    @parametrize("m,n", ((57344, 16384), (1835008, 512)))
    @largeTensorTest("9GB", device="cuda")  # 3.5 GiB in and out
    def test_large_span_matches_aten(self, m, n):
        # Nothing else here clears 0.5 GiB, so if FlyDSL ever indexed in signed
        # 32-bit bytes, rows past the crossover would read out of bounds unseen.
        x, weight, bias = self._make_inputs(m, n, torch.float32)
        got, got_mean, got_rstd = torch.ops.aten.native_layer_norm(
            x, [n], weight, bias, EPS
        )
        self.assertEqual(self._misses(), 1)

        # layer_norm is row-independent, so only rows around the crossover need
        # a reference; comparing the whole tensor would hide a broken tail.
        crossover = ((1 << 31) - 1) // (n * x.element_size())
        self.assertLess(crossover, m)
        rows = torch.tensor(
            [0, crossover - 1, crossover, crossover + 1, m - 1], device=x.device
        )
        probe = x[rows].contiguous()
        ref, ref_mean, ref_rstd = self._aten(probe, n, weight, bias)

        self.assertEqual(got[rows], ref)
        self.assertEqual(got_mean[rows], ref_mean)
        self.assertEqual(got_rstd[rows], ref_rstd)

    @parametrize("shape", ((4, 1024, DISPATCH_N), (4, 8192, SMALL_N_N)))
    def test_nd_input_dispatches_and_matches_aten(self, shape):
        # layernorm_fwd flattens to (M, N) and rebuilds the stat shape for
        # ndim != 2, and (batch, seq, hidden) is what a model actually passes.
        n = shape[-1]
        x = make_tensor(shape, device="cuda", dtype=DISPATCH_DTYPE)
        weight = make_tensor((n,), device="cuda", dtype=DISPATCH_DTYPE)
        bias = make_tensor((n,), device="cuda", dtype=DISPATCH_DTYPE)

        ref = self._aten(x, n, weight, bias)
        self._assert_no_flydsl_compiles()

        got = torch.ops.aten.native_layer_norm(x, [n], weight, bias, EPS)
        self.assertEqual(self._misses(), 1)
        self.assertEqual(got[0].shape, shape)
        self._assert_matches_aten(got, ref, (*shape[:-1], 1))

    def test_nn_layernorm_dispatches(self):
        module = torch.nn.LayerNorm(DISPATCH_N, device="cuda", dtype=DISPATCH_DTYPE)
        with torch.no_grad():
            for param in (module.weight, module.bias):
                param.copy_(
                    make_tensor((DISPATCH_N,), device="cuda", dtype=DISPATCH_DTYPE)
                )
        x = make_tensor((DISPATCH_M, DISPATCH_N), device="cuda", dtype=DISPATCH_DTYPE)

        with pn.flydsl.disabled():
            ref = module(x)
        got = module(x)

        self.assertEqual(got, ref)
        self.assertEqual(self._misses(), 1)

    @parametrize("kwargs", ({"bias": False}, {"elementwise_affine": False}))
    def test_nn_layernorm_without_full_affine_falls_back(self, kwargs):
        # The kernel always applies a weight and a bias.
        module = torch.nn.LayerNorm(
            DISPATCH_N, device="cuda", dtype=DISPATCH_DTYPE, **kwargs
        )
        x = make_tensor((DISPATCH_M, DISPATCH_N), device="cuda", dtype=DISPATCH_DTYPE)

        with pn.flydsl.disabled():
            ref = module(x)
        got = module(x)

        self.assertEqual(got, ref, rtol=0, atol=0)
        self._assert_no_flydsl_compiles()

    def test_autocast_runs_the_float32_kernel(self):
        # Autocast runs layer_norm in float32 whatever the input dtype, so a
        # bfloat16 model under autocast reaches the override as float32.
        from torch._native.ops.norm import flydsl_layernorm_fwd as fwd

        x, weight, bias = self._make_inputs(DISPATCH_M, DISPATCH_N, torch.bfloat16)
        with pn.flydsl.disabled(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
        self._assert_no_flydsl_compiles()

        with (
            mock.patch.object(fwd, "layernorm_fwd", wraps=fwd.layernorm_fwd) as wrapped,
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            got = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)

        self.assertEqual(got.dtype, torch.float32)
        self.assertEqual(got, ref)
        self.assertEqual(wrapped.call_count, 1)
        for tensor in wrapped.call_args.args[:1] + wrapped.call_args.args[2:4]:
            self.assertEqual(tensor.dtype, torch.float32)

    def test_multi_dim_normalized_shape_falls_back(self):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        x = make_tensor((DISPATCH_M, 64, 64), device="cuda", dtype=DISPATCH_DTYPE)
        weight = make_tensor((64, 64), device="cuda", dtype=DISPATCH_DTYPE)
        bias = make_tensor((64, 64), device="cuda", dtype=DISPATCH_DTYPE)

        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (64, 64), weight, bias, EPS)
        got = F.layer_norm(x, (64, 64), weight, bias, EPS)

        self.assertEqual(got, ref, rtol=0, atol=0)
        self._assert_no_flydsl_compiles()
        with self.assertRaisesRegex(ValueError, "one normalized dimension"):
            layernorm_fwd(x, [64, 64], weight, bias, EPS)

    def test_unsupported_dtype_raises(self):
        from torch._native.ops.norm.flydsl_layernorm_fwd import layernorm_fwd

        x, weight, bias = self._make_inputs(8, 128, torch.float64)
        with self.assertRaisesRegex(TypeError, "unsupported LayerNorm dtype"):
            layernorm_fwd(x, [128], weight, bias, EPS)

    def test_noncontiguous_input_falls_back_without_compiling(self):
        base = make_tensor(
            (DISPATCH_N, DISPATCH_M), device="cuda", dtype=DISPATCH_DTYPE
        )
        x = base.transpose(0, 1)
        self.assertFalse(x.is_contiguous())
        weight = make_tensor((DISPATCH_N,), device="cuda", dtype=x.dtype)
        bias = make_tensor((DISPATCH_N,), device="cuda", dtype=x.dtype)

        F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
        self._assert_no_flydsl_compiles()

    @parametrize("dtype", (torch.float16, torch.float32))
    @parametrize("m,n", DISPATCH_SHAPES)
    def test_misaligned_base_dispatches_and_matches_aten(self, dtype, m, n):
        storage = make_tensor((m * n + 1,), device="cuda", dtype=dtype)
        weight_storage = make_tensor((n + 1,), device="cuda", dtype=dtype)
        bias_storage = make_tensor((n + 1,), device="cuda", dtype=dtype)
        x = storage[1:].view(m, n)
        weight = weight_storage[1:]
        bias = bias_storage[1:]
        self.assertTrue(x.is_contiguous())
        for tensor in (x, weight, bias):
            self.assertNotEqual(tensor.data_ptr() % 16, 0)

        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (n,), weight, bias, EPS)
        got = F.layer_norm(x, (n,), weight, bias, EPS)

        self.assertEqual(got, ref)
        self.assertEqual(self._misses(), 1)

    @parametrize("cow_arg", ("input", "weight", "bias"))
    def test_cow_inputs_dispatch_and_remain_cow(self, cow_arg):
        x, weight, bias = self._make_dispatch_inputs()
        ref = self._aten(x, DISPATCH_N, weight, bias)

        if cow_arg == "input":
            x = x._lazy_clone()
            cow = x
        elif cow_arg == "weight":
            weight = weight._lazy_clone()
            cow = weight
        else:
            bias = bias._lazy_clone()
            cow = bias
        if not torch._C._is_cow_tensor(cow):
            self.skipTest("allocator does not support COW sharing")
        data_ptr = cow.const_data_ptr()

        got = torch.ops.aten.native_layer_norm(x, [DISPATCH_N], weight, bias, EPS)

        self.assertEqual(self._misses(), 1)
        self._assert_matches_aten(got, ref, (DISPATCH_M, 1))
        self.assertTrue(torch._C._is_cow_tensor(cow))
        self.assertEqual(cow.const_data_ptr(), data_ptr)

    def test_user_disable_falls_back_and_restores(self):
        x, weight, bias = self._make_dispatch_inputs()

        with pn.flydsl.disabled():
            ref = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
            self._assert_no_flydsl_compiles()

        got = F.layer_norm(x, (DISPATCH_N,), weight, bias, EPS)
        self.assertEqual(got, ref)
        self.assertEqual(self._misses(), 1)


instantiate_parametrized_tests(TestFlyDSLLayerNormHelpers)
instantiate_parametrized_tests(TestFlyDSLLayerNorm)


if __name__ == "__main__":
    run_tests()
