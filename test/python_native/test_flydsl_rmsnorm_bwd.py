# Owner(s): ["module: dsl-native-ops"]

import unittest

import torch
import torch.backends.python_native as pn
from torch.testing import make_tensor
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_device_type import largeTensorTest
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


EPS = 1e-5
# The smallest row count the perf gate admits at this N. 16-bit rows of this
# width move as vectors; fp32 rows move one element per thread.
DISPATCH_M = 2048
DISPATCH_N = 4096
DISPATCH_DTYPE = torch.float16
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
BOTH_GRADS = [True, True]
# Largest error allowed, as a fraction of the largest reference magnitude:
# twice the rounding step of a 16-bit result, and fp32 accumulation for fp32.
REL_TOL = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 1e-5}
# 3 leaves most threads idle and 1000 ends in a ragged step. 2056 is narrower
# than one vector per thread, so every dtype moves it one element at a time.
# 4096, 8192, 12288 and 16384 take one to four vector steps in 16-bit dtypes;
# 4100 is not a whole number of vectors.
KERNEL_PATH_NS = (3, 1000, 2056, 4096, 4100, 8192, 12288, 16384)
# 8 rows leave most programs without one. 700 rows are not a multiple of the
# program count, and 2100 rows select the larger program count on both paths.
KERNEL_PATH_ROWS = (8, 700, 2100)
# (rows, N) on the edge of _fused_rms_norm_bwd_perf_wins: one row fewer misses.
GATE_MINIMUMS = ((8192, 1024), (2048, 4096), (512, 16384))
# Cycles torch.cuda._sleep keeps a side stream busy, so a launch that lands on
# another stream runs before the work queued behind the sleep.
SLEEP_CYCLES = 100_000_000


def _unsupported_environment_reason() -> str | None:
    """Why this machine cannot exercise the override, or None if it can.

    Only environmental facts belong here; whether the override registered on a
    machine that satisfies them is asserted by a test.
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


def _reference(grad_out, x, weight):
    """fp64 gradients of rms_norm with respect to the input and the weight."""
    n = x.shape[-1]
    x64, w64, dy64 = x.double(), weight.double(), grad_out.double()
    rstd = torch.rsqrt(x64.square().mean(-1, keepdim=True) + EPS)
    x_hat = x64 * rstd
    wdy = dy64 * w64
    c1 = (x_hat * wdy).mean(-1, keepdim=True)
    dx = (wdy - x_hat * c1) * rstd
    dw = (dy64 * x_hat).reshape(-1, n).sum(0)
    return dx, dw


class TestFlyDSLRMSNormBackwardHelpers(TestCase):
    """The dispatcher predicate on inputs that need neither flydsl nor a device."""

    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "rows,n,expected",
        (
            # 2**23 elements, one row either side, at both ends of the N range.
            (8192, 1024, True),
            (8191, 1024, False),
            (8192, 1023, False),
            (512, 16384, True),
            (511, 16384, False),
            (512, 16385, False),
            (2048, 4096, True),
            (2047, 4096, False),
            # Enough elements, but rows too narrow or too wide to gain.
            (1 << 20, 512, False),
            (1 << 20, 32768, False),
            (0, 4096, False),
        ),
    )
    def test_perf_gate(self, rows, n, expected):
        from torch._native.ops.norm.flydsl_rmsnorm_impl import (
            _fused_rms_norm_bwd_perf_wins,
        )

        self.assertEqual(_fused_rms_norm_bwd_perf_wins(rows, n), expected)

    def test_impl_without_weight_raises(self):
        # The predicate declines weight=None, so reaching the impl means a
        # caller bypassed it.
        from torch._native.ops.norm.flydsl_rmsnorm_impl import (
            _fused_rms_norm_backward_impl,
        )

        x = make_tensor((8, 128), device="cpu", dtype=torch.float32)
        rstd = torch.ones(8, 1)
        with self.assertRaisesRegex(RuntimeError, "requires an explicit weight"):
            _fused_rms_norm_backward_impl(x, x, [128], rstd, None, BOTH_GRADS)

    def test_cond_declines_degenerate_shapes_without_raising(self):
        # The eager router does not swallow predicate exceptions, so the size
        # check must not divide by a zero normalized size.
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        for x, normalized_shape in (
            (torch.zeros(0, 0), [0]),
            (torch.zeros(4, 0), [0]),
            (torch.zeros(()), [1]),
            (torch.zeros(8, 128), [-1]),
            (torch.zeros(8, 128), [8, 128]),
        ):
            with self.subTest(shape=tuple(x.shape), normalized_shape=normalized_shape):
                rstd = torch.zeros(x.shape[:-1] + (1,))
                self.assertFalse(
                    impl._fused_rms_norm_backward_cond(
                        x, x, normalized_shape, rstd, None, BOTH_GRADS
                    )
                )


@unittest.skipIf(_UNSUPPORTED_REASON is not None, str(_UNSUPPORTED_REASON))
class TestFlyDSLRMSNormBackward(TestCase):
    hw_classification = HardwareClassification.CUDA

    def setUp(self):
        super().setUp()
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import clear_rmsnorm_bwd_caches
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import clear_rmsnorm_caches

        clear_rmsnorm_bwd_caches()
        clear_rmsnorm_caches()
        torch.manual_seed(0)

    def _make_inputs(self, shape, dtype, device="cuda"):
        """grad_out, input, the rstd ATen's forward saves for it, and weight."""
        n = shape[-1]
        grad_out = make_tensor(shape, device=device, dtype=dtype)
        x = make_tensor(shape, device=device, dtype=dtype)
        weight = make_tensor((n,), device=device, dtype=dtype)
        with pn.flydsl.disabled():
            _, rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
        return grad_out, x, rstd, weight

    def _make_dispatch_inputs(self, dtype=DISPATCH_DTYPE):
        return self._make_inputs((DISPATCH_M, DISPATCH_N), dtype)

    def _op(self, grad_out, x, rstd, weight, mask=BOTH_GRADS):
        return torch.ops.aten._fused_rms_norm_backward(
            grad_out, x, [x.shape[-1]], rstd, weight, mask
        )

    def _aten(self, grad_out, x, rstd, weight, mask=BOTH_GRADS):
        with pn.flydsl.disabled():
            return self._op(grad_out, x, rstd, weight, mask)

    def _compiles(self):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import rmsnorm_bwd_cache_info

        return rmsnorm_bwd_cache_info()["bwd"].misses

    def _assert_close(self, actual, expected, dtype=None):
        dtype = actual.dtype if dtype is None else dtype
        self.assertEqual(actual.shape, expected.shape)
        scale = expected.abs().max().item()
        error = (actual.double() - expected.double()).abs().max().item()
        self.assertLessEqual(error, REL_TOL[dtype] * scale)

    def _assert_grads(self, got, grad_out, x, rstd, weight):
        """Check FlyDSL gradients against fp64 and against ATen."""
        got_dx, got_dw = got
        self.assertEqual(got_dx.dtype, x.dtype)
        self.assertEqual(got_dw.dtype, weight.dtype)
        ref_dx, ref_dw = _reference(grad_out, x, weight)
        self._assert_close(got_dx, ref_dx)
        self._assert_close(got_dw, ref_dw)
        aten_dx, aten_dw = self._aten(grad_out, x, rstd, weight)
        self._assert_close(got_dx, aten_dx)
        self._assert_close(got_dw, aten_dw)

    def test_override_is_registered(self):
        self.assertIn("_fused_rms_norm_backward", pn.get_dsl_operations("flydsl"))

    @parametrize(
        "dtype,n,expected",
        (
            (torch.bfloat16, 4096, True),
            (torch.float16, 16384, True),
            # Narrower than one vector per thread, not a whole number of
            # vectors, and a dtype that is not 16 bits wide.
            (torch.bfloat16, 4088, False),
            (torch.bfloat16, 4100, False),
            (torch.float32, 4096, False),
        ),
    )
    def test_vector_io_selection(self, dtype, n, expected):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import _uses_vector_io
        from torch._native.ops.norm.flydsl_rmsnorm_utils import SUPPORTED_DTYPES

        self.assertEqual(_uses_vector_io(n, SUPPORTED_DTYPES[dtype]), expected)

    @parametrize(
        "rows,n,dtype_str,expected",
        (
            # Vector rows step from one program per CU to 1.5 at 8 rows per CU.
            (2047, 4096, "bf16", 256),
            (2048, 4096, "bf16", 384),
            # Scalar rows step from one to two at 4 rows per CU.
            (1023, 4096, "f32", 256),
            (1024, 4096, "f32", 512),
            (1024, 2048, "bf16", 512),
        ),
    )
    def test_program_count(self, rows, n, dtype_str, expected):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import _num_programs

        self.assertEqual(_num_programs(rows, n, dtype_str, 256), expected)

    def test_cond_accepts_dispatch_inputs(self):
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        grad_out, x, rstd, weight = self._make_dispatch_inputs()
        n = DISPATCH_N
        cond = impl._fused_rms_norm_backward_cond
        self.assertTrue(cond(grad_out, x, [n], rstd, weight, BOTH_GRADS))
        # The forward returns rstd as (M, 1); any contiguous layout of M
        # floats is the same buffer.
        self.assertTrue(cond(grad_out, x, [n], rstd.flatten(), weight, BOTH_GRADS))
        # ATen makes grad_out contiguous itself, so the impl does too.
        expanded = grad_out[:1].expand_as(grad_out)
        self.assertFalse(expanded.is_contiguous())
        self.assertTrue(cond(expanded, x, [n], rstd, weight, BOTH_GRADS))

    @parametrize(
        "what",
        (
            "missing_weight",
            "input_only",
            "weight_only",
            "no_grads",
            "input_dtype",
            "input_strided",
            "weight_dtype",
            "weight_device",
            "grad_out_shape",
            "grad_out_dtype",
            "grad_out_device",
            "rstd_dtype",
            "rstd_numel",
            "rstd_strided",
            "rstd_device",
        ),
    )
    def test_cond_declines(self, what):
        # Storage is uninitialized: the predicate reads metadata only.
        from torch._native.ops.norm import flydsl_rmsnorm_impl as impl

        m, n, dtype = DISPATCH_M, DISPATCH_N, DISPATCH_DTYPE
        grad_out = torch.empty((m, n), device="cuda", dtype=dtype)
        x = torch.empty((m, n), device="cuda", dtype=dtype)
        rstd = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        weight = torch.empty((n,), device="cuda", dtype=dtype)
        mask = BOTH_GRADS

        if what == "missing_weight":
            weight = None
        elif what == "input_only":
            mask = [True, False]
        elif what == "weight_only":
            mask = [False, True]
        elif what == "no_grads":
            mask = [False, False]
        elif what == "input_dtype":
            x = x.double()
            grad_out = grad_out.double()
            weight = weight.double()
        elif what == "input_strided":
            x = torch.empty((n, m), device="cuda", dtype=dtype).t()
            self.assertFalse(x.is_contiguous())
        elif what == "weight_dtype":
            weight = weight.float()
        elif what == "weight_device":
            weight = weight.cpu()
        elif what == "grad_out_shape":
            grad_out = torch.empty((m, n + 1), device="cuda", dtype=dtype)
        elif what == "grad_out_dtype":
            grad_out = grad_out.float()
        elif what == "grad_out_device":
            grad_out = grad_out.cpu()
        elif what == "rstd_dtype":
            rstd = rstd.to(dtype)
        elif what == "rstd_numel":
            rstd = torch.empty((m + 1, 1), device="cuda", dtype=torch.float32)
        elif what == "rstd_strided":
            rstd = torch.empty((m, 2), device="cuda", dtype=torch.float32)[:, :1]
            self.assertFalse(rstd.is_contiguous())
        else:
            rstd = rstd.cpu()

        self.assertFalse(
            impl._fused_rms_norm_backward_cond(grad_out, x, [n], rstd, weight, mask)
        )

    @parametrize("dtype", DTYPES)
    @parametrize("n", KERNEL_PATH_NS)
    def test_numerics_across_kernel_paths(self, dtype, n):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import rmsnorm_bwd

        for rows in KERNEL_PATH_ROWS:
            with self.subTest(rows=rows):
                grad_out, x, rstd, weight = self._make_inputs((rows, n), dtype)
                got = rmsnorm_bwd(grad_out, x, [n], rstd, weight)
                self.assertEqual(got[0].shape, (rows, n))
                self.assertEqual(got[1].shape, (n,))
                self._assert_grads(got, grad_out, x, rstd, weight)

    @parametrize("dtype", DTYPES)
    @parametrize("n", (1024, DISPATCH_N))
    @parametrize("where", ("input", "grad_out"))
    def test_nonfinite_values_match_aten(self, dtype, n, where):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import rmsnorm_bwd

        grad_out, x, _, weight = self._make_inputs((600, n), dtype)
        target = x if where == "input" else grad_out
        target[0, 0] = float("nan")
        target[1, 0] = float("inf")
        target[2, 1] = float("-inf")
        with pn.flydsl.disabled():
            _, rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)
            ref = self._op(grad_out, x, rstd, weight)
        got = rmsnorm_bwd(grad_out, x, [n], rstd, weight)

        for got_grad, ref_grad in zip(got, ref):
            self.assertEqual(torch.isnan(got_grad), torch.isnan(ref_grad))
            infinite = torch.isinf(ref_grad)
            self.assertEqual(got_grad[infinite], ref_grad[infinite])
            finite = torch.isfinite(ref_grad)
            if finite.any():
                self._assert_close(got_grad[finite], ref_grad[finite], dtype)
        # A non-finite value spoils its own row of dx and no other row.
        self.assertFalse(torch.isfinite(got[0][:3]).all(dim=1).any())
        self.assertTrue(torch.isfinite(got[0][3:]).all())

    @parametrize("dtype", DTYPES)
    def test_fused_backward_dispatches_and_matches(self, dtype):
        grad_out, x, rstd, weight = self._make_dispatch_inputs(dtype)

        got = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 1)
        self._assert_grads(got, grad_out, x, rstd, weight)

    @parametrize("rows,n", GATE_MINIMUMS)
    def test_gate_minimum_dispatches(self, rows, n):
        grad_out, x, rstd, weight = self._make_inputs((rows, n), DISPATCH_DTYPE)

        got = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 1)
        self._assert_grads(got, grad_out, x, rstd, weight)

    @parametrize("rows,n", GATE_MINIMUMS)
    def test_one_row_below_gate_minimum_falls_back(self, rows, n):
        grad_out, x, rstd, weight = self._make_inputs((rows - 1, n), DISPATCH_DTYPE)

        got = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 0)
        self.assertEqual(got, self._aten(grad_out, x, rstd, weight))

    @parametrize("mask", ([True, False], [False, True]))
    def test_single_gradient_falls_back_to_aten(self, mask):
        grad_out, x, rstd, weight = self._make_dispatch_inputs()

        got = self._op(grad_out, x, rstd, weight, mask)

        self.assertEqual(self._compiles(), 0)
        ref = self._aten(grad_out, x, rstd, weight, mask)
        for got_grad, ref_grad, requested in zip(got, ref, mask):
            if requested:
                self.assertEqual(got_grad, ref_grad)
            else:
                self.assertIsNone(got_grad)

    @parametrize("dtype", DTYPES)
    def test_autograd_backward_dispatches_and_matches(self, dtype):
        grad_out, x, rstd, weight = self._make_dispatch_inputs(dtype)
        x.requires_grad_(True)
        weight.requires_grad_(True)

        out = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        got = torch.autograd.grad(out, (x, weight), grad_out)

        self.assertEqual(self._compiles(), 1)
        self._assert_grads(got, grad_out, x.detach(), rstd, weight.detach())

    def test_sum_backward_dispatches_with_expanded_grad(self):
        # sum() hands the backward a grad_out expanded from one element.
        _, x, rstd, weight = self._make_dispatch_inputs()
        x.requires_grad_(True)
        weight.requires_grad_(True)

        torch.rms_norm(x, (DISPATCH_N,), weight, EPS).sum().backward()

        self.assertEqual(self._compiles(), 1)
        got = (x.grad, weight.grad)
        ones = torch.ones_like(x)
        self._assert_grads(got, ones, x.detach(), rstd, weight.detach())

    def test_backward_of_flydsl_forward_matches(self):
        # 8192 rows are inside the forward's gate too, so the backward reads
        # the rstd the FlyDSL forward saved rather than ATen's.
        from torch._native.ops.norm.flydsl_rmsnorm_fwd import rmsnorm_cache_info

        shape = (8192, DISPATCH_N)
        grad_out, x, rstd, weight = self._make_inputs(shape, DISPATCH_DTYPE)
        x.requires_grad_(True)
        weight.requires_grad_(True)

        out = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        got = torch.autograd.grad(out, (x, weight), grad_out)

        self.assertEqual(rmsnorm_cache_info()["fwd"].misses, 1)
        self.assertEqual(self._compiles(), 1)
        self._assert_grads(got, grad_out, x.detach(), rstd, weight.detach())

    def test_nd_input_dispatches_and_matches(self):
        # (batch, seq, hidden) is what a model passes; rstd is (batch, seq, 1).
        shape = (2, DISPATCH_M // 2, DISPATCH_N)
        grad_out, x, rstd, weight = self._make_inputs(shape, DISPATCH_DTYPE)
        self.assertEqual(rstd.shape, (*shape[:-1], 1))

        got = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 1)
        self.assertEqual(got[0].shape, shape)
        self._assert_grads(got, grad_out, x, rstd, weight)

        # The same rows as a matrix reuse the specialization.
        flat = self._op(grad_out.flatten(0, 1), x.flatten(0, 1), rstd, weight)
        self.assertEqual(self._compiles(), 1)
        self.assertEqual(flat[0], got[0].flatten(0, 1))
        self.assertEqual(flat[1], got[1])

    def test_strided_input_falls_back_without_compiling(self):
        grad_out, _, _, weight = self._make_dispatch_inputs()
        x = make_tensor(
            (DISPATCH_N, DISPATCH_M), device="cuda", dtype=DISPATCH_DTYPE
        ).t()
        self.assertFalse(x.is_contiguous())
        x.requires_grad_(True)
        weight.requires_grad_(True)

        out = torch.rms_norm(x, (DISPATCH_N,), weight, EPS)
        torch.autograd.grad(out, (x, weight), grad_out)

        self.assertEqual(self._compiles(), 0)

    def test_repeated_calls_are_bitwise_equal(self):
        # dweight is reduced in a fixed order, not with atomics.
        grad_out, x, rstd, weight = self._make_dispatch_inputs(torch.float32)

        first = self._op(grad_out, x, rstd, weight)
        second = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 1)
        self.assertEqual(first, second, rtol=0, atol=0)

    def test_inputs_are_not_modified(self):
        args = self._make_dispatch_inputs()
        saved = [arg.clone() for arg in args]

        self._op(*args)
        torch.cuda.synchronize()

        self.assertEqual(self._compiles(), 1)
        for arg, before in zip(args, saved):
            self.assertEqual(arg, before, rtol=0, atol=0)

    @parametrize("cow_arg", ("grad_out", "input", "rstd", "weight"))
    def test_cow_inputs_dispatch_and_remain_cow(self, cow_arg):
        args = list(self._make_dispatch_inputs())
        ref = self._aten(*args)

        index = ("grad_out", "input", "rstd", "weight").index(cow_arg)
        args[index] = cow = args[index]._lazy_clone()
        if not torch._C._is_cow_tensor(cow):
            self.skipTest("allocator does not support COW sharing")
        data_ptr = cow.const_data_ptr()

        got = self._op(*args)

        self.assertEqual(self._compiles(), 1)
        self._assert_close(got[0], ref[0])
        self._assert_close(got[1], ref[1])
        self.assertTrue(torch._C._is_cow_tensor(cow))
        self.assertEqual(cow.const_data_ptr(), data_ptr)

    @parametrize("dtype", (torch.float16, torch.float32))
    def test_misaligned_bases_dispatch_and_match(self, dtype):
        m, n = DISPATCH_M, DISPATCH_N

        def offset_by_one(shape):
            numel = 1
            for size in shape:
                numel *= size
            storage = make_tensor((numel + 1,), device="cuda", dtype=dtype)
            view = storage[1:].view(shape)
            self.assertNotEqual(view.data_ptr() % 16, 0)
            return view

        grad_out = offset_by_one((m, n))
        x = offset_by_one((m, n))
        weight = offset_by_one((n,))
        with pn.flydsl.disabled():
            _, rstd = torch.ops.aten._fused_rms_norm(x, [n], weight, EPS)

        got = self._op(grad_out, x, rstd, weight)

        self.assertEqual(self._compiles(), 1)
        self._assert_grads(got, grad_out, x, rstd, weight)

    def test_nondefault_stream_reuses_specialization(self):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import rmsnorm_bwd

        n = DISPATCH_N
        grad_out, x, rstd, weight = self._make_dispatch_inputs()
        new_grad_out = make_tensor(x.shape, device="cuda", dtype=x.dtype)
        ref = self._aten(new_grad_out, x, rstd, weight)

        rmsnorm_bwd(grad_out, x, [n], rstd, weight)  # compile on the default stream
        torch.cuda.synchronize()

        # grad_out is overwritten on the side stream, behind a sleep. A launch
        # of either kernel on another stream would run first: the first one
        # would read the old grad_out, the second an unwritten workspace.
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLEEP_CYCLES)
            grad_out.copy_(new_grad_out)
            got = rmsnorm_bwd(grad_out, x, [n], rstd, weight)
            done = torch.cuda.Event()
            done.record(stream)
        done.synchronize()

        self._assert_close(got[0], ref[0])
        self._assert_close(got[1], ref[1])
        self.assertEqual(self._compiles(), 1)

    @parametrize("warm", (False, True))
    def test_cuda_graph_capture_dispatches_and_replays(self, warm):
        # A cold capture compiles inside it; a warm one reuses the
        # specialization. Both allocate the workspace during capture.
        grad_out, x, rstd, weight = self._make_dispatch_inputs()
        if warm:
            self._op(grad_out, x, rstd, weight)
        self.assertEqual(self._compiles(), int(warm))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = self._op(grad_out, x, rstd, weight)

        grad_out.neg_()
        ref = self._aten(grad_out, x, rstd, weight)
        got[0].zero_()
        got[1].zero_()
        graph.replay()
        torch.cuda.synchronize()

        self._assert_close(got[0], ref[0])
        self._assert_close(got[1], ref[1])
        self.assertEqual(self._compiles(), 1)

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_launch_on_a_device_that_is_not_current(self):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import (
            rmsnorm_bwd,
            rmsnorm_bwd_cache_info,
        )

        n = DISPATCH_N
        self.assertEqual(torch.cuda.current_device(), 0)
        for index in (0, 1):
            device = torch.device("cuda", index)
            grad_out, x, rstd, weight = self._make_inputs(
                (DISPATCH_M, n), DISPATCH_DTYPE, device
            )

            got = rmsnorm_bwd(grad_out, x, [n], rstd, weight)

            self.assertEqual(got[0].device, device)
            self.assertEqual(got[1].device, device)
            self._assert_grads(got, grad_out, x, rstd, weight)
            self.assertEqual(torch.cuda.current_device(), 0)

        # Each device compiles its own specialization.
        info = rmsnorm_bwd_cache_info()["bwd"]
        self.assertEqual(info.misses, 2)
        self.assertEqual(info.currsize, 2)

    @largeTensorTest("12GB", device="cuda")  # three 2.6 GiB buffers and ATen's
    def test_large_span_matches_aten(self):
        # Nothing else here clears 2 GiB, so if a kernel indexed in signed
        # 32-bit bytes, rows past the crossover would read out of bounds unseen.
        m, n = 40000, 16384
        grad_out, x, rstd, weight = self._make_inputs((m, n), torch.float32)
        crossover = ((1 << 31) - 1) // (n * x.element_size())
        self.assertLess(crossover, m)

        got_dx, got_dw = self._op(grad_out, x, rstd, weight)
        self.assertEqual(self._compiles(), 1)

        # dx is row-independent, so rows around the crossover are enough;
        # dweight sums every row.
        rows = torch.tensor(
            [0, crossover - 1, crossover, crossover + 1, m - 1], device=x.device
        )
        ref_dx, _ = _reference(grad_out[rows], x[rows], weight)
        self._assert_close(got_dx[rows], ref_dx)
        del got_dx
        _, ref_dw = self._aten(grad_out, x, rstd, weight)
        self._assert_close(got_dw, ref_dw)

    def test_user_disable_falls_back_and_restores(self):
        grad_out, x, rstd, weight = self._make_dispatch_inputs()

        with pn.flydsl.disabled():
            self._op(grad_out, x, rstd, weight)
            self.assertEqual(self._compiles(), 0)

        self._op(grad_out, x, rstd, weight)
        self.assertEqual(self._compiles(), 1)

    def test_multi_dim_normalized_shape_raises(self):
        from torch._native.ops.norm.flydsl_rmsnorm_bwd import rmsnorm_bwd

        grad_out, x, rstd, weight = self._make_inputs((8, 128), torch.float16)
        with self.assertRaisesRegex(ValueError, "one normalized dimension"):
            rmsnorm_bwd(grad_out, x.view(8, 8, 16), [8, 16], rstd, weight)


instantiate_parametrized_tests(TestFlyDSLRMSNormBackwardHelpers)
instantiate_parametrized_tests(TestFlyDSLRMSNormBackward)


if __name__ == "__main__":
    run_tests()
