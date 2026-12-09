# Owner(s): ["module: dsl-native-ops"]
#
# MXFP6 (float6_e2m3fn_x4) aten::_scaled_mm_v2 calls run through a CuTeDSL
# override, the vendored QuACK block-scaled GEMM on SM100.

import math
import threading
import unittest
from unittest.mock import MagicMock

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_cuda import IS_SM10X, TEST_CUDA
from torch.testing._internal.common_quantized import (
    _float6_e2m3fn_x4_to_float32,
    to_blocked,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)


def _override_registered() -> bool:
    from torch._native.registry import get_dsl_operations

    return "_scaled_mm_v2.out" in get_dsl_operations("cutedsl")


def _quantize(value):
    """bf16 [R, K] -> (float6_e2m3fn_x4 [R, K/4], swizzled e8m0 scales, fp64 values)."""
    from torch._vendor.quack.blockscaled.quantize import to_mxfp6_e2m3_packed

    packed, scale = to_mxfp6_e2m3_packed(value, 32)
    data = packed.view(torch.float6_e2m3fn_x4)
    dequantized = _float6_e2m3fn_x4_to_float32(data).double()
    dequantized *= scale.double().repeat_interleave(32, dim=-1)
    return data, to_blocked(scale).flatten(), dequantized


def _operands(m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
    data_a, scale_a, ref_a = _quantize(a)
    data_b, scale_b, ref_b = _quantize(b)
    return data_a, data_b.t(), scale_a, scale_b, ref_a @ ref_b.t()


def _scaled_mm(a, b, scale_a, scale_b, **kwargs):
    kwargs.setdefault("swizzle_a", F.SwizzleType.SWIZZLE_32_4_4)
    kwargs.setdefault("swizzle_b", F.SwizzleType.SWIZZLE_32_4_4)
    return F.scaled_mm(
        a,
        b,
        scale_a,
        F.ScalingType.BlockWise1x32,
        scale_b,
        F.ScalingType.BlockWise1x32,
        **kwargs,
    )


def _scaled_mm_v2_args(a, b, scale_a, scale_b, out_dtype, *, swizzle_b=None):
    block = [F.ScalingType.BlockWise1x32.value]
    swizzle = [F.SwizzleType.SWIZZLE_32_4_4.value]
    swizzle_b = swizzle if swizzle_b is None else [swizzle_b.value]
    return (
        a,
        b,
        [scale_a],
        block,
        swizzle,
        [scale_b],
        block,
        swizzle_b,
        None,
        out_dtype,
    )


@unittest.skipUnless(TEST_CUDA and IS_SM10X, "requires an SM100-family GPU")
@unittest.skipUnless(
    TEST_CUDA and _override_registered(), "CuTeDSL override not registered"
)
class TestScaledMmMXFP6CuTeDSL(TestCase):
    hw_classification = HardwareClassification.CUDA

    def assertMatches(self, out, reference, out_dtype=torch.bfloat16):
        self.assertEqual(out.dtype, out_dtype)
        tolerance = 1e-2 if out_dtype is torch.bfloat16 else 1e-4
        self.assertEqual(
            out.double(), reference, atol=tolerance * reference.abs().max(), rtol=0
        )

    # Shapes cover each branch of the config choice, M off the 128-row tile, and
    # an N whose bf16 rows are not 16-byte aligned.
    @parametrize(
        "m,n,k",
        [
            (16, 512, 256),
            (16, 13056, 256),
            (64, 13056, 256),
            (16, 26112, 128),
            (200, 520, 512),
            (640, 512, 1024),
            (16, 33, 128),
        ],
    )
    def test_matches_dequantized_reference(self, m, n, k):
        a, b, scale_a, scale_b, reference = _operands(m, n, k)
        self.assertMatches(_scaled_mm(a, b, scale_a, scale_b), reference)

    @parametrize("out_dtype", (torch.bfloat16, torch.float32))
    def test_out_dtype_and_out(self, out_dtype):
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        out = _scaled_mm(a, b, scale_a, scale_b, output_dtype=out_dtype)
        self.assertMatches(out, reference, out_dtype)
        args = _scaled_mm_v2_args(a, b, scale_a, scale_b, out_dtype)
        buffer = torch.empty(0, dtype=out_dtype, device="cuda")
        torch.ops.aten._scaled_mm_v2.out(*args, out=buffer)
        self.assertEqual(buffer, out, atol=0, rtol=0)
        strided = torch.empty(128, 512, dtype=out_dtype, device="cuda")[:, ::2]
        torch.ops.aten._scaled_mm_v2.out(*args, out=strided)
        self.assertEqual(strided, out, atol=0, rtol=0)

    def test_unaligned_out_and_scales(self):
        # Contiguous views that start off a 16-byte boundary.
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        scale_b = torch.empty(scale_b.numel() + 1, dtype=scale_b.dtype, device="cuda")[
            1:
        ].copy_(scale_b)
        out = torch.empty(128 * 256 + 1, dtype=torch.bfloat16, device="cuda")[1:]
        out = out.view(128, 256)
        args = _scaled_mm_v2_args(a, b, scale_a, scale_b, torch.bfloat16)
        torch.ops.aten._scaled_mm_v2.out(*args, out=out)
        self.assertMatches(out, reference)

    def test_out_resizes_and_checks_its_device(self):
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        args = _scaled_mm_v2_args(a, b, scale_a, scale_b, torch.bfloat16)
        out = torch.empty(7, dtype=torch.bfloat16, device="cuda")
        torch.ops.aten._scaled_mm_v2.out(*args, out=out)
        self.assertMatches(out, reference)
        with self.assertRaisesRegex(ValueError, "expected out"):
            torch.ops.aten._scaled_mm_v2.out(*args, out=out.cpu())

    def test_empty_and_zero_k(self):
        a, b, scale_a, scale_b, _ = _operands(128, 256, 512)
        self.assertEqual(_scaled_mm(a[:0], b, scale_a[:0], scale_b).shape, (0, 256))
        zero_k = _scaled_mm(a[:, :0], b[:0], scale_a[:0], scale_b[:0])
        self.assertEqual(
            zero_k, torch.zeros(128, 256, device="cuda", dtype=torch.bfloat16)
        )

    def test_out_with_unaligned_row_stride(self):
        # With M == 1 a row stride of 9 is still contiguous.
        a, b, scale_a, scale_b, reference = _operands(1, 8, 512)
        out = torch.empty_strided((1, 8), (9, 1), dtype=torch.bfloat16, device="cuda")
        args = _scaled_mm_v2_args(a, b, scale_a, scale_b, torch.bfloat16)
        torch.ops.aten._scaled_mm_v2.out(*args, out=out)
        self.assertMatches(out, reference)

    def test_other_dtypes_stay_out_of_python(self):
        # The override declares its dtype, so fp8 calls never reach its cond.
        from torch._native import registry

        key = ("aten", "_scaled_mm_v2", "CUDA")
        node = registry._graphs[key][0]
        original = node.cond_fn
        node.cond_fn = MagicMock(wraps=original)
        try:
            registry._register_overrides_from_graph(*key, registry._graphs[key])
            a = torch.randn(128, 512, device="cuda").to(torch.float8_e4m3fn)
            b = torch.randn(256, 512, device="cuda").to(torch.float8_e4m3fn).t()
            one = torch.ones((), device="cuda")
            recipe = [F.ScalingType.TensorWise.value]
            swizzle = [F.SwizzleType.NO_SWIZZLE.value]
            torch.ops.aten._scaled_mm_v2(
                a,
                b,
                [one],
                recipe,
                swizzle,
                [one],
                recipe,
                swizzle,
                None,
                torch.bfloat16,
            )
            node.cond_fn.assert_not_called()
            mxfp6 = _scaled_mm_v2_args(*_operands(128, 256, 512)[:4], torch.bfloat16)
            torch.ops.aten._scaled_mm_v2(*mxfp6)
            node.cond_fn.assert_called_once()
        finally:
            node.cond_fn = original
            registry._register_overrides_from_graph(*key, registry._graphs[key])

    def test_override_validates_its_inputs(self):
        # The override replaces the C++ kernel that runs _scaled_mm_v2's meta,
        # so it checks its inputs itself.
        a, b, scale_a, scale_b, _ = _operands(128, 256, 512)

        def op(a, b, scale_a, scale_b, out_dtype=torch.bfloat16, **kwargs):
            args = _scaled_mm_v2_args(a, b, scale_a, scale_b, out_dtype, **kwargs)
            return torch.ops.aten._scaled_mm_v2(*args)

        def op_out(a, b, scale_a, scale_b, *, out):
            args = _scaled_mm_v2_args(a, b, scale_a, scale_b, torch.bfloat16)
            return torch.ops.aten._scaled_mm_v2.out(*args, out=out)

        with self.assertRaisesRegex(ValueError, "SWIZZLE_32_4_4"):
            op(a, b, scale_a, scale_b, swizzle_b=F.SwizzleType.NO_SWIZZLE)
        with self.assertRaisesRegex(ValueError, "contraction_dim"):
            torch.ops.aten._scaled_mm_v2(
                *_scaled_mm_v2_args(a, b, scale_a, scale_b, torch.bfloat16), [0, 1]
            )
        cases = {
            "got torch.float8_e8m0fnu on cpu": (a, b, scale_a.cpu(), scale_b),
            "multiple of 128": (a[:, :16], b[:16], scale_a, scale_b),
            "float6_e2m3fn_x4": (a.view(torch.uint8), b, scale_a, scale_b),
            "elements": (a, b, scale_a[:-1], scale_b),
        }
        for message, args in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                op(*args)
        with self.assertRaisesRegex(ValueError, "out_dtype"):
            op(a, b, scale_a, scale_b, torch.int32)
        # Scales are checked before ``out`` is touched, also for empty products.
        strided = torch.empty(2 * scale_b.numel(), dtype=scale_b.dtype, device="cuda")
        strided = strided[::2].copy_(scale_b)
        bad_scales = {
            "elements": (scale_b[:-1], scale_b),
            "contiguous scale_b, got strides": (strided, None),
            "got torch.float8_e8m0fnu on cpu": (scale_b.cpu(), scale_b[:0].cpu()),
            "got torch.float32 on cuda": (scale_b.float(), scale_b[:0].float()),
            "got torch.uint8 on cuda": (
                scale_b.view(torch.uint8),
                scale_b[:0].view(torch.uint8),
            ),
        }
        for message, (bad, bad_for_zero_k) in bad_scales.items():
            with self.subTest(message):
                out = torch.empty(0, dtype=torch.bfloat16, device="cuda")
                with self.assertRaisesRegex(ValueError, message):
                    op_out(a, b, scale_a, bad, out=out)
                self.assertEqual(out.shape, (0,))
                if bad_for_zero_k is not None:
                    with self.assertRaisesRegex(ValueError, message):
                        op(a[:, :0], b[:0], scale_a[:0], bad_for_zero_k)
        # Freshly allocated K=0 operands have degenerate strides.
        empty_a = torch.empty(128, 0, dtype=a.dtype, device="cuda")
        empty_b = torch.empty(0, 256, dtype=a.dtype, device="cuda").t().contiguous().t()
        none = torch.empty(0, dtype=scale_a.dtype, device="cuda")
        self.assertEqual(
            op(empty_a, empty_b, none, none),
            torch.zeros(128, 256, device="cuda", dtype=torch.bfloat16),
        )

    def test_single_row_operands(self):
        # A single row's stride is arbitrary, e.g. (1, 1) from torch.empty(K/4, 1).
        a, b, scale_a, scale_b, reference = _operands(128, 1, 512)
        b = torch.empty(b.shape, dtype=b.dtype, device="cuda").copy_(b)
        self.assertEqual(b.stride(), (1, 1))
        self.assertMatches(_scaled_mm(a, b, scale_a, scale_b), reference)

    def test_compile_dynamic(self):
        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(_scaled_mm, backend=counter, dynamic=True)
        # 200 and 384 also change the padded scale size. K/4 = 160 stays apart
        # from M and N so duck sizing does not tie them.
        for m in (128, 200, 384):
            a, b, scale_a, scale_b, reference = _operands(m, 256, 640)
            self.assertMatches(compiled(a, b, scale_a, scale_b), reference)
        self.assertEqual(counter.frame_count, 1)

    def test_contraction_dim(self):
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        for contraction_dim in ((1, 0), (-1, -2)):
            out = _scaled_mm(a, b, scale_a, scale_b, contraction_dim=contraction_dim)
            self.assertMatches(out, reference)

    def test_compile(self):
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)

        def fn(a, b, scale_a, scale_b):
            out = _scaled_mm(a, b, scale_a, scale_b)
            # Branch on the dtype so a wrong traced dtype changes the result.
            return out * 2 if out.dtype is torch.bfloat16 else out

        compiled = torch.compile(fn, fullgraph=True)
        self.assertMatches(compiled(a, b, scale_a, scale_b), reference * 2)

    def test_fake_out(self):
        a, b, scale_a, scale_b, _ = _operands(128, 256, 512)
        with FakeTensorMode() as mode:
            args = _scaled_mm_v2_args(
                *map(mode.from_tensor, (a, b, scale_a, scale_b)), torch.bfloat16
            )
            out = torch.empty(0, dtype=torch.bfloat16, device="cuda")
            torch.ops.aten._scaled_mm_v2.out(*args, out=out)
            self.assertEqual(out.shape, (128, 256))

    @unittest.skipUnless(torch.cuda.device_count() > 1, "requires two GPUs")
    def test_direct_op_on_another_device(self):
        # The override replaces the generated kernel's device guard.
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        args = [t.to("cuda:1") for t in (a, b, scale_a, scale_b)]
        # A side stream makes a launch on the wrong device or stream race visibly.
        # Entering the stream also switches devices, so switch back to 0 after.
        stream = torch.cuda.Stream(device=1)
        with torch.cuda.stream(stream), torch.cuda.device(0):
            self.assertEqual(torch.cuda.current_device(), 0)
            out = torch.ops.aten._scaled_mm_v2(
                *_scaled_mm_v2_args(*args, torch.bfloat16)
            )
        stream.synchronize()
        self.assertEqual(out.device, torch.device("cuda:1"))
        self.assertMatches(out.cpu().cuda(), reference)

    def test_warm_launch_skips_compile_lock(self):
        from torch._native.cutedsl.compile_lock import CUTEDSL_COMPILE_LOCK

        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        _scaled_mm(a, b, scale_a, scale_b)
        results = []
        # Another thread compiling holds the lock; a compiled shape does not wait.
        with CUTEDSL_COMPILE_LOCK:
            thread = threading.Thread(
                target=lambda: results.append(_scaled_mm(a, b, scale_a, scale_b))
            )
            thread.start()
            thread.join(timeout=60)
            finished_under_lock = not thread.is_alive()
        thread.join()
        self.assertTrue(finished_under_lock)
        self.assertEqual(len(results), 1)
        self.assertMatches(results[0], reference)

    def test_scaled_addmm_raises(self):
        a, b, scale_a, scale_b, _ = _operands(128, 256, 512)
        block = [F.ScalingType.BlockWise1x32.value]
        swizzle = [F.SwizzleType.SWIZZLE_32_4_4.value]
        acc = torch.zeros(128, 256, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(NotImplementedError, "does not support MXFP6"):
            torch._scaled_addmm(
                acc, a, b, [scale_a], block, swizzle, [scale_b], block, swizzle
            )

    def test_bias_raises(self):
        a, b, scale_a, scale_b, _ = _operands(128, 256, 512)
        bias = torch.zeros(256, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(NotImplementedError, "bias"):
            _scaled_mm(a, b, scale_a, scale_b, bias=bias)

    def test_disabled_override_reports_it(self):
        a, b, scale_a, scale_b, reference = _operands(128, 256, 512)
        # The override is the only MXFP6 kernel, so the DSL filter keeps it.
        with torch.backends.python_native.cutedsl.disabled():
            self.assertMatches(_scaled_mm(a, b, scale_a, scale_b), reference)
        with (
            torch.backends.python_native.cutedsl.disabled(),
            torch._native._unconditional_masked(),
            self.assertRaisesRegex(NotImplementedError, "CuTeDSL override"),
        ):
            _scaled_mm(a, b, scale_a, scale_b)


def _zero_operands():
    """CPU [128, K/4] x [K/4, 256] MXFP6 operands and scales with K = 512."""
    a = torch.zeros(128, 384, dtype=torch.uint8).view(torch.float6_e2m3fn_x4)
    b = torch.zeros(256, 384, dtype=torch.uint8).view(torch.float6_e2m3fn_x4).t()
    scale_a = torch.zeros(128 * 16, dtype=torch.float8_e8m0fnu)
    scale_b = torch.zeros(256 * 16, dtype=torch.float8_e8m0fnu)
    return a, b, scale_a, scale_b


class TestScaledMmMXFP6CPU(TestCase):
    hw_classification = HardwareClassification.CPU

    @skipIfTorchDynamo("the CPU kernel raises while the compiled graph runs")
    def test_cpu_raises(self):
        with self.assertRaisesRegex(NotImplementedError, "NVIDIA CUDA device"):
            _scaled_mm(*_zero_operands())


class TestScaledMmMXFP6Generic(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_invalid_calls_raise(self):
        # _scaled_mm_v2's meta rejects these before any kernel runs.
        a, b, scale_a, scale_b = _zero_operands()
        fp8 = torch.zeros(256, 128, dtype=torch.float8_e4m3fn).t()
        cases = {
            "contiguous along K": (a, b.contiguous(), scale_a, scale_b, {}),
            "SWIZZLE_32_4_4": (
                a,
                b,
                scale_a,
                scale_b,
                {"swizzle_b": F.SwizzleType.NO_SWIZZLE},
            ),
            "both operands to be Float6_e2m3fn_x4": (a, fp8, scale_a, scale_b, {}),
            "multiple of 128": (a[:, :16], b[:16], scale_a, scale_b, {}),
            "scale_b to have": (a, b, scale_a, scale_b[:-1], {}),
            "out_dtype": (a, b, scale_a, scale_b, {"output_dtype": None}),
        }
        for message, (*args, kwargs) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                _scaled_mm(*args, **kwargs)

    def test_meta_rejects_bias(self):
        # The Python meta, which tracing uses, rejects bias like the CUDA kernel.
        args = [t.to("meta") for t in _zero_operands()]
        bias = torch.zeros(256, dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(NotImplementedError, "bias"):
            _scaled_mm(*args, bias=bias)


instantiate_parametrized_tests(TestScaledMmMXFP6CuTeDSL)


if __name__ == "__main__":
    run_tests()
