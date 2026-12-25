# Owner(s): ["module: linear algebra"]

import contextlib
import json
import math
import os
import re
import subprocess
import sys
import unittest
import warnings
from collections.abc import Callable
from functools import partial, wraps
from itertools import product
from unittest import mock

import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity, supported_activities

from torch.quantization._quantized_conversions import (
    pack_int4_to_int8,
    quantized_weight_reorder_for_mixed_dtypes_linear_cutlass,
)

from torch.testing import make_tensor
from torch.testing._internal.common_cuda import (
    _get_torch_rocm_version,
    BF16X9_API_SUPPORTED,
    BF16X9_SUPPORTED,
    blas_library_context,
    IS_SM90,
    PLATFORM_SUPPORTS_BF16,
    PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM,
    SM90OrLater,
    SM100OrLater,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyCUDA,
    preserves_device_selection,
    onlyOn,
    skipCUDAIfNotRocm,
    skipXPU,
    tol as xtol,
    toleranceOverride,
)

from torch.testing._internal.common_utils import (
    _restore_fp32_precision,
    _snapshot_fp32_precision,
    IS_JETSON,
    IS_WINDOWS,
    MI200_ARCH,
    MI300_ARCH,
    MI350_ARCH,
    NAVI3_5_ARCH,
    NAVI3_ARCH,
    NAVI_ARCH,
    getRocmVersion,
    isRocmArchAnyOf,
    parametrize,
    random_matrix_with_scaled_reduction_dim,
    run_tests,
    runOnRocmArch,
    serialTest,
    skipIfRocm,
    skipIfRocmArch,
    subtest,
    TEST_CUDA,
    TEST_WITH_ROCM,
    TestCase,
    TemporaryFileName,
    decorateIf,
    xfailIfNoAcceleratorTriton,
)

from torch.testing._internal.inductor_utils import IS_BIG_GPU

from torch._inductor.kernel.mm_grouped import has_grouped_mm_triton_support
from torch._inductor.test_case import TestCase as InductorTestCase
from torch._inductor.utils import run_and_get_code
from torch.testing import FileCheck

_IS_SM8X = False
if TEST_CUDA:
    _IS_SM8X = torch.cuda.get_device_capability(0)[0] == 8

# Protects against includes accidentally setting the default dtype
if torch.get_default_dtype() is not torch.float32:
    raise AssertionError("default dtype should be float32")

def xfailIfSM100OrLaterNonRTXAndCondition(condition_fn):
    """
    Conditionally xfail tests on SM100+ datacenter SKUs based on a condition function.
    The condition function receives the test parameters dict and returns True to xfail.
    """
    computeCapabilityCheck = SM100OrLater and torch.cuda.get_device_capability()[0] != 12
    return decorateIf(
        unittest.expectedFailure,
        lambda params: computeCapabilityCheck and condition_fn(params)
    )


@contextlib.contextmanager
def rocm_group_gemm_ck_env(value, var="ROCM_ALLOW_GROUP_GEMM_CK"):
    old = os.environ.get(var, None)
    try:
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value
        yield
    finally:
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old


@contextlib.contextmanager
def prefer_cublaslt_grouped_gemm():
    old = torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm
    try:
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = True
        yield
    finally:
        torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = old


@contextlib.contextmanager
def cublas_reduction_flags(fp16=None, bf16=None, fp16_accumulation=None):
    matmul = torch.backends.cuda.matmul
    # Save (allow_reduced_precision, allow_splitk) so a (False, False) setting is undone completely
    old_fp16 = (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction_split_k)
    old_bf16 = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
    old_fp16_accumulation = matmul.allow_fp16_accumulation
    try:
        if fp16 is not None:
            matmul.allow_fp16_reduced_precision_reduction = fp16
        if bf16 is not None:
            matmul.allow_bf16_reduced_precision_reduction = bf16
        if fp16_accumulation is not None:
            matmul.allow_fp16_accumulation = fp16_accumulation
        yield
    finally:
        matmul.allow_fp16_reduced_precision_reduction = old_fp16
        matmul.allow_bf16_reduced_precision_reduction = old_bf16
        matmul.allow_fp16_accumulation = old_fp16_accumulation


@contextlib.contextmanager
def sm_carveout(value: int | None):
    torch._C._set_sm_carveout_experimental(value)
    try:
        yield
    finally:
        torch._C._set_sm_carveout_experimental(None)


def _isolated_gfx942_tf32_rounding(value: bool | None):
    def decorator(test_fn):
        @wraps(test_fn)
        def wrapper(self, *args, **kwargs):
            child = "PYTORCH_GFX942_TF32_ROUNDING_TEST_CHILD"
            if os.environ.get(child) == "1":
                return test_fn(self, *args, **kwargs)

            env = {**os.environ, child: "1"}
            flag = "TORCH_GFX942_ENABLE_RN"
            if value is None:
                env.pop(flag, None)
            else:
                env[flag] = "1" if value else "0"
            test_id = f"{type(self).__name__}.{self._testMethodName}"
            proc = subprocess.run(
                [sys.executable, __file__, test_id],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            self.assertEqual(
                0,
                proc.returncode,
                f"isolated subprocess for {test_id} failed\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
            )

        return wrapper

    return decorator


def _tf32_rounding_outputs(a, identity):
    size = a.shape[-1]
    bias = torch.zeros((size, size), device=a.device, dtype=a.dtype)
    batch_a = a.unsqueeze(0)
    batch_identity = identity.unsqueeze(0)
    batch_bias = bias.unsqueeze(0)
    expanded_batch_a = batch_a.expand(3, -1, -1)
    expanded_batch_identity = batch_identity.expand(3, -1, -1)
    return {
        "mm": torch.mm(a, identity),
        "addmm": torch.addmm(bias, a, identity),
        "linear": F.linear(a, identity, torch.zeros(size, device=a.device)),
        "bmm": torch.bmm(batch_a, batch_identity).squeeze(0),
        "bmm_expanded": torch.bmm(
            expanded_batch_a, expanded_batch_identity
        ),
        "baddbmm": torch.baddbmm(
            batch_bias, batch_a, batch_identity
        ).squeeze(0),
    }


def _float32_matrix_from_bits(bits, device):
    signed_bits = bits if bits < 2**31 else bits - 2**32
    return torch.tensor(
        [[signed_bits]], dtype=torch.int32, device=device
    ).view(torch.float32)


class TestMatmulCuda(InductorTestCase):
    setUpClass = classmethod(preserves_device_selection(InductorTestCase.setUpClass.__func__))

    @preserves_device_selection
    def setUp(self):
        super().setUp()
        # allow_tf32 writes both the legacy Float32MatmulPrecision enum and the
        # backend-specific fp32_precision, so snapshot and restore all of it.
        self._prev_fp32_state = _snapshot_fp32_precision()
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        _restore_fp32_precision(self._prev_fp32_state)
        super().tearDown()

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @serialTest()
    def test_bfx9_does_not_affect_non_float32_matmuls(self, device):
        for dtype in (torch.float64, torch.complex64):
            with self.subTest(dtype=dtype):
                a = torch.randn(32, 32, device=device, dtype=dtype)
                torch.backends.cuda.matmul.fp32_precision = "ieee"
                expected = torch.mm(a, a)
                torch.backends.cuda.matmul.fp32_precision = "bfx9"
                self.assertEqual(torch.mm(a, a), expected)

    @onlyCUDA
    @skipIfRocm
    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @torch._inductor.config.patch(coordinate_descent_tuning=True)
    @serialTest()
    def test_bfx9_does_not_change_float16_decomposition(self, device):
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        a = torch.randn(8, 1, device=device, dtype=torch.float16)
        b = torch.randn(1, 8, device=device, dtype=torch.float16)
        actual, code = run_and_get_code(
            torch.compile(lambda x, y: torch.mm(x, y), fullgraph=True), a, b
        )
        self.assertEqual(actual, torch.mm(a, b))
        self.assertNotIn("extern_kernels.mm(", "\n".join(code))

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @serialTest()
    def test_bfx9_gemm_backed_convolution(self, device):
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        torch.manual_seed(1234)
        input = torch.randn(2, 3, 16, 16, device=device)
        weight = torch.randn(5, 3, 3, 3, device=device)
        bias = torch.randn(5, device=device)
        args = (input, weight, [3, 3], bias, [1, 1], [1, 1])
        actual = torch.ops.aten._slow_conv2d_forward(*args)
        reference = torch.ops.aten._slow_conv2d_forward(
            input.double(), weight.double(), [3, 3], bias.double(), [1, 1], [1, 1]
        )
        self.assertEqual(actual, reference.float(), atol=2e-4, rtol=2e-4)

    @unittest.skipIf(BF16X9_SUPPORTED, "requires a device without BF16x9 emulation")
    @serialTest()
    def test_bfx9_platform_fallback(self, device):
        if not BF16X9_API_SUPPORTED:
            expected_error = (
                "only supported on NVIDIA CUDA"
                if TEST_WITH_ROCM
                else "CUDA 12.9 or later"
            )
            with self.assertRaisesRegex(RuntimeError, expected_error):
                torch.backends.cuda.matmul.fp32_precision = "bfx9"
            return

        torch.manual_seed(1234)
        a = torch.randn(32, 32, device=device)
        b = torch.randn(32, 32, device=device)
        bias = torch.randn(32, device=device)
        batched_a = a.unsqueeze(0).expand(2, -1, -1).contiguous()
        batched_b = b.unsqueeze(0).expand(2, -1, -1).contiguous()
        cases = (
            ("cublas", "gemm", lambda: torch.mm(a, b)),
            ("cublas", "strided_batched_gemm", lambda: torch.bmm(batched_a, batched_b)),
            ("cublaslt", "lt_matmul", lambda: torch.addmm(bias, a, b)),
        )
        for backend, api, op in cases:
            with self.subTest(api=api), blas_library_context(backend):
                torch.backends.cuda.matmul.fp32_precision = "ieee"
                expected = op()
                torch.backends.cuda.matmul.fp32_precision = "bfx9"
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    actual = op()
                    self.assertEqual(actual, expected, atol=1e-5, rtol=1e-5)
                self.assertFalse(
                    any("attempt to recover" in str(w.message) for w in caught),
                    msg=f"{api} rejected bfx9 and used PyTorch's fallback path",
                )

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @parametrize("backend", ("cublas", "cublaslt"))
    @serialTest()
    def test_bfx9_matmul_precision(self, device, backend):
        torch.manual_seed(1234)
        a = make_tensor((257, 513), device=device, dtype=torch.float32)
        b = make_tensor((513, 129), device=device, dtype=torch.float32)
        reference = torch.mm(a.double(), b.double())

        results = {}
        with blas_library_context(backend):
            for precision in ("ieee", "bfx9"):
                torch.backends.cuda.matmul.fp32_precision = precision
                results[precision] = torch.mm(a, b)

        errors = {
            precision: (result.double() - reference).abs()
            for precision, result in results.items()
        }
        self.assertTrue(torch.isfinite(results["bfx9"]).all())
        rounding_atol = (
            math.sqrt(a.shape[1])
            * torch.finfo(torch.float32).eps
            * reference.abs().mean()
        )
        self.assertLessEqual(
            errors["bfx9"].mean().item(),
            (errors["ieee"].mean() + rounding_atol).item(),
        )
        max_rounding_atol = (
            math.sqrt(a.shape[1])
            * torch.finfo(torch.float32).eps
            * reference.abs().max()
        )
        self.assertLessEqual(
            errors["bfx9"].max().item(),
            (errors["ieee"].max() + max_rounding_atol).item(),
        )

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @serialTest()
    def test_bfx9_matmul_operations(self, device):
        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        torch.manual_seed(1234)
        a = make_tensor((65, 67), device=device, dtype=torch.float32)
        b = make_tensor((67, 33), device=device, dtype=torch.float32)
        bias = make_tensor((33,), device=device, dtype=torch.float32)
        batch_a = a[:8].reshape(2, 4, 67)
        batch_b = b.unsqueeze(0).expand(2, -1, -1)
        batch_bias = make_tensor((2, 4, 33), device=device, dtype=torch.float32)
        group_a = make_tensor((2, 64, 64), device=device, dtype=torch.float32)
        group_b = make_tensor((2, 64, 64), device=device, dtype=torch.float32)

        cases = (
            (
                "addmm",
                lambda: torch.addmm(bias, a, b),
                lambda: torch.addmm(bias.double(), a.double(), b.double()),
            ),
            (
                "bmm",
                lambda: torch.bmm(batch_a, batch_b),
                lambda: torch.bmm(batch_a.double(), batch_b.double()),
            ),
            (
                "baddbmm",
                lambda: torch.baddbmm(batch_bias, batch_a, batch_b),
                lambda: torch.baddbmm(
                    batch_bias.double(), batch_a.double(), batch_b.double()
                ),
            ),
            (
                "grouped_mm",
                lambda: torch._grouped_mm(group_a, group_b),
                lambda: torch.bmm(group_a.double(), group_b.double()),
            ),
        )
        for name, op, reference_op in cases:
            with self.subTest(op=name):
                actual = op()
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(
                    actual,
                    reference_op().float(),
                    atol=1e-4,
                    rtol=1e-4,
                )

        with self.subTest(op="mm_backward"):
            a.requires_grad_()
            b.requires_grad_()
            grad_output = torch.randn(65, 33, device=device)
            grad_a, grad_b = torch.autograd.grad(torch.mm(a, b), (a, b), grad_output)
            reference_a = torch.mm(grad_output.double(), b.detach().double().t()).float()
            reference_b = torch.mm(a.detach().double().t(), grad_output.double()).float()
            self.assertEqual(grad_a, reference_a, atol=1e-4, rtol=1e-4)
            self.assertEqual(grad_b, reference_b, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @serialTest()
    def test_bfx9_compile_uses_aten_gemm(self, device):
        torch.backends.cuda.matmul.fp32_precision = "bfx9"

        def matrix(*shape):
            return torch.randn(*shape, device=device)

        a, b = matrix(64, 64), matrix(64, 64)
        batch_a, batch_b = matrix(2, 64, 64), matrix(2, 64, 64)

        def check(name, fn, args, expected_call):
            with self.subTest(op=name):
                expected = fn(*args)
                actual, code = run_and_get_code(
                    torch.compile(fn, fullgraph=True), *args
                )
                self.assertEqual(actual, expected)
                source = "\n".join(code)
                self.assertIn(expected_call, source)
                self.assertNotIn("tl.dot", source)

        cases = (
            ("mm", torch.mm, (a, b), "extern_kernels.mm("),
            (
                "addmm_beta_zero",
                lambda bias, x, y: torch.addmm(bias, x, y, beta=0, alpha=2),
                (matrix(64), a, b),
                "extern_kernels.addmm(",
            ),
            (
                "baddbmm",
                torch.baddbmm,
                (matrix(2, 64, 64), batch_a, batch_b),
                "extern_kernels.baddbmm(",
            ),
            (
                "outer_mm",
                torch.mm,
                (matrix(8, 1), matrix(1, 8)),
                "extern_kernels.mm(",
            ),
            (
                "dot_bmm",
                torch.bmm,
                (matrix(2, 1, 64), matrix(2, 64, 1)),
                "extern_kernels.bmm(",
            ),
            (
                "outer_addmm",
                torch.addmm,
                (matrix(8), matrix(8, 1), matrix(1, 8)),
                "extern_kernels.addmm(",
            ),
        )

        with torch._inductor.config.patch(
            coordinate_descent_tuning=True,
            max_autotune=True,
            max_autotune_gemm_backends="TRITON",
        ):
            for case in cases:
                check(*case)

        with torch._inductor.config.patch(max_autotune=False, max_autotune_gemm=False):
            check(
                "small_mm",
                torch.mm,
                (matrix(64, 2), matrix(2, 4)),
                "extern_kernels.mm(",
            )

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx942"])
    @serialTest()
    @_isolated_gfx942_tf32_rounding(True)
    def test_gfx942_tf32_rounding_to_nearest(self, device):
        size = 128
        input_value = 1.0 + 3.0 * 2.0**-12
        rounded_value = 1.0 + 2.0**-10
        a = torch.full((size, size), input_value, device=device).t()
        identity = torch.eye(size, device=device)

        torch.backends.cuda.matmul.allow_tf32 = True
        with blas_library_context("cublaslt"):
            rounded_outputs = _tf32_rounding_outputs(a, identity)
            os.environ["TORCH_GFX942_ENABLE_RN"] = "0"
            cached_outputs = _tf32_rounding_outputs(a, identity)

        expected_rounded = torch.full_like(a, rounded_value)
        for name, output in rounded_outputs.items():
            with self.subTest(operation=name):
                rounded_for_output = expected_rounded.expand_as(output)
                self.assertEqual(output, rounded_for_output, atol=0, rtol=0)
                self.assertEqual(
                    cached_outputs[name], rounded_for_output, atol=0, rtol=0
                )

        torch.backends.cuda.matmul.allow_tf32 = False
        self.assertEqual(torch.mm(a, identity), a, atol=0, rtol=0)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx942"])
    @serialTest()
    @_isolated_gfx942_tf32_rounding(None)
    def test_gfx942_tf32_rounding_disabled_by_default(self, device):
        size = 128
        input_value = 1.0 + 3.0 * 2.0**-12
        a = torch.full((size, size), input_value, device=device).t()
        identity = torch.eye(size, device=device)

        torch.backends.cuda.matmul.allow_tf32 = True
        with blas_library_context("cublaslt"):
            output = torch.mm(a, identity)
        self.assertEqual(output, torch.ones_like(a), atol=0, rtol=0)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx942"])
    @serialTest()
    @_isolated_gfx942_tf32_rounding(True)
    def test_gfx942_tf32_rounding_edge_cases(self, device):
        finite_cases = {
            "below_halfway": (0x3F800FFF, 0x3F800000),
            "halfway_to_even_down": (0x3F801000, 0x3F800000),
            "above_halfway": (0x3F801001, 0x3F802000),
            "halfway_to_even_up": (0x3F803000, 0x3F804000),
            "negative_above_halfway": (0xBF801001, 0xBF802000),
            "subnormal_halfway_to_zero": (0x00001000, 0x00000000),
            "finite_overflow_to_infinity": (0x7F7FF000, 0x7F800000),
            "positive_infinity": (0x7F800000, 0x7F800000),
            "negative_infinity": (0xFF800000, 0xFF800000),
        }

        torch.backends.cuda.matmul.allow_tf32 = True
        one = torch.ones((1, 1), device=device)
        with blas_library_context("cublaslt"):
            for name, (input_bits, expected_bits) in finite_cases.items():
                with self.subTest(case=name):
                    output = torch.mm(
                        _float32_matrix_from_bits(input_bits, device), one
                    )
                    output_bits = output.view(torch.int32).item() & 0xFFFFFFFF
                    self.assertEqual(output_bits, expected_bits)

            # A NaN whose payload is entirely in the discarded low 13 bits
            # must remain a NaN instead of being rounded into infinity.
            nan_output = torch.mm(
                _float32_matrix_from_bits(0x7F800001, device), one
            )
            self.assertTrue(torch.isnan(nan_output).item())

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx942"])
    @parametrize(
        "a_shape,b_shape",
        [((0, 1024), (1024, 1024)), ((1024, 1024), (1024, 0))],
    )
    @serialTest()
    @_isolated_gfx942_tf32_rounding(True)
    def test_gfx942_tf32_rounding_skips_empty_output(
        self, device, a_shape, b_shape
    ):
        a = torch.empty(a_shape, device=device)
        b = torch.empty(b_shape, device=device)
        torch.backends.cuda.matmul.allow_tf32 = True

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
        output = torch.mm(a, b)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - allocated_before

        self.assertEqual(output.shape, (a_shape[0], b_shape[1]))
        self.assertLess(peak_delta, a.nbytes + b.nbytes)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx950"])
    @serialTest()
    @_isolated_gfx942_tf32_rounding(True)
    def test_gfx942_tf32_rounding_is_noop_on_gfx950(self, device):
        size = 128
        input_value = 1.0 + 3.0 * 2.0**-12
        a = torch.full((size, size), input_value, device=device).t()
        identity = torch.eye(size, device=device)
        torch.backends.cuda.matmul.allow_tf32 = True
        with blas_library_context("cublaslt"):
            output = torch.mm(a, identity)
        self.assertEqual(output, a, atol=0, rtol=0)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @runOnRocmArch(["gfx942"])
    @serialTest()
    @_isolated_gfx942_tf32_rounding(True)
    def test_gfx942_tf32_rounding_with_fp32_precision_api(self, device):
        size = 128
        input_value = 1.0 + 3.0 * 2.0**-12
        rounded_value = 1.0 + 2.0**-10
        a = torch.full((size, size), input_value, device=device).t()
        identity = torch.eye(size, device=device)

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        with blas_library_context("cublaslt"):
            outputs = _tf32_rounding_outputs(a, identity)

        expected = torch.full_like(a, rounded_value)
        for name, output in outputs.items():
            with self.subTest(operation=name):
                self.assertEqual(output, expected.expand_as(output), atol=0, rtol=0)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @serialTest()
    @_isolated_gfx942_tf32_rounding(None)
    def test_tf32_fp32_precision_api_with_rounding_disabled(self, device):
        size = 128
        input_value = 1.0 + 3.0 * 2.0**-12
        a = torch.full((size, size), input_value, device=device).t()
        identity = torch.eye(size, device=device)

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        outputs = _tf32_rounding_outputs(a, identity)

        for name, output in outputs.items():
            with self.subTest(operation=name):
                self.assertEqual(output, a.expand_as(output), atol=1e-3, rtol=0)

    @unittest.skipIf(not SM90OrLater, "sm89 kernel isn't opted into carveout yet")
    @unittest.skipIf(torch.version.cuda is None or not IS_SM90, "cublasSetSmCountTarget requires CUDA and sm90")
    def test_legacy_cublas_honors_sm_carveout(self, device):
        if torch.version.cuda is None or not IS_SM90:
            raise unittest.SkipTest("cublasSetSmCountTarget requires CUDA and sm90")

        torch._C._set_sm_carveout_experimental(None)
        dtype = torch.float16
        sm_count = torch.cuda.get_device_properties().multi_processor_count
        carveout = max(1, sm_count // 2)
        a = torch.empty(8192, 8192, device=device, dtype=dtype)
        b = torch.empty(8192, 8192, device=device, dtype=dtype)

        def mm_grid_size(carveout_value: int | None) -> int:
            with sm_carveout(carveout_value), TemporaryFileName(mode="w+") as fname:
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    torch.mm(a, b)
                prof.export_chrome_trace(fname)
                with open(fname) as trace_file:
                    total_grid_size = 0
                    kernel_count = 0
                    for evt in json.load(trace_file)["traceEvents"]:
                        grid = evt.get("args", {}).get("grid")
                        if evt.get("cat", "") == "kernel" and grid:
                            total_grid_size += math.prod(grid)
                            kernel_count += 1

            self.assertNotEqual(0, kernel_count)
            return total_grid_size

        with blas_library_context("cublas"):
            torch.mm(a, b)
            torch.cuda.synchronize()

            no_carveout = mm_grid_size(None)
            carveout_0 = mm_grid_size(0)
            carved_out = mm_grid_size(carveout)
            no_carveout_again = mm_grid_size(None)

        self.assertEqual(no_carveout, carveout_0)
        self.assertNotEqual(no_carveout, carved_out)
        self.assertEqual(no_carveout, no_carveout_again)

    @unittest.skipIf(not SM90OrLater, "sm89 kernel isn't opted into carveout yet")
    @unittest.skipIf(torch.version.cuda is None or not IS_SM90, "cublasSetSmCountTarget requires CUDA and sm90")
    def test_sm_carveout_invalid_value_throws(self, device):
        if torch.version.cuda is None or not IS_SM90:
            raise unittest.SkipTest("cublasSetSmCountTarget requires CUDA and sm90")
        sm_count = torch.cuda.get_device_properties().multi_processor_count
        a = torch.empty(64, 64, device=device, dtype=torch.float16)
        b = torch.empty(64, 64, device=device, dtype=torch.float16)

        with blas_library_context("cublas"):
            with sm_carveout(sm_count):
                self.assertRaisesRegex(
                    RuntimeError,
                    r"SM carveout must be between 0 and \d+",
                    torch.mm,
                    a,
                    b,
                )

            with sm_carveout(sm_count + 1):
                self.assertRaisesRegex(
                    RuntimeError,
                    r"SM carveout must be between 0 and \d+",
                    torch.mm,
                    a,
                    b,
                )

            with sm_carveout(-1):
                self.assertRaisesRegex(
                    RuntimeError,
                    r"SM carveout must be between 0 and \d+",
                    torch.mm,
                    a,
                    b,
                )

    def cublas_addmm(
        self,
        size: int,
        dtype: torch.dtype,
        reduced_precision: bool = False,
        fp16_accumulate: bool = False,
        bias_shape_modifier: Callable | None = None,
    ):
        #
        # Check for catastrophic cuBLAS inaccuracy by measuring the deviation between
        # results from the CUDA invocation of torch.addmm and the CPU invocation
        # (which does not use CUDA backend).
        #
        # Get dims
        m, k, n = (size + 1, size, size + 2)
        # Disable reduced precision reductions in BFloat16 to bypass some kernels
        # which fail the threshold check
        with cublas_reduction_flags(fp16=reduced_precision, bf16=reduced_precision, fp16_accumulation=fp16_accumulate):
            # Make random tensors on CPU (seed set on common_utils.py import)
            # (Not using numpy because it does not support bfloat16)
            make_arg = partial(random_matrix_with_scaled_reduction_dim, dtype=dtype, device="cpu")

            bias_shape_modifier = (lambda shape: shape) if bias_shape_modifier is None else bias_shape_modifier
            m_input = torch.randn(bias_shape_modifier((m, n)), dtype=dtype, device="cpu")
            m_1 = make_arg(m, k, reduction_dim=-1)
            m_2 = make_arg(k, n, reduction_dim=-2)
            m_beta = torch.randn(1, dtype=dtype, device="cpu")
            # scale to abate overflows in fp16 accum
            if fp16_accumulate:
                m_1 = m_1 / 100
                m_2 = m_2 / 100
            # *(B)FLOAT16 Special Handling*
            # Backend does not tensorize float16 on CPU,
            # and bloat16 may present accuracy issues,
            # so convert to float32 for these cases
            # (but keep same for other types, e.g. float32 and int*)
            if dtype == torch.float16 or dtype == torch.bfloat16:
                m_beta = m_beta.to(dtype=torch.float32)
                m_input = m_input.to(dtype=torch.float32)
                m_1 = m_1.to(dtype=torch.float32)
                m_2 = m_2.to(dtype=torch.float32)
            # Get CPU result
            res_cpu = torch.addmm(m_input, m_1, m_2, beta=m_beta.item())
            # *(B)FLOAT16 Special Handling*``
            # Convert back to (b)float16
            if dtype == torch.float16 or dtype == torch.bfloat16:
                m_beta = m_beta.to(dtype=dtype)
                m_input = m_input.to(dtype=dtype)
                m_1 = m_1.to(dtype=dtype)
                m_2 = m_2.to(dtype=dtype)
                res_cpu = res_cpu.to(dtype=dtype)
            # Move arg tensors to CUDA
            m_beta = m_beta.to("cuda")
            m_input = m_input.to("cuda")
            m_1 = m_1.to("cuda")
            m_2 = m_2.to("cuda")
            # Get CUDA result
            res_cuda = torch.addmm(m_input, m_1, m_2, beta=m_beta.item())
            # Move to CPU for comparison
            res_cuda = res_cuda.to("cpu")
            # Compare
            self.assertEqual(res_cpu, res_cuda)

    @onlyCUDA
    @dtypes(torch.cfloat, torch.cdouble)
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_mm_with_mH_args(self, dtype, backend):
        # Testing mm with mH-transformed arguments.
        # The root cause of:
        # https://github.com/pytorch/pytorch/issues/174382
        val = 3 + 4j
        x = torch.zeros(2, 3, dtype=dtype, device="cuda")
        x.diagonal().fill_(val)

        ref_corrcoef = torch.empty(2, 2, dtype=dtype, device="cuda")
        ref_corrcoef.fill_(-0.5)
        ref_corrcoef.diagonal().fill_(1.0)

        with blas_library_context(backend):
            for a in (x, x.mH):
                norm_squared = (a @ a.mH).sum().item()
                self.assertEqual(norm_squared, 50 + 0j)

            self.assertEqual(torch.corrcoef(x), ref_corrcoef)

    @onlyCUDA
    # imported 'tol' as 'xtol' to avoid aliasing in code above
    @toleranceOverride({torch.float16: xtol(atol=1e-4, rtol=1e-4),
                        torch.bfloat16: xtol(atol=1e-4, rtol=1e-4),
                        torch.float32: xtol(atol=1e-4, rtol=1e-4)})
    @dtypes(torch.float16, torch.bfloat16, torch.float32)
    @parametrize("size", [100, 1000, 10000])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_cublas_addmm(self, size: int, dtype: torch.dtype, backend):
        with blas_library_context(backend):
            if (TEST_WITH_ROCM and backend == "cublas" and isRocmArchAnyOf(NAVI_ARCH) and
                    getRocmVersion() < (6, 4) and dtype == torch.float16 and size >= 10000):
                self.skipTest(f"failed on Navi for ROCm6.3 due to hipblas backend, dtype={dtype} and size={size}")
            self.cublas_addmm(size, dtype, False)

    @onlyCUDA
    # imported 'tol' as 'xtol' to avoid aliasing in code above
    @toleranceOverride({torch.float16: xtol(atol=2e-3, rtol=2e-3),
                        torch.bfloat16: xtol(atol=2e-3, rtol=2e-3)})
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("size", [100, 1000, 10000])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_cublas_addmm_reduced_precision(self, size: int, dtype: torch.dtype, backend):
        with blas_library_context(backend):
            self.cublas_addmm(size, dtype, True)


    @onlyCUDA
    # imported 'tol' as 'xtol' to avoid aliasing in code above
    @toleranceOverride({torch.float16: xtol(atol=1e-4, rtol=1e-4),
                        torch.bfloat16: xtol(atol=1e-4, rtol=1e-4),
                        torch.float32: xtol(atol=1e-4, rtol=1e-4)})
    @dtypes(torch.bfloat16, torch.float16, torch.float32)
    @parametrize("size", [128])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_cublas_addmm_bias_shapes(self, size: int, dtype: torch.dtype, backend):
        with blas_library_context(backend):
            # 2D bias
            self.cublas_addmm(size, dtype, bias_shape_modifier=lambda shape: shape)
            # 1D bias which is row-broadcast to 2D
            self.cublas_addmm(size, dtype, bias_shape_modifier=lambda shape: (1, shape[-1]))
            # 1D bias which row-broadcasts
            self.cublas_addmm(size, dtype, bias_shape_modifier=lambda shape: (shape[-1],))


    @onlyCUDA
    # Fails with triton 3.7 on RDNA3/RDNA3.5 with the cublaslt backend
    @decorateIf(
        skipIfRocmArch(NAVI3_ARCH + NAVI3_5_ARCH),
        lambda params: params["backend"] == "cublaslt",
    )
    @dtypes(torch.float16)
    # m == 4 chooses OUTPUT_TYPE reduction on H200
    # m == 8 chooses OUTPUT_TYPE reduction on A100
    @parametrize("small_size", [4, 8])
    @parametrize("size", [32768])
    @parametrize("backend", ["cublaslt", "cublas"])
    def test_cublas_addmm_no_reduced_precision(self, small_size: int, size: int, dtype: torch.dtype, backend):
        with blas_library_context(backend), cublas_reduction_flags(fp16=False):
            torch.backends.cuda.preferred_blas_library(backend)
            m1 = torch.full((small_size, size), 65504.0, dtype=dtype, device='cuda')
            m2 = torch.ones((size, small_size), dtype=dtype, device='cuda')
            m2[size // 2:, :] = -1.0
            b = torch.zeros((small_size,), dtype=dtype, device='cuda')
            out = torch.addmm(b, m1, m2, beta=1.0)
            self.assertEqual(out.sum().item(), 0.0)

    @onlyCUDA
    @skipCUDAIfNotRocm
    @parametrize("batched", [False, True])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_fp16_backward_preserves_subnormals_rocm(self, backend, batched):
        # Regression test for issue #182952. On ROCm, the hipBLASLt path for
        # at::Half had no equivalent of rocBLAS's fp16_alt_impl, so backward
        # fp16 GEMMs silently flushed subnormals to zero. The dispatcher now
        # routes fp16 backward GEMMs to rocBLAS on gfx90a regardless of the
        # user's preferred backend.
        dtype = torch.float16
        M = K = N = 64
        sub_val = torch.finfo(dtype).tiny / 2
        ref = M * sub_val
        with blas_library_context(backend):
            if batched:
                B = 3
                x = torch.ones(B, M, K, dtype=dtype, device="cuda")
                w = torch.nn.Parameter(
                    torch.ones(B, K, N, dtype=dtype, device="cuda")
                )
                d = torch.full((B, M, N), sub_val, dtype=dtype, device="cuda")
            else:
                x = torch.ones(M, K, dtype=dtype, device="cuda")
                w = torch.nn.Parameter(
                    torch.ones(K, N, dtype=dtype, device="cuda")
                )
                d = torch.full((M, N), sub_val, dtype=dtype, device="cuda")
            (x @ w).backward(d)
            torch.cuda.synchronize()
            grad = w.grad.flatten()[0].item()
            self.assertEqual(grad, ref)

    @onlyCUDA
    # imported 'tol' as 'xtol' to avoid aliasing in code above
    @toleranceOverride({torch.float16: xtol(atol=1e-4, rtol=1e-4),
                        torch.bfloat16: xtol(atol=1e-4, rtol=1e-4)})
    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("size", [100, 1000, 10000])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_cublas_addmm_reduced_precision_fp16_accumulate(self, size: int, dtype: torch.dtype, backend):
        with blas_library_context(backend):
            self.cublas_addmm(size, dtype, False, True)

    @onlyCUDA
    def test_cublas_and_lt_reduced_precision_fp16_accumulate(self):
        with cublas_reduction_flags(fp16_accumulation=True):
            x = torch.rand(32, 512, 512, device='cuda', dtype=torch.half)
            w = torch.rand(512, 512, device='cuda', dtype=torch.half)
            b = torch.rand(512, device='cuda', dtype=torch.half)
            out = torch.nn.functional.linear(x, w, b)
            out_cpu = torch.nn.functional.linear(x.cpu(), w.cpu(), b.cpu())
            self.assertEqual(out, out_cpu, atol=5e-3, rtol=8e-3)

            a = torch.rand(16, 128, 128, device='cuda', dtype=torch.half)
            b = torch.rand(16, 128, 128, device='cuda', dtype=torch.half)
            c = torch.rand(16, 128, 128, device='cuda', dtype=torch.half)
            out = torch.baddbmm(a, b, c)
            out_cpu = torch.baddbmm(a.cpu(), b.cpu(), c.cpu())
            self.assertEqual(out, out_cpu, atol=1e-3, rtol=5e-3)

    @onlyCUDA
    @toleranceOverride({torch.float16: xtol(atol=1e-3, rtol=3e-3)})
    @dtypes(torch.float16)
    def test_cublas_addmm_alignment(self, dtype):
        device = 'cuda'
        # perturb X, A, or B alignment
        for idx in range(3):
            for offset in range(1, 3):
                offsets = [0, 0, 0]
                offsets[idx] = offset
                x_offset, a_offset, b_offset = offsets
                A = torch.rand((5120 * 2560 + a_offset), requires_grad=True, dtype=dtype, device=device)
                A = A[a_offset:].reshape(5120, 2560)
                X = torch.rand((26 * 2560 + x_offset), requires_grad=True, dtype=dtype, device=device)
                X = X[x_offset:].reshape(26, 1, 2560)
                B = torch.rand((5120 + b_offset), requires_grad=True, dtype=dtype, device=device)
                B = B[b_offset:].reshape(5120)
                out = torch.nn.functional.linear(X, A, B)
                self.assertEqual(out, torch.matmul(X, A.transpose(1, 0)) + B)

    @onlyCUDA
    @unittest.skipIf(IS_JETSON, "Too large for Jetson")
    @toleranceOverride({torch.float32: xtol(atol=1e-5, rtol=1.1e-5)})
    @dtypes(torch.float32, torch.float16, torch.bfloat16)
    @parametrize(
        "batch_size, N, M, P",
        [(2, 100, 100, 100),
         (2, 1000, 1000, 1000),
         (1, 10000, 1000, 10000),
         (1, 10000, 10000, 10000)],
        name_fn=lambda batch_size, N, M, P: f"{batch_size}_{N}_{M}_{P}",
    )
    def test_cublas_baddbmm_large_input(self, device, batch_size, N, M, P, dtype):
        cpu_dtype = dtype
        if dtype == torch.float16 or dtype == torch.bfloat16:
            cpu_dtype = torch.float32

        M1 = torch.rand((N, M), device=device, dtype=dtype)
        M2 = torch.rand((M, P), device=device, dtype=dtype)
        A = torch.rand((N, P), device=device, dtype=dtype)

        def _convert_to_cpu(t):
            return t.to(device='cpu', dtype=cpu_dtype)
        M1_cpu, M2_cpu, A_cpu = map(_convert_to_cpu, [M1, M2, A])

        # linear
        out1_cpu = torch.nn.functional.linear(M1_cpu, M2_cpu.t(), A_cpu).to(dtype=dtype)
        out1_gpu = torch.nn.functional.linear(M1, M2.t(), A).cpu()
        self.assertEqual(out1_cpu, out1_gpu)
        # test multiply the identity matrix
        if N == M and M == P:
            M2_eye = torch.eye(N, device=device, dtype=dtype)
            out1_eye_gpu = torch.nn.functional.linear(M1, M2_eye.t(), torch.zeros_like(A))
            if TEST_WITH_ROCM and isRocmArchAnyOf(MI200_ARCH) and dtype == torch.float16:
                self.assertEqual(M1_cpu.to(dtype=dtype), out1_eye_gpu.cpu(), atol=1e-4, rtol=0.001)
            else:
                self.assertEqual(M1_cpu.to(dtype=dtype), out1_eye_gpu.cpu())

        # baddbmm
        def _expand_to_batch(t: torch.Tensor):
            return t.expand((batch_size, ) + t.size())
        alpha, beta = 1.0, 1.0
        M1, M2, A, M1_cpu, M2_cpu, A_cpu = map(_expand_to_batch, [M1, M2, A, M1_cpu, M2_cpu, A_cpu])

        out2_cpu = torch.baddbmm(A_cpu, M1_cpu, M2_cpu, beta=beta, alpha=alpha).to(dtype=dtype)
        out2_gpu = torch.baddbmm(A, M1, M2, beta=beta, alpha=alpha).cpu()
        self.assertEqual(out2_cpu, out2_gpu)
        # test multiply the identity matrix
        if N == M and M == P:
            M2_eye = torch.eye(N, device=device, dtype=dtype).expand(batch_size, N, N)
            out2_eye_gpu = torch.baddbmm(torch.zeros_like(A), M1, M2_eye, beta=beta, alpha=alpha)
            if TEST_WITH_ROCM and isRocmArchAnyOf(MI200_ARCH) and dtype == torch.float16:
                self.assertEqual(M1_cpu.to(dtype=dtype), out2_eye_gpu.cpu(), atol=1e-4, rtol=0.001)
            else:
                self.assertEqual(M1_cpu.to(dtype=dtype), out2_eye_gpu.cpu())

        # cross comparison
        self.assertEqual(out1_gpu, out2_gpu[0])

    @onlyCUDA
    @skipCUDAIfNotRocm
    def test_hipblaslt_heuristic_cache_keys(self, device):
        # These configurations share M, N, and K but must not share a cached
        # heuristic result. hipblasLtMatmul() does not reject an algorithm that
        # does not fit the problem, so a key collision shows up as a wrong
        # result. Each runs twice so the second call reuses the cached entry.
        self._skip_unless_hipblaslt()
        m, n, k, batch = 64, 96, 128, 3

        def make(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, device=device, dtype=dtype)

        def check(fn, *args):
            with blas_library_context("cublas"):
                expected = fn(*(t.float() for t in args))
            with blas_library_context("cublaslt"):
                for _ in range(2):
                    self.assertEqual(fn(*args).float(), expected, atol=0.1, rtol=0.02)

        a, b, bias, w = make(m, k), make(k, n), make(n), make(n, k)
        a_col, b_col = a.t().contiguous().t(), b.t().contiguous().t()

        for x, y in [(a, b), (a_col, b), (a, b_col), (a_col, b_col),
                     (make(m, k + 32)[:, :k], b), (a, make(k, n + 32)[:, :n])]:
            check(torch.mm, x, y)

        check(lambda x, y, z: torch.addmm(z, x, y), a, b, bias)
        check(lambda x, y, z: torch._addmm_activation(z, x, y), a, b, bias)
        check(lambda x, y, z: torch._addmm_activation(z, x, y, use_gelu=True), a, b, bias)
        check(F.linear, a, w, bias)

        check(torch.bmm, make(batch, m, k), make(batch, k, n))
        check(torch.bmm, make(batch, m, k + 32)[:, :, :k], make(batch, k, n))
        check(torch.bmm, make(batch, k, m).transpose(1, 2), make(batch, k, n))

        af, bf = make(m, k, dtype=torch.float32), make(k, n, dtype=torch.float32)
        check(torch.mm, af, bf)
        torch.backends.cuda.matmul.allow_tf32 = True
        check(torch.mm, af, bf)
        torch.backends.cuda.matmul.allow_tf32 = False

        # A repeated call with the same inputs must return the same bits.
        with blas_library_context("cublaslt"):
            first = torch.mm(a, b)
            second = torch.mm(a, b)
        self.assertEqual(second, first, atol=0, rtol=0)

    def _skip_unless_hipblaslt(self):
        # If hipBLASLt is not supported on this device, PyTorch falls back to
        # rocBLAS and these tests would not exercise the cache.
        with blas_library_context("cublaslt"):
            backend = torch._C._get_blas_preferred_backend()
        if backend != torch._C._BlasBackend.Cublaslt:
            self.skipTest("hipBLASLt is not the effective BLAS backend on this device")

    def _count_hipblaslt_heuristic_calls(self, script, device, extra_env=None):
        # Runs script in a fresh process with the hipBLASLt log enabled. Returns
        # (label, heuristic_calls) for each "STEP <label>" marker, in order.
        # The count is taken from the log lines of hipblasLtMatmulAlgoGetHeuristic.
        env = dict(os.environ, HIPBLASLT_LOG_MASK="16")
        for var in ("TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT", "DISABLE_ADDMM_CUDA_LT",
                    "PYTORCH_TUNABLEOP_ENABLED", "HIPBLASLT_LOG_FILE"):
            env.pop(var, None)
        env.update(extra_env or {})
        proc = subprocess.run(
            [sys.executable, "-c", script.replace("__DEVICE__", repr(device))],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-4000:])
        self.assertIn("DONE", proc.stdout)
        steps = []
        for line in proc.stdout.splitlines():
            if line.startswith("STEP "):
                steps.append([line[len("STEP "):], 0])
            elif steps and "][rocblaslt_matmul_algo_get_heuristic]" in line:
                steps[-1][1] += 1
        return [(label, n) for label, n in steps]

    @onlyCUDA
    @skipCUDAIfNotRocm
    def test_hipblaslt_heuristic_cache_limit(self, device):
        # With TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT=2, the cache keeps two
        # entries per thread and evicts the least recently used one. Hits do not
        # call the heuristic. Sequence A, B, A, C, A, B, B, C, A:
        #   A miss; B miss; A hit (order is now A, B); C miss, evicts B;
        #   A hit; B miss, evicts C; B hit on the reused entry; C miss, evicts A;
        #   A miss, evicts B.
        self._skip_unless_hipblaslt()
        script = r"""
import torch

torch.cuda.set_device(__DEVICE__)
torch.backends.cuda.preferred_blas_library("cublaslt")

def r(*shape):
    return torch.randn(*shape, device=__DEVICE__, dtype=torch.bfloat16)

a, b = r(128, 128), r(128, 128)
fa = lambda: torch.mm(a, b)
fb = lambda: torch.mm(a[:64], b)
fc = lambda: torch.mm(a[:, :64], b[:64])
seq = [("A", fa), ("B", fb), ("A", fa), ("C", fc), ("A", fa), ("B", fb),
       ("B", fb), ("C", fc), ("A", fa)]
for i, (name, fn) in enumerate(seq):
    print(f"STEP {i} {name}", flush=True)
    fn()
    torch.cuda.synchronize()
print("DONE", flush=True)
"""
        steps = self._count_hipblaslt_heuristic_calls(
            script, device, extra_env={"TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT": "2"})
        self.assertEqual(
            steps,
            [("0 A", 1), ("1 B", 1), ("2 A", 0), ("3 C", 1), ("4 A", 0), ("5 B", 1),
             ("6 B", 0), ("7 C", 1), ("8 A", 1)],
        )

        # TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT=0 disables the cache, so every
        # call runs the heuristic.
        steps = self._count_hipblaslt_heuristic_calls(
            script, device, extra_env={"TORCH_HIPBLASLT_HEURISTIC_CACHE_LIMIT": "0"})
        self.assertEqual([n for _, n in steps], [1] * 9)

    @onlyCUDA
    @skipCUDAIfNotRocm
    def test_hipblaslt_heuristic_cache_key_fields(self, device):
        # hipblasLtMatmul() does not reject an algo that does not fit the
        # problem, so a key that misses a field silently reuses the wrong
        # heuristic result. Each case warms one configuration, checks that a
        # repeat hits the cache, then changes exactly one key field and expects
        # one new heuristic call. Calls are counted from HIPBLASLT_LOG_MASK in
        # a subprocess, because the log is written by the hipBLASLt library.
        # Labels name the torch-level change, not a single key field: an operand
        # change can move more than one field, because mm swaps its operands.
        self._skip_unless_hipblaslt()
        script = r"""
import torch

torch.cuda.set_device(__DEVICE__)
torch.backends.cuda.preferred_blas_library("cublaslt")

def r(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device=__DEVICE__, dtype=dtype)

def noop():
    pass

def set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = on

def set_deterministic(on):
    torch.use_deterministic_algorithms(on)

def set_carveout(on):
    torch._C._set_sm_carveout_experimental(2 if on else None)

def run(fn):
    fn()
    torch.cuda.synchronize()

a, b, bias = r(128, 128), r(128, 128), r(128)
a3, b3 = r(2, 128, 128), r(2, 128, 128)
af, bf = r(128, 128, dtype=torch.float32), r(128, 128, dtype=torch.float32)
a_pad, b_pad = r(128, 160)[:, :128], r(128, 160)[:, :128]
c_pad = torch.empty(128, 160, device="cuda", dtype=torch.bfloat16)[:, :128]
c_m_pad = torch.empty(128, 128, device="cuda", dtype=torch.bfloat16)[:, :64]
a3_big = r(2, 256, 128)
b3_big = r(2, 256, 128)
c3_pad = torch.empty(2, 256, 128, device="cuda", dtype=torch.bfloat16)[:, :128]
a3_3, b3_3 = r(3, 128, 128), r(3, 128, 128)
a16, b16 = a.half(), b.half()

# name: (base, variant, setup for variant, teardown for variant)
cases = {
    "a_transposed": (lambda: torch.mm(a, b), lambda: torch.mm(a.t(), b), noop, noop),
    "b_transposed": (lambda: torch.mm(a, b), lambda: torch.mm(a, b.t()), noop, noop),
    "a_padded_ld": (lambda: torch.mm(a, b), lambda: torch.mm(a_pad, b), noop, noop),
    "b_padded_ld": (lambda: torch.mm(a, b), lambda: torch.mm(a, b_pad), noop, noop),
    "out_padded_ld": (lambda: torch.mm(a, b), lambda: torch.mm(a, b, out=c_pad), noop, noop),
    "n": (lambda: torch.mm(a, b), lambda: torch.mm(a[:64], b), noop, noop),
    "m": (lambda: torch.mm(a, b), lambda: torch.mm(a, b[:, :64], out=c_m_pad), noop, noop),
    "k": (lambda: torch.mm(a, b), lambda: torch.mm(a[:, :64], b[:64]), noop, noop),
    "dtype_fp16": (lambda: torch.mm(a, b), lambda: torch.mm(a16, b16), noop, noop),
    "epilogue_bias_relu": (
        lambda: torch.addmm(bias, a, b),
        lambda: torch._addmm_activation(bias, a, b, use_gelu=False),
        noop, noop),
    "epilogue_bias_gelu": (
        lambda: torch.addmm(bias, a, b),
        lambda: torch._addmm_activation(bias, a, b, use_gelu=True),
        noop, noop),
    "batch_count": (lambda: torch.bmm(a3, b3), lambda: torch.bmm(a3_3, b3_3), noop, noop),
    "stride_a": (lambda: torch.bmm(a3, b3), lambda: torch.bmm(a3_big[:, :128], b3), noop, noop),
    "stride_b": (lambda: torch.bmm(a3, b3), lambda: torch.bmm(a3, b3_big[:, :128]), noop, noop),
    "stride_c": (lambda: torch.bmm(a3, b3), lambda: torch.bmm(a3, b3, out=c3_pad), noop, noop),
    "deterministic": (
        lambda: torch.mm(a, b), lambda: torch.mm(a, b),
        lambda: set_deterministic(True), lambda: set_deterministic(False)),
    "compute_type": (
        lambda: torch.mm(af, bf), lambda: torch.mm(af, bf),
        lambda: set_tf32(True), lambda: set_tf32(False)),
    "sm_carveout": (
        lambda: torch.mm(a, b), lambda: torch.mm(a, b),
        lambda: set_carveout(True), lambda: set_carveout(False)),
}

# The first call in a fresh process always misses, so this checks the log format.
print("STEP probe warm", flush=True)
run(lambda: torch.mm(a, b))

for name, (base, variant, setup, teardown) in cases.items():
    print(f"STEP {name} warm", flush=True)
    run(base)
    print(f"STEP {name} hit", flush=True)
    run(base)
    setup()
    print(f"STEP {name} variant", flush=True)
    run(variant)
    teardown()
print("DONE", flush=True)
"""
        steps = self._count_hipblaslt_heuristic_calls(script, device)
        self.assertEqual(steps[0][0], "probe warm")
        self.assertGreaterEqual(
            steps[0][1], 1, "no heuristic log lines found; the log format may have changed")

        failures = []
        for label, n in steps[1:]:
            name, phase = label.rsplit(" ", 1)
            if phase == "hit" and n != 0:
                failures.append(f"{name}: repeated base config missed the cache ({n} heuristic calls)")
            if phase == "variant" and n != 1:
                failures.append(
                    f"{name}: changed key field did not miss the cache "
                    f"({n} heuristic calls, expected 1)"
                )
        variants = [label for label, _ in steps if label.endswith(" variant")]
        self.assertEqual(len(variants), 18, f"cases ran: {variants}")
        if failures:
            self.fail("\n".join(failures))

    @onlyCUDA
    @parametrize("shape", [2**i for i in range(5, 14)])
    @dtypes(torch.float, torch.half, torch.bfloat16)
    def test_cublas_deterministic(self, device, shape, dtype):
        inp = torch.randn(shape, shape, device=device, dtype=dtype)
        first = torch.matmul(inp, inp)
        for _ in range(10):
            self.assertEqual(first, torch.matmul(inp, inp), atol=0., rtol=0.)

    @onlyCUDA
    @skipIfRocm
    @dtypes(torch.half, torch.bfloat16)
    @parametrize("batched", [False, True])
    @unittest.skipIf(not SM100OrLater, "cuBLAS integration for batch invariance is only on Blackwell")
    @unittest.skipIf(IS_WINDOWS, "Windows doesn't support preferred_blas_library, which this test needs for cuBLASLt")
    @serialTest()
    def test_cublas_batch_invariance_blackwell(self, device, dtype, batched):
        with cublas_reduction_flags(fp16=(False, False), bf16=(False, False)), blas_library_context('cublaslt'):
            N = 2048
            K = 6144
            M_max = 32
            if batched:
                B = 8
                x = torch.randn(B, M_max, K, device=device, dtype=dtype)
                w = torch.randn(B, N, K, device=device, dtype=dtype).transpose(-2, -1)
                full = x @ w
                xx = x[:, :1]
                out = xx @ w
                self.assertEqual(full[:, :1], out, atol=0.0, rtol=0.0)
            else:
                x = torch.randn(M_max, K, device=device, dtype=dtype)
                w = torch.randn(N, K, device=device, dtype=dtype).t()
                full = x @ w
                xx = x[:1]
                out = xx @ w
                self.assertEqual(full[:1], out, atol=0.0, rtol=0.0)

    # TODO(future PR): enable compile for torch.nn.functional.grouped_mm fallback path
    @onlyOn(["cuda", "xpu"])
    @xfailIfNoAcceleratorTriton
    @unittest.skipIf(TEST_CUDA and not has_grouped_mm_triton_support(), "Grouped gemm with compile supported on SM90")
    @parametrize(
        "config",
        [
            subtest(("triton", False), name="no_max_autotune"),
            subtest(("triton", True), name="triton_max_autotune"),
            subtest(("gluon", True), name="gluon_max_autotune"),
        ],
    )
    @parametrize("op", ["2d/2d", "2d/3d", "3d/2d", "3d/3d"])
    @parametrize("a_row_major", [False, True])
    @parametrize("b_row_major", [False, True])
    @parametrize("dtype_AB", [torch.bfloat16, torch.float16])
    def test_grouped_gemm_compiled(
        self, device, config, op, a_row_major, b_row_major, dtype_AB
    ):
        template, max_autotune = config

        if max_autotune and torch.device(device).type == "xpu":
            self.skipTest("XPU has no Triton grouped_mm template, only the ATEN kernel")

        if template == "gluon":
            major, minor = torch.cuda.get_device_capability()
            if not (major == 10 and minor in [0, 3]):
                self.skipTest("Supported only on CC 10.0 and 10.3")

        dtype_offset = torch.int32

        align = 16 // dtype_AB.itemsize

        f_ref = F.grouped_mm

        options = {}
        if max_autotune:
            options.update(
                {
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "triton.gluon_mode": "force" if template == "gluon" else None,
                }
            )
        f = torch.compile(
            f_ref,
            options=options,
        )

        if op == "2d/2d":
            m, n = 3, 7
            m_align = (m + align - 1) // align * align
            n_align = (n + align - 1) // align * align
            if not a_row_major and not b_row_major:
                offs = torch.tensor([0, 1, 6, 6, 7], device=device, dtype=dtype_offset)
            else:
                offs = torch.tensor([0, 8, 16, 16, 27], device=device, dtype=dtype_offset)
            ngroups = offs.shape[0]
            k = offs[-1]
            k_align = (k + align - 1) // align * align

            if a_row_major:
                A = torch.randn(m, k_align, device=device, dtype=dtype_AB)[:, :k]
            else:
                A = torch.randn(k, m_align, device=device, dtype=dtype_AB).t()[:m, :]
            if b_row_major:
                B = torch.randn(n, k_align, device=device, dtype=dtype_AB)[:, :k]
            else:
                B = torch.randn(k, n_align, device=device, dtype=dtype_AB).t()[:n, :]
        elif op == "2d/3d":
            n, k = 7, 259  # k is larger here, to validate iterating over k tiles on an op
            n_align = (n + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            if a_row_major:
                offs = torch.tensor([0, 1, 3, 3, 5], device=device, dtype=dtype_offset)
            else:
                offs = torch.tensor([0, 8, 16, 16, 19], device=device, dtype=dtype_offset)
            ngroups = offs.shape[0]
            m = offs[-1]
            m_align = (m + align - 1) // align * align

            if a_row_major:
                A = torch.randn(m, k_align, device=device, dtype=dtype_AB)[:, :k]
            else:
                A = torch.randn(k, m_align, device=device, dtype=dtype_AB).t()[:m, :]
            if b_row_major:
                B = torch.randn(ngroups, n, k_align, device=device, dtype=dtype_AB)[:, :, :k]
            else:
                B = torch.randn(ngroups, k, n_align, device=device, dtype=dtype_AB).transpose(
                    -2, -1
                )[:, :n, :]
        elif op == "3d/2d":
            m, k = 3, 13
            m_align = (m + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            offs = torch.tensor([0, 8, 16, 16, 19], device=device, dtype=dtype_offset)
            ngroups = offs.shape[0]
            n = offs[-1]
            n_align = (n + align - 1) // align * align

            if a_row_major:
                A = torch.randn(ngroups, m, k_align, device=device, dtype=dtype_AB)[:, :, :k]
            else:
                A = torch.randn(ngroups, k, m_align, device=device, dtype=dtype_AB).transpose(
                    -2, -1
                )[:, :m, :]
            if b_row_major:
                B = torch.randn(n, k_align, device=device, dtype=dtype_AB)[:, :k]
            else:
                B = torch.randn(k, n_align, device=device, dtype=dtype_AB).t()[:n, :]
        elif op == "3d/3d":
            offs = None
            ngroups = 5
            m, n, k = 3, 7, 13
            m_align = (m + align - 1) // align * align
            n_align = (n + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            if a_row_major:
                A = torch.randn(ngroups, m, k_align, device=device, dtype=dtype_AB)[:, :, :k]
            else:
                A = torch.randn(ngroups, k, m_align, device=device, dtype=dtype_AB).transpose(
                    -2, -1
                )[:, :m, :]
            if b_row_major:
                B = torch.randn(ngroups, n, k_align, device=device, dtype=dtype_AB)[:, :, :k]
            else:
                B = torch.randn(ngroups, k, n_align, device=device, dtype=dtype_AB).transpose(
                    -2, -1
                )[:, :n, :]
        else:
            raise AssertionError(f"Invalid op: {op}")

        C_ref = f_ref(A, B.transpose(-2, -1), offs=offs)
        if TEST_WITH_ROCM:
            # Inductor's ROCm extern layout for grouped_mm must match ATen,
            # which returns contiguous outputs on ROCm rather than CUDA's
            # TMA-aligned padded strides.
            contiguous_stride = torch.empty_like(C_ref).stride()
            self.assertEqual(C_ref.stride(), contiguous_stride)
        if not IS_BIG_GPU and max_autotune:
            with self.assertRaisesRegex(torch._inductor.exc.InductorError, "NoValidChoicesError"):
                C = f(A, B.transpose(-2, -1), offs=offs)
        else:
            C, code = run_and_get_code(f, A, B.transpose(-2, -1), offs=offs)
            if template == "gluon":
                FileCheck().check("gluon_tem_fused__grouped_mm").run("\n".join(code))
            self.assertEqual(C, C_ref)

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    @parametrize("template", ["triton", "gluon"])
    @parametrize("epilogue", ["relu", "scale", "dtypes", "keep_gemm"])
    def test_grouped_gemm_compiled_epilogue(self, template, epilogue):
        if template == "gluon":
            major, minor = torch.cuda.get_device_capability()
            if not (major == 10 and minor in [0, 3]):
                self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        device = "cuda"
        G, M, N, K = 4, 256, 128, 64
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(G, K, N, device=device, dtype=torch.bfloat16)
        offs = torch.tensor([32, 96, 96, 256], device=device, dtype=torch.int32)
        row = torch.rand(M, 1, device=device, dtype=torch.bfloat16)
        col = torch.rand(N, device=device, dtype=torch.bfloat16)
        scale = torch.rand((), device=device, dtype=torch.bfloat16)

        def f(a, b, offs):
            y = F.grouped_mm(a, b, offs=offs)
            if epilogue == "relu":
                return (y.relu() * 2,)
            if epilogue == "scale":
                return (y * row * col * scale + 1,)
            if epilogue == "dtypes":
                return y.half(), y.float(), (y * 2).to(torch.float8_e4m3fn)
            return y, y.relu() * 2

        num_tma_stores = {"relu": 1, "scale": 1, "dtypes": 1, "keep_gemm": 2}[epilogue]

        tma_store_variants = [False, True] if template == "gluon" else [None]
        for tma_store in tma_store_variants:
            options = {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.gluon_mode": "force" if template == "gluon" else None,
            }
            if tma_store is not None:
                options["test_configs.autotune_choice_desc_regex"] = f"USE_TMA_STORE={tma_store}"
            torch._dynamo.reset()
            out, code = run_and_get_code(torch.compile(f, options=options), A, B, offs)
            for actual, expected in zip(out, f(A, B, offs), strict=True):
                # One fp8 rounding step is up to 1/8 of the value.
                rtol = 0.125 if actual.dtype == torch.float8_e4m3fn else 2e-2
                self.assertEqual(actual.float(), expected.float(), atol=2e-2, rtol=rtol)
            FileCheck().check(f"{template}_tem_fused__grouped_mm").run(code[0])
            self.assertNotIn("_poi_", code[0])
            if tma_store:
                # 2-D A with 3-D B stores through the ragged-descriptor helper, one call per output.
                self.assertEqual(len(re.findall(r"async_store_ragged\w*\(\s*\w+_desc,", code[0])), num_tma_stores)

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    @parametrize("b_k_major", [True, False])
    @parametrize("allow_tf32", [True, False])
    def test_grouped_gemm_gluon_fp32_falls_back_to_triton(self, b_k_major, allow_tf32):
        major, minor = torch.cuda.get_device_capability()
        if not (major == 10 and minor in [0, 3]):
            self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        torch.backends.cuda.matmul.fp32_precision = "tf32" if allow_tf32 else "ieee"
        device = "cuda"
        G, M, N, K = 4, 256, 128, 64
        A = torch.randn(M, K, device=device)
        if b_k_major:
            B = torch.randn(G, N, K, device=device).transpose(-2, -1)
        else:
            B = torch.randn(G, K, N, device=device)
        offs = torch.tensor([32, 96, 96, 256], device=device, dtype=torch.int32)

        options = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.gluon_mode": "force",
        }
        out, code = run_and_get_code(torch.compile(F.grouped_mm, options=options), A, B, offs=offs)
        # The Triton template always computes fp32 as TF32, hence the tolerance.
        self.assertEqual(out, F.grouped_mm(A, B, offs=offs), atol=5e-2, rtol=2e-2)
        template = "gluon" if b_k_major and allow_tf32 else "triton"
        FileCheck().check(f"{template}_tem_fused__grouped_mm").run(code[0])

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    def test_grouped_gemm_gluon_unaligned_n_offsets(self):
        major, minor = torch.cuda.get_device_capability()
        if not (major == 10 and minor in [0, 3]):
            self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        from torch._inductor.kernel.mm_grouped import gluon_grouped_mm_template

        torch.backends.cuda.matmul.fp32_precision = "tf32"
        device = "cuda"
        G, M, N, K = 4, 128, 256, 64
        A = torch.randn(G, M, K, device=device)
        B = torch.randn(N, K, device=device).t()
        offs = torch.tensor([33, 98, 163, 256], device=device, dtype=torch.int32)

        options = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.gluon_mode": "force",
        }
        append_choice = gluon_grouped_mm_template.maybe_append_choice
        with mock.patch.object(gluon_grouped_mm_template, "maybe_append_choice", wraps=append_choice) as append:
            out, code = run_and_get_code(torch.compile(F.grouped_mm, options=options), A, B, offs=offs)
        self.assertEqual({call.kwargs["USE_TMA_STORE"] for call in append.call_args_list}, {False})
        self.assertEqual(out, F.grouped_mm(A, B, offs=offs), atol=5e-2, rtol=2e-2)
        FileCheck().check("gluon_tem_fused__grouped_mm").run(code[0])

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    def test_grouped_gemm_gluon_fp8_epilogue_n_offsets(self):
        major, minor = torch.cuda.get_device_capability()
        if not (major == 10 and minor in [0, 3]):
            self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        kw = {"device": "cuda", "dtype": torch.bfloat16}
        G, M, N, K = 4, 128, 256, 64
        A = torch.randn(G, M, K, **kw)
        B = torch.randn(N, K, **kw).t()
        # 16-byte aligned for bf16, but not for fp8.
        offs = torch.tensor([40, 104, 168, 256], device="cuda", dtype=torch.int32)

        def f(a, b, offs):
            y = F.grouped_mm(a, b, offs=offs)
            return y * 2, y.to(torch.float8_e4m3fn)

        options = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.gluon_mode": "force",
            "test_configs.autotune_choice_desc_regex": "USE_TMA_STORE=True",
        }
        out, code = run_and_get_code(torch.compile(f, options=options), A, B, offs)
        for actual, expected in zip(out, f(A, B, offs), strict=True):
            # One fp8 rounding step is up to 1/8 of the value.
            rtol = 0.125 if actual.dtype == torch.float8_e4m3fn else 2e-2
            self.assertEqual(actual.float(), expected.float(), atol=2e-2, rtol=rtol)
        FileCheck().check("gluon_tem_fused__grouped_mm").run(code[0])
        self.assertNotIn("_poi_", code[0])
        # Only the bf16 output can be stored with TMA.
        self.assertEqual(len(re.findall(r"tma\.async_store\(\s*c\d+_desc,", code[0])), 1)

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    @parametrize("op", ["2d/3d", "3d/2d", "3d/3d"])
    @parametrize("two_cta", [False, True])
    def test_grouped_gemm_gluon_empty_k(self, op, two_cta):
        major, minor = torch.cuda.get_device_capability()
        if not (major == 10 and minor in [0, 3]):
            self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        kw = {"device": "cuda", "dtype": torch.bfloat16}
        G, M, N = 4, 256, 256
        offs = torch.tensor([256, 768, 768, 1024], device="cuda", dtype=torch.int32)
        if op == "2d/3d":
            A = torch.randn(G * M, 8, **kw)[:, :0]
            B = torch.randn(G, 8, N, **kw)[:, :0, :]
            out_shape = (G * M, N)
        elif op == "3d/2d":
            A = torch.randn(G, M, 8, **kw)[:, :, :0]
            B = torch.randn(8, G * N, **kw)[:0, :]
            out_shape = (M, G * N)
        else:
            A = torch.randn(G, M, 8, **kw)[:, :, :0]
            B = torch.randn(G, 8, N, **kw)[:, :0, :]
            offs = None
            out_shape = (G, M, N)

        options = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.gluon_mode": "force",
            "test_configs.autotune_choice_desc_regex": f"USE_TWO_CTA={two_cta}",
        }
        f = torch.compile(F.grouped_mm, options=options)
        _, code = run_and_get_code(f, A, B, offs=offs)
        FileCheck().check("gluon_tem_fused__grouped_mm").run(code[0])
        # Leave nonzero accumulators in TMEM on every SM, so a kernel reading it back fails.
        x = torch.randn(8192, 8192, **kw)
        x @ x
        self.assertEqual(f(A, B, offs=offs), torch.zeros(out_shape, **kw))

    @unittest.skipIf(not SM90OrLater, "Grouped gemm with compile supported on SM90")
    def test_grouped_gemm_gluon_two_cta_cpp_wrapper(self):
        major, minor = torch.cuda.get_device_capability()
        if not (major == 10 and minor in [0, 3]):
            self.skipTest("Supported only on CC 10.0 and 10.3")
        if not IS_BIG_GPU:
            self.skipTest("max-autotune requires a big GPU")

        device = "cuda"
        G, M, N, K = 4, 2048, 640, 512
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(G, N, K, device=device, dtype=torch.bfloat16).transpose(-2, -1)
        offs = torch.tensor([0, 520, 1304, 2048], device=device, dtype=torch.int32)

        options = {
            "cpp_wrapper": True,
            "triton.autotune_at_compile_time": True,
            "max_autotune": True,
            "max_autotune_gemm_backends": "TRITON",
            "triton.gluon_mode": "force",
            "test_configs.autotune_choice_desc_regex": "USE_TWO_CTA=True",
        }
        out, code = run_and_get_code(torch.compile(F.grouped_mm, options=options), A, B, offs=offs)
        self.assertEqual(out, F.grouped_mm(A, B, offs=offs), atol=5e-2, rtol=2e-2)
        FileCheck().check("gluon_tem_fused__grouped_mm").run("\n".join(code))

    def grouped_gemm_cublaslt_common(self, op, jagged_size, a_row_major, b_row_major, dtype):
        device = "cuda"
        element_size = dtype.itemsize
        align = 16 // element_size  # 8 for bf16

        if op == "2d/2d":
            # Jagged K with non-multiple-of-8 total, but all offsets
            # are multiples of 8 so per-group pointers stay aligned.
            m, n = 3, 7
            m_align = (m + align - 1) // align * align
            n_align = (n + align - 1) // align * align
            offs = torch.tensor([0, 8, 16, 16, jagged_size], device=device, dtype=torch.int32)
            k = jagged_size
            k_align = (k + align - 1) // align * align

            if a_row_major:
                A = torch.randn(m, k_align, device=device, dtype=dtype)[:, :k]
            else:
                A = torch.randn(k, m_align, device=device, dtype=dtype).t()[:m, :]
            if b_row_major:
                B = torch.randn(n, k_align, device=device, dtype=dtype)[:, :k]
            else:
                B = torch.randn(k, n_align, device=device, dtype=dtype).t()[:n, :]

        elif op == "2d/3d":
            # Jagged M with aligned offsets.
            n, k = 7, 32
            n_align = (n + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            offs = torch.tensor([0, 8, 16, 16, jagged_size], device=device, dtype=torch.int32)
            m = jagged_size
            m_align = (m + align - 1) // align * align
            ngroups = offs.shape[0]

            if a_row_major:
                A = torch.randn(m, k_align, device=device, dtype=dtype)[:, :k]
            else:
                A = torch.randn(k, m_align, device=device, dtype=dtype).t()[:m, :]
            if b_row_major:
                B = torch.randn(ngroups, n, k_align, device=device, dtype=dtype)[:, :, :k]
            else:
                B = torch.randn(ngroups, k, n_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :n, :]

        elif op == "3d/2d":
            # Jagged N with aligned offsets.
            m, k = 3, 32
            m_align = (m + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            offs = torch.tensor([0, 8, 16, 16, jagged_size], device=device, dtype=torch.int32)
            n = jagged_size
            n_align = (n + align - 1) // align * align
            ngroups = offs.shape[0]

            if a_row_major:
                A = torch.randn(ngroups, m, k_align, device=device, dtype=dtype)[:, :, :k]
            else:
                A = torch.randn(ngroups, k, m_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :m, :]
            if b_row_major:
                B = torch.randn(n, k_align, device=device, dtype=dtype)[:, :k]
            else:
                B = torch.randn(k, n_align, device=device, dtype=dtype).t()[:n, :]

        elif op == "3d/3d":
            # No jagged dimension, all dims fixed. Use non-multiple-of-8
            # dimensions with padded strides.
            ngroups = 5
            m, n, k = 3, 7, jagged_size
            m_align = (m + align - 1) // align * align
            n_align = (n + align - 1) // align * align
            k_align = (k + align - 1) // align * align
            offs = None

            if a_row_major:
                A = torch.randn(ngroups, m, k_align, device=device, dtype=dtype)[:, :, :k]
            else:
                A = torch.randn(ngroups, k, m_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :m, :]
            if b_row_major:
                B = torch.randn(ngroups, n, k_align, device=device, dtype=dtype)[:, :, :k]
            else:
                B = torch.randn(ngroups, k, n_align, device=device, dtype=dtype).transpose(
                    -2, -1
                )[:, :n, :]

        return A, B.transpose(-2, -1), offs

    def grouped_gemm_reference(self, A, B, offs):
        if A.dim() == 2 and B.dim() == 2:
            offs_cpu = offs.cpu()
            outputs = []
            start = 0
            for end in offs_cpu:
                end = int(end)
                outputs.append(torch.mm(A[:, start:end], B[start:end]))
                start = end
            return torch.stack(outputs)
        if A.dim() == 2:
            offs_cpu = offs.cpu()
            outputs = []
            start = 0
            for i, end in enumerate(offs_cpu):
                end = int(end)
                outputs.append(torch.mm(A[start:end], B[i]))
                start = end
            return torch.cat(outputs)
        if B.dim() == 2:
            offs_cpu = offs.cpu()
            outputs = []
            start = 0
            for i, end in enumerate(offs_cpu):
                end = int(end)
                outputs.append(torch.mm(A[i], B[:, start:end]))
                start = end
            return torch.cat(outputs, dim=1)
        return torch.stack([torch.mm(a, b) for a, b in zip(A, B)])

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM, "requires CUDA >= 13.3 and SM9.x-SM11.x")
    @parametrize("op", ["2d/2d", "2d/3d", "3d/2d", "3d/3d"])
    @parametrize("jagged_size", [31, 32])
    @parametrize("a_row_major", [False, True])
    @parametrize("b_row_major", [False, True])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_grouped_gemm_cublaslt(self, op, jagged_size, a_row_major, b_row_major, dtype):
        A, B, offs = self.grouped_gemm_cublaslt_common(op, jagged_size, a_row_major, b_row_major, dtype)
        C_ref = self.grouped_gemm_reference(A, B, offs)
        with prefer_cublaslt_grouped_gemm():
            C = torch._grouped_mm(A, B, offs=offs)
        self.assertEqual(C, C_ref)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM, "requires CUDA >= 13.3 and SM9.x-SM11.x")
    @parametrize("op", ["2d/2d", "2d/3d", "3d/2d", "3d/3d"])
    @parametrize("jagged_size", [31, 32])
    @parametrize("a_row_major", [False, True])
    @parametrize("b_row_major", [False, True])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("mode", ["default", "reduce-overhead"])
    def test_grouped_gemm_cublaslt_compiled(self, op, jagged_size, a_row_major, b_row_major, dtype, mode):
        def f_ref(A, B, offs):
            return torch._grouped_mm(A, B, offs=offs)

        A, B, offs = self.grouped_gemm_cublaslt_common(op, jagged_size, a_row_major, b_row_major, dtype)
        with prefer_cublaslt_grouped_gemm():
            f = torch.compile(f_ref, fullgraph=True, mode=mode)
            C_ref = f_ref(A, B, offs)
            C = f(A, B, offs)
        self.assertEqual(C, C_ref)

    def test_grouped_gemm_doubly_non_contiguous(self, device):
        # Verify that doubly-non-contiguous inputs (neither stride is 1)
        # are rejected by _grouped_mm_validate_inputs.
        dtype = torch.bfloat16
        k = 32
        ngroups = 5
        # Create a doubly-non-contiguous 2D matrix: stride on both dims > 1
        A_full = torch.randn(3, 2 * k, device=device, dtype=dtype)
        A = A_full[:, 0:2 * k:2]  # shape (3, k), strides (2*k, 2)
        self.assertNotEqual(A.stride(-1), 1)
        self.assertNotEqual(A.stride(-2), 1)

        B = torch.randn(ngroups, k, 7, device=device, dtype=dtype)
        offs = torch.tensor([0, 1, 1, 2, 3], device=device, dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "Invalid strides/sizes"):
            torch._grouped_mm(A, B, offs=offs)

    @unittest.skipIf(not PLATFORM_SUPPORTS_CUBLASLT_GROUPED_GEMM, "requires CUDA >= 13.3 and SM9.x-SM11.x")
    @parametrize("op", ["2d/2d", "2d/3d", "3d/3d"])
    def test_grouped_gemm_cublaslt_int64_indexing(self, op):
        # Verify that the int64 indexing path works correctly when a
        # leading dimension (stride) exceeds INT32_MAX. Uses as_strided
        # with M=1 or N=1 so only a small amount of storage is needed
        # despite the large stride.
        device = "cuda"
        dtype = torch.bfloat16

        big_ld = (1 << 31)  # > INT32_MAX, divisible by 8
        K = 8

        if op == "3d/3d":
            # 3D x 3D with ngroups=1. mat_a has a large leading dimension
            # but M=1 so only K elements of storage are actually accessed.
            M, N = 1, 8
            storage_a = torch.randn(K, device=device, dtype=dtype)
            A = torch.as_strided(storage_a, (1, M, K), (M * K, big_ld, 1))
            B = torch.randn(1, K, N, device=device, dtype=dtype)
            offs = None

            C_ref = torch.mm(A[0].contiguous(), B[0]).unsqueeze(0)
        elif op == "2d/3d":
            # 2D x 3D (jagged M) with ngroups=1. mat_a (2D) has a large
            # leading dimension but M=1 so only K elements are accessed.
            M, N = 1, 8
            storage_a = torch.randn(K, device=device, dtype=dtype)
            A = torch.as_strided(storage_a, (M, K), (big_ld, 1))
            B = torch.randn(1, K, N, device=device, dtype=dtype)
            offs = torch.tensor([1], device=device, dtype=torch.int32)

            C_ref = torch.mm(A.contiguous(), B[0])
        elif op == "3d/2d":
            # 3D x 2D (jagged N) with ngroups=1. mat_b (2D) is column-major
            # with a large column stride but N=1, so only K elements of
            # storage are actually accessed.
            M, N = 8, 1
            A = torch.randn(1, M, K, device=device, dtype=dtype)
            storage_b = torch.randn(K, device=device, dtype=dtype)
            B = torch.as_strided(storage_b, (K, N), (1, big_ld))
            offs = torch.tensor([1], device=device, dtype=torch.int32)

            C_ref = torch.mm(A[0], B.contiguous())
        elif op == "2d/2d":
            # 2D x 2D (jagged K) with ngroups=1. mat_a (2D) has a large
            # leading dimension but M=1 so only K elements of storage are
            # actually accessed.
            M, N = 1, 8
            storage_a = torch.randn(K, device=device, dtype=dtype)
            A = torch.as_strided(storage_a, (M, K), (big_ld, 1))
            B = torch.randn(K, N, device=device, dtype=dtype)
            offs = torch.tensor([K], device=device, dtype=torch.int32)

            C_ref = torch.mm(A.contiguous(), B).unsqueeze(0)
        else:
            raise AssertionError(f"Invalid op: {op}")

        with prefer_cublaslt_grouped_gemm():
            C = torch._grouped_mm(A, B, offs=offs)
        self.assertEqual(C, C_ref)

    @skipCUDAIfNotRocm
    @skipXPU
    # Fails with triton 3.7
    @parametrize("backend", ["ck", "ck_tile"])
    def test_grouped_gemm_rocm_ck_flag(self, backend):
        if ProfilerActivity.CUDA not in supported_activities():
            self.skipTest("CUDA profiling is not supported")

        # env var that enables the backend, and a substring of its kernel name for both equal and unequal K
        env_var, CK_EQUAL_K_HINT, CK_UNEQUAL_K_HINT = {
            "ck": ("ROCM_ALLOW_GROUP_GEMM_CK", "kernel_grouped_gemm_xdl_splitk", "kernel_grouped_gemm_xdl_splitk"),
            # matches ck_tile::GroupedGemmKernel and the StreamingGroupedGemmKernel built on it
            "ck_tile": ("ROCM_ALLOW_GROUP_GEMM_CK_TILE", "GroupedGemmKernel", "GroupedGemmKernel"),
        }[backend]
        # ck_tile is on by default and is tried before ck, so the other backend is turned off
        other_env_var = {"ck": "ROCM_ALLOW_GROUP_GEMM_CK_TILE", "ck_tile": "ROCM_ALLOW_GROUP_GEMM_CK"}[backend]
        if backend == "ck_tile" and not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH):
            raise unittest.SkipTest("ck_tile grouped gemm is only dispatched on gfx942 and gfx950")
        HIPBLASLT_HINT = "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs"

        def has_ck_kernel(kernels: set[str], hint: str) -> bool:
            return any(hint in k for k in kernels)

        def uses_hipblaslt(kernels: set[str]) -> bool:
            return any(HIPBLASLT_HINT in k for k in kernels)

        def run_grouped_mm(equal_k: bool, size=(4, 16, 32, 64)):
            device = "cuda"
            dtype = torch.bfloat16
            if equal_k:
                # 3d-3d grouped GEMM with identical K for all groups
                G, M, N, K = size
                a = torch.randn(G, M, K, device=device, dtype=dtype)
                b = torch.randn(G, N, K, device=device, dtype=dtype)
                return F.grouped_mm(a, b.transpose(-2, -1), out_dtype=dtype)

            # 2d-2d grouped GEMM with non-uniform offs, i.e. per-group K is not equal
            M, N = 16, 32
            offs = torch.tensor([64, 136], device=device, dtype=torch.int32)
            K_total = offs[-1].item()
            a = torch.randn(M, K_total, device=device, dtype=dtype)
            b = torch.randn(N, K_total, device=device, dtype=dtype)
            return F.grouped_mm(a, b.transpose(-2, -1), offs=offs, out_dtype=dtype)

        def collect_kernel_names(equal_k: bool, size=(4, 16, 32, 64)):
            kernels = set()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            ) as prof:
                run_grouped_mm(equal_k=equal_k, size=size)
            for evt in prof.key_averages(group_by_input_shape=False):
                kernels.add(evt.key)
            return kernels

        with rocm_group_gemm_ck_env("0", var=other_env_var), rocm_group_gemm_ck_env("0", var=env_var):
            self.assertTrue(uses_hipblaslt(collect_kernel_names(equal_k=True)))
        with rocm_group_gemm_ck_env("0", var=other_env_var), rocm_group_gemm_ck_env("1", var=env_var):
            ck_equal_kernels = collect_kernel_names(equal_k=True)
            self.assertTrue(has_ck_kernel(ck_equal_kernels, CK_EQUAL_K_HINT))

            ck_unequal_kernels = collect_kernel_names(equal_k=False)
            self.assertTrue(has_ck_kernel(ck_unequal_kernels, CK_UNEQUAL_K_HINT))

        # Unset, the heuristic picks ck_tile for a small GEMM and hipBLASLt for one above every GPU's threshold
        if backend == "ck_tile":
            with rocm_group_gemm_ck_env("0", var=other_env_var), rocm_group_gemm_ck_env(None, var=env_var):
                self.assertTrue(has_ck_kernel(collect_kernel_names(equal_k=True), CK_EQUAL_K_HINT))
                large_kernels = collect_kernel_names(equal_k=True, size=(2, 4096, 4096, 4096))
                self.assertFalse(has_ck_kernel(large_kernels, CK_EQUAL_K_HINT))
                self.assertTrue(uses_hipblaslt(large_kernels))

    @skipCUDAIfNotRocm
    @skipXPU
    def test_grouped_gemm_ck_tile_bf16_rounding(self):
        if not isRocmArchAnyOf(MI300_ARCH + MI350_ARCH):
            raise unittest.SkipTest("ck_tile grouped gemm is only dispatched on gfx942 and gfx950")
        # Truncating float to bf16 stays within the default bf16 tolerance, so check the direction of the rounding
        # error instead: truncation always rounds toward zero, round-to-nearest only about half the time.
        G, M, N, K = 4, 64, 128, 256
        a = torch.randn(G * M, K, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16)
        offs = torch.arange(1, G + 1, device="cuda", dtype=torch.int32) * M
        with rocm_group_gemm_ck_env("1", var="ROCM_ALLOW_GROUP_GEMM_CK_TILE"):
            out = F.grouped_mm(a, b.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
        ref = torch.cat([a[g * M:(g + 1) * M].double() @ b[g].double().t() for g in range(G)])
        diff = out.double() != ref
        toward_zero = (out.double().abs() < ref.abs())[diff].float().mean().item()
        self.assertLess(toward_zero, 0.6)  # round-to-nearest gives about 0.5, truncation about 1.0

    @onlyCUDA
    @parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M", [1, 32, 64])
    @parametrize("N", [1, 32, 64])
    @parametrize("K", [1, 32, 64])
    @parametrize("batch_size", [None, 1, 16])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_mm_bmm_dtype_overload(self, input_dtype, M, N, K, batch_size, backend):
        if torch.version.hip and _get_torch_rocm_version() < (7, 2, 1):
            msg = "accuracy regression in hipblas and hipblaslt in ROCm 7.0 for certain shapes"
            if input_dtype == torch.bfloat16 and N == 1 and K == 32 and batch_size:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.bfloat16 and N == 1 and K == 64 and batch_size:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.float16 and M == 32 and N == 1 and K == 64 and batch_size == 1:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.float16 and M == 64 and N == 1 and K == 64 and batch_size == 1:
                raise unittest.SkipTest(msg)

        device = "cuda"
        dtype = input_dtype
        with blas_library_context(backend):
            def create_inputs(B=None):
                if B is None:
                    a = torch.randn(M, K, device=device, dtype=dtype)
                    b = torch.randn(K, N, device=device, dtype=dtype)
                else:
                    a = torch.randn(B, M, K, device=device, dtype=dtype)
                    b = torch.randn(B, K, N, device=device, dtype=dtype)
                return a, b

            a, b = create_inputs(batch_size)

            a_fp32, b_fp32 = a.to(torch.float32), b.to(torch.float32)

            output_dtypes = [torch.float32]

            if input_dtype != torch.float32:
                output_dtypes.append(input_dtype)

            for output_dtype in output_dtypes:
                # Catch edge case of incompat with bfloat16 and major version < 8
                if input_dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
                    if output_dtype == torch.bfloat16:
                        continue

                    if batch_size:
                        with self.assertRaises(RuntimeError):
                            torch.bmm(a, b, out_dtype=output_dtype)
                    else:
                        with self.assertRaises(RuntimeError):
                            torch.mm(a, b, out_dtype=output_dtype)
                else:
                    if batch_size:
                        out = torch.bmm(a, b, out_dtype=output_dtype)
                        baseline = torch.bmm(a_fp32, b_fp32) if output_dtype == torch.float32 else torch.bmm(a, b)
                    else:
                        out = torch.mm(a, b, out_dtype=output_dtype)
                        baseline = torch.mm(a_fp32, b_fp32) if output_dtype == torch.float32 else torch.mm(a, b)

                    self.assertEqual(out.dtype, output_dtype)

                    torch.testing.assert_close(out, baseline, atol=1e-3, rtol=1e-3)


    @onlyCUDA
    @parametrize("input_dtype", [torch.float32, torch.float16, torch.bfloat16])
    @parametrize("M", [1, 32, 64])
    @parametrize("N", [1, 64])
    @parametrize("K", [1, 32, 64])
    @parametrize("batch_size", [None, 1])
    @parametrize("broadcast_self", [False, True])
    @parametrize("high_precision_self", [False, True])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_addmm_baddmm_dtype_overload(self, input_dtype, M, N, K, batch_size, broadcast_self, high_precision_self, backend):
        if torch.version.hip and (
            _get_torch_rocm_version() < (7, 2, 1)
        ):
            msg = "accuracy regression in hipblas and hipblaslt in ROCm 7.0 for certain shapes"
            if input_dtype == torch.bfloat16 and N == 1 and K == 32 and batch_size:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.bfloat16 and N == 1 and K == 64 and batch_size:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.float16 and M == 32 and N == 1 and K == 64 and batch_size == 1:
                raise unittest.SkipTest(msg)
            if input_dtype == torch.float16 and M == 64 and N == 1 and K == 64 and batch_size == 1:
                raise unittest.SkipTest(msg)

        device = "cuda"
        dtype = input_dtype
        with blas_library_context(backend):
            def create_inputs(B, broadcast_self):
                if B is None:
                    a = torch.randn(M, K, device=device, dtype=dtype)
                    b = torch.randn(K, N, device=device, dtype=dtype)
                    c_shape = (M, N) if not broadcast_self else (N)
                    c = torch.randn(c_shape, device=device, dtype=dtype)
                else:
                    a = torch.randn(B, M, K, device=device, dtype=dtype)
                    b = torch.randn(B, K, N, device=device, dtype=dtype)
                    c_shape = (B, M, N) if not broadcast_self else (N)
                    c = torch.randn(c_shape, device=device, dtype=dtype)

                return a, b, c

            a, b, c = create_inputs(batch_size, broadcast_self)

            a_fp32, b_fp32, c_fp32 = a.to(torch.float32), b.to(torch.float32), c.to(torch.float32)

            output_dtypes = [torch.float32]

            if input_dtype != torch.float32:
                output_dtypes.append(input_dtype)

            for output_dtype in output_dtypes:
                # Catch edge case of incompat with bfloat16 and major version < 8
                if input_dtype == torch.bfloat16 and not PLATFORM_SUPPORTS_BF16:
                    if output_dtype == torch.bfloat16:
                        continue

                    if batch_size:
                        with self.assertRaises(RuntimeError):
                            torch.baddbmm(c, a, b, out_dtype=output_dtype)
                    else:
                        with self.assertRaises(RuntimeError):
                            torch.addmm(c, a, b, out_dtype=output_dtype)
                else:
                    if c.dtype != output_dtype and high_precision_self:
                        c = c.to(output_dtype)
                    if batch_size:
                        out = torch.baddbmm(c, a, b, out_dtype=output_dtype)
                        if output_dtype == torch.float32:
                            baseline = torch.baddbmm(c_fp32, a_fp32, b_fp32)
                        else:
                            baseline = torch.baddbmm(c, a, b)
                        # test out variant
                        out_ten = torch.full_like(out, float("nan"))
                        torch.baddbmm(c, a, b, out_dtype=output_dtype, out=out_ten)
                    else:
                        out = torch.addmm(c, a, b, out_dtype=output_dtype)
                        if output_dtype == torch.float32:
                            baseline = torch.addmm(c_fp32, a_fp32, b_fp32)
                        else:
                            baseline = torch.addmm(c, a, b)
                        # test out variant
                        out_ten = torch.full_like(out, float("nan"))
                        torch.addmm(c, a, b, out_dtype=output_dtype, out=out_ten)

                    self.assertEqual(out.dtype, output_dtype)
                    self.assertEqual(out_ten.dtype, output_dtype)
                    torch.testing.assert_close(out, baseline, atol=1e-3, rtol=1e-3)
                    torch.testing.assert_close(out_ten, out, atol=0, rtol=0)


    @onlyCUDA
    @parametrize("batch_size", [1, 32])
    @parametrize("backend", ["cublas", "cublaslt"])
    def test_fp16_accum_and_fp32_out_failure(self, batch_size, backend):
        M, N, K = 32, 32, 32
        device = "cuda"
        dtype = torch.float16
        with blas_library_context(backend), cublas_reduction_flags(fp16_accumulation=True):
            torch.backends.cuda.preferred_blas_library(backend)

            def create_inputs():
                a = torch.randn(M, K, device=device, dtype=dtype)
                b = torch.randn(K, N, device=device, dtype=dtype)
                c = torch.randn(M, N, device=device, dtype=dtype)
                return a, b, c

            def expand(tensor):
                return tensor.unsqueeze(0).expand(batch_size, *tensor.shape)

            a, b, c = create_inputs()

            with self.assertRaises(Exception):
                torch.baddbmm(expand(c), expand(a), expand(b), out_dtype=torch.float32)

            with self.assertRaises(Exception):
                torch.addmm(c, a, b, out_dtype=torch.float32)

            with self.assertRaises(Exception):
                torch.bmm(expand(a,), expand(b), out_dtype=torch.float32)

            with self.assertRaises(Exception):
                torch.mm(a, b, out_dtype=torch.float32)

    @onlyCUDA
    @parametrize("ops", [("mm", torch.mm), ("bmm", torch.bmm), ("addmm", torch.addmm), ("baddbmm", torch.baddbmm)])
    def test_input_dimension_checking_out_dtype(self, ops):
        op_name, op = ops
        B = 2
        M, N, K = 32, 32, 32

        def is_addmm():
            return "add" in op_name

        def is_batched():
            return "bmm" in op_name

        if is_batched():
            a = torch.randn(B, M, K, device="cuda", dtype=torch.bfloat16)
            mismatch_k_b = torch.randn(B, K + 1, N, device="cuda", dtype=torch.bfloat16)
            c = torch.randn(B, M, N, device="cuda", dtype=torch.bfloat16)
            extra_dim_b = a.clone().unsqueeze(0)

            mismatch_k_err = "Expected size for first two dimensions of batch2 tensor to be"
            extra_dim_err = "batch2 must be a 3D tensor"
        else:
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            mismatch_k_b = torch.randn(K + 1, N, device="cuda", dtype=torch.bfloat16)
            c = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
            extra_dim_b = a.clone().unsqueeze(0)

            mismatch_k_err = "mat1 and mat2 shapes cannot be multiplied"
            extra_dim_err = "mat2 must be a matrix, got 3-D tensor"

        # Test mismatch K
        with self.assertRaisesRegex(RuntimeError, mismatch_k_err):
            if is_addmm():
                op(c, a, mismatch_k_b, out_dtype=torch.float32)
            else:
                op(a, mismatch_k_b, out_dtype=torch.float32)

        # Test extra dimension
        with self.assertRaisesRegex(RuntimeError, extra_dim_err):
            if is_addmm():
                op(c, a, extra_dim_b, out_dtype=torch.float32)
            else:
                op(c, extra_dim_b, out_dtype=torch.float32)

        if is_batched():
            with self.assertRaisesRegex(RuntimeError, "Expected size for first two dimensions of batch2 tensor to be"):
                # Test mismatch B for bmm/baddbmm
                mismatch_batch_dim_b = torch.randn(B + 1, K, N, device="cuda", dtype=torch.bfloat16)
                if is_addmm():
                    op(c, a, mismatch_batch_dim_b, out_dtype=torch.float32)
                else:
                    op(a, mismatch_batch_dim_b, out_dtype=torch.float32)


@unittest.skipIf(TEST_WITH_ROCM, "ROCm doesn't support CUTLASS")
@unittest.skipIf(IS_WINDOWS, "Windows doesn't support CUTLASS extensions")
@unittest.skipIf(not _IS_SM8X, "mixed dtypes linear only supported on SM 8.x")
class TestMixedDtypesLinearCuda(TestCase):
    @dtypes(torch.float16, torch.bfloat16)
    def test_mixed_dtypes_linear(self, dtype: torch.dtype, device: str = "cuda"):
        def run_test(
            batch_shape,
            m,
            n,
            k,
            add_bias,
            activation,
            dtype,
            dtypeq,
            device,
            rtol,
            atol,
        ):
            if not add_bias and activation != "none":
                return

            val_lo, val_hi = -1, 1
            valq_lo, valq_hi = -2, 2
            input = make_tensor(
                *batch_shape, m, k, low=val_lo, high=val_hi, dtype=dtype, device=device
            )
            weight = make_tensor(
                n, k, low=valq_lo, high=valq_hi, dtype=torch.int8, device=device
            )
            scale = make_tensor(
                (n,), low=val_lo, high=val_hi, dtype=input.dtype, device=device
            )
            bias = (
                make_tensor(
                    (n,), low=val_lo, high=val_hi, dtype=input.dtype, device=device
                )
                if add_bias
                else None
            )

            input_ref = input.reshape(-1, input.shape[-1])

            # First, test plain multiplication.
            weight_ref = weight.T.to(torch.float32) * scale.float().view(1, n)
            weightq = (
                pack_int4_to_int8(weight.T) if dtypeq == torch.quint4x2 else weight.T
            )
            output_ref = torch.mm(input_ref.float(), weight_ref).to(input.dtype).reshape(*input.shape[:-1], n)
            output = torch.ops.aten._mixed_dtypes_linear(
                input,
                quantized_weight_reorder_for_mixed_dtypes_linear_cutlass(
                    weightq, dtypeq, transpose=False
                ),
                scale,
            )
            torch.testing.assert_close(output, output_ref, rtol=rtol, atol=atol)

            # Second, test the linear operator itself.
            weight_ref = weight.to(torch.float32) * scale.float().view(n, 1)
            weightq = pack_int4_to_int8(weight) if dtypeq == torch.quint4x2 else weight
            bias_ref = bias.float().view(1, n) if add_bias else None
            output_ref = torch.nn.functional.linear(
                input_ref.float(), weight_ref, bias=bias_ref
            ).to(input.dtype).reshape(*input.shape[:-1], n)
            if activation == "relu":
                relu = torch.nn.ReLU()
                output_ref = relu(output_ref)
            elif activation == "silu":
                silu = torch.nn.SiLU()
                output_ref = silu(output_ref)
            output = torch.ops.aten._mixed_dtypes_linear(
                input,
                quantized_weight_reorder_for_mixed_dtypes_linear_cutlass(
                    weightq, dtypeq, transpose=True
                ),
                scale,
                bias=bias,
                activation=activation,
            )
            torch.testing.assert_close(output, output_ref, rtol=rtol, atol=atol)

        dtypeqs = [torch.int8, torch.quint4x2]
        batch_shapes = [[], [2], [2, 1]]
        shapes = [
            [8, 64, 64],
            [8, 64, 128],
            [8, 128, 64],
            [8, 128, 128],
            [8, 128, 192],
            [8, 128, 256],
            [8, 256, 128],
            [8, 256, 384],
            [8, 384, 256],
        ]
        activations = [None, "relu", "silu"]
        rtol, atol = 1e-3, 1e-3
        if dtype == torch.bfloat16:
            rtol, atol = 1e-2, 1e-3
        for dtypeq, batch_shape, (m, n, k), add_bias, activation in product(
            dtypeqs, batch_shapes, shapes, (False, True), activations
        ):
            run_test(
                batch_shape,
                m,
                n,
                k,
                add_bias,
                activation,
                dtype,
                dtypeq,
                device,
                rtol,
                atol,
            )

instantiate_device_type_tests(TestMatmulCuda, globals(), except_for="cpu", allow_xpu=True)
instantiate_device_type_tests(TestMixedDtypesLinearCuda, globals(), except_for="cpu", allow_xpu=True)

if __name__ == '__main__':
    TestCase._default_dtype_check_enabled = True
    run_tests()
