# Owner(s): ["module: inductor"]

import glob
import math
import os
import re
import unittest

import torch
from torch._higher_order_ops.associative_scan import associative_scan
from torch._inductor.cpu_vec_isa import pick_vec_isa
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import (
    fresh_cache,
    is_triton_fp8_dtype_supported,
    run_and_get_code,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    skipCPUIf,
)
from torch.testing._internal.common_utils import HardwareClassification, parametrize
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


HAS_CUDA = HAS_GPU and GPU_TYPE == "cuda" and torch.version.hip is None


def _cuda_capability(device="cuda"):
    return DeviceProperties.create(torch.device(device)).cc


def _midpoint_neighbors(dst):
    """The float64 values next to the midpoints between dst's finite values, on
    both sides, and their negations."""
    int_dtype = torch.int16 if dst.itemsize == 2 else torch.uint8
    bits = torch.arange(1 << (8 * dst.itemsize), dtype=torch.int32)
    values = bits.to(int_dtype).view(dst).double()
    values = values[values.isfinite()].unique()
    mid = (values[1:] + values[:-1]) / 2
    near = torch.cat([mid.nextafter(values[1:]), mid.nextafter(values[:-1])])
    return torch.cat([near, -near])


def _inputs(src, n=1 << 16):
    """Every float8, float16 and bfloat16 value; for float32, random bit
    patterns, and for float64, random values biased toward the narrow formats'
    range, both with the values of a fine grid around powers of two and special
    values."""
    if src.itemsize == 1:
        return torch.arange(256, dtype=torch.int32).to(torch.uint8).view(src)
    if src in (torch.float16, torch.bfloat16):
        return (
            torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16).view(src)
        )
    if src is torch.float32:
        bits = torch.randint(-(2**31), 2**31 - 1, (n,), dtype=torch.int32)
        x = bits.view(torch.float32)
    else:
        exponents = torch.randint(1023 - 160, 1023 + 160, (n,), dtype=torch.int64)
        mantissas = torch.randint(0, 2**52, (n,), dtype=torch.int64)
        signs = torch.randint(0, 2, (n,), dtype=torch.int64) << 63
        x = (signs | (exponents << 52) | mantissas).view(torch.float64)
    grid = torch.cat(
        [
            torch.linspace(0.5, 4, 4097, dtype=torch.float64) * 2.0**e
            for e in (-140, -127, -24, -9, -6, 0, 7, 8, 15, 16, 127)
        ]
    ).to(src)
    finfo = torch.finfo(src)
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            math.inf,
            -math.inf,
            math.nan,
            finfo.max,
            -finfo.max,
            finfo.tiny,
            finfo.tiny / 3,
        ],
        dtype=src,
    )
    return torch.cat([x, grid, -grid, specials])


class _RoundedConversionTestMixin:
    def assertSameValues(self, actual, expected):
        actual = actual.cpu().double()
        expected = expected.cpu().double()
        self.assertEqual(actual.isnan(), expected.isnan())
        ok = expected.isnan() | (
            (actual == expected) & (torch.signbit(actual) == torch.signbit(expected))
        )
        self.assertTrue(ok.all(), f"{int((~ok).sum())} mismatches")


class TestRoundedConversionInductor(_RoundedConversionTestMixin, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize(
        "dst",
        [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2],
        name_fn=lambda dst: str(dst).removeprefix("torch."),
    )
    def test_float64_to_dtype_rounds_once(self, device, dst):
        # Like eager, rounding to float32 first (the compute type of Triton, or
        # through float constructors in C++) must be avoided: test the
        # neighbors of the midpoints between dst's values.
        if not is_triton_fp8_dtype_supported(dst, device):
            self.skipTest(f"Triton does not support {dst} here")
        cuda = torch.device(device).type == "cuda" and torch.version.hip is None
        if dst == torch.float8_e5m2 and cuda and _cuda_capability(device) < 89:
            # Not a single instruction before sm_89, and not checked here.
            self.skipTest("float8_e5m2 is not checked before sm_89")
        x = torch.cat([_midpoint_neighbors(dst), _inputs(torch.float64)]).to(device)
        if dst == torch.float8_e5m2 and torch.device(device).type == "cuda":
            # Triton's conversion to float8_e5m2 saturates, unlike eager's.
            x = x.clamp(-57344, 57344)

        def fn(x):
            return x.to(dst)

        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertSameValues(actual, fn(x))
        # The vectorized loop uses VecConvert, the tail c10::convert.
        if torch.device(device).type == "cpu" and pick_vec_isa():
            self.assertIn("at::vec::convert", "\n".join(code))

    @dtypes(torch.float16, torch.bfloat16)
    def test_float64_scalar_operands(self, device, dtype):
        # Eager's arithmetic ops convert a float64 CPU scalar (for division, a
        # divisor) to the op math type (float32), a float64 0-dim tensor on the
        # device to dtype first.
        x = torch.randn(4096, device=device, dtype=dtype)

        def foreach_mul(x, t):
            return torch._foreach_mul([x], t)[0]

        def foreach_div(x, t):
            return torch._foreach_div([x], t)[0]

        for scalar_device in dict.fromkeys(("cpu", device)):
            t = torch.tensor(0.1000061, dtype=torch.float64, device=scalar_device)
            for fn in (torch.mul, torch.div, foreach_mul, foreach_div):
                with self.subTest(scalar_device=scalar_device, fn=fn.__name__):
                    torch._dynamo.reset()
                    actual = torch.compile(fn, fullgraph=True)(x, t)
                    self.assertSameValues(actual, fn(x, t))

    @skipCPUIf(True, "tests a Triton helper")
    def test_round_toward_to_odd(self, device):
        import triton
        import triton.language as tl

        from torch._inductor.runtime import triton_helpers

        @triton.jit
        def kernel(in_ptr, out_ptr, n, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            x = tl.load(in_ptr + offsets, mask=mask)
            y = triton_helpers.round_toward(x, tl.float32, "to_odd", 0.0)
            tl.store(out_ptr + offsets, y, mask=mask)

        x = torch.cat(
            [
                _inputs(torch.float64),
                torch.tensor(
                    [3.5e38, -3.5e38, 3.4028235677973366e38, 1e-46],
                    dtype=torch.float64,
                ),
                torch.randn(1 << 16, dtype=torch.float64),
            ]
        ).to(device)
        out = torch.empty_like(x, dtype=torch.float32)
        kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK=1024)
        # Truncate (stepping back toward zero where rounding to nearest went
        # past x), and set the last bit if inexact.
        x = x.cpu()
        rn = x.to(torch.float32)
        zero = torch.zeros_like(rn)
        rz = torch.where(rn.double().abs() > x.abs(), rn.nextafter(zero), rn)
        inexact = (rz.double() != x).to(torch.int32)
        expected = (rz.view(torch.int32) | inexact).view(torch.float32)
        self.assertSameValues(out, expected)


def _compile_and_get_ptx(fn, *args):
    """Compiles and runs fn with Inductor. Returns its result, the PTX of its
    Triton kernels (one per config), which Triton writes to its cache, and its
    code."""
    with fresh_cache():
        torch._dynamo.reset()
        result, code = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        cache_dir = os.environ["TRITON_CACHE_DIR"]
        paths = glob.glob(os.path.join(cache_dir, "**", "*.ptx"), recursive=True)
        ptx = []
        for path in paths:
            with open(path) as f:
                ptx.append(f.read())
        return result, ptx, "\n".join(code)


@unittest.skipIf(not HAS_CUDA, "requires CUDA")
class TestRoundedConversionInductorCUDAOnly(_RoundedConversionTestMixin, TestCase):
    hw_classification = HardwareClassification.CUDA

    def assertPTX(self, ptx, present, absent=None):
        if present is not None:
            self.assertTrue(
                any(re.search(present, p) for p in ptx), f"{present} not in PTX"
            )
        if absent is not None:
            self.assertFalse(any(re.search(absent, p) for p in ptx), f"{absent} in PTX")

    def test_float64_instructions(self):
        # The default conversions from float64, as in eager (rounding to odd
        # into float32 also starts with cvt.rn.f32.f64:
        # test_float64_to_dtype_rounds_once checks it).
        cc = _cuda_capability()
        rn_f32 = r"cvt\.rn\.f32\.f64"
        expectations = [(torch.float16, r"cvt\.rn\.f16\.f64")]
        # Triton's conversion to float8_e5m2 uses cvt.rz.f16x2.f32 before sm_89,
        # which needs sm_80.
        if cc >= 80:
            expectations.append((torch.float8_e5m2, rn_f32))
        if cc >= 89:
            expectations.append((torch.float8_e4m3fn, rn_f32))
        if cc >= 90:
            expectations.append((torch.bfloat16, r"cvt\.rn\.bf16\.f64"))

        x = torch.randn(1024, device="cuda", dtype=torch.float64)
        for dst, present in expectations:
            with self.subTest(dst=dst):

                def fn(x):
                    return x.to(dst)

                actual, ptx, _ = _compile_and_get_ptx(fn, x)
                self.assertSameValues(actual, fn(x))
                self.assertPTX(ptx, present)

    def test_scan_combine_fn(self):
        # Scans lift their combine function into a separate Triton function,
        # so the float64 conversion (to odd, then Triton's conversion) must not
        # write to the kernel. This combine function is associative, as the
        # rounding is monotonic and idempotent.
        if _cuda_capability() < 80:
            self.skipTest("Triton's float8_e5m2 conversion needs sm_80")
        convert = torch.ops.prims.convert_element_type

        def combine(a, b):
            # Back through float32: Triton has no float8 -> float64 conversion.
            e5m2 = convert(b, torch.float8_e5m2)
            return torch.maximum(a, convert(convert(e5m2, torch.float32), a.dtype))

        def fn(x):
            return associative_scan(combine, x, 1, combine_mode="pointwise")

        x = torch.randn(4, 64, device="cuda", dtype=torch.float64) * 100
        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertIn("_triton_helper_fn", code)
        self.assertIn('"to_odd"', code)
        self.assertEqual(actual, fn(x), atol=0, rtol=0)


# Triton on XPU still rounds float64 to float16 and bfloat16 through float32,
# and MPS has no float64.
instantiate_device_type_tests(
    TestRoundedConversionInductor, globals(), except_for=("mps", "xpu")
)

if __name__ == "__main__":
    run_tests()
