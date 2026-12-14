# Owner(s): ["module: inductor"]

import glob
import math
import os
import re
import unittest

import torch
from torch._higher_order_ops.associative_scan import associative_scan
from torch._inductor import config as inductor_config
from torch._inductor.codegen import ptx_cvt
from torch._inductor.codegen.cpp import VECTORIZABLE_DTYPES
from torch._inductor.codegen.triton_utils import rounding_plan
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


MODES = ("to_nearest_even", "toward_zero", "toward_positive", "toward_negative")
FLOAT8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
    torch.float8_e8m0fnu,
    torch.float8_e5m3fnu,
)
PAIRS = [
    (torch.float64, torch.float32),
    (torch.float64, torch.float16),
    (torch.float64, torch.bfloat16),
    (torch.float64, torch.float8_e4m3fn),
    (torch.float64, torch.float8_e8m0fnu),
    (torch.float32, torch.float16),
    (torch.float32, torch.bfloat16),
    *[(torch.float32, dtype) for dtype in FLOAT8_DTYPES],
    (torch.float16, torch.bfloat16),
    (torch.float16, torch.float8_e5m2),
    (torch.bfloat16, torch.float16),
    (torch.bfloat16, torch.float8_e8m0fnu),
    (torch.float8_e4m3fn, torch.float8_e5m2),
    (torch.float8_e5m2, torch.float8_e4m3fn),
    (torch.float8_e8m0fnu, torch.float16),
]

HAS_CUDA = HAS_GPU and GPU_TYPE == "cuda" and torch.version.hip is None
FALLBACK = "= torch.ops.aten._to_dtype_rounded.default("


def _pair_name(pair):
    src, dst = pair
    return f"{str(src).removeprefix('torch.')}_to_{str(dst).removeprefix('torch.')}"


def _lowered(device, src, dst, mode):
    """Whether Inductor generates code for the conversion rather than falling
    back: in C++, and in Triton with CUDA's conversion instructions."""
    device = torch.device(device)
    if device.type == "cpu":
        return True
    if not HAS_CUDA:
        return False
    return rounding_plan(src, dst, mode, device) is not None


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

    def _check(self, device, src, dst, mode):
        x = _inputs(src).to(device)

        def fn(x):
            return x.to(dst, round=mode)

        torch._dynamo.reset()
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertEqual(actual.dtype, dst)
        # Against the CPU's eager results.
        self.assertSameValues(actual, fn(x.cpu()))
        return "\n".join(code)


class TestRoundedConversionInductor(_RoundedConversionTestMixin, TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @parametrize("pair", PAIRS, name_fn=_pair_name)
    def test_matches_eager(self, device, pair):
        src, dst = pair
        for mode in MODES:
            with self.subTest(mode=mode):
                code = self._check(device, src, dst, mode)
                if _lowered(device, src, dst, mode):
                    self.assertNotIn(FALLBACK, code)
                else:
                    self.assertIn(FALLBACK, code)
                if torch.device(device).type == "cpu":
                    self.assertIn("c10::convert_with_rounding", code)

    @parametrize(
        "dst",
        [
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ],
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
        saturating = (torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)
        if dst in saturating and torch.device(device).type == "cuda":
            # Triton's conversions to them saturate, unlike eager's.
            x = x.clamp(-torch.finfo(dst).max, torch.finfo(dst).max)

        def fn(x):
            return x.to(dst)

        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertSameValues(actual, fn(x))
        # The vectorized loop uses VecConvert, the tail c10::convert.
        cpu = torch.device(device).type == "cpu"
        if cpu and pick_vec_isa() and dst in VECTORIZABLE_DTYPES:
            self.assertIn("at::vec::convert", "\n".join(code))

    @dtypes(torch.float16, torch.bfloat16)
    def test_float64_scalar_operands(self, device, dtype):
        # Eager's mul reads a float64 CPU scalar in the op math type (float32),
        # also where CUDA graphs move it to the device first.
        x = torch.randn(4096, device=device, dtype=dtype)
        t = torch.tensor(0.1000061, dtype=torch.float64)
        for mode in (None, "reduce-overhead"):
            with self.subTest(mode=mode):
                torch._dynamo.reset()
                fn = torch.compile(torch.mul, mode=mode, fullgraph=True)
                for _ in range(3):  # CUDA graphs record from the third call
                    actual = fn(x, t)
                self.assertSameValues(actual, x * t)

    def test_inputs_taken_by_other_devices(self, device):
        # Inputs that kernels on other devices can take in fall back (on CPU,
        # also in CPU-only graphs), as the conversion would need a plan for
        # their device (float8_e8m0fnu to nearest has none on any GPU): 0-dim
        # CPU tensors and views of them, which they inline, and values computed
        # from constants only, which DeviceCopy recomputes on their device.
        x = torch.randn(64, device=device)
        s = torch.tensor(0.3, dtype=torch.float64)
        e8m0 = torch.float8_e8m0fnu

        def scalar(x, s):
            return x * s.to(torch.bfloat16, round="toward_zero")

        def scalar_view(x, s):
            return x * s.view(1).to(e8m0, round="to_nearest_even")[0].float()

        def constant(x, s):
            y = (torch.arange(2.0) + 1).to(e8m0, round="to_nearest_even")
            return x[:2] * y.float().to(x.device)

        def device_constant(x, s):
            y = torch.arange(2.0, device=x.device) + 1
            return x[:2] * y.to(torch.bfloat16, round="toward_zero")

        for fn in (scalar, scalar_view, constant, device_constant):
            with self.subTest(fn=fn.__name__):
                actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x, s)
                self.assertIn(FALLBACK, "\n".join(code))
                self.assertSameValues(actual, fn(x, s))

    @parametrize(
        "dst",
        [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2],
        name_fn=lambda dst: str(dst).removeprefix("torch."),
    )
    def test_float64_rounds_once(self, device, dst):
        # round= from float64 rounds once, also where the plan goes through
        # float32 (rounded to odd, then to nearest): next to every midpoint.
        if not _lowered(device, torch.float64, dst, "to_nearest_even"):
            self.skipTest("the conversion falls back to eager here")
        x = _midpoint_neighbors(dst).to(device)

        def fn(x):
            return x.to(dst, round="to_nearest_even")

        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertNotIn(FALLBACK, "\n".join(code))
        self.assertSameValues(actual, fn(x.cpu()))

    def test_memory_format(self, device):
        if not _lowered(device, torch.float32, torch.bfloat16, "toward_zero"):
            self.skipTest("the conversion falls back to eager here")

        def fn(x):
            return (x * 2).to(
                torch.bfloat16,
                round="toward_zero",
                memory_format=torch.channels_last,
            )

        x = torch.randn(2, 8, 5, 6, device=device)
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x)
        self.assertNotIn(FALLBACK, "\n".join(code))
        self.assertTrue(actual.is_contiguous(memory_format=torch.channels_last))
        self.assertSameValues(actual, fn(x.cpu()))

    @parametrize(
        "dst",
        [torch.float16, torch.bfloat16],
        name_fn=lambda dst: str(dst).removeprefix("torch."),
    )
    def test_low_precision_users(self, device, dst):
        # The rounded result feeds ops that mix it with other values (in C++,
        # the low-precision legalization widens it).
        if not _lowered(device, torch.float32, dst, "toward_zero"):
            self.skipTest("the conversion falls back to eager here")

        def fn(x, m):
            r = x.to(dst, round="toward_zero")
            return torch.maximum(r + r, r), torch.where(m, r * r, r)

        x = torch.randn(1024, device=device)
        m = torch.rand(1024, device=device) > 0.5
        actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), x, m)
        code = "\n".join(code)
        self.assertNotIn(FALLBACK, code)
        if torch.device(device).type == "cpu":
            if pick_vec_isa():
                # Only the conversion is scalarized in the vectorized loop.
                self.assertIn("at::vec::Vectorized", code)
            # In scalar kernels, its users get it widened to float.
            torch._dynamo.reset()
            with inductor_config.patch({"cpp.simdlen": 0}):
                compiled = torch.compile(fn, fullgraph=True)
                scalar, scalar_code = run_and_get_code(compiled, x, m)
            for a, e in zip(scalar, fn(x.cpu(), m.cpu())):
                self.assertSameValues(a, e)
            scalar_code = "\n".join(scalar_code)
            cpp_dtype = "at::BFloat16" if dst == torch.bfloat16 else "at::Half"
            rounded = rf"auto (tmp\d+) = c10::convert_with_rounding<{cpp_dtype}>"
            widened = r"[\s\S]*?c10::convert<float>\(\1\)"
            self.assertRegex(scalar_code, rounded + widened)
        for a, e in zip(actual, fn(x.cpu(), m.cpu())):
            self.assertSameValues(a, e)

    def test_fusion(self, device):
        conversions = [
            (torch.float32, torch.float8_e8m0fnu, "toward_positive"),
            (torch.float32, torch.float8_e4m3fn, "toward_zero"),
            (torch.float32, torch.bfloat16, "toward_negative"),
        ]
        if not all(_lowered(device, *conversion) for conversion in conversions):
            self.skipTest("some of the conversions fall back to eager here")

        def fn(x, y):
            scale = x.abs().amax(dim=-1, keepdim=True) / 448
            e8m0 = scale.to(torch.float8_e8m0fnu, round="toward_positive")
            q = (x / e8m0.float()).to(torch.float8_e4m3fn, round="toward_zero")
            return q, e8m0, (y * 2).to(torch.bfloat16, round="toward_negative") + 1

        x = torch.randn(64, 32, device=device)
        y = torch.randn(1024, device=device)
        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), x, y)
        for a, e in zip(actual, fn(x.cpu(), y.cpu())):
            self.assertSameValues(a, e)
        self.assertNotIn(FALLBACK, code)
        # The conversions fuse with their producers (kernel names list the
        # fused ops, sorted): the quantization (_to_copy, div) with the amax.
        self.assertRegex(code, r"fused__to_copy__to_dtype_rounded_abs_\w*amax_div")
        self.assertRegex(code, r"fused_\w*_to_dtype_rounded_\w*add_\w*mul")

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
            rounded = x.to(tl.float32, fp_downcast_rounding="rtne")
            y = triton_helpers.round_toward(x, rounded, "to_odd", 0.0)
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
    """Compiles and runs fn with Inductor, which must not fall back to eager.
    Returns its result, the PTX of its Triton kernels (one per config), which
    Triton writes to its cache, and its code."""
    with fresh_cache():
        torch._dynamo.reset()
        result, code = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        if FALLBACK in "\n".join(code):
            raise AssertionError("Inductor fell back to eager")
        cache_dir = os.environ["TRITON_CACHE_DIR"]
        paths = glob.glob(os.path.join(cache_dir, "**", "*.ptx"), recursive=True)
        ptx = []
        for path in paths:
            with open(path) as f:
                ptx.append(f.read())
        return result, ptx, "\n".join(code)


# A packed instruction, of two registers (rather than of a constant).
PACKED = r"\s+%\w+, %\w+, %\w+;"
# The directed instructions, to check that a conversion steps the result of the
# conversion to nearest.
DIRECTED = r"cvt\.r[zpm]\."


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

    def test_rounding_helpers(self):
        # round_toward in every mode, even where Inductor would emit a directed
        # instruction, for the conversions with an instruction to nearest (see
        # ptx_cvt.plan), and round_overflow.
        if not ptx_cvt.triton_version_is_sufficient():
            self.skipTest("Inductor follows plans from Triton 3.8")
        import triton
        import triton.language as tl

        from torch._inductor.runtime import triton_helpers

        @triton.jit
        def kernel(
            in_ptr, out_ptr, n, DTYPE: tl.constexpr, ASM: tl.constexpr,
            CONSTRAINTS: tl.constexpr, PACK: tl.constexpr, MODE: tl.constexpr,
            SATURATION: tl.constexpr, OVERFLOW: tl.constexpr, BLOCK: tl.constexpr,
        ):  # fmt: skip
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            x = tl.load(in_ptr + offsets, mask=mask)
            # The instruction to nearest that Inductor emits (inline_asm_elementwise
            # doesn't unwrap a constexpr dtype).
            rounded = tl.inline_asm_elementwise(
                ASM, CONSTRAINTS, [x], dtype=DTYPE.value, is_pure=True, pack=PACK
            )
            y = triton_helpers.round_toward(x, rounded, MODE, SATURATION)
            if len(OVERFLOW) > 0:
                y = triton_helpers.round_overflow(
                    x, y, MODE, OVERFLOW[0], OVERFLOW[1], OVERFLOW[2]
                )
            tl.store(out_ptr + offsets, y, mask=mask)

        ccs = (_cuda_capability(),)
        pairs = [
            (torch.float64, torch.float32, tl.float32),
            (torch.float64, torch.float16, tl.float16),
            (torch.float64, torch.bfloat16, tl.bfloat16),
            (torch.float32, torch.float16, tl.float16),
            (torch.float32, torch.bfloat16, tl.bfloat16),
            (torch.float32, torch.float8_e5m2, tl.float8e5),
            (torch.float32, torch.float8_e4m3fn, tl.float8e4nv),
        ]
        for src, dst, tl_dtype in pairs:
            cvt = ptx_cvt.find_cvt(src, dst, "to_nearest_even", ccs)
            if cvt is None:
                continue
            step = ptx_cvt.Step(src, dst, "to_nearest_even", cvt, adjusted=False)
            asm, constraints = ptx_cvt.cvt_inline_asm(step)
            x = _inputs(src, 1 << 20)
            if src == torch.float32:
                # Every float32 value below 2^-125, subnormals included.
                x = torch.cat(
                    [x, torch.arange(0, 1 << 24, dtype=torch.int32).view(src)]
                )
            x = x.cuda()
            for mode in MODES:
                with self.subTest(src=src, dst=dst, mode=mode):
                    saturation = ptx_cvt.saturation(dst)
                    overflow = ptx_cvt.overflow(ptx_cvt.plan(src, dst, mode, ccs)[-1])
                    actual = torch.empty_like(x, dtype=dst)
                    kernel[(triton.cdiv(x.numel(), 1024),)](
                        x, actual, x.numel(), tl_dtype, asm, constraints, cvt.pack,
                        mode, saturation, overflow or (), BLOCK=1024,
                    )  # fmt: skip
                    self.assertSameValues(actual, x.cpu().to(dst, round=mode))

    def test_falls_back_without_instructions(self):
        cc = _cuda_capability()
        # No instruction rounds to float8_e8m0fnu to nearest.
        cases = [(torch.float32, torch.float8_e8m0fnu, "to_nearest_even")]
        if cc < 100:
            cases.append((torch.float32, torch.float8_e8m0fnu, "toward_positive"))
        if cc < 89:
            cases.append((torch.float32, torch.float8_e5m2, "toward_zero"))
        for src, dst, mode in cases:
            with self.subTest(dst=dst, mode=mode):
                self.assertIn(FALLBACK, self._check("cuda", src, dst, mode))

    def test_cuda_instructions(self):
        # The instructions of ptx_cvt.CVT, packed where they have a packed
        # form, and otherwise Triton's conversion to nearest without a directed
        # instruction (triton_helpers.round_toward).
        if not ptx_cvt.triton_version_is_sufficient():
            self.skipTest("Inductor follows plans from Triton 3.8")
        cc = _cuda_capability()
        f32, f64, f16, bf16 = (
            torch.float32,
            torch.float64,
            torch.float16,
            torch.bfloat16,
        )
        e4m3, e5m2, e8m0, e5m3 = (
            torch.float8_e4m3fn,
            torch.float8_e5m2,
            torch.float8_e8m0fnu,
            torch.float8_e5m3fnu,
        )
        # (src, dst, mode, regex in some PTX, regex in none)
        expectations = [
            (f32, f16, "toward_positive", r"cvt\.rp\.f16\.f32", None),
            (f32, f16, "toward_negative", r"cvt\.rm\.f16\.f32", None),
            (f64, f32, "toward_positive", r"cvt\.rp\.f32\.f64", None),
            (f64, f16, "to_nearest_even", r"cvt\.rn\.f16\.f64", None),
            (f64, f16, "toward_zero", r"cvt\.rz\.f16\.f64", None),
        ]
        if cc >= 80:
            expectations += [
                (f32, f16, "to_nearest_even", r"cvt\.rn\.f16x2\.f32" + PACKED, None),
                (f32, f16, "toward_zero", r"cvt\.rz\.f16x2\.f32" + PACKED, None),
                (f32, bf16, "to_nearest_even", r"cvt\.rn\.bf16x2\.f32" + PACKED, None),
                (f32, bf16, "toward_zero", r"cvt\.rz\.bf16x2\.f32" + PACKED, None),
                (f32, bf16, "toward_negative", r"cvt\.rm\.bf16\.f32", None),
            ]
        else:
            expectations.append((f32, f16, "toward_zero", r"cvt\.rz\.f16\.f32", None))
        if cc >= 89:
            rn_e4m3 = r"cvt\.rn\.satfinite\.e4m3x2\.f32" + PACKED
            rn_e5m2 = r"cvt\.rn\.satfinite\.e5m2x2\.f32" + PACKED
            expectations += [
                (f32, e4m3, "to_nearest_even", rn_e4m3, None),
                (f32, e4m3, "toward_positive", rn_e4m3, DIRECTED),
                (f32, e5m2, "to_nearest_even", rn_e5m2, None),
                (f32, e5m2, "toward_negative", rn_e5m2, DIRECTED),
                # Through float32, rounded to odd or in the same direction
                # (rounding to odd also starts with cvt.rn.f32.f64:
                # test_float64_rounds_once checks it).
                (f64, e4m3, "to_nearest_even", r"cvt\.rn\.f32\.f64", None),
                (f64, e5m2, "toward_zero", r"cvt\.rz\.f32\.f64", None),
            ]
            if cc == 107:
                rz_e4m3 = r"cvt\.rz\.satfinite\.e4m3x2\.f32" + PACKED
                rz_e5m2 = r"cvt\.rz\.satfinite\.e5m2x2\.f32" + PACKED
                rn_e5m3 = r"cvt\.rn\.satfinite\.ue5m3x2\.f32" + PACKED
                rz_e5m3 = r"cvt\.rz\.satfinite\.ue5m3x2\.f32" + PACKED
                expectations += [
                    (f32, e4m3, "toward_zero", rz_e4m3, None),
                    (f32, e5m2, "toward_zero", rz_e5m2, None),
                    (f32, e5m3, "to_nearest_even", rn_e5m3, None),
                    # Unsigned, so the same as toward_zero.
                    (f32, e5m3, "toward_negative", rz_e5m3, None),
                ]
            else:
                expectations += [
                    (f32, e4m3, "toward_zero", rn_e4m3, DIRECTED),
                    (f32, e5m2, "toward_zero", rn_e5m2, DIRECTED),
                ]
        if cc >= 90:
            expectations.append(
                (f64, bf16, "toward_positive", r"cvt\.rp\.bf16\.f64", None)
            )
        if cc >= 100:
            rp_e8m0 = r"cvt\.rp\.ue8m0x2\.f32" + PACKED
            rz_e8m0 = r"cvt\.rz\.ue8m0x2\.f32" + PACKED
            expectations += [
                (f32, e8m0, "toward_positive", rp_e8m0, None),
                (f32, e8m0, "toward_zero", rz_e8m0, None),
                # Unsigned, so the same as toward_zero.
                (f32, e8m0, "toward_negative", rz_e8m0, None),
                (f64, e8m0, "toward_positive", r"cvt\.rp\.f32\.f64", None),
            ]
        for src, dst, mode, present, absent in expectations:
            with self.subTest(src=src, dst=dst, mode=mode):
                x = _inputs(src).cuda()

                def fn(x):
                    return x.to(dst, round=mode)

                actual, ptx, code = _compile_and_get_ptx(fn, x)
                self.assertSameValues(actual, fn(x.cpu()))
                self.assertTrue(ptx, "no PTX")
                self.assertPTX(ptx, present, absent)
                if absent is None:
                    # Inductor's instruction, rather than Triton's conversion.
                    self.assertIn("tl.inline_asm_elementwise('cvt.", code)

    def test_fused_instructions(self):
        # Packed in a kernel fused with a reduction.
        if not ptx_cvt.triton_version_is_sufficient():
            self.skipTest("Inductor follows plans from Triton 3.8")
        if _cuda_capability() < 100:
            self.skipTest("cvt.rp.ue8m0x2.f32 needs sm_100")

        def fn(x):
            scale = x.abs().amax(dim=-1, keepdim=True)
            return scale, (x - scale).to(torch.float8_e8m0fnu, round="toward_positive")

        x = torch.randn(1024, 512, device="cuda")
        (scale, actual), ptx, _ = _compile_and_get_ptx(fn, x)
        expected = (x - scale).cpu().to(torch.float8_e8m0fnu, round="toward_positive")
        self.assertSameValues(actual, expected)
        fused = [p for p in ptx if "max.f32" in p or "max.NaN.f32" in p]
        self.assertPTX(fused, r"cvt\.rp\.ue8m0x2\.f32" + PACKED)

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
        # write to the kernel. (round= cannot appear there: combine functions
        # may only use ops tagged pointwise.) This combine function is
        # associative, as the rounding is monotonic and idempotent.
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
        helper = code[code.index("def _triton_helper_fn") :]
        self.assertIn('"to_odd"', helper[: helper.index("@triton.jit")])
        self.assertEqual(actual, fn(x), atol=0, rtol=0)


# Inductor falls back to eager for MPS and XPU, which have no _to_dtype_rounded
# kernel (and Triton on XPU still rounds float64 to float16 and bfloat16 through
# float32).
instantiate_device_type_tests(
    TestRoundedConversionInductor, globals(), except_for=("mps", "xpu")
)

if __name__ == "__main__":
    run_tests()
