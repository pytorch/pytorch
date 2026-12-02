# Owner(s): ["module: dsl-native-ops"]

import math
import unittest
from unittest import mock

import torch
import torch.backends.python_native as pn
from torch._native.triton import ptx_cvt
from torch._native.triton.ptx_cvt import plan
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


MODES = ("to_nearest_even", "toward_zero", "toward_positive", "toward_negative")
FLOAT8 = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e8m0fnu,
    torch.float8_e5m3fnu,
)
PAIRS = [
    (torch.float64, torch.float32),
    (torch.float64, torch.float16),
    (torch.float64, torch.bfloat16),
    *[(torch.float64, dst) for dst in FLOAT8],
    (torch.float32, torch.float16),
    (torch.float32, torch.bfloat16),
    *[(torch.float32, dst) for dst in FLOAT8],
    (torch.float16, torch.bfloat16),
    (torch.bfloat16, torch.float16),
    *[(src, dst) for src in (torch.float16, torch.bfloat16) for dst in FLOAT8],
]


def _pair_name(pair):
    src, dst = pair
    return f"{str(src).removeprefix('torch.')}_to_{str(dst).removeprefix('torch.')}"


def _boundaries(src, dst):
    """dst's finite values, the midpoints between them and the one past the
    largest (where IEEE rounding to nearest overflows), with their neighbors in
    src, and their negations."""
    int_dtype = torch.uint8 if dst.itemsize == 1 else torch.int16
    bits = torch.arange(1 << (8 * dst.itemsize), dtype=torch.int32).to(int_dtype)
    values = bits.view(dst).double()
    values = values[values.isfinite()].abs().unique()
    # Half the spacing of the largest value's binade past it, where rounding to
    # nearest overflows.
    spacing = torch.finfo(dst).eps * 2.0 ** math.floor(math.log2(values[-1]))
    past = values[-1:] + spacing / 2
    points = torch.cat([values, (values[1:] + values[:-1]) / 2, past]).to(src)
    up = points.nextafter(torch.tensor(math.inf, dtype=src))
    down = points.nextafter(torch.zeros((), dtype=src))
    near = torch.cat([points, up, down])
    return torch.cat([near, -near])


def _inputs(src, dst):
    """Every float16 and bfloat16 value; for float32, random bits; for float64,
    random values near float32's range, and random float32 values and their
    neighboring float64 values; and, from float32 and float64 to dtypes of 16
    bits or fewer, _boundaries."""
    if src in (torch.float16, torch.bfloat16):
        bits = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
        return bits.view(src)
    bits = torch.randint(-(2**31), 2**31 - 1, (1 << 20,), dtype=torch.int32)
    f32 = bits.view(torch.float32)
    boundaries = torch.empty(0, dtype=src)
    if dst.itemsize <= 2:
        boundaries = _boundaries(src, dst)
    if src == torch.float32:
        return torch.cat([f32, boundaries])
    exponents = torch.randint(1023 - 160, 1023 + 160, (1 << 20,), dtype=torch.int64)
    mantissas = torch.randint(0, 2**52, (1 << 20,), dtype=torch.int64)
    signs = torch.randint(0, 2, (1 << 20,), dtype=torch.int64) << 63
    random = (signs | (exponents << 52) | mantissas).view(torch.float64)
    near = f32.double().view(torch.int64) + torch.randint(-2, 3, (1 << 20,))
    return torch.cat([random, near.view(torch.float64), boundaries])


def _strided(x):
    strided = torch.empty(2 * x.numel(), dtype=x.dtype, device=x.device)[::2]
    return strided.copy_(x)


def _capability():
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def _skip_reason():
    """Why the override cannot register here, if it cannot: only environmental
    facts, as whether it did is test_override_is_registered's to check."""
    if not TEST_CUDA or torch.version.hip:
        return "requires CUDA"
    from torch._native import triton_utils as tu

    if tu.check_native_jit_disabled():
        return "native DSL overrides are disabled via TORCH_DISABLE_NATIVE_JIT"
    if not tu.runtime_available() or not tu._version_is_sufficient():
        return "a supported Triton is not installed"
    if not ptx_cvt.triton_version_is_sufficient():
        return "the override needs Triton 3.8"
    return None


@unittest.skipIf(_skip_reason() is not None, _skip_reason() or "")
class TestToDtypeRoundedTriton(TestCase):
    hw_classification = HardwareClassification.CUDA

    def assertSameBits(self, actual, expected):
        # NaN's encoding is unspecified (see Tensor.to).
        nan = actual.float().isnan()
        self.assertEqual(nan, expected.float().isnan())
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[actual.itemsize]
        self.assertEqual(actual.view(bits)[~nan], expected.view(bits)[~nan])

    def test_override_is_registered(self):
        self.assertIn("_to_dtype_rounded.out", pn.get_dsl_operations("triton"))

    @parametrize("pair", PAIRS, name_fn=_pair_name)
    def test_matches_cuda_kernel(self, pair):
        # Contiguous tensors take the Triton kernel where it has a plan; the
        # same values in a strided view fall back to the CUDA kernel of
        # aten._to_dtype_rounded.
        src, dst = pair
        x = _inputs(src, dst).cuda()
        from torch._native.ops.to_dtype_rounded import triton_kernels

        for mode in MODES:
            with self.subTest(mode=mode):
                planned = plan(src, dst, mode, (_capability(),)) is not None
                with mock.patch.object(
                    triton_kernels,
                    "to_dtype_rounded",
                    wraps=triton_kernels.to_dtype_rounded,
                ) as kernel:
                    actual = x.to(dst, round=mode)
                    self.assertEqual(kernel.call_count, int(planned))
                    expected = _strided(x).to(dst, round=mode)
                    self.assertEqual(kernel.call_count, int(planned))
                self.assertSameBits(actual, expected)

    def test_dense_layouts(self):
        # Dense tensors that are not contiguous take the Triton kernel too, as
        # the result gets the same strides; the same values in a strided view
        # take the ATen kernel. float32 -> float16 has a plan on every GPU.
        from torch._native.ops.to_dtype_rounded import triton_kernels

        x = torch.randn(64, 3, 8, 16, device="cuda")
        layouts = {
            "transposed": x.flatten(1).t(),
            "channels_last": x.contiguous(memory_format=torch.channels_last),
        }
        for name, y in layouts.items():
            with self.subTest(layout=name):
                values = _strided(y.contiguous().flatten())
                with mock.patch.object(
                    triton_kernels,
                    "to_dtype_rounded",
                    wraps=triton_kernels.to_dtype_rounded,
                ) as kernel:
                    actual = y.to(torch.float16, round="toward_positive")
                    self.assertEqual(kernel.call_count, 1)
                    expected = values.to(torch.float16, round="toward_positive")
                    self.assertEqual(kernel.call_count, 1)
                self.assertEqual(actual.stride(), y.stride())
                self.assertSameBits(actual.contiguous().flatten(), expected)

    def test_size_one_strides(self):
        # The strides of size-1 dims don't change the memory order: an out=
        # tensor whose size-1 dim has another stride takes the Triton kernel.
        from torch._native.ops.to_dtype_rounded import triton_kernels

        x = torch.randn(1, 16, 8, device="cuda").transpose(1, 2)
        storage = torch.empty(128, device="cuda", dtype=torch.float16)
        out = storage.as_strided(x.shape, (5, 1, 8))
        self.assertNotEqual(out.stride(), x.stride())
        values = _strided(x.contiguous().flatten())
        with mock.patch.object(
            triton_kernels, "to_dtype_rounded", wraps=triton_kernels.to_dtype_rounded
        ) as kernel:
            torch.ops.aten._to_dtype_rounded.out(
                x, torch.float16, "toward_positive", out=out
            )
            self.assertEqual(kernel.call_count, 1)
            expected = values.to(torch.float16, round="toward_positive")
        self.assertSameBits(out.contiguous().flatten(), expected)

    @parametrize("cc", [80, 89, 90])
    def test_plans_of_older_gpus(self, cc):
        # Their instructions exist here too: none is family-specific before
        # sm_100.
        if cc > _capability():
            self.skipTest(f"requires sm_{cc}")
        from torch._native.ops.to_dtype_rounded import triton_kernels

        planned = 0
        for src, dst in PAIRS:
            x = _inputs(src, dst).cuda()
            for mode in MODES:
                if plan(src, dst, mode, (cc,)) is None:
                    continue
                planned += 1
                with self.subTest(pair=_pair_name((src, dst)), mode=mode):
                    actual = torch.empty_like(x, dtype=dst)
                    triton_kernels.to_dtype_rounded(x, actual, mode, (cc,))
                    self.assertSameBits(actual, _strided(x).to(dst, round=mode))
        self.assertGreater(planned, 0)

    def test_float8_e5m3fnu_compiles_for_sm_107(self):
        # Its instructions need sm_107f, which CI lacks: compile the kernel for
        # sm_107 (which runs ptxas) without running it.
        from collections import defaultdict

        import triton
        from triton.backends.compiler import GPUTarget
        from triton.runtime.jit import JITFunction

        from torch._native.ops.to_dtype_rounded import triton_kernels

        if ptx_cvt.triton_ptx_version(107) < 94:
            self.skipTest("cvt with .ue5m3x2 needs PTX ISA 9.4")
        compiled = []
        run = JITFunction.run

        def warmup(fn, *args, grid, warmup, **kwargs):
            compiled.append(run(fn, *args, grid=grid, warmup=True, **kwargs))

        jit = triton_kernels._to_dtype_rounded_kernel.jit_kernel
        driver = triton.runtime.driver.active
        sm_107 = GPUTarget("cuda", 107, 32)
        roundings = {"to_nearest_even": "rn", "toward_positive": "rp"}
        for src in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(1024, device="cuda").to(src)
            out = torch.empty_like(x, dtype=torch.float8_e5m3fnu)
            for mode in MODES:
                # The kernel keeps the target of each device, so a new cache
                # for sm_107, which leaves the GPU's alone.
                caches = defaultdict(jit.create_binder)
                with (
                    self.subTest(src=src, mode=mode),
                    mock.patch.object(jit, "device_caches", caches),
                    mock.patch.object(driver, "get_current_target", lambda: sm_107),
                    mock.patch.object(JITFunction, "run", warmup),
                ):
                    triton_kernels.to_dtype_rounded(x, out, mode, (107,))
                    rounding = roundings.get(mode, "rz")
                    cvt = rf"cvt\.{rounding}\.satfinite\.ue5m3x2\."
                    self.assertRegex(compiled[-1].asm["ptx"], cvt)


class TestToDtypeRoundedPlans(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_plans_need_ptx_versions(self):
        # Triton's code has the PTX version of its ptxas, which can be older
        # than the instructions (e.g. 8.8 for sm_100 with Triton 3.6).
        def plan_at(ptx, *args):
            plan.cache_clear()
            with mock.patch.object(ptx_cvt, "triton_ptx_version", lambda cc: ptx):
                return plan(*args)

        self.addCleanup(plan.cache_clear)
        # cvt.rn.satfinite.e4m3x2.bf16x2 needs PTX 9.1, and otherwise the
        # values are widened.
        bf16_e4m3 = (torch.bfloat16, torch.float8_e4m3fn, "to_nearest_even", (100,))
        self.assertEqual(plan_at(91, *bf16_e4m3)[0].src, torch.bfloat16)
        self.assertEqual(plan_at(90, *bf16_e4m3)[0].src, torch.float32)
        # The ue8m0x2 forms need PTX 8.6, the ue5m3x2 ones 9.4.
        e8m0 = (torch.float32, torch.float8_e8m0fnu, "toward_positive", (100,))
        self.assertIsNotNone(plan_at(86, *e8m0))
        self.assertIsNone(plan_at(85, *e8m0))
        e5m3 = (torch.float32, torch.float8_e5m3fnu, "toward_zero", (107,))
        self.assertIsNotNone(plan_at(94, *e5m3))
        self.assertIsNone(plan_at(93, *e5m3))


instantiate_parametrized_tests(TestToDtypeRoundedTriton)


if __name__ == "__main__":
    run_tests()
