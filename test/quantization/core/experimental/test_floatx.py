# Owner(s): ["oncall: quantization"]

import copy
import ctypes
import math
import struct
import unittest

import torch
from torch._inductor.utils import run_and_get_code
from torch._prims_common import _packed_shell_float_dtypes, _uncastable_shell_dtypes
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing import FileCheck
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfCUDA,
    dtypesIfMPS,
    dtypesIfXPU,
    instantiate_device_type_tests,
    onlyCPU,
    onlyCUDA,
    onlyMPS,
)
from torch.testing._internal.common_quantized import (
    _float32_to_float6_e2m3fn_x4,
    _float6_e2m3fn_x4_to_float32,
    pack_uint6,
    unpack_uint6,
)
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    HardwareClassification,
    IS_WINDOWS,
    parametrize,
    run_tests,
    subtest,
    TemporaryFileName,
    TestCase,
)


FLOAT8_DTYPES = [
    torch.float8_e5m2,
    torch.float8_e5m2fnuz,
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e8m0fnu,
    torch.float8_e5m3fnu,
]

CUDA_FLOAT8_DTYPES = [
    torch.float8_e5m2,
    torch.float8_e4m3fn,
    torch.float8_e8m0fnu,
    torch.float8_e5m3fnu,
]
MPS_FLOAT8_DTYPES = [torch.float8_e4m3fn, torch.float8_e8m0fnu]
# torch-xpu-ops has no copy kernel for float8_e5m3fnu yet
XPU_FLOAT8_DTYPES = [d for d in FLOAT8_DTYPES if d is not torch.float8_e5m3fnu]

# The following information are not yet provided by torch.finfo.

MANTISSA_BITS = {
    torch.float8_e5m2: 2,
    torch.float8_e5m2fnuz: 2,
    torch.float8_e4m3fn: 3,
    torch.float8_e4m3fnuz: 3,
    torch.float8_e8m0fnu: 0,
    torch.float8_e5m3fnu: 3,
}

# As in np.finfo(dtype).minexp
MINEXP = {
    torch.float8_e5m2: -14,
    torch.float8_e5m2fnuz: -15,
    torch.float8_e4m3fn: -6,
    torch.float8_e4m3fnuz: -7,
    torch.float8_e8m0fnu: -127,
    torch.float8_e5m3fnu: -14,
}

SPECIAL_NUMBERS = {
    torch.float8_e5m2: [
        ("01111100", float("inf"), "inf"),
        ("11111100", -1.0 * float("inf"), "neg_inf"),
        ("01111101", float("nan"), "nan"),
        ("11111101", float("nan"), "nan"),
        ("01111110", float("nan"), "nan"),
        ("11111110", float("nan"), "nan"),
        ("01111111", float("nan"), "nan"),
        ("11111111", float("nan"), "nan"),
        ("00000000", 0.0, "zero"),
        ("10000000", -0.0, "neg_zero"),
        ("01111011", 57344.0, "max_normal"),
        ("11111011", -57344.0, "neg_max_normal"),
        ("00000100", 2**-14, "min_normal"),
        ("10000100", -1 * (2**-14), "neg_min_normal"),
        ("00000011", 0.75 * (2**-14), "max_subnorm"),
        ("10000011", -0.75 * (2**-14), "neg_max_subnorm"),
        ("00000001", 2**-16, "min_subnorm"),
        ("10000001", -1 * (2**-16), "neg_min_subnorm"),
    ],
    torch.float8_e5m2fnuz: [
        ("10000000", float("nan"), "nan"),
        ("00000000", 0.0, "zero"),
        ("00000000", -0.0, "neg_zero"),
        ("01111111", 57344.0, "max_normal"),
        ("11111111", -57344.0, "neg_max_normal"),
        ("00000100", 2**-15, "min_normal"),
        ("10000100", -1 * (2**-15), "neg_min_normal"),
        ("00000011", 0.75 * (2**-15), "max_subnorm"),
        ("10000011", -0.75 * (2**-15), "neg_max_subnorm"),
        ("00000001", 0.25 * (2**-15), "min_subnorm"),
        ("10000001", -0.25 * (2**-15), "neg_min_subnorm"),
    ],
    torch.float8_e4m3fn: [
        ("01111111", float("nan"), "nan"),
        ("11111111", float("nan"), "nan"),
        ("00000000", 0.0, "zero"),
        ("10000000", -0.0, "neg_zero"),
        ("01111110", 448.0, "max_normal"),
        ("11111110", -448.0, "neg_max_normal"),
        ("00001000", 2**-6, "min_normal"),
        ("10001000", -1 * (2**-6), "neg_min_normal"),
        ("00000111", 0.875 * (2**-6), "max_subnorm"),
        ("10000111", -0.875 * (2**-6), "neg_max_subnorm"),
        ("00000001", 2**-9, "min_subnorm"),
        ("10000001", -1 * (2**-9), "neg_min_subnorm"),
    ],
    torch.float8_e4m3fnuz: [
        ("10000000", float("nan"), "nan"),
        ("00000000", 0.0, "zero"),
        ("00000000", -0.0, "neg_zero"),
        ("01111111", 240.0, "max_normal"),
        ("11111111", -240.0, "neg_max_normal"),
        ("00001000", 2**-7, "min_normal"),
        ("10001000", -1 * (2**-7), "neg_min_normal"),
        ("00000111", 0.875 * (2**-7), "max_subnorm"),
        ("10000111", -0.875 * (2**-7), "neg_max_subnorm"),
        ("00000001", 0.125 * (2**-7), "min_subnorm"),
        ("10000001", -0.125 * (2**-7), "neg_min_subnorm"),
    ],
    torch.float8_e8m0fnu: [
        ("00000000", float(2**-127), "smallest_number"),
        ("11111110", float(2**127), "largest_number"),
        ("01111110", 0.5, "zero_point_five"),
        ("01111111", 1.0, "one"),
        ("10000000", 2.0, "two"),
        ("11111111", float("nan"), "nan"),
    ],
    torch.float8_e5m3fnu: [
        ("00000000", 0.0, "zero"),
        ("00000001", 2**-17, "min_subnorm"),
        ("00000111", 0.875 * (2**-14), "max_subnorm"),
        ("00001000", 2**-14, "min_normal"),
        ("01111000", 1.0, "one"),
        ("11111000", 65536.0, "min_exponent_31"),
        ("11111110", 114688.0, "max_normal"),
        ("11111111", float("nan"), "nan"),
    ],
}

FLOAT8_DTYPES_WITH_INF = [torch.float8_e5m2]

FLOAT8_DTYPES_SATURATE_ON_OVERFLOW = [torch.float8_e4m3fn]


def _int_bits_to_float(x):
    y = struct.unpack("!f", struct.pack("!I", x))[0]
    return y


def simulate_fp8_precision(input, variant):
    """Round input (as float32) to the given float8 datatype variant."""

    # Constants
    dtype = torch.float32
    int_type = torch.int32
    mbits = MANTISSA_BITS[variant]
    minexp = MINEXP[variant]  # ml_dtypes.finfo(variant).

    input = input.to(dtype)

    # Extract bitfield components
    signs = torch.sign(input)
    input_int = torch.abs(input).view(int_type)

    exponent_bits = (input_int & 0x7F800000) >> 23
    mantissa_bits = input_int & 0x007FFFFF

    exponent_base = exponent_bits - 0x7F

    # Add implicit leading 1 to mantissas, i.e. create 1.mmmmmmmm
    f32_is_normal = exponent_bits != 0
    mantissa_val_base = f32_is_normal * 0x00800000 + mantissa_bits

    # Shift mantissa to match minimum exponent - denormals in the lower
    # precision dtype remain normal in the higher precision dtype
    denormal_bits = torch.maximum(
        minexp - exponent_base, torch.tensor(0, dtype=int_type)
    )
    mantissa_val = mantissa_val_base >> denormal_bits
    exponent = exponent_base + denormal_bits

    # Round off mantissas
    last_unrounded_bit = 1 << (23 - mbits)
    rounding_mask = last_unrounded_bit - 1
    mantissa_val_rounded = (mantissa_val + (rounding_mask >> 1)) & ~rounding_mask

    # Round ties to nearest even
    ties = (mantissa_val & rounding_mask) == (last_unrounded_bit >> 1)
    is_odd = (mantissa_val_rounded & last_unrounded_bit) != 0
    mantissa_val_rounded += (ties & is_odd) * last_unrounded_bit

    # Re-compose mantissa and exponent
    vals = (mantissa_val_rounded * 2.0 ** (-23 + exponent)).to(dtype)

    # Replace overflows: inf for types that have it, saturate to max for types
    # that use satfinite semantics, NaN otherwise
    overflow = vals > torch.finfo(variant).max
    if variant in FLOAT8_DTYPES_WITH_INF:
        vals[overflow] = torch.inf
    elif variant in FLOAT8_DTYPES_SATURATE_ON_OVERFLOW:
        vals[overflow] = torch.finfo(variant).max
    else:
        vals[overflow] = torch.nan

    return vals * signs


def _round_e8m0(x):
    """The power of two nearest to x >= 0, with ties going up (e8m0 has no
    mantissa bits to be even), or NaN beyond e8m0's range. e8m0 has no zero, so
    values below 2**-127 become 2**-127."""
    if not math.isfinite(x):
        return math.nan
    if x == 0:
        return 2.0**-127
    m, e = math.frexp(x)  # x = m * 2**e with 0.5 <= m < 1
    rounded = 2.0**e if m >= 0.75 else 2.0 ** (e - 1)
    if rounded > 2.0**127:
        return math.nan
    if rounded < 2.0**-127:
        return 2.0**-127
    return rounded


ROUND_TRIP_TEST_CASES = (
    # A general 'soak test'.
    subtest(
        lambda dtype, device: torch.rand((100, 100), device=device)
        * torch.finfo(dtype).max,
        name="soak",
    ),
    # A range below the smallest normal in the lower precision type, to ensure
    # these are rounded correctly to their nearest subnormal in that type.
    subtest(
        lambda dtype, device: torch.rand(1000, device=device)
        * 2
        * torch.finfo(dtype).smallest_normal,
        name="subnormals",
    ),
    # A range of integers to exert rounding to nearest even.
    subtest(
        lambda dtype, device: torch.arange(
            int(torch.finfo(dtype).max), dtype=torch.int, device=device
        ),
        name="rte",
    ),
    # Values around max.
    subtest(
        lambda dtype, device: torch.finfo(dtype).max
        + (torch.finfo(dtype).eps * torch.finfo(dtype).max)
        * torch.arange(-3, 3, 0.25, device=device),
        name="extremes",
    ),
)


class TestFloat8Dtype(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_creation_with_zeros(self, dtype, device):
        """Sanity test, round-trip casting of zeros."""
        x8 = torch.zeros(8, dtype=dtype, device=device)
        if dtype is torch.float8_e8m0fnu:
            # zeros are not supported for this dtype, values get clamped
            # to 2 ^ -127
            x = torch.full((8,), 2**-127, dtype=torch.float, device=device)
            self.assertEqual(x, x8.float(), atol=0, rtol=0)
        else:
            x = torch.zeros(8, dtype=torch.float, device=device)
            self.assertEqual(x, x8.float(), atol=0, rtol=0)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    @parametrize("get_input", ROUND_TRIP_TEST_CASES)
    def test_cast_round_trip(self, dtype, get_input, device):
        """Numerical test of float8 conversion, by performing a round-trip cast
        to the float8 dtype and back to float32, comparing against simulated
        lower precision."""
        if dtype in (torch.float8_e8m0fnu, torch.float8_e5m3fnu):
            self.skipTest(f"numerics for {dtype} are tested elsewhere")

        x = get_input(dtype, device)
        x = torch.cat((x, -x))
        x8 = x.to(dtype)
        x8_simulated = simulate_fp8_precision(x, dtype)
        self.assertEqual(x8_simulated, x8.float())

    def test_float8_e8m0fnu_rounding(self, device):
        """
        For every possible e8m0 exponent (256 options) and for every possible
        g, r, s bits of the float32 mantissa, verify that casting from float32
        to e8m0 rounds to nearest, with ties going up.

        Note: this code is morally similar to `test_cast_round_trip`, but
        IMO simpler to special case e8m0 here.
        """

        for biased_exponent in range(256):
            # iterate through all the possible options of guard, round, sticky bits
            # for the current exponent
            for grs in range(8):
                # create a positive floating point number with the specified exponent
                # and mantissa guard, round, sticky bits
                uint32_t_start = (biased_exponent << 23) + (grs << 20)
                fp32_start = _int_bits_to_float(uint32_t_start)

                fp32_pt_start = torch.full(
                    (1,), fp32_start, device=device, dtype=torch.float
                )
                # Compared as bits: 2^-127, the smallest e8m0 value, is a float32
                # subnormal.
                rounded = _round_e8m0(fp32_start)
                expected = 0xFF if math.isnan(rounded) else math.frexp(rounded)[1] + 126
                actual = fp32_pt_start.to(torch.float8_e8m0fnu).view(torch.uint8).item()

                self.assertEqual(
                    expected,
                    actual,
                    lambda msg: f"{msg}\nexpected: {expected}, actual: {actual}",
                    atol=0,
                    rtol=0,
                )

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_special_numbers(self, dtype, device):
        """Test special numbers."""

        def compare_binary_with_decimal(binary, decimal, number_name, dtype, device):
            bits_int = int(binary, 2)
            tensor_int = torch.tensor([bits_int], dtype=torch.uint8, device=device)
            tensor_fp8 = tensor_int.view(dtype)
            if number_name == "nan":
                if not tensor_fp8.isnan():
                    raise AssertionError(
                        f"Expected NaN for {number_name}, got {tensor_fp8}"
                    )
            else:
                tensor_fp32 = tensor_fp8.float()
                ref_tensor_fp32 = torch.tensor(
                    [decimal], dtype=torch.float, device=device
                )
                self.assertEqual(tensor_fp32, ref_tensor_fp32, atol=0, rtol=0)

        for number in SPECIAL_NUMBERS[dtype]:
            compare_binary_with_decimal(*number, dtype, device)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_type_promotion_fails(self, dtype, device):
        """Test that float8 is not promoted to higher precision Float Type."""
        for other_dtype in [
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ]:
            if other_dtype == torch.float64 and self.device_type == "mps":
                continue  # MPS does not support float64
            x = torch.randn(8, device=device).to(dtype)
            y = torch.randn(8, device=device).to(other_dtype)
            with self.assertRaisesRegex(
                RuntimeError, "Promotion for Float8 Types is not supported"
            ):
                x + y

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_empty(self, dtype, device):
        with DeterministicGuard(torch.are_deterministic_algorithms_enabled()):
            for use_deterministic in (True, False):
                torch.use_deterministic_algorithms(use_deterministic)
                torch.empty(4, 4, device=device, dtype=dtype)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_to_string(self, dtype, device):
        x = torch.empty(4, 4, device=device, dtype=dtype)
        str(x)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_finfo(self, dtype, device):
        torch.finfo(dtype)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_cat(self, dtype, device):
        x1 = torch.empty(4, 4, device=device, dtype=dtype)
        x2 = torch.empty(4, 4, device=device, dtype=dtype)
        torch.cat([x1, x2])

    @onlyMPS
    @dtypes(*MPS_FLOAT8_DTYPES)
    def test_data_movement_mps(self, dtype, device):
        """Data movement ops move the bits, so they match the same op on uint8 codes."""
        codes = torch.randint(0, 256, (6, 8), dtype=torch.uint8)
        x = codes.to(device).view(dtype)
        idx = torch.tensor([[1, 0], [7, 3], [2, 4], [0, 5], [6, 7], [4, 1]])

        def check(fn):
            self.assertEqual(fn(x).view(torch.uint8).cpu(), fn(codes), atol=0, rtol=0)

        check(lambda t: torch.cat([t.t(), t.t()], dim=1))
        check(lambda t: t.gather(1, idx.to(t.device)))
        check(lambda t: t.clone().scatter_(1, idx.to(t.device), t[:, :2]))
        one = torch.tensor(1.0).to(dtype).view(torch.uint8).item()
        self.assertEqual(
            torch.nn.functional.pad(x, (1, 2), value=1.0).view(torch.uint8).cpu(),
            torch.nn.functional.pad(codes, (1, 2), value=one),
            atol=0,
            rtol=0,
        )
        self.assertEqual(x[2, 3].item(), codes.view(dtype)[2, 3].item(), atol=0, rtol=0)

    @dtypes(*FLOAT8_DTYPES)
    @dtypesIfXPU(*XPU_FLOAT8_DTYPES)
    @dtypesIfCUDA(*CUDA_FLOAT8_DTYPES)
    @dtypesIfMPS(*MPS_FLOAT8_DTYPES)
    def test_save_load(self, dtype, device):
        x1 = torch.randint(0, 10, (4, 4), device=device, dtype=torch.uint8).view(dtype)
        with TemporaryFileName() as fname:
            torch.save(x1, fname)
            x1_save_load = torch.load(fname)
            torch.testing.assert_close(x1, x1_save_load, atol=0, rtol=0)


class TestFloat4Dtype(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    # TODO(#146647): make the testing generic for shell dtypes
    def test_float4_e2m1fn_x2(self, device):
        # can create a tensor of dtype float4
        x1 = torch.empty(4096, 4096, device=device, dtype=torch.float4_e2m1fn_x2)

        # can create a string (so printing will work)
        str(x1)

        # can view float4_e2m1fn_x2 as uint8
        x2 = x1.view(torch.uint8)

        # can view uint8 as float4_e2m1fn_x2
        x2.view(torch.float4_e2m1fn_x2)

        # can do equality comparisons
        x3 = copy.deepcopy(x1)
        self.assertEqual(x1, x3, atol=0, rtol=0)

        # can call contiguous on a dim1 slice (calls `copy_` under the hood)
        x1[:, 0:2048].contiguous()

    def test_float4_e2m1fn_x2_bytes(self, device):
        # Comparisons and copies run on the device and act on the packed bytes
        codes = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
        other = codes.clone()
        other[3, 5] ^= 0x10
        x = codes.to(device).view(torch.float4_e2m1fn_x2)
        y = other.to(device).view(torch.float4_e2m1fn_x2)
        self.assertEqual((x == y).cpu(), codes == other)
        self.assertEqual((x != y).cpu(), codes != other)
        self.assertEqual((x.t() == x.t().contiguous()).cpu().all(), True)

        def bits(t):
            return t.view(torch.uint8).cpu()

        self.assertEqual(bits(x[:, 0:16].contiguous()), codes[:, 0:16])
        self.assertEqual(bits(x.t().contiguous()), codes.t())
        self.assertEqual(bits(x[::2, 1::3].cpu()), codes[::2, 1::3])
        self.assertEqual(
            bits(torch.cat([x.t(), x.t()], dim=1)), torch.cat([codes.t(), codes.t()], 1)
        )

    def test_float4_e2m1fn_x2_mixed_compare_raises(self, device):
        # Comparing float4 with another dtype needs a cast, which is not defined
        x = torch.zeros(4, dtype=torch.uint8, device=device).view(
            torch.float4_e2m1fn_x2
        )
        others = (
            True,
            1,
            0.5,
            torch.tensor(5, dtype=torch.uint8, device=device),
            torch.tensor(1.0, device=device).to(torch.float8_e4m3fn),
        )
        for other in others:
            for op in (torch.eq, torch.ne):
                with self.assertRaisesRegex(NotImplementedError, "is not supported"):
                    op(x, other)

    def test_cast_raises_on_host(self, device):
        # Casting to or from fp4x2 used to device-assert on CUDA, poisoning the
        # context; it must raise on the host instead.
        x_f4 = torch.zeros(4, 8, dtype=torch.uint8, device=device).view(
            torch.float4_e2m1fn_x2
        )
        msg = r"view\(torch.uint8\) and unpack"
        for dtype in (torch.float32, torch.bfloat16, torch.uint8, torch.float8_e4m3fn):
            with self.assertRaisesRegex(NotImplementedError, msg):
                x_f4.to(dtype)
        with self.assertRaisesRegex(NotImplementedError, msg):
            torch.empty(4, 8, device=device).copy_(x_f4)
        with self.assertRaisesRegex(NotImplementedError, msg):
            torch.zeros(4, 8, device=device).to(torch.float4_e2m1fn_x2)
        # zero-element casts are rejected too, rather than silently succeeding
        with self.assertRaisesRegex(NotImplementedError, msg):
            torch.empty(0, dtype=torch.float4_e2m1fn_x2, device=device).float()
        # the device is still usable afterwards
        self.assertEqual((torch.ones(3, device=device) + 1).sum().item(), 6)

    def test_cast_raises_when_tracing(self, device):
        # Meta, FakeTensor, the prims decomposition, and Dynamo tracing must
        # reject the same casts as eager instead of tracing them.
        msg = r"view\(torch.uint8\) and unpack"
        x_meta = torch.empty(4, 8, dtype=torch.float4_e2m1fn_x2, device="meta")
        with self.assertRaisesRegex(NotImplementedError, msg):
            x_meta.to(torch.float32)
        with FakeTensorMode():
            x_fake = torch.empty(4, 8, dtype=torch.float4_e2m1fn_x2, device=device)
            with self.assertRaisesRegex(NotImplementedError, msg):
                x_fake.to(torch.float32)
            with self.assertRaisesRegex(NotImplementedError, msg):
                torch.empty(4, 8, device=device).copy_(x_fake)
            with self.assertRaisesRegex(NotImplementedError, msg):
                torch.ops.prims.convert_element_type(x_fake, torch.float32)
        x = torch.zeros(4, 8, dtype=torch.uint8, device=device).view(
            torch.float4_e2m1fn_x2
        )
        torch._dynamo.reset()
        # fullgraph, so a graph break cannot fall back to the eager check
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(
                lambda t: t.to(torch.float32), backend="eager", fullgraph=True
            )(x)

    @onlyCPU
    def test_shell_dtype_lists_match(self, device):
        # The prims check mirrors the C++ copy_ check; keep their dtype sets equal.
        quantized = {
            torch.qint8,
            torch.qint32,
            torch.quint8,
            torch.quint4x2,
            torch.quint2x4,
        }
        dtypes = {d for d in vars(torch).values() if isinstance(d, torch.dtype)}
        for dtype in dtypes - quantized - {torch.float32}:
            meta = torch.empty(2, dtype=dtype, device="meta")
            meta_f32 = torch.empty(2, device="meta")
            for cast in (lambda: meta.to(torch.float32), lambda: meta_f32.to(dtype)):
                try:
                    cast()
                    rejected = False
                except NotImplementedError:
                    rejected = True
                self.assertEqual(
                    rejected, dtype in _uncastable_shell_dtypes, msg=str(dtype)
                )

    def test_f4_save_load(self, device):
        x1 = torch.randint(0, 10, (4, 4), device=device, dtype=torch.uint8).view(
            torch.float4_e2m1fn_x2
        )
        with TemporaryFileName() as fname:
            torch.save(x1, fname)
            x1_save_load = torch.load(fname)
            # TODO(#146647): make this and all other shell dtypes support equality
            # comparison
            torch.testing.assert_close(
                x1.view(torch.uint8), x1_save_load.view(torch.uint8), atol=0, rtol=0
            )


def _e5m3fnu_decode_lut():
    """float64 values of all 256 e5m3fnu codes, from the format definition."""
    values = []
    for code in range(256):
        exponent, mantissa = code >> 3, code & 0b111
        if code == 0xFF:
            values.append(float("nan"))
        elif exponent == 0:
            values.append(math.ldexp(mantissa / 8, -14))
        else:
            values.append(math.ldexp(1 + mantissa / 8, exponent - 15))
    return torch.tensor(values, dtype=torch.float64)


def _e5m3fnu_encode_reference(x):
    """Round-to-nearest-even encode of float64 `|x|` by searching the decode LUT:
    the sign is ignored, NaN maps to NaN, values above the max saturate."""
    x = x.abs()
    lut = _e5m3fnu_decode_lut()[:255]
    dist = (x.unsqueeze(-1) - lut).abs()
    min_dist = dist.min(dim=-1, keepdim=True).values
    candidates = (dist == min_dist).nonzero()
    codes = torch.full(x.shape, -1, dtype=torch.int64)
    for row, code in candidates.tolist():
        # ties go to the even code, i.e. the even mantissa
        if codes[row] == -1 or code % 2 == 0:
            codes[row] = code
    codes[x > lut[-1]] = 0xFE
    codes[x.isnan()] = 0xFF
    return codes.to(torch.uint8)


class TestFloat8E5M3FNU(TestCase):
    dtype = torch.float8_e5m3fnu

    def test_decode_all_codes(self, device):
        codes = torch.arange(256, dtype=torch.uint8, device=device)
        actual = codes.view(self.dtype).to(torch.float64)
        self.assertEqual(actual.cpu(), _e5m3fnu_decode_lut(), atol=0, rtol=0)
        self.assertTrue(codes.view(self.dtype).isnan()[0xFF])
        self.assertEqual(codes.view(self.dtype).isnan().sum().item(), 1)

    @parametrize("src_dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_encode(self, device, src_dtype):
        lut = _e5m3fnu_decode_lut()
        finite = lut[:255]
        mids = (finite[:-1] + finite[1:]) / 2
        x = torch.cat(
            (
                finite,
                mids,
                torch.tensor(
                    [
                        2**-18,  # tie between zero and the min subnormal
                        2**-19,
                        2**-30,
                        2**-130,  # float32 subnormal
                        118784.0,  # tie between max (even) and the next code
                        114689.0,
                        118785.0,
                        2.0**100,
                        float("inf"),
                        -0.0,
                        -(2**-17),
                        -1.0,
                        -(2.0**100),
                        float("-inf"),
                        float("nan"),
                    ],
                    dtype=torch.float64,
                ),
            )
        ).to(torch.float32)
        # also cover the float32 neighbors of every code and tie
        x = torch.cat(
            (
                x,
                x.nextafter(torch.tensor(-math.inf)),
                x.nextafter(torch.tensor(math.inf)),
            )
        )
        x = x.to(src_dtype)
        expected = _e5m3fnu_encode_reference(x.to(torch.float64))
        actual = x.to(device).to(self.dtype).view(torch.uint8).cpu()
        self.assertEqual(actual, expected, atol=0, rtol=0)

    def test_shell_ops(self, device):
        codes = torch.arange(256, dtype=torch.uint8, device=device)
        x = codes.view(self.dtype)
        self.assertEqual(x.dtype, self.dtype)
        self.assertEqual(x.view(torch.uint8), codes, atol=0, rtol=0)

        def bits(t):
            return t.view(torch.uint8).cpu()

        # copies across devices and layouts preserve the bits
        self.assertEqual(bits(x.cpu().to(device)), codes.cpu(), atol=0, rtol=0)
        self.assertEqual(bits(x.clone()), codes.cpu(), atol=0, rtol=0)
        self.assertEqual(
            bits(x.view(16, 16).t().contiguous()),
            codes.cpu().view(16, 16).t(),
            atol=0,
            rtol=0,
        )
        y = torch.empty(256, dtype=self.dtype, device=device)
        y.copy_(x)
        self.assertEqual(bits(y), codes.cpu(), atol=0, rtol=0)

        # indexing
        idx = torch.tensor([0x78, 0x00, 0xFE, 0xFF], device=device)
        self.assertEqual(bits(x[idx]), idx.cpu().to(torch.uint8), atol=0, rtol=0)
        self.assertEqual(bits(x[1:4]), codes.cpu()[1:4], atol=0, rtol=0)
        self.assertEqual(
            bits(x.index_select(0, idx)), idx.cpu().to(torch.uint8), atol=0, rtol=0
        )

        # creation and fill
        self.assertEqual(bits(torch.zeros(3, dtype=self.dtype, device=device)).sum(), 0)
        full = torch.full((3,), 1.0, dtype=self.dtype, device=device)
        self.assertEqual(bits(full), torch.full((3,), 0x78, dtype=torch.uint8))
        full.fill_(114688.0)
        self.assertEqual(bits(full), torch.full((3,), 0xFE, dtype=torch.uint8))
        # like the other float8 dtypes, the checked Scalar conversion in
        # fill_kernel rejects values below finfo.min (0) instead of following
        # the cast rule (|x|); some fill paths (one-element CPU tensors,
        # integer Scalars) skip that check, as they do for float8_e8m0fnu
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            full.fill_(-1.0)
        t = torch.tensor([0.5, 2.0], dtype=self.dtype, device=device)
        self.assertEqual(bits(t), torch.tensor([0x70, 0x80], dtype=torch.uint8))
        self.assertEqual(t.tolist(), [0.5, 2.0])
        self.assertEqual(t[1].item(), 2.0)

        # equality comparison and printing
        self.assertEqual(x, x.clone(), atol=0, rtol=0)
        self.assertIn("dtype=torch.float8_e5m3fnu", str(t))
        self.assertIn("0.5000", str(t))

    def test_finfo(self, device):
        finfo = torch.finfo(self.dtype)
        self.assertEqual(finfo.bits, 8)
        self.assertEqual(finfo.max, 114688.0)
        self.assertEqual(finfo.min, 0.0)
        self.assertEqual(finfo.smallest_normal, 2**-14)
        self.assertEqual(finfo.eps, 2**-3)
        self.assertFalse(self.dtype.is_signed)
        self.assertTrue(self.dtype.is_floating_point)
        self.assertEqual(self.dtype.itemsize, 1)

    def test_promotion_and_dlpack_fail(self, device):
        x = torch.ones(2, dtype=self.dtype, device=device)
        with self.assertRaisesRegex(
            RuntimeError, "Promotion for Float8 Types is not supported"
        ):
            torch.promote_types(self.dtype, torch.float32)
        with self.assertRaisesRegex(BufferError, "not supported by dlpack"):
            torch.utils.dlpack.to_dlpack(x)


instantiate_device_type_tests(
    TestFloat8Dtype, globals(), allow_mps=True, allow_xpu=True
)
instantiate_device_type_tests(TestFloat8E5M3FNU, globals(), except_for="mps")
instantiate_device_type_tests(
    TestFloat4Dtype, globals(), allow_mps=True, allow_xpu=True
)


def _e2m3_decode_lut():
    """float64 values of all 64 E2M3 codes, from OCP MX v1.0 Section 5.3."""
    values = []
    for code in range(64):
        sign = -1.0 if code & 0b100000 else 1.0
        exponent, mantissa = (code >> 3) & 0b11, code & 0b111
        if exponent == 0:
            values.append(sign * mantissa / 8)
        else:
            values.append(sign * math.ldexp(1 + mantissa / 8, exponent - 1))
    return torch.tensor(values, dtype=torch.float64)


def _as_bytes(x):
    """Each 3-byte element as a trailing dim of 3 uint8 values (any strides)."""
    return x.unsqueeze(-1).view(torch.uint8)


class TestFloat6E2M3FNx4(TestCase):
    dtype = torch.float6_e2m3fn_x4

    def _random(self, *shape, device):
        raw = torch.randint(0, 256, (*shape[:-1], 3 * shape[-1]), dtype=torch.uint8)
        return raw.to(device).view(self.dtype)

    def test_packing_is_little_endian_bitstream(self, device):
        codes = torch.tensor([1, 2, 3, 4], dtype=torch.uint8, device=device)
        self.assertEqual(pack_uint6(codes).tolist(), [0x81, 0x30, 0x10])
        # one value per position, so every byte-boundary crossing is pinned
        for i, expected in enumerate(
            ([0x3F, 0, 0], [0xC0, 0x0F, 0], [0, 0xF0, 0x03], [0, 0, 0xFC])
        ):
            one_hot = torch.zeros(4, dtype=torch.uint8, device=device)
            one_hot[i] = 0x3F
            self.assertEqual(pack_uint6(one_hot).tolist(), expected)
        # the whole buffer is one little-endian bitstream: value i is at bits
        # [6i, 6i + 6), the DLPack sub-byte rule
        codes = torch.randint(0, 64, (8, 64), dtype=torch.uint8, device=device)
        packed = pack_uint6(codes)
        for row, packed_row in zip(codes.tolist(), packed.tolist()):
            stream = int.from_bytes(bytes(packed_row), "little")
            self.assertEqual([(stream >> (6 * i)) & 0x3F for i in range(64)], row)
        self.assertEqual(unpack_uint6(packed), codes)

    def test_decode_all_codes(self, device):
        codes = torch.arange(64, dtype=torch.uint8, device=device)
        x = pack_uint6(codes).view(self.dtype)
        self.assertEqual(x.shape, (16,))
        decoded = _float6_e2m3fn_x4_to_float32(x)
        self.assertEqual(decoded.double().cpu(), _e2m3_decode_lut(), atol=0, rtol=0)

    def test_encode(self, device):
        lut = _e2m3_decode_lut().float()
        x = lut.to(device).reshape(2, 32)
        x_fp6 = _float32_to_float6_e2m3fn_x4(x)
        self.assertEqual(x_fp6.shape, (2, 8))
        self.assertEqual(_float6_e2m3fn_x4_to_float32(x_fp6), x, atol=0, rtol=0)
        # saturates to +-7.5 and rounds ties to even (0.0625 is between 0 and 0.125)
        x = torch.tensor([100.0, -100.0, 0.0625, 0.1875], device=device)
        self.assertEqual(
            _float6_e2m3fn_x4_to_float32(_float32_to_float6_e2m3fn_x4(x)),
            torch.tensor([7.5, -7.5, 0.0, 0.25], device=device),
        )

    def test_metadata(self, device):
        x = torch.empty(4, 8, dtype=self.dtype, device=device)
        self.assertEqual(self.dtype.itemsize, 3)
        self.assertEqual(x.element_size(), 3)
        self.assertEqual(x.nbytes, 4 * 8 * 3)
        self.assertTrue(self.dtype.is_floating_point)
        self.assertEqual(self.dtype.abbr, "f6e2m3fnx4")
        self.assertIn("dtype=torch.float6_e2m3fn_x4", str(x))
        self.assertIn(
            "[129,  48,  16]",
            str(pack_uint6(torch.tensor([1, 2, 3, 4])).view(self.dtype)),
        )

    @onlyCPU
    def test_print_summarizes_whole_elements(self, device):
        x = torch.arange(24, dtype=torch.uint8, device=device).view(self.dtype)
        # summarization counts packed elements, not bytes: 8 elements fit a
        # threshold of 8
        with torch._tensor_str.printoptions(threshold=8):
            summarized = str(x)
        self.assertEqual(summarized, str(x))
        self.assertNotIn("...", summarized)
        # elision drops whole elements and keeps all 3 bytes of the others
        with torch._tensor_str.printoptions(threshold=0, edgeitems=1):
            self.assertExpectedInline(
                str(x),
                """\
tensor([[ 0,  1,  2],
        ...,
        [21, 22, 23]], dtype=torch.float6_e2m3fn_x4)""",
            )
            self.assertExpectedInline(
                str(x.view(2, 4)),
                """\
tensor([[[ 0,  1,  2],
         ...,
         [ 9, 10, 11]],

        [[12, 13, 14],
         ...,
         [21, 22, 23]]], dtype=torch.float6_e2m3fn_x4)""",
            )
            self.assertExpectedInline(
                str(x[7]), """tensor([21, 22, 23], dtype=torch.float6_e2m3fn_x4)"""
            )

    def test_view_dtype(self, device):
        x = self._random(4, 8, device=device)
        x_u8 = x.view(torch.uint8)
        self.assertEqual(x_u8.shape, (4, 24))
        self.assertEqual(_as_bytes(x_u8.view(self.dtype)), _as_bytes(x))
        self.assertEqual(x.view(torch.float4_e2m1fn_x2).shape, (4, 24))
        self.assertEqual(x_u8[:, 3:].view(self.dtype).view(torch.uint8), x_u8[:, 3:])
        with self.assertRaisesRegex(RuntimeError, "must be divisible by 3"):
            x_u8[:, 1:].view(self.dtype)
        with self.assertRaisesRegex(RuntimeError, "storage_offset"):
            x_u8.flatten()[1:4].view(self.dtype)
        for other in (torch.int16, torch.float32, torch.float64):
            with self.assertRaisesRegex(
                RuntimeError, "one element size must divide the other"
            ):
                x.view(other)
            with self.assertRaisesRegex(
                RuntimeError, "one element size must divide the other"
            ):
                torch.zeros(4, 24, dtype=other, device=device).view(self.dtype)

    def test_byte_level_ops(self, device):
        x = self._random(6, 16, device=device)
        y = self._random(6, 16, device=device)
        xb, yb = _as_bytes(x), _as_bytes(y)
        # each op must also apply to the bytes view, which has a trailing dim of 3
        ops = [
            lambda t: t[:, 8:16],  # second MX block of each row
            lambda t: t[1::2, 3:11],
            lambda t: t.transpose(0, 1).contiguous(),
            lambda t: t.transpose(0, 1).clone(),
            lambda t: t.reshape(3, 32, *t.shape[2:]),
            lambda t: t.unsqueeze(0).expand(2, *t.shape).contiguous(),
        ]
        for op in ops:
            self.assertEqual(_as_bytes(op(x)), op(xb))
        self.assertEqual(_as_bytes(copy.deepcopy(x)), xb)
        for dim in (0, 1):
            self.assertEqual(
                _as_bytes(torch.cat([x, y], dim=dim)), torch.cat([xb, yb], dim=dim)
            )
            self.assertEqual(
                _as_bytes(torch.cat([x, y.t().contiguous().t()], dim=dim)),
                torch.cat([xb, yb], dim=dim),
            )
        self.assertEqual(_as_bytes(torch.stack([x, y])), torch.stack([xb, yb]))
        # large enough for the parallel (non-serial) cat paths
        big = self._random(512, 64, device=device)
        self.assertEqual(
            _as_bytes(torch.cat([big, big], dim=1)),
            torch.cat([_as_bytes(big)] * 2, dim=1),
        )
        out = torch.empty(16, 6, dtype=self.dtype, device=device)
        out.copy_(x.t())
        self.assertEqual(_as_bytes(out), xb.transpose(0, 1))
        # copy_ broadcasts like any other dtype, and errors report the real shapes
        out = torch.empty(6, 16, dtype=self.dtype, device=device)
        out.copy_(x[0])
        self.assertEqual(_as_bytes(out), xb[0].expand(6, 16, 3))
        with self.assertRaisesRegex(RuntimeError, r"output with shape \[16\]"):
            torch.empty(16, dtype=self.dtype, device=device).copy_(x)
        # 0-dim tensors
        scalar = x[1, 2]
        self.assertEqual(_as_bytes(scalar.clone()), xb[1, 2])
        scalar.zero_()
        self.assertEqual(_as_bytes(x[1, 2]).tolist(), [0, 0, 0])

    def test_transposed_copies(self, device):
        # Large enough for the CUDA tiled transpose; the reference permutes the
        # [..., 3] bytes view on the CPU, which never takes that kernel.
        profile = (
            torch.device(device).type == "cuda" and torch.autograd.kineto_available()
        )

        def copy_(dst, src, tiled):
            if not profile:
                return dst.copy_(src)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                dst.copy_(src)
                torch.cuda.synchronize()
            used = any("transpose_copy_3byte_kernel" in e.name for e in prof.events())
            self.assertEqual(used, tiled, f"{tuple(src.shape)} {src.stride()}")
            return dst

        def check(src, *dims, tiled=True):
            if not dims:  # swap the last two dims
                dims = (*range(src.dim() - 2), src.dim() - 1, src.dim() - 2)
            src = src.permute(dims)
            out = copy_(
                torch.empty(src.shape, dtype=self.dtype, device=device), src, tiled
            )
            # Build the reference from a plain byte copy of the whole storage:
            # copying the strided CUDA view itself could run the kernel under test.
            storage = torch.empty(0, dtype=torch.uint8, device=device)
            storage = storage.set_(src.untyped_storage()).cpu()
            ref = storage.as_strided(
                (*src.shape, 3),
                (*(3 * s for s in src.stride()), 1),
                3 * src.storage_offset(),
            )
            self.assertEqual(_as_bytes(out).cpu(), ref)

        for shape in ((256, 512), (260, 516), (1, 512, 520)):
            check(self._random(*shape, device=device))
        # extents that are not multiples of 4 take the generic path
        check(self._random(257, 515, device=device), tiled=False)
        x = self._random(272, 520, device=device)
        # strided sources: row pitch, word-aligned and unaligned storage offsets
        check(x[:, 4:516])
        check(x[4:, :512])
        check(x[:, 1:513], tiled=False)
        # batched, with odd slice sizes and non-contiguous outer dims
        b = self._random(3, 132, 264, device=device)
        check(b)
        check(b[:, :128, 4:260])
        # the row slice keeps TensorIterator from merging the 3 and 128 dims
        check(b[:, :128], 2, 0, 1)
        check(self._random(132, 3, 264, device=device).transpose(0, 1))
        check(self._random(2, 2, 136, 400, device=device)[:, 1])
        # a transposed destination
        out = torch.empty(520, 272, dtype=self.dtype, device=device)
        copy_(out.t(), x, tiled=True)
        self.assertEqual(_as_bytes(out).cpu(), _as_bytes(x).cpu().transpose(0, 1))

    def test_zeros(self, device):
        # large enough to skip the CPU memset fast path
        for shape in ((4, 8), (1024, 1024)):
            x = torch.zeros(shape, dtype=self.dtype, device=device)
            self.assertEqual(x.view(torch.uint8).count_nonzero().item(), 0)
            # zero_ on nonzero data, since fresh memory is often already zero
            x = self._random(*shape, device=device).zero_()
            self.assertEqual(x.view(torch.uint8).count_nonzero().item(), 0)
        x = self._random(64, 32, device=device)
        x_ref = _as_bytes(x).clone()
        x[:, 8:16].zero_()
        x_ref[:, 8:16] = 0
        self.assertEqual(_as_bytes(x), x_ref)

    @onlyCUDA
    def test_cross_device_copy(self, device):
        x = self._random(8, 16, device="cpu")
        for src in (x, x.t()):
            on_device = src.to(device)
            self.assertEqual(on_device.dtype, self.dtype)
            self.assertEqual(_as_bytes(on_device).cpu(), _as_bytes(src))
            self.assertEqual(_as_bytes(on_device.cpu()), _as_bytes(src))

    def test_cast_raises(self, device):
        msg = r"\.unsqueeze\(-1\)\.view\(torch\.uint8\) and unpack each 3-byte group"
        x = self._random(4, 8, device=device)
        for dtype in (torch.float32, torch.bfloat16, torch.uint8, torch.float8_e4m3fn):
            with self.assertRaisesRegex(NotImplementedError, msg):
                x.to(dtype)
            with self.assertRaisesRegex(NotImplementedError, msg):
                torch.zeros(4, 8, dtype=dtype, device=device).to(self.dtype)
        with self.assertRaisesRegex(NotImplementedError, msg):
            torch.empty(0, dtype=self.dtype, device=device).float()
        with FakeTensorMode():
            x_fake = torch.empty(4, 8, dtype=self.dtype, device=device)
            with self.assertRaisesRegex(NotImplementedError, msg):
                x_fake.to(torch.float32)
            with self.assertRaisesRegex(NotImplementedError, msg):
                torch.ops.prims.convert_element_type(x_fake, torch.float32)
        torch._dynamo.reset()
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, msg):
            torch.compile(
                lambda t: t.to(torch.float32), backend="eager", fullgraph=True
            )(x)
        # the casts raise on the host, so the device is still usable
        self.assertEqual((torch.ones(3, device=device) + 1).sum().item(), 6)

    def test_compile_views(self, device):
        x = self._random(4, 16, device=device)
        torch._dynamo.reset()
        fn = torch.compile(
            lambda t: t[:, 8:].contiguous().view(torch.uint8),
            backend="aot_eager",
            fullgraph=True,
        )
        self.assertEqual(fn(x), x[:, 8:].contiguous().view(torch.uint8))

    @unittest.skipIf(IS_WINDOWS, "torch.compile not supported on Windows yet")
    def test_compile_inductor_falls_back(self, device):
        # Inductor has no type for the 3-byte element: views stay in the graph
        # and every other op runs as an ATen fallback instead of failing codegen.
        x = self._random(8, 16, device=device)

        def fn(t):
            return (
                t.clone(),
                torch.cat([t, t]),
                t.t().contiguous(),
                t[:, 4:12],
                t.unfold(1, 4, 4),
                t[:, :8].reshape(16, 4),
            )

        for dynamic in (False, True):
            torch._dynamo.reset()
            compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)
            out, (code,) = run_and_get_code(compiled, x)
            for got, want in zip(out, fn(x), strict=True):
                self.assertEqual(_as_bytes(got), _as_bytes(want))
            # views run in ATen too, since some lower to copy kernels
            FileCheck().check("aten.unfold.default").run(code)
            FileCheck().check_not("@triton.jit").check_not("cpp_fused").run(code)

    def test_save_load(self, device):
        x = self._random(4, 8, device=device)[:, 2:6]
        with TemporaryFileName() as fname:
            torch.save(x, fname)
            loaded = torch.load(fname)
        self.assertEqual(loaded.dtype, self.dtype)
        self.assertEqual(loaded.shape, x.shape)
        self.assertEqual(_as_bytes(loaded), _as_bytes(x))

    def test_dlpack(self, device):
        x = self._random(4, 8, device=device)
        y = torch.from_dlpack(torch.utils.dlpack.to_dlpack(x))
        self.assertEqual(y.dtype, self.dtype)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.data_ptr(), x.data_ptr())
        z = torch.from_dlpack(x[:, 1:5])
        self.assertEqual(_as_bytes(z), _as_bytes(x[:, 1:5]))

    def _dlpack_header(self, capsule):
        """The DLManagedTensorVersioned that a versioned capsule points to."""
        get = ctypes.pythonapi.PyCapsule_GetPointer
        get.restype = ctypes.c_void_p
        get.argtypes = [ctypes.py_object, ctypes.c_char_p]

        class DataType(ctypes.Structure):
            _fields_ = [
                ("code", ctypes.c_uint8),
                ("bits", ctypes.c_uint8),
                ("lanes", ctypes.c_uint16),
            ]

        class Header(ctypes.Structure):
            # leading fields of DLManagedTensorVersioned and its DLTensor
            _fields_ = [
                ("version", ctypes.c_uint32 * 2),
                ("manager_ctx", ctypes.c_void_p),
                ("deleter", ctypes.c_void_p),
                ("flags", ctypes.c_uint64),
                ("data", ctypes.c_void_p),
                ("device", ctypes.c_int32 * 2),
                ("ndim", ctypes.c_int32),
                ("dtype", DataType),
            ]

        return Header.from_address(get(capsule, b"dltensor_versioned"))

    def test_dlpack_dtype(self, device):
        x = self._random(4, 8, device=device)
        capsule = x.__dlpack__(max_version=(1, 0))
        header = self._dlpack_header(capsule)
        # kDLFloat6_e2m3fn: four 6-bit lanes per element, as DLPack's sub-byte
        # rule describes the packed bytes
        dtype = header.dtype
        self.assertEqual((dtype.code, dtype.bits, dtype.lanes), (15, 6, 4))
        self.assertEqual(header.ndim, 2)
        self.assertEqual(header.data, x.data_ptr())
        # one 6-bit lane per element would describe a different buffer
        dtype.lanes = 1
        with self.assertRaisesRegex(BufferError, "only bits=6, lanes=4"):
            torch.from_dlpack(capsule)

    def test_dlpack_rejects_padded(self, device):
        capsule = self._random(4, 8, device=device).__dlpack__(max_version=(1, 0))
        header = self._dlpack_header(capsule)
        header.flags |= 1 << 2  # DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED
        with self.assertRaisesRegex(BufferError, "Padded sub-byte DLPack"):
            torch.from_dlpack(capsule)

    def test_promotion_raises(self, device):
        for other in (torch.float32, torch.float4_e2m1fn_x2):
            with self.assertRaisesRegex(
                RuntimeError, "Promotion for packed sub-byte float types"
            ):
                torch.promote_types(self.dtype, other)

    def test_deterministic_fill(self, device):
        x = self._random(4, 8, device=device)
        with DeterministicGuard(True, fill_uninitialized_memory=True):
            # neither packed format has a NaN encoding, so uninitialized memory
            # is filled with 0xFF
            for dtype in (self.dtype, torch.float4_e2m1fn_x2):
                empty = torch.empty(4, 8, dtype=dtype, device=device)
                self.assertTrue((empty.view(torch.uint8) == 0xFF).all(), dtype)
            zeros = torch.zeros(4, 8, dtype=self.dtype, device=device)
            self.assertEqual(zeros.view(torch.uint8).count_nonzero().item(), 0)
            self.assertEqual(_as_bytes(x.t().clone()), _as_bytes(x).transpose(0, 1))


instantiate_device_type_tests(TestFloat6E2M3FNx4, globals(), except_for="mps")


class TestPackedFloatShellOps(TestCase):
    """Ops that move or compare whole elements of the packed float shell dtypes
    must match the same op on the [..., itemsize] uint8 view of the bytes."""

    def _random(self, dtype, *shape, device):
        raw = torch.randint(
            0, 256, (*shape, dtype.itemsize), dtype=torch.uint8, device=device
        )
        return raw.view(dtype).squeeze(-1)

    def _inputs(self, dtype, device):
        x = self._random(dtype, 6, 5, 4, device=device)
        return x, x.transpose(0, 2), x[1::2, :, 1:]

    def _expand_index(self, index, dtype):
        return index.unsqueeze(-1).expand(*index.shape, dtype.itemsize)

    def _unique_index(self, x, dim):
        # distinct along dim, so scatter has no colliding writes
        perm = torch.rand(x.shape, device=x.device).argsort(dim=dim)
        return perm.narrow(dim, 0, min(3, x.shape[dim]))

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_dim_ops(self, device, dtype):
        for x in self._inputs(dtype, device):
            xb = _as_bytes(x)
            for dim in range(-x.dim(), x.dim()):
                bdim = dim % x.dim()  # negative dims count from the element dims
                n = x.shape[dim]
                idx = torch.tensor([n - 1, 0, n - 1], device=device)
                self.assertEqual(_as_bytes(x.flip(dim)), xb.flip(bdim))
                self.assertEqual(_as_bytes(x.roll(2, dim)), xb.roll(2, bdim))
                self.assertEqual(
                    _as_bytes(x.index_select(dim, idx)), xb.index_select(bdim, idx)
                )
                index = self._unique_index(x, dim)
                index_b = self._expand_index(index, dtype)
                src = self._random(dtype, *index.shape, device=device)
                expected = xb.scatter(bdim, index_b, _as_bytes(src))
                for deterministic in (False, True):
                    # NaN-filling new tensors needs a value conversion
                    with DeterministicGuard(
                        deterministic, fill_uninitialized_memory=False
                    ):
                        self.assertEqual(
                            _as_bytes(x.gather(dim, index)), xb.gather(bdim, index_b)
                        )
                        self.assertEqual(
                            _as_bytes(x.scatter(dim, index, src)), expected
                        )
                        y = x.clone()
                        y.scatter_(dim, index, src)
                        self.assertEqual(_as_bytes(y), expected)
            self.assertEqual(_as_bytes(x.flip(0, -1)), xb.flip(0, 2))
            self.assertEqual(
                _as_bytes(x.roll((1, -1), (0, -1))), xb.roll((1, -1), (0, 2))
            )
            self.assertEqual(
                _as_bytes(x.roll(3)), xb.flatten(0, -2).roll(3, 0).view_as(xb)
            )
            empty = torch.empty(0, dtype=torch.long, device=device)
            self.assertEqual(
                x.index_select(1, empty).shape, (x.shape[0], 0, x.shape[2])
            )
            out = torch.empty(0, dtype=dtype, device=device)
            torch.index_select(x, -1, idx, out=out)
            self.assertEqual(_as_bytes(out), xb.index_select(2, idx))
            index = self._unique_index(x, 0)
            out = torch.empty(0, dtype=dtype, device=device)
            torch.gather(x, 0, index, out=out)
            self.assertEqual(
                _as_bytes(out), xb.gather(0, self._expand_index(index, dtype))
            )

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_cat_roll(self, device, dtype):
        # small contiguous pieces take the serial CPU cat path
        for shape in ((1, 4), (2, 1, 3), (1, 4, 3), (6, 5, 4)):
            y = self._random(dtype, *shape, device=device)
            yb = _as_bytes(y)
            self.assertEqual(_as_bytes(y.roll(1, 1)), yb.roll(1, 1))
            self.assertEqual(_as_bytes(torch.cat([y, y], 1)), torch.cat([yb, yb], 1))
            self.assertEqual(_as_bytes(torch.cat([y, y], 0)), torch.cat([yb, yb], 0))

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_advanced_indexing(self, device, dtype):
        for x in self._inputs(dtype, device):
            xb = _as_bytes(x)
            i0 = torch.tensor([2, 0], device=device)
            i2 = torch.tensor([1, 2], device=device)
            mask = torch.rand(x.shape[:2], device=device) > 0.5
            for key in ((i0,), (slice(None), i0), (i0, slice(None), i2), (mask,)):
                self.assertEqual(_as_bytes(x[key]), xb[key])
                v = self._random(dtype, *x[key].shape, device=device)
                for deterministic in (False, True):
                    # NaN-filling new tensors needs a value conversion
                    with DeterministicGuard(
                        deterministic, fill_uninitialized_memory=False
                    ):
                        y, yb = x.clone(), xb.clone()
                        y[key] = v
                        yb[key] = _as_bytes(v)
                        self.assertEqual(_as_bytes(y), yb)
                # values broadcast like any other dtype
                v = self._random(dtype, x[key].shape[-1], device=device)
                y, yb = x.clone(), xb.clone()
                y[key] = v
                yb[key] = _as_bytes(v)
                self.assertEqual(_as_bytes(y), yb)
            y, yb = x.clone(), xb.clone()
            v = self._random(dtype, x.shape[-1], device=device)
            y.index_put_((i0,), v, accumulate=False)
            yb[i0] = _as_bytes(v)
            self.assertEqual(_as_bytes(y), yb)

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_where_eq_ne(self, device, dtype):
        for x in self._inputs(dtype, device):
            xb = _as_bytes(x)
            other = self._random(dtype, *x.shape, device=device)
            for cond in (
                torch.rand(x.shape, device=device) > 0.5,
                torch.rand(x.shape[0], 1, x.shape[2], device=device) > 0.5,
                torch.rand(x.shape[2], device=device) > 0.5,
                torch.tensor(True, device=device),
            ):
                cond_b = cond if cond.dim() == 0 else cond.unsqueeze(-1)
                expected = torch.where(cond_b, xb, _as_bytes(other))
                self.assertEqual(_as_bytes(torch.where(cond, x, other)), expected)
                out = torch.empty(0, dtype=dtype, device=device)
                torch.where(cond, x, other, out=out)
                self.assertEqual(_as_bytes(out), expected)
            y = torch.where(torch.rand(x.shape, device=device) > 0.5, x, other)
            yb = _as_bytes(y)
            self.assertEqual(x == y, (xb == yb).all(-1))
            self.assertEqual(x != y, (xb != yb).any(-1))
            self.assertEqual(torch.eq(x, y[0]), (xb == yb[0]).all(-1))
            self.assertTrue((x == x.clone()).all())
            self.assertFalse((x != x.clone()).any())
            out = torch.empty(0, dtype=torch.bool, device=device)
            torch.ne(x, y, out=out)
            self.assertEqual(out, (xb != yb).any(-1))
        # Bool results cannot be stored in these dtypes. fp4x2 used to abort on
        # CUDA and write meaningless bytes on CPU.
        for name in ("eq", "ne"):
            with self.assertRaisesRegex(
                NotImplementedError, rf"{name}\(\): cannot write"
            ):
                getattr(x.clone(), f"{name}_")(x)
            with self.assertRaisesRegex(
                NotImplementedError, rf"{name}\(\): cannot write"
            ):
                getattr(torch, name)(x, x, out=torch.empty_like(x))

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_index_select_bad_index_keeps_out(self, device, dtype):
        x = self._random(dtype, 4, 5, device=device)
        out = torch.empty(0, dtype=dtype, device=device)
        index = torch.zeros(2, 2, dtype=torch.long, device=device)
        with self.assertRaisesRegex(IndexError, "Index is supposed to be a vector"):
            torch.index_select(x, 0, index, out=out)
        self.assertEqual(out.shape, (0,))

        index = torch.zeros(2, dtype=torch.float32, device=device)
        with self.assertRaisesRegex(RuntimeError, "int32 or int64"):
            torch.index_select(x, 0, index, out=out)
        self.assertEqual(out.shape, (0,))

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    @parametrize("indices", (subtest([1], name="nonempty"), subtest([], name="empty")))
    def test_index_select_aliased_out_keeps_input(self, device, dtype, indices):
        x = self._random(dtype, 3, device=device)
        original = _as_bytes(x).clone()
        index = torch.tensor(indices, dtype=torch.long, device=device)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            torch.index_select(x, 0, index, out=x)
        self.assertEqual(_as_bytes(x), original)

    def test_where_aliased_out_cannot_broadcast(self, device):
        dtype = torch.float6_e2m3fn_x4
        x = self._random(dtype, 1, device=device)
        original = _as_bytes(x).clone()
        other = self._random(dtype, 3, device=device)
        condition = torch.ones(3, dtype=torch.bool, device=device)
        with self.assertRaisesRegex(RuntimeError, "doesn't match the broadcast shape"):
            torch.where(condition, x, other, out=x)
        self.assertEqual(_as_bytes(x), original)

    @onlyCUDA
    def test_scatter_rejects_negative_index(self, device):
        from torch.testing._internal.common_cuda import has_device_side_assert

        dtype = torch.float6_e2m3fn_x4
        x = self._random(dtype, 3, device=device)
        src = self._random(dtype, 1, device=device)
        index = torch.tensor([-1], device=device)
        self.assertEqual(_as_bytes(x.index_put((index,), src))[-1:], _as_bytes(src))

        # A CUDA device assert poisons the context, so isolate it in a subprocess.
        _, stderr = self.run_process_no_exception(f"""
import torch
x = torch.zeros(3, dtype=torch.float6_e2m3fn_x4, device={device!r})
x.scatter(0, torch.tensor([-1], device=x.device), x[:1])
torch.cuda.synchronize(x.device)
""")
        error = stderr.decode(errors="replace")
        self.assertTrue(has_device_side_assert(error), error)

    @unittest.skipIf(IS_WINDOWS, "torch.compile not supported on Windows yet")
    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_compile_movement(self, device, dtype):
        x = self._random(dtype, 4, 8, device=device)
        y = self._random(dtype, 4, 8, device=device)
        index = torch.tensor([1, 0], device=device)
        cond = torch.tensor([[True], [False], [True], [False]], device=device)

        def move(x, y, index, cond):
            z = x.clone()
            z[1:3] = y[:2]  # slice_scatter
            z[0] = y[2]  # select_scatter
            return (
                z,
                x.gather(0, index.unsqueeze(1).expand(2, 8)),
                x.flip(0),
                x.roll(1, 0),
                x.index_select(0, index),
                x[index],
                x.repeat(2, 1),
                torch.cat([x, y]),
                x.t().contiguous(),
                torch.where(cond, x, y),
                x == y,
            )

        torch._dynamo.reset()
        compiled = torch.compile(move, fullgraph=True)
        out, codes = run_and_get_code(compiled, x, y, index, cond)
        for got, want in zip(out, move(x, y, index, cond), strict=True):
            if want.dtype == torch.bool:
                self.assertEqual(got, want)
            else:
                self.assertEqual(_as_bytes(got), _as_bytes(want))
        code = "\n".join(codes)
        if dtype == torch.float4_e2m1fn_x2 and torch.device(device).type != "cpu":
            # generated kernels store fp4x2 as uint8, so its data movement fuses
            FileCheck().check_not("aten.cat.default").run(code)
        else:
            # no generated-kernel type: every op on the data runs in ATen (roll
            # may still generate an int64 index kernel)
            FileCheck().check("aten.cat.default").run(code)

        def write(x, y):
            x[1:3] = y[:2]

        expected = x.clone()
        write(expected, y)
        torch.compile(write, fullgraph=True)(x, y)
        self.assertEqual(_as_bytes(x), _as_bytes(expected))

    # fp4x2 has 1-byte elements, so it has no bytes to mix
    @dtypes(torch.float6_e2m3fn_x4)
    def test_duplicate_indices_write_whole_elements(self, device, dtype):
        # Colliding writes pick one source element; they must not mix its bytes.
        # The CPU index_put_ kernel writes in parallel without ordering, so its
        # duplicate-index result stays undefined.
        x = self._random(dtype, 8, 16, device=device)
        src = self._random(dtype, 4096, 16, device=device)
        index = torch.zeros(4096, 16, dtype=torch.long, device=device)
        results = [
            x.scatter(0, index, src),
            x.scatter(0, index[:, :1].expand(4096, 16), src),
        ]
        if torch.device(device).type == "cuda":
            results.append(x.index_put((index[:, 0],), src))
        for result in results:
            # [1, 16, itemsize] row 0 against every [4096, 16, itemsize] source
            matches = (_as_bytes(src) == _as_bytes(result)[:1]).all(-1)
            self.assertTrue(matches.any(0).all())
            self.assertEqual(_as_bytes(result)[1:], _as_bytes(x)[1:])
        # a 0-dim self takes one whole source element
        result = x[0, 0].scatter(0, index[:, 0], src[:, 0])
        self.assertTrue((_as_bytes(src[:, 0]) == _as_bytes(result)).all(-1).any())

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_scatter_index_expanded_over_part_of_dim(self, device, dtype):
        x = self._random(dtype, 8, 16, device=device)
        src = self._random(dtype, 2, 16, device=device)
        for index in (
            torch.tensor([2, 5], device=device)[:, None].expand(2, 4),
            torch.tensor(2, device=device).expand(1, 1),
        ):
            expected = _as_bytes(x).scatter(
                0, self._expand_index(index, dtype), _as_bytes(src)
            )
            self.assertEqual(_as_bytes(x.scatter(0, index, src)), expected)

    @onlyCUDA
    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_cpu_scalar_operand(self, device, dtype):
        # A 0-dim CPU tensor is accepted as an operand of a CUDA op, like for
        # any other dtype.
        x = self._random(dtype, 4, 6, device=device)
        s = self._random(dtype, device="cpu")
        xb, sb = _as_bytes(x), _as_bytes(s).to(device)
        cond = torch.rand(x.shape, device=device) > 0.5
        cond_b = cond.unsqueeze(-1)
        self.assertEqual(
            _as_bytes(torch.where(cond, x, s)), torch.where(cond_b, xb, sb)
        )
        self.assertEqual(
            _as_bytes(torch.where(cond, s, x)), torch.where(cond_b, sb, xb)
        )
        x[1, 2] = s
        self.assertEqual(x == s, (xb == sb).all(-1))
        self.assertEqual(s == x, (sb == xb).all(-1))
        self.assertEqual(x != s, (xb != sb).any(-1))
        self.assertEqual(s != x, (sb != xb).any(-1))
        self.assertTrue((x == s)[1, 2])

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_0dim(self, device, dtype):
        x = self._random(dtype, 5, device=device)
        s, sb = x[3], _as_bytes(x[3])
        zero = torch.tensor(0, device=device)
        self.assertEqual(_as_bytes(s.flip(0)), sb)
        self.assertEqual(_as_bytes(s.index_select(0, zero)), sb)
        self.assertEqual(_as_bytes(s.gather(0, zero)), sb)
        self.assertEqual(
            _as_bytes(x.gather(0, torch.tensor(1, device=device))), _as_bytes(x[1])
        )
        self.assertEqual(_as_bytes(x[0].scatter(0, zero, s)), sb)
        self.assertEqual(
            _as_bytes(torch.where(torch.tensor(False, device=device), x[0], s)), sb
        )
        self.assertTrue(s == s.clone())
        # a 0-dim value may come from the CPU, like for any other dtype
        rows = torch.tensor([1, 4], device=device)
        y, yb = x.clone(), _as_bytes(x).clone()
        y[rows] = s.cpu()
        yb[rows] = sb
        self.assertEqual(_as_bytes(y), yb)

    def _arithmetic_ops(self, x):
        """(message regex, op) pairs that need arithmetic or a Scalar conversion
        on a [4, 6] tensor x; all must raise NotImplementedError."""
        idx = torch.tensor([0, 2], device=x.device)
        index = torch.zeros(1, 6, dtype=torch.long, device=x.device)
        src = x[:1].clone()
        v = x[:2].clone()
        msg = "not supported for .*which has no arithmetic"
        return [
            (
                "accumulate=True.*" + msg,
                lambda: x.index_put((idx,), v, accumulate=True),
            ),
            (
                "accumulate=True.*" + msg,
                lambda: x.clone().index_put_((idx,), v, accumulate=True),
            ),
            (msg, lambda: x.scatter_add(0, index, src)),
            (msg, lambda: x.scatter_reduce(0, index, src, "amax")),
            (msg, lambda: x.scatter(0, index, src, reduce="add")),
            ("Scalar value.*" + msg, lambda: x.scatter(0, index, 1.0)),
            ("index_add.*" + msg, lambda: x.index_add(0, idx, v)),
            ("index_reduce.*" + msg, lambda: x.index_reduce(0, idx, v, "prod")),
        ]

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_arithmetic_ops_raise(self, device, dtype):
        x = self._random(dtype, 4, 6, device=device)
        for regex, op in self._arithmetic_ops(x):
            with self.assertRaisesRegex(NotImplementedError, regex):
                op()
        idx = torch.tensor([0, 2], device=device)
        with self.assertRaisesRegex(RuntimeError, "dtypes match"):
            x.index_put_((idx,), x[:2].view(torch.uint8))
        # Scalar fills still need a value conversion the dtype does not have
        with self.assertRaisesRegex(
            NotImplementedError, r'"masked_fill\w*" not implemented'
        ):
            x.masked_fill(torch.ones_like(x, dtype=torch.bool), 1.0)
        with self.assertRaisesRegex(NotImplementedError, r'"fill\w*" not implemented'):
            x.fill_(1.0)

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_index_put_without_index_tensors(self, device, dtype):
        x = self._random(dtype, 4, 6, device=device)
        v = self._random(dtype, 4, 6, device=device)
        # No index tensor selects the whole tensor; the value broadcasts.
        self.assertEqual(_as_bytes(x.clone().index_put_((), v)), _as_bytes(v))
        self.assertEqual(
            _as_bytes(x.clone().index_put_((), v[0])), _as_bytes(v[0].expand(4, 6))
        )
        self.assertEqual(
            _as_bytes(x.clone().index_put_((), v[0, 0])),
            _as_bytes(v[0, 0].expand(4, 6)),
        )
        # A transposed value large enough for copy_'s transpose kernel, which
        # has no fp4x2 case, still copies its bytes.
        xt = self._random(dtype, 64, 64, device=device)
        vt = self._random(dtype, 64, 64, device=device).t()
        self.assertEqual(_as_bytes(xt.index_put_((), vt)), _as_bytes(vt))
        with self.assertRaisesRegex(IndexError, "0-dim bool/byte indices"):
            x.clone().index_put_((torch.tensor(True, device=device),), v)

    @dtypes(torch.float4_e2m1fn_x2)
    def test_index_put_mask_with_single_byte_value(self, device, dtype):
        # A mask with a one-byte CPU value runs as masked_fill_, like uint8: it
        # accepts a 0-dim mask and reads the value before writing, so on CPU the
        # value may alias self.
        x = self._random(dtype, 2, device=device)
        v = self._random(dtype, device="cpu")
        masks = {(True,): [1, 1], (False,): [0, 0], (False, True): [0, 1]}
        for mask, selected in masks.items():
            mask = torch.tensor(mask if len(mask) > 1 else mask[0], device=device)
            y = x.clone().index_put_((mask,), v)
            expected = torch.where(
                torch.tensor(selected, dtype=torch.bool, device=device).unsqueeze(-1),
                _as_bytes(v).to(device),
                _as_bytes(x),
            )
            self.assertEqual(_as_bytes(y), expected)
        if device == "cpu":
            expected = _as_bytes(x)[[0, 0]]
            x[torch.tensor([False, True])] = x[0]
            self.assertEqual(_as_bytes(x), expected)

    @dtypes(torch.float4_e2m1fn_x2, torch.float6_e2m3fn_x4)
    def test_index_put_mask_with_too_many_dims_raises(self, device, dtype):
        x = self._random(dtype, 2, device=device)
        expected = _as_bytes(x).clone()
        # One more dim than x: it must not reach into the bytes of an element.
        # It selects itemsize bytes, as many as the value has.
        mask = torch.zeros(2, dtype.itemsize, dtype=torch.bool, device=device)
        mask[0, 0] = True
        mask[1, 1:] = True
        with self.assertRaises(IndexError):
            x.index_put_((mask,), self._random(dtype, device=device))
        self.assertEqual(_as_bytes(x), expected)

    @onlyCPU
    @dtypes(*_packed_shell_float_dtypes)
    def test_arithmetic_ops_raise_meta_fake_compile(self, device, dtype):
        # The Python metas behind Meta, FakeTensor and torch.compile raise the
        # same error as the eager kernels.
        x = torch.empty(4, 6, dtype=dtype, device="meta")
        for regex, op in self._arithmetic_ops(x):
            with self.assertRaisesRegex(NotImplementedError, regex):
                op()
        with FakeTensorMode():
            x = torch.empty(4, 6, dtype=dtype)
            for regex, op in self._arithmetic_ops(x):
                with self.assertRaisesRegex(NotImplementedError, regex):
                    op()
        # One op is enough for torch.compile, which traces with FakeTensors.
        torch._dynamo.reset()

        @torch.compile(fullgraph=True, backend="aot_eager")
        def f(x):
            return self._arithmetic_ops(x)[0][1]()

        x = self._random(dtype, 4, 6, device=device)
        regex = self._arithmetic_ops(x)[0][0]
        # Unsupported: the error comes from FakeTensor propagation at trace time
        with self.assertRaisesRegex(torch._dynamo.exc.Unsupported, regex):
            f(x)


instantiate_device_type_tests(TestPackedFloatShellOps, globals(), except_for="mps")


class TestFloat8DtypeCPUOnly(TestCase):
    """
    Test of mul implementation

    NOTE: this is CPU-only for now because adding it to CUDA requires adding yet
    another C++ dtype macro, and there is no use case yet for unscaled float8
    multiplication - doesn't seem worth it.
    """

    hw_classification = HardwareClassification.CPU

    @dtypes(*CUDA_FLOAT8_DTYPES)
    def test_mul(self, dtype):
        # TODO(#113663): remove arithmetic support from all float8 dtypes
        if dtype in (torch.float8_e8m0fnu, torch.float8_e5m3fnu):
            self.skipTest(f"arithmetic not supported for {dtype}")
        shape = (10, 10)
        a = torch.randn(shape)
        a8_simulated = simulate_fp8_precision(a, dtype)
        a8 = a.to(dtype)
        b = torch.randn(shape)
        b8_simulated = simulate_fp8_precision(b, dtype)
        b8 = b.to(dtype)
        mul8 = a8 * b8
        mul8_simulated = (a8_simulated * b8_simulated).to(dtype)
        self.assertEqual(mul8, mul8_simulated)

    @unittest.skipIf(IS_WINDOWS, "torch.compile not supported on Windows yet")
    @dtypes(*CUDA_FLOAT8_DTYPES)
    def test_pt2_traceable_aot_eager(self, dtype):
        if dtype in (torch.float8_e8m0fnu, torch.float8_e5m3fnu):
            self.skipTest(f"PT2 support for {dtype} is not implemented yet")

        @torch.compile(backend="aot_eager", fullgraph=True)
        def f(x):
            x = x.to(dtype)
            x = x.float()
            return x

        x = torch.randn(1).requires_grad_()
        f(x).sum().backward()


instantiate_device_type_tests(TestFloat8DtypeCPUOnly, globals(), only_for="cpu")


if __name__ == "__main__":
    run_tests()
