"""
Triton helpers of Tensor.to(..., round=...), for the steps of ptx_cvt.plan (and,
in Inductor, the rounding to odd of float64 values in to_dtype).
Inductor's generated code calls them from torch._inductor.runtime.triton_helpers;
they live here so that eager Triton kernels can use them without importing
Inductor.
"""

import triton
import triton.language as tl


# The rounding functions below take MODE as the round argument of
# Tensor.to(..., round=...). round_toward also takes "to_odd": truncating, and
# setting the last bit if inexact. Rounded to odd into a format with at least
# two more bits, such as float64 into float32, x then rounds once into the
# narrower dtypes.


@triton.jit
def round_toward(x, DTYPE: tl.constexpr, MODE: tl.constexpr, SATURATION: tl.constexpr):
    """
    Converts x to the narrower floating-point DTYPE, rounding in MODE: Triton's
    conversion rounds to nearest, and the result is then stepped one value
    toward the rounding direction where it lies on the other side of x (to odd:
    toward x where it is even and inexact). The encodings of the magnitudes are
    consecutive, so this adds one to or subtracts one from the bits, across
    zero, subnormals and up to infinity, but not past SATURATION, the largest
    finite value of formats that saturate (0 for others). Comparisons with NaN
    are false, so NaN is left alone. The steps need Triton's conversion to give
    one of the two values around x, which it does where ptx_cvt.plan steps it
    (even through float16, as Triton 3.8 converts to float8 on sm_89), and
    to_nearest_even (which returns it) a correctly rounded one, which it is
    where it is a single instruction to nearest.
    """
    rounded = x.to(DTYPE, fp_downcast_rounding="rtne")
    if MODE == "to_nearest_even":
        return rounded
    else:
        back = tl.abs(rounded.to(x.dtype))
        width: tl.constexpr = DTYPE.primitive_bitwidth
        idtype: tl.constexpr = tl.core.get_int_dtype(width, signed=True)
        bits = rounded.to(idtype, bitcast=True)
        if SATURATION > 0:
            up = tl.where((back < tl.abs(x)) & (back != SATURATION), 1, 0)
        else:
            up = tl.where(back < tl.abs(x), 1, 0)
        down = tl.where(back > tl.abs(x), -1, 0)
        if MODE == "toward_zero":
            step = down
        elif MODE == "toward_positive":
            step = tl.where(x < 0, down, up)
        elif MODE == "toward_negative":
            step = tl.where(x < 0, up, down)
        elif MODE == "to_odd":
            step = tl.where((bits & 1) == 0, up + down, 0)
        else:
            tl.static_assert(False, "unknown rounding MODE")
            step = down  # Unreachable: defines step for type checkers.
        return (bits + step.to(bits.dtype)).to(DTYPE, bitcast=True)


@triton.jit
def round_overflow(
    x,
    y,
    MODE: tl.constexpr,
    LARGEST: tl.constexpr,
    HALFWAY: tl.constexpr,
    OVERFLOW: tl.constexpr,
):
    """
    Corrects y, x converted by an instruction that saturates where y's format
    overflows to infinity (OVERFLOW), or the reverse (OVERFLOW is LARGEST, its
    largest finite value): gives OVERFLOW, with the sign of x, where IEEE
    rounding in MODE gives infinity. That is for infinite x, from HALFWAY
    rounding to nearest, and past LARGEST rounding away from zero.
    """
    if MODE == "to_nearest_even":
        big = tl.abs(x) >= HALFWAY
    elif MODE == "toward_positive":
        big = (x > LARGEST) | (x == -float("inf"))
    elif MODE == "toward_negative":
        big = (x < -LARGEST) | (x == float("inf"))
    elif MODE == "toward_zero":
        big = tl.abs(x) == float("inf")
    else:
        tl.static_assert(False, "unknown rounding MODE")
        big = x != x  # Unreachable: defines big for type checkers.
    overflow = tl.full(y.shape, OVERFLOW, y.dtype)
    return tl.where(big, tl.where(x < 0, -overflow, overflow), y)
