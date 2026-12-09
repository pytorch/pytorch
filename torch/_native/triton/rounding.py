"""
A Triton helper that rounds in a given direction: in Inductor, the rounding to odd
of float64 values in to_dtype.
Inductor's generated code calls it from torch._inductor.runtime.triton_helpers;
it lives here so that eager Triton kernels can use it without importing
Inductor.
"""

import triton
import triton.language as tl


# round_toward takes MODE as "to_nearest_even", "toward_zero",
# "toward_positive" or "toward_negative", or "to_odd": truncating, and setting
# the last bit if inexact. Rounded to odd into a format with at least two more
# bits, such as float64 into float32, x then rounds once into the narrower
# dtypes.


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
    one of the two values around x, and to_nearest_even (which returns it) a
    correctly rounded one, which it is where it is a single instruction to
    nearest (as from float64 to float32).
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
