#pragma once

// Narrowing floating-point conversions with an explicit IEEE 754 rounding
// direction, implemented with integer arithmetic so that they are portable
// (host and device) and cover non-IEEE formats such as float8.
//
// Semantics:
// - The exact source value is rounded once to the destination format.
// - On overflow, results rounded toward zero become the largest finite value;
//   otherwise they become infinity or, for formats without infinity, the value
//   that the default conversion produces on overflow (saturation for
//   Float8_e4m3fn and Float8_e5m3fnu, NaN for the fnuz formats and
//   Float8_e8m0fnu).
// - For the unsigned formats (Float8_e8m0fnu and Float8_e5m3fnu), the
//   magnitude of the source is rounded.
// - Float8_e8m0fnu has no zero: values below the smallest power of two clamp
//   to it, and ties of ToNearestEven round up (it has no mantissa bits to be
//   even).
// - Infinities become infinity or, for formats without infinity, the value
//   that the default conversion produces on overflow, in every mode (toward
//   zero too).
// - NaN becomes the format's quiet NaN, with the source's sign for signed
//   formats that have two (the fnuz formats' only NaN is 0x80): its bits
//   (sign, payload) can differ from those of the default conversion's NaN.
// - The fnuz formats have no negative zero (0x80 is their NaN): -0, and
//   negative values that round to zero, become +0.

#ifdef __METAL__
#include <metal_stdlib>
#else
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Float8_e4m3fn.h>
#include <torch/headeronly/util/Float8_e4m3fnuz.h>
#include <torch/headeronly/util/Float8_e5m2.h>
#include <torch/headeronly/util/Float8_e5m2fnuz.h>
#include <torch/headeronly/util/Float8_e5m3fnu.h>
#include <torch/headeronly/util/Float8_e8m0fnu.h>
#include <torch/headeronly/util/Half.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

// Bits are copied with __builtin_bit_cast (see detail::cast_bits), which needs
// GCC 11, Clang 9 or MSVC 19.27: every compiler that meets PyTorch's C++20
// requirement (see ATen.h) has it. Do not replace it for older compilers:
// kFloatFormat's encodings need a constexpr bit cast, which memcpy and
// reinterpret_cast are not, and device code cannot call std::bit_cast without
// nvcc's --expt-relaxed-constexpr.
#if defined(__has_builtin)
#if !__has_builtin(__builtin_bit_cast)
#error "FloatRounding.h needs __builtin_bit_cast (GCC 11, Clang 9, MSVC 19.27)"
#endif
#elif !defined(_MSC_VER) || _MSC_VER < 1927
#error "FloatRounding.h needs __builtin_bit_cast (GCC 11, Clang 9, MSVC 19.27)"
#endif
#endif // __METAL__

#ifdef __METAL__
// Metal device functions do not use host symbol visibility attributes.
namespace torch {
namespace headeronly {
#else
HIDDEN_NAMESPACE_BEGIN(torch, headeronly)
#endif

// The values are part of the ABI (e.g. of compiled extensions): do not reorder.
// Other values are undefined.
enum class FloatRoundingMode : uint8_t {
  ToNearestEven = 0,
  TowardZero = 1,
  TowardPositive = 2,
  TowardNegative = 3,
};

namespace detail {

// Unsigned integer with the size of T, to copy the bits of T to and from.
template <typename T>
#ifdef __METAL__
using Bits = ::metal::conditional_t<
    sizeof(T) == 1,
    uint8_t,
    ::metal::conditional_t<
        sizeof(T) == 2,
        uint16_t,
        ::metal::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
#else
using Bits = std::conditional_t<
    sizeof(T) == 1,
    uint8_t,
    std::conditional_t<
        sizeof(T) == 2,
        uint16_t,
        std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
#endif

// This is std::bit_cast, which needs C++20 and, in device code, nvcc's
// --expt-relaxed-constexpr (torch::headeronly::bit_cast can be std::bit_cast,
// or a memcpy, which isn't constexpr). Not named bit_cast, which
// argument-dependent lookup would make ambiguous with c10::bit_cast for c10
// types.
template <typename To, typename From>
#ifdef __METAL__
inline To cast_bits(From x) {
  // Metal's as_type builtin must be unqualified.
  return as_type<To>(x);
}
#else
C10_HOST_DEVICE constexpr To cast_bits(const From& x) {
  return __builtin_bit_cast(To, x);
}
#endif

#ifndef __METAL__
// Whether the default conversion to T saturates to the largest finite value on
// overflow, rather than producing infinity or, without infinity, NaN.
template <typename T>
struct Saturates : std::false_type {};
template <>
struct Saturates<Float8_e4m3fn> : std::true_type {};
template <>
struct Saturates<Float8_e5m3fnu> : std::true_type {};

// The result of rounding past the largest finite magnitude of T.
template <typename T>
constexpr T overflow_value() {
  using L = std::numeric_limits<T>;
  if constexpr (Saturates<T>::value) {
    return L::max();
  } else if constexpr (L::has_infinity) {
    return L::infinity();
  } else {
    return L::quiet_NaN();
  }
}
#endif // __METAL__

// Requires x != 0. This is std::countl_zero, which needs C++20 and, in device
// code, nvcc's --expt-relaxed-constexpr.
#ifndef __METAL__
C10_HOST_DEVICE
#endif
inline int leading_zeros(uint64_t x) {
#if defined(__METAL__)
  return ::metal::clz(x);
#elif defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __clzll(static_cast<long long>(x));
#elif defined(_MSC_VER) && !defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
  unsigned long index = 0;
  _BitScanReverse64(&index, x);
  return 63 - static_cast<int>(index);
#else
  return __builtin_clzll(x);
#endif
}

// A destination format of convert_with_rounding, as values rather than a type,
// so that one function, convert_to_format, converts to any of them (e.g. in a
// single GPU kernel for every dtype). kFloatFormat<T> describes T.
struct FloatFormat {
  // Without the implicit leading 1.
  int mantissa_bits;
  // Exponent of the smallest normal value (std::numeric_limits'
  // min_exponent - 1).
  int min_normal_exponent;
  bool has_subnormals;
  // 0 for unsigned formats.
  uint32_t sign_bit;
  // Encodings.
  uint32_t max_finite;
  uint32_t nan;
  uint32_t overflow;
};
static_assert(
    sizeof(FloatFormat) == 28,
    "FloatFormat layout crosses the host/Metal boundary");

#ifndef __METAL__
// T's format: T is described by its std::numeric_limits and Saturates. T's
// finite magnitudes, in increasing order, must have consecutive encodings
// starting at 0, which holds for IEEE-like formats including their subnormals.
// A variable (the lambda only initializes it) rather than a function: device
// code (convert_with_rounding) can read a constexpr variable, but not call
// numeric_limits' constexpr host functions without nvcc's
// --expt-relaxed-constexpr. convert_with_rounding passes it as a constant,
// which the compiler folds into convert_to_format.
template <typename T>
inline constexpr FloatFormat kFloatFormat = [] {
  using L = std::numeric_limits<T>;
  static_assert(
      L::is_specialized && !L::is_integer && L::radix == 2,
      "the destination must be a binary floating-point format");
  constexpr bool has_subnormals = L::has_denorm == std::denorm_present;
  static_assert(
      has_subnormals || cast_bits<Bits<T>>(L::min()) == 0,
      "a destination without subnormals must have no zero either, so that "
      "encoding 0 is its smallest normal value");
  return FloatFormat{
      L::digits - 1,
      L::min_exponent - 1,
      has_subnormals,
      L::is_signed ? uint32_t{1} << (sizeof(T) * 8 - 1) : 0,
      cast_bits<Bits<T>>(L::max()),
      cast_bits<Bits<T>>(L::quiet_NaN()),
      cast_bits<Bits<T>>(overflow_value<T>())};
}();
#endif // __METAL__

// convert_with_rounding to the format dst, which must have fewer mantissa bits
// than Src: returns the encoding of the result.
template <typename Src>
#ifdef __METAL__
inline uint32_t
#else
C10_HOST_DEVICE C10_ALWAYS_INLINE uint32_t
#endif
convert_to_format(Src x, FloatFormat dst, FloatRoundingMode mode) {
#ifdef __METAL__
  using SrcL = ::metal::numeric_limits<Src>;
  static_assert(::metal::is_same_v<Src, float>, "the source must be float");
#else
  using SrcL = std::numeric_limits<Src>;
  static_assert(
      std::is_same_v<Src, float> || std::is_same_v<Src, double>,
      "the source must be float or double");
#endif

  constexpr int kSrcMantBits = SrcL::digits - 1;
  // The bits that are neither the sign nor the mantissa.
  constexpr int kSrcExpBits = sizeof(Src) * 8 - SrcL::digits;
  constexpr uint32_t kSrcExpMax = (1u << kSrcExpBits) - 1;
  // Exponent of the smallest normal value.
  constexpr int kSrcExpMin = SrcL::min_exponent - 1;
  constexpr int kSrcBias = 1 - kSrcExpMin;

  const int dst_bias = (dst.has_subnormals ? 1 : 0) - dst.min_normal_exponent;
  // The fnuz formats encode NaN as negative zero.
  const bool dst_has_neg_zero = dst.sign_bit != 0 && dst.nan != dst.sign_bit;

  // The mantissa arithmetic fits in the source's width (32 bits for float, so
  // that it doesn't need 64-bit operations).
  using Mant = Bits<Src>;
  auto src_enc = cast_bits<Mant>(x);
  auto src_exp = static_cast<uint32_t>((src_enc >> kSrcMantBits) & kSrcExpMax);
  Mant src_mant = src_enc & ((Mant{1} << kSrcMantBits) - 1);
  bool neg = dst.sign_bit != 0 && (src_enc >> (sizeof(Src) * 8 - 1)) != 0;
  // Sign bit to apply to a nonzero result; the fnuz NaN is 0x80 either way.
  uint32_t dst_sign = neg ? dst.sign_bit : 0;

  if (src_exp == kSrcExpMax) {
    return (src_mant != 0 ? dst.nan : dst.overflow) | dst_sign;
  }
  if (src_exp == 0 && src_mant == 0) {
    return dst_has_neg_zero ? dst_sign : 0;
  }

  bool src_normal = src_exp > 0;

  // |x| = explicit_mantissa * 2^(unbiased_exponent - kSrcMantBits), where
  // explicit_mantissa has its leading 1 explicitly at bit kSrcMantBits.
  Mant explicit_mantissa = 0;
  int unbiased_exponent = 0;
  if (src_normal) {
    // Make the implicit leading 1 explicit.
    explicit_mantissa = src_mant | (Mant{1} << kSrcMantBits);
    unbiased_exponent = static_cast<int>(src_exp) - kSrcBias;
  } else {
    // Normalize the subnormal, which takes unbiased_exponent below kSrcExpMin.
    int norm_shift = leading_zeros(src_mant) - (63 - kSrcMantBits);
    explicit_mantissa = src_mant << norm_shift;
    unbiased_exponent = kSrcExpMin - norm_shift;
  }

  bool dst_normal = unbiased_exponent >= dst.min_normal_exponent;

  if (!dst_normal && !dst.has_subnormals) {
    // Without subnormals there is no zero either: encoding 0 is the smallest
    // normal value (see kFloatFormat).
    return 0;
  }

  // Number of low bits of explicit_mantissa below the destination's quantum at
  // this exponent.
  int shift = kSrcMantBits - dst.mantissa_bits;
  // For subnormals we allow the leading 1 to move to a lower position.
  if (!dst_normal) {
    shift += dst.min_normal_exponent - unbiased_exponent;
  }
  // Shifts by Mant's width or more are undefined behavior, hence clamp. This
  // doesn't change the result: beyond kSrcMantBits + 1 even the leading 1 is
  // below the guard bit, so the value only sets sticky.
  shift = shift < kSrcMantBits + 2 ? shift : kSrcMantBits + 2;
  // The bits from the quantum up are kept, the one below is the guard bit and
  // the rest are sticky.
  Mant kept = explicit_mantissa >> shift;
  bool guard = (explicit_mantissa >> (shift - 1)) & 1;
  bool sticky = (explicit_mantissa & ((Mant{1} << (shift - 1)) - 1)) != 0;

  // The destination's unsigned encoding of the value truncated to its
  // precision. Past the destination's range, it can take more than 32 bits
  // (from double), but not more than Mant's.
  Mant dst_exp = 0;
  Mant dst_mant = 0;
  if (dst_normal) {
    dst_exp = static_cast<Mant>(unbiased_exponent + dst_bias);
    dst_mant = kept - (Mant{1} << dst.mantissa_bits); // drop the leading 1
  } else {
    dst_mant = kept;
  }

  Mant dst_enc = (dst_exp << dst.mantissa_bits) | dst_mant;

  // Consecutive magnitudes have consecutive encodings, so rounding up is a +1
  // that carries into the exponent, or past the largest finite value, by
  // itself.
  bool to_zero = mode == FloatRoundingMode::TowardZero ||
      (mode == FloatRoundingMode::TowardPositive && neg) ||
      (mode == FloatRoundingMode::TowardNegative && !neg);
  if (mode == FloatRoundingMode::ToNearestEven) {
    dst_enc += guard && (sticky || (dst_enc & 1) || dst.mantissa_bits == 0);
  } else if (!to_zero) {
    dst_enc += guard || sticky;
  }

  if (dst_enc > dst.max_finite) {
    return (to_zero ? dst.max_finite : dst.overflow) | dst_sign;
  }
  if (dst_enc == 0 && !dst_has_neg_zero) {
    return 0;
  }
  return static_cast<uint32_t>(dst_enc) | dst_sign;
}

} // namespace detail

#ifndef __METAL__
// Converts x to the narrower floating-point type Dst with the given rounding
// direction, with the semantics described at the top of this file.
//
// Src is float or double: Half and BFloat16 sources must be converted to float
// first, which is exact. Dst is float (from double only), Half, BFloat16 or a
// Float8 type, as described by detail::kFloatFormat.
template <typename Dst, typename Src>
C10_HOST_DEVICE Dst convert_with_rounding(Src x, FloatRoundingMode mode) {
  static_assert(
      std::is_same_v<Src, float> || std::is_same_v<Src, double>,
      "the source must be float or double");
  static_assert(
      std::numeric_limits<Src>::digits > std::numeric_limits<Dst>::digits,
      "the destination must have fewer mantissa bits than the source");
  constexpr detail::FloatFormat kDst = detail::kFloatFormat<Dst>;
  const uint32_t bits = detail::convert_to_format(x, kDst, mode);
  return detail::cast_bits<Dst>(static_cast<detail::Bits<Dst>>(bits));
}
#endif // __METAL__

#ifdef __METAL__
} // namespace headeronly
} // namespace torch
#else
HIDDEN_NAMESPACE_END(torch, headeronly)
#endif

namespace c10 {
#ifndef __METAL__
using torch::headeronly::convert_with_rounding;
#endif
using torch::headeronly::FloatRoundingMode;
} // namespace c10
