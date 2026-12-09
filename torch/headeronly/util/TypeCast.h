#pragma once
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Float8_e4m3fn.h>
#include <torch/headeronly/util/Float8_e4m3fnuz.h>
#include <torch/headeronly/util/Float8_e5m2.h>
#include <torch/headeronly/util/Float8_e5m2fnuz.h>
#include <torch/headeronly/util/Float8_e5m3fnu.h>
#include <torch/headeronly/util/Float8_e8m0fnu.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/complex.h>
#include <torch/headeronly/util/floating_point_utils.h>
#include <torch/headeronly/util/overflows.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

C10_CLANG_DIAGNOSTIC_PUSH()
#if C10_CLANG_HAS_WARNING("-Wimplicit-float-conversion")
C10_CLANG_DIAGNOSTIC_IGNORE("-Wimplicit-float-conversion")
#endif
#if C10_CLANG_HAS_WARNING("-Wimplicit-int-float-conversion")
C10_CLANG_DIAGNOSTIC_IGNORE("-Wimplicit-int-float-conversion")
#endif

namespace c10 {

template <typename dest_t, typename src_t>
struct needs_real {
  constexpr static bool value =
      (torch::headeronly::is_complex<src_t>::value &&
       !torch::headeronly::is_complex<dest_t>::value);
};

template <bool, typename src_t>
struct maybe_real {
  C10_HOST_DEVICE static inline src_t apply(src_t src) {
    return src;
  }
};

template <typename src_t>
struct maybe_real<true, src_t> {
  C10_HOST_DEVICE static inline decltype(auto) apply(src_t src) {
    return src.real();
  }
};

template <bool, typename src_t>
struct maybe_bool {
  C10_HOST_DEVICE static inline src_t apply(src_t src) {
    return src;
  }
};

template <typename src_t>
struct maybe_bool<true, src_t> {
  C10_HOST_DEVICE static inline decltype(auto) apply(src_t src) {
    // Don't use bool operator so as to also compile for ComplexHalf.
    return src.real() || src.imag();
  }
};

// Float -> integer is UB on out-of-range/NaN values; we keep the
// platform-defined result for NumPy compatibility and suppress UBSan only
// here, so the dispatching template below stays UBSan-clean.
template <typename dest_t, typename src_t>
C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline dest_t
unchecked_cast_to_int(src_t src) {
#if defined(__s390x__)
  // if float/double is +infinity, a different result is returned on s390x.
  // Process such case specially to get same behaviour as on x86.
  if constexpr (
      std::is_floating_point_v<src_t> && !std::is_floating_point_v<dest_t>) {
    if (std::isinf(src)) {
      if constexpr (std::is_same_v<dest_t, int>) {
        return static_cast<dest_t>(std::numeric_limits<int>::min());
      } else {
        return static_cast<dest_t>(std::numeric_limits<int64_t>::min());
      }
    }
  }
#endif /* defined(__s390x__) */
  return static_cast<dest_t>(src);
}

namespace detail {
// Whether a double can be rounded correctly to T through float: rounding it to
// odd (round_to_odd_float) and then with T's float conversion rounds it once,
// for binary formats that float covers with at least two more significand
// bits. Converting a double through T's float conversion directly would round
// twice. This holds for any T with a complete floating-point numeric_limits
// specialization whose conversion from float rounds to nearest (with any tie
// rule) and handles NaN, infinities and overflow as a conversion from double
// would.
// Complex types are excluded: their parts are converted on their own.
template <typename T>
inline constexpr bool rounds_through_float = [] {
  using L = std::numeric_limits<T>;
  using F = std::numeric_limits<float>;
  // Only floating-point specializations must have the other members.
  if constexpr (
      L::is_specialized && !L::is_integer &&
      !torch::headeronly::is_complex<T>::value) {
    return L::radix == 2 && L::digits + 2 <= F::digits &&
        L::max_exponent <= F::max_exponent &&
        L::min_exponent - L::digits >= F::min_exponent - F::digits + 2;
  } else {
    return false;
  }
}();
// This deliberately includes Half on aarch64 CPUs, where it is constructed from
// the native float16_t, which converts from double with a single rounding (fcvt
// h, d): GCC 13 to 15 vectorize that conversion for SVE as two roundings (fcvt
// z.s, z.d then fcvt z.h, z.s), so Half goes through round_to_odd_float there
// too.
} // namespace detail

template <typename dest_t, typename src_t>
struct static_cast_with_inter_type {
  C10_HOST_DEVICE static inline dest_t apply(src_t src) {
    constexpr bool real = needs_real<dest_t, src_t>::value;
    auto r = maybe_real<real, src_t>::apply(src);
    if constexpr (
        std::is_integral_v<dest_t> && !std::is_integral_v<decltype(r)>) {
      return unchecked_cast_to_int<dest_t>(r);
    } else if constexpr (
        std::is_same_v<decltype(r), double> &&
        torch::headeronly::is_complex<dest_t>::value) {
      // The real part on its own, so that it is rounded once.
      using part_t = std::decay_t<decltype(std::declval<dest_t>().real())>;
      return dest_t(
          static_cast_with_inter_type<part_t, double>::apply(r), part_t(0));
    } else if constexpr (
        std::is_same_v<decltype(r), double> &&
        detail::rounds_through_float<dest_t>) {
      return static_cast<dest_t>(detail::round_to_odd_float(r));
    } else {
      return static_cast<dest_t>(r);
    }
  }
};

// Partial template specialization for casting to bool.
// Need to handle complex types separately, as we don't
// simply want to cast the real part to bool.
template <typename src_t>
struct static_cast_with_inter_type<bool, src_t> {
  C10_HOST_DEVICE static inline bool apply(src_t src) {
    constexpr bool complex = needs_real<bool, src_t>::value;
    return static_cast<bool>(maybe_bool<complex, src_t>::apply(src));
  }
};

// Route float -> uint8 via int64 to get consistent results across CPU/GPU
// compilers; float -> unsigned directly is UB and platform-divergent.
template <typename src_t>
struct static_cast_with_inter_type<uint8_t, src_t> {
  C10_HOST_DEVICE static inline uint8_t apply(src_t src) {
    constexpr bool real = needs_real<uint8_t, src_t>::value;
    auto r = maybe_real<real, src_t>::apply(src);
    if constexpr (std::is_integral_v<decltype(r)>) {
      return static_cast<uint8_t>(static_cast<int64_t>(r));
    } else {
      return static_cast<uint8_t>(unchecked_cast_to_int<int64_t>(r));
    }
  }
};

template <>
struct static_cast_with_inter_type<c10::complex<c10::Half>, c10::BFloat16> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::BFloat16 src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<c10::complex<c10::Half>, c10::Float8_e5m2> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e5m2 src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::Float8_e5m2fnuz> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e5m2fnuz src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::Float8_e4m3fn> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e4m3fn src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::Float8_e4m3fnuz> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e4m3fnuz src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

// TODO(#146647): Can we make all these template specialization happen
// based off our apply macros?
template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::Float8_e8m0fnu> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e8m0fnu src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::Float8_e5m3fnu> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::Float8_e5m3fnu src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<c10::complex<c10::Half>, c10::Half> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(c10::Half src) {
    return static_cast<c10::complex<c10::Half>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::complex<double>> {
  C10_HOST_DEVICE static inline c10::complex<c10::Half> apply(
      c10::complex<double> src) {
    using part = static_cast_with_inter_type<c10::Half, double>;
    return c10::complex<c10::Half>(
        part::apply(src.real()), part::apply(src.imag()));
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e5m2> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e5m2 src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e5m2fnuz> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e5m2fnuz src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e4m3fn> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e4m3fn src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e4m3fnuz> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e4m3fnuz src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

// TODO(#146647): Can we make all these template specialization happen
// based off our apply macros?
template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e8m0fnu> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e8m0fnu src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::Float8_e5m3fnu> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Float8_e5m3fnu src) {
    return static_cast<c10::complex<c10::BFloat16>>(c10::complex<float>{src});
  }
};

template <>
struct static_cast_with_inter_type<c10::complex<c10::BFloat16>, c10::Half> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::Half src) {
    return static_cast<c10::complex<c10::BFloat16>>(
        static_cast<c10::complex<float>>(src));
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::complex<double>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::complex<double> src) {
    using part = static_cast_with_inter_type<c10::BFloat16, double>;
    return c10::complex<c10::BFloat16>(
        part::apply(src.real()), part::apply(src.imag()));
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::BFloat16>,
    c10::complex<c10::Half>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::complex<c10::Half> src) {
    return static_cast<c10::complex<c10::BFloat16>>(
        static_cast<c10::complex<float>>(src));
  }
};

template <>
struct static_cast_with_inter_type<
    c10::complex<c10::Half>,
    c10::complex<c10::BFloat16>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::Half>
  apply(c10::complex<c10::BFloat16> src) {
    return static_cast<c10::complex<c10::Half>>(
        static_cast<c10::complex<float>>(src));
  }
};

template <>
struct static_cast_with_inter_type<c10::Half, c10::complex<c10::BFloat16>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::Half apply(
      c10::complex<c10::BFloat16> src) {
    return static_cast<c10::Half>(static_cast<float>(src.real()));
  }
};

template <>
struct static_cast_with_inter_type<c10::BFloat16, c10::complex<c10::Half>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::BFloat16 apply(
      c10::complex<c10::Half> src) {
    return static_cast<c10::BFloat16>(static_cast<float>(src.real()));
  }
};

template <>
struct static_cast_with_inter_type<c10::BFloat16, c10::complex<c10::BFloat16>> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::BFloat16 apply(
      c10::complex<c10::BFloat16> src) {
    return src.real();
  }
};

template <>
struct static_cast_with_inter_type<c10::complex<c10::BFloat16>, c10::BFloat16> {
  C10_HOST_DEVICE __ubsan_ignore_undefined__ static inline c10::complex<
      c10::BFloat16>
  apply(c10::BFloat16 src) {
    return c10::complex<c10::BFloat16>{src, 0};
  }
};

template <typename To, typename From>
C10_HOST_DEVICE To convert(From f) {
  return static_cast_with_inter_type<To, From>::apply(f);
}

// Define with C10_NOINLINE to prevent code-size bloat.
[[noreturn]] C10_NOINLINE inline void report_overflow(const char* name) {
  std::ostringstream oss{};
  oss << "value cannot be converted to type " << name << " without overflow";
  // @allow-raw-throw: plain message required; STD_TORCH_CHECK adds prefix
  throw std::runtime_error(
      std::move(oss).str()); // runtime_error rather than domain_error (#33562)
}

template <typename To, typename From>
To checked_convert(From f, const char* name) {
  constexpr bool strict_unsigned =
      std::is_integral_v<To> && std::is_integral_v<From>;
  // Converting to bool can't overflow so we exclude this case from checking.
  if (!std::is_same_v<To, bool> && overflows<To, From>(f, strict_unsigned)) {
    report_overflow(name);
  }
  return convert<To, From>(f);
}

// Range-checked conversion that PERMITS signed->unsigned two's-complement
// wraparound (via overflows() with its default strict_unsigned=false). Retained
// only to preserve the historical behavior of the few call sites that relied on
// the wrap. DO NOT use in new code: use c10::safe_conv (strict integer
// narrowing, c10/util/safe_conv.h) or c10::checked_convert (general, above).
template <typename To, typename From>
To unsafe_wrapping_convert(From f, const char* name) {
  // Converting to bool can't overflow so we exclude this case from checking.
  if (!std::is_same_v<To, bool> && overflows<To, From>(f)) {
    report_overflow(name);
  }
  return convert<To, From>(f);
}

} // namespace c10

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)
using c10::checked_convert;
using c10::convert;
using c10::maybe_bool;
using c10::maybe_real;
using c10::needs_real;
using c10::report_overflow;
using c10::static_cast_with_inter_type;
using c10::unchecked_cast_to_int;
using c10::unsafe_wrapping_convert;
namespace detail {
using c10::detail::rounds_through_float;
} // namespace detail
HIDDEN_NAMESPACE_END(torch, headeronly)

C10_CLANG_DIAGNOSTIC_POP()

// Trigger tests for D25440771. TODO: Remove this line any time you want.
