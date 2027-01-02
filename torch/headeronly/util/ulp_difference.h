#pragma once

#include <torch/headeronly/macros/Macros.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)

namespace detail {

template <std::size_t Size>
struct unsigned_of_size;
template <>
struct unsigned_of_size<1> {
  using type = uint8_t;
};
template <>
struct unsigned_of_size<2> {
  using type = uint16_t;
};
template <>
struct unsigned_of_size<4> {
  using type = uint32_t;
};
template <>
struct unsigned_of_size<8> {
  using type = uint64_t;
};

template <typename T>
inline constexpr bool is_ulp_measurable_v =
    std::numeric_limits<T>::is_specialized &&
    !std::numeric_limits<T>::is_integer && std::is_trivially_copyable_v<T> &&
    (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

template <typename T>
C10_HOST_DEVICE inline uint64_t raw_bits(T x) {
  typename unsigned_of_size<sizeof(T)>::type bits;
  std::memcpy(&bits, &x, sizeof(T));
  return bits;
}

template <typename T>
C10_HOST_DEVICE inline bool is_nan(T x) {
  if constexpr (std::numeric_limits<T>::is_iec559) {
    // IEEE 754 NaNs are the encodings whose magnitude is above infinity's.
    constexpr auto magnitude_mask = (uint64_t{1} << (8 * sizeof(T) - 1)) - 1;
    return (raw_bits(x) & magnitude_mask) >
        (raw_bits(std::numeric_limits<T>::infinity()) & magnitude_mask);
  } else {
    // The other formats are narrower than float and convert to it exactly.
    return is_nan(static_cast<float>(x));
  }
}

// Maps a non-NaN value onto an unsigned number line on which neighboring
// representable values are neighboring integers.
template <typename T>
C10_HOST_DEVICE inline uint64_t ordered_bits(T x) {
  const auto bits = raw_bits(x);
  if constexpr (std::numeric_limits<T>::is_signed) {
    // Sign-magnitude encoding: mirror negative values below the positive ones
    // so that +0 and -0 coincide. The fnuz formats spend the -0 encoding on
    // NaN, which callers have already excluded.
    constexpr auto sign = uint64_t{1} << (8 * sizeof(T) - 1);
    const auto magnitude = bits & (sign - 1);
    return (bits & sign) ? sign - magnitude : sign + magnitude;
  } else {
    // Formats without a sign bit, such as Float8_e8m0fnu, already order their
    // encodings by value.
    return bits;
  }
}

} // namespace detail

// Returns how many units in the last place (ULPs) apart a and b are: the number
// of representable values of T you step through to get from one to the other.
// T is any floating-point type with std::numeric_limits whose encoding is
// sign-magnitude or unsigned: float, double, Half, BFloat16 and every Float8
// format. +0 and -0 are equal, and the largest finite value is one ULP from
// infinity. The result saturates at the largest int64_t, which is also returned
// if either argument is NaN so that tolerance checks such as
// `ulp_difference(a, b) <= 1` fail.
template <typename T>
C10_HOST_DEVICE inline int64_t ulp_difference(T a, T b) {
  static_assert(
      detail::is_ulp_measurable_v<T>,
      "ulp_difference needs a 1, 2, 4 or 8 byte floating-point type with "
      "std::numeric_limits");
  constexpr auto max_distance = std::numeric_limits<int64_t>::max();
  if (detail::is_nan(a) || detail::is_nan(b)) {
    return max_distance;
  }
  const auto ordered_a = detail::ordered_bits(a);
  const auto ordered_b = detail::ordered_bits(b);
  const auto distance =
      ordered_a > ordered_b ? ordered_a - ordered_b : ordered_b - ordered_a;
  return distance > static_cast<uint64_t>(max_distance)
      ? max_distance
      : static_cast<int64_t>(distance);
}

HIDDEN_NAMESPACE_END(torch, headeronly)
