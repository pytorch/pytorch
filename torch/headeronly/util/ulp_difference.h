#pragma once

#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/NumericUtils.h>
#include <torch/headeronly/util/bit_cast.h>
#include <torch/headeronly/util/floating_point_utils.h>

#include <cstdint>
#include <limits>

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)

namespace detail {

C10_HOST_DEVICE inline uint16_t float_bits(Half x) {
  return x.x;
}

C10_HOST_DEVICE inline uint16_t float_bits(BFloat16 x) {
  return x.x;
}

C10_HOST_DEVICE inline uint32_t float_bits(float x) {
  return fp32_to_bits(x);
}

C10_HOST_DEVICE inline uint64_t float_bits(double x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return static_cast<uint64_t>(__double_as_longlong(x));
#else
  return bit_cast<uint64_t>(x);
#endif
}

// Maps a non-NaN value onto an unsigned number line on which neighboring
// representable values are neighboring integers and +0 and -0 coincide.
template <typename T>
C10_HOST_DEVICE inline uint64_t ordered_bits(T x) {
  using Bits = decltype(float_bits(x));
  constexpr auto sign = static_cast<Bits>(Bits{1} << (8 * sizeof(Bits) - 1));
  const auto bits = float_bits(x);
  const auto magnitude = static_cast<Bits>(bits & ~sign);
  return (bits & sign) ? uint64_t{sign} - magnitude
                       : uint64_t{sign} + magnitude;
}

} // namespace detail

// Returns how many units in the last place (ULPs) apart a and b are: the number
// of representable values of T you step through to get from one to the other.
// +0 and -0 are equal, and the largest finite value is one ULP from infinity.
// The result saturates at the largest int64_t, which is also returned if either
// argument is NaN so that tolerance checks such as `ulp_difference(a, b) <= 1`
// fail.
template <typename T>
C10_HOST_DEVICE inline int64_t ulp_difference(T a, T b) {
  constexpr auto max_distance = std::numeric_limits<int64_t>::max();
  if (_isnan(a) || _isnan(b)) {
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

namespace c10 {
using torch::headeronly::ulp_difference;
} // namespace c10
