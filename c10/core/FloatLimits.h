#pragma once

#include <c10/core/ScalarType.h>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>

namespace c10 {

// std::numeric_limits of a floating-point dtype, looked up at run time. Doubles
// hold the values of every floating-point dtype exactly.
struct FloatLimits {
  int digits;
  int min_exponent;
  int max_exponent;
  bool is_signed;
  bool has_infinity;
  bool has_quiet_NaN;
  bool has_denorm;
  double min;
  double max;
  double lowest;
  double epsilon;
  // min without subnormals, as the standard requires.
  double denorm_min;
};

namespace detail {
template <typename T>
std::optional<FloatLimits> float_limits_of() {
  using L = std::numeric_limits<T>;
  if constexpr (!L::is_specialized || L::is_integer) {
    return std::nullopt;
  } else {
    return FloatLimits{
        L::digits,
        L::min_exponent,
        L::max_exponent,
        L::is_signed,
        L::has_infinity,
        L::has_quiet_NaN,
        L::has_denorm == std::denorm_present,
        static_cast<double>(L::min()),
        static_cast<double>(L::max()),
        static_cast<double>(L::lowest()),
        static_cast<double>(L::epsilon()),
        static_cast<double>(L::denorm_min())};
  }
}
} // namespace detail

// The limits of dtype, or nullopt if numeric_limits doesn't describe it as
// floating-point (complex dtypes have their real part's, as in torch.finfo).
inline const std::optional<FloatLimits>& float_limits(ScalarType dtype) {
  static const auto table = [] {
    std::array<
        std::optional<FloatLimits>,
        static_cast<size_t>(ScalarType::NumOptions)>
        table{};
#define C10_FLOAT_LIMITS_ENTRY(T, name) \
  table[static_cast<size_t>(ScalarType::name)] = detail::float_limits_of<T>();
    AT_FORALL_SCALAR_TYPES_WITH_COMPLEX_AND_QINTS(C10_FLOAT_LIMITS_ENTRY)
#undef C10_FLOAT_LIMITS_ENTRY
    return table;
  }();
  return table[static_cast<size_t>(dtype)];
}

} // namespace c10
