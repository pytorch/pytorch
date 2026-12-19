#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace c10d::detail {

inline std::optional<int64_t> tryAddCounter(int64_t previous, int64_t delta) {
  const bool overflow =
      (delta > 0 && previous > std::numeric_limits<int64_t>::max() - delta) ||
      (delta < 0 && previous < std::numeric_limits<int64_t>::min() - delta);
  if (overflow) {
    return std::nullopt;
  }
  return previous + delta;
}

inline int64_t checkedAddValue(
    const std::vector<uint8_t>& value,
    int64_t delta) {
  if (value.empty()) {
    return delta;
  }
  const auto* data = reinterpret_cast<const char*>(value.data());
  const int64_t previous = std::stoll(std::string(data, value.size()));
  const auto sum = tryAddCounter(previous, delta);
  TORCH_CHECK_WITH(
      DistStoreError,
      sum.has_value(),
      "Store::add result is outside int64 range (previous=",
      previous,
      ", delta=",
      delta,
      ")");
  return *sum;
}

} // namespace c10d::detail
