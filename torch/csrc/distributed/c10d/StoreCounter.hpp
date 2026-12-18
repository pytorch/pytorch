#pragma once

#include <c10/util/Exception.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace c10d::detail {

inline int64_t checkedAddValue(
    const std::vector<uint8_t>& value,
    int64_t delta) {
  if (value.empty()) {
    return delta;
  }
  const auto* data = reinterpret_cast<const char*>(value.data());
  const int64_t previous = std::stoll(std::string(data, value.size()));
  const bool overflow =
      (delta > 0 && previous > std::numeric_limits<int64_t>::max() - delta) ||
      (delta < 0 && previous < std::numeric_limits<int64_t>::min() - delta);
  TORCH_CHECK_WITH(
      DistStoreError,
      !overflow,
      "Store::add result is outside int64 range (previous=",
      previous,
      ", delta=",
      delta,
      ")");
  return previous + delta;
}

} // namespace c10d::detail
