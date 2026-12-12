#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace at::mkl {

template <typename Count, typename Function>
void for_each_vsl_chunk(int64_t begin, int64_t end, Function&& function) {
  while (begin < end) {
    const auto length = static_cast<Count>(
        std::min<int64_t>(end - begin, std::numeric_limits<Count>::max()));
    function(begin, length);
    begin += length;
  }
}

} // namespace at::mkl
