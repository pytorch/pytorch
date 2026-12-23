#pragma once

#include <string>
#include <utility>
#include <vector>

namespace at::mps {

// Nested ATen calls report launches on the innermost active operator.
struct MetalKernelNames {
  static inline thread_local MetalKernelNames* current = nullptr;
  std::vector<std::string> names;
  MetalKernelNames* previous = std::exchange(current, this);

  ~MetalKernelNames() {
    // Overlapping profiler scopes can close out of order.
    for (auto** link = &current; *link; link = &(*link)->previous) {
      if (*link == this) {
        *link = previous;
        break;
      }
    }
  }
};

} // namespace at::mps
