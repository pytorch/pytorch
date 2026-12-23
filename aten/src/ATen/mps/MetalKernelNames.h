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
    current = previous;
  }
};

} // namespace at::mps
