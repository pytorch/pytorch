#pragma once

#include <torch/csrc/jit/serialization/flatbuffer_serializer.h>

#include <fstream>
#include <type_traits>

namespace torch::jit::detail {

template <typename Path>
void writeFlatbuffer(const Path& filename, const DetachedBuffer& buffer) {
  std::ofstream out;
  // Preserve the legacy string overload's stream error behavior.
  if constexpr (std::is_same_v<Path, std::filesystem::path>) {
    out.exceptions(std::ios::failbit | std::ios::badbit);
  }
  out.open(filename, std::ios::binary);
  out.write(
      static_cast<const char*>(buffer.data()),
      static_cast<std::streamsize>(buffer.size()));
  out.close();
}

} // namespace torch::jit::detail
