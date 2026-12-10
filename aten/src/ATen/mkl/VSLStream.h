#pragma once

#include <ATen/mkl/Exceptions.h>
#include <mkl_vsl.h>

#include <cstdint>
#include <memory>
#include <type_traits>

namespace at::mkl {
namespace {

struct VSLStreamDeleter {
  void operator()(VSLStreamStatePtr stream) const noexcept {
    vslDeleteStream(&stream);
  }
};

using VSLStream = std::unique_ptr<std::remove_pointer_t<VSLStreamStatePtr>, VSLStreamDeleter>;

inline VSLStream make_stream(uint32_t seed, int64_t offset) {
  VSLStreamStatePtr raw = nullptr;
  const auto status = vslNewStream(&raw, VSL_BRNG_PHILOX4X32X10, seed);
  VSLStream stream(raw);
  check_vsl(status, "vslNewStream");
  if (offset != 0) {
    check_vsl(vslSkipAheadStream(stream.get(), offset), "vslSkipAheadStream");
  }
  return stream;
}

} // namespace
} // namespace at::mkl
