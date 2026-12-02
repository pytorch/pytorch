#include <torch/csrc/stable/mps.h>
#include <torch/csrc/stable/library.h>

#include "../stream_test.h"

namespace {
int64_t get_mps_stream_from_pool(bool native_handle) {
  const auto mps_stream = torch::stable::mps::getStreamFromPool();
  check_stream_conversions(mps_stream, torch::headeronly::DeviceType::MPS);
  if (native_handle) {
    return reinterpret_cast<intptr_t>(mps_stream.unwrap().nativeHandle());
  }
  return mps_stream.id();
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("get_mps_stream_from_pool(bool native_handle) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("get_mps_stream_from_pool", TORCH_BOX(&get_mps_stream_from_pool));
}
