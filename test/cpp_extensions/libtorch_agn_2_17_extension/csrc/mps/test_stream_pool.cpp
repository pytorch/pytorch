#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/mps.h>

namespace {
using torch::stable::mps::getStreamFromPool;

int64_t get_mps_stream_from_pool() {
  return getStreamFromPool().id();
}

torch::stable::Device mps_stream_device_type() {
  return torch::stable::Device(getStreamFromPool().device_type());
}

void* mps_stream_native_handle() {
  return getStreamFromPool().unwrap().nativeHandle();
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("get_mps_stream_from_pool() -> int");
  m.def("mps_stream_device_type() -> Device");
  m.def("mps_stream_native_handle() -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("get_mps_stream_from_pool", TORCH_BOX(&get_mps_stream_from_pool));
  m.impl("mps_stream_device_type", TORCH_BOX(&mps_stream_device_type));
  m.impl("mps_stream_native_handle", TORCH_BOX(&mps_stream_native_handle));
}
