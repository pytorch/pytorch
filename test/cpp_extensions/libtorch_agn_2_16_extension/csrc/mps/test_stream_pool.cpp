#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>

namespace {
int64_t get_mps_stream_from_pool(bool native_handle) {
  auto stream = torch::stable::accelerator::getStreamFromPool<
      torch::headeronly::DeviceType::MPS>();
  if (native_handle) {
    return reinterpret_cast<intptr_t>(stream.nativeHandle());
  }
  return stream.id();
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("get_mps_stream_from_pool(bool native_handle) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("get_mps_stream_from_pool", TORCH_BOX(&get_mps_stream_from_pool));
}
