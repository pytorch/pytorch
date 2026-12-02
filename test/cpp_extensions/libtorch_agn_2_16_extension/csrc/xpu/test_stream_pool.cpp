#include <torch/csrc/stable/xpu.h>
#include <torch/csrc/stable/library.h>

namespace {
void* get_xpu_stream_from_pool(bool is_high_priority, int32_t device_index) {
  auto stream = torch::stable::xpu::getStreamFromPool(is_high_priority, device_index);
  return &stream.queue();
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("get_xpu_stream_from_pool(bool is_high_priority, int device_index) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("get_xpu_stream_from_pool", TORCH_BOX(&get_xpu_stream_from_pool));
}
