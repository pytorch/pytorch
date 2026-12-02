#ifdef USE_XPU
#include <c10/util/safe_conv.h>
#include <c10/xpu/XPUStream.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>
#include <torch/csrc/stable/c/shim.h>

namespace {
template <typename Priority>
AOTITorchError get_stream_handle_from_pool(
    Priority priority,
    int32_t device_index,
    StreamHandle* ret_stream) {
  AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
    const auto device =
        c10::safe_conv<c10::DeviceIndex>(device_index, "DeviceIndex");
    *ret_stream = reinterpret_cast<StreamHandle>(new c10::Stream(
        c10::xpu::getStreamFromPool(priority, device).unwrap()));
  });
}
} // namespace

AOTITorchError torch_get_xpu_stream_from_pool(
    bool is_high_priority,
    int32_t device_index,
    StreamHandle* ret_stream) {
  return get_stream_handle_from_pool(
      is_high_priority, device_index, ret_stream);
}

AOTITorchError torch_get_xpu_stream_from_pool_with_priority(
    int32_t priority,
    int32_t device_index,
    StreamHandle* ret_stream) {
  return get_stream_handle_from_pool(priority, device_index, ret_stream);
}
#endif // USE_XPU
