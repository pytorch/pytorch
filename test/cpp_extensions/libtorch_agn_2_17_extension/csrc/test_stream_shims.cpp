#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>

namespace {
using torch::stable::Device;
using torch::stable::accelerator::Stream;
namespace detail = torch::stable::detail;

Stream new_stream(Device device, int32_t priority) {
  const auto type = detail::to<int32_t>(detail::from(device.type()));
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_new_stream(
      type, device.index(), priority, &handle));
  STD_TORCH_CHECK(handle != nullptr);
  return Stream(handle);
}

Stream stream_from_global_pool(Device device, bool high_priority) {
  const auto type = detail::to<int32_t>(detail::from(device.type()));
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_stream_from_global_pool(
      type, device.index(), high_priority, &handle));
  STD_TORCH_CHECK(handle != nullptr);
  return Stream(handle);
}

std::tuple<Stream, Device> stream_and_device(const Stream& stream) {
  return {stream, stream.device()};
}

Device stream_device_type(const Stream& stream) {
  return Device(stream.device_type());
}

int64_t stream_device_index(const Stream& stream) {
  return stream.device_index();
}

std::tuple<bool, bool> compare_streams(const Stream& lhs, const Stream& rhs) {
  return {lhs == rhs, lhs != rhs};
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("stream_device_type(Stream stream) -> Device");
  m.def("stream_device_index(Stream stream) -> int");
  m.def("compare_streams(Stream lhs, Stream rhs) -> (bool, bool)");
  m.def("stream_and_device(Stream stream) -> (Stream, Device)");
  m.def("new_stream(Device device, int priority) -> Stream");
  m.def("stream_from_global_pool(Device device, bool high_priority) -> Stream");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("stream_device_type", TORCH_BOX(&stream_device_type));
  m.impl("stream_device_index", TORCH_BOX(&stream_device_index));
  m.impl("compare_streams", TORCH_BOX(&compare_streams));
  m.impl("stream_and_device", TORCH_BOX(&stream_and_device));
  m.impl("new_stream", TORCH_BOX(&new_stream));
  m.impl("stream_from_global_pool", TORCH_BOX(&stream_from_global_pool));
}
