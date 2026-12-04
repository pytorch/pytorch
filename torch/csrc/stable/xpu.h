#pragma once

#include <torch/csrc/stable/accelerator.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_XPU)
#include <sycl/sycl.hpp>
#endif

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, xpu)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_XPU)

class XPUStream {
 public:
  enum Unchecked { UNCHECKED };

  // Shares the handle with the generic stream and checks its backend.
  explicit XPUStream(accelerator::Stream stream) : stream_(std::move(stream)) {
    STD_TORCH_CHECK(
        stream_.device_type() == torch::headeronly::DeviceType::XPU,
        "Expected XPU stream");
  }

  // Shares the handle. The caller must supply a stream for an XPU.
  explicit XPUStream(Unchecked /*unused*/, accelerator::Stream stream)
      : stream_(std::move(stream)) {}

  bool operator==(const XPUStream& other) const {
    return unwrap() == other.unwrap();
  }

  bool operator!=(const XPUStream& other) const {
    return unwrap() != other.unwrap();
  }

  Device device() const {
    return stream_.device();
  }

  accelerator::DeviceIndex device_index() const {
    return stream_.device_index();
  }

  accelerator::StreamId id() const {
    return stream_.id();
  }

  torch::headeronly::DeviceType device_type() const {
    return torch::headeronly::DeviceType::XPU;
  }

  // Borrows the native SYCL queue.
  sycl::queue& queue() const {
    return *static_cast<sycl::queue*>(stream_.nativeHandle());
  }

  operator sycl::queue&() const {
    return queue();
  }

  operator sycl::queue*() const {
    return &queue();
  }

  // Both conversions share ownership of the opaque stream handle.
  accelerator::Stream unwrap() const {
    return stream_;
  }

  operator accelerator::Stream() const {
    return unwrap();
  }

 private:
  accelerator::Stream stream_;
};

inline XPUStream getStreamFromPool(
    bool is_high_priority = false,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_stream_from_global_pool(
      aoti_torch_device_type_xpu(), device_index, is_high_priority, &handle));
  return XPUStream(XPUStream::UNCHECKED, accelerator::Stream(handle));
}

inline XPUStream getStreamFromPool(
    int priority,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_new_stream(
      aoti_torch_device_type_xpu(), device_index, priority, &handle));
  return XPUStream(XPUStream::UNCHECKED, accelerator::Stream(handle));
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_XPU)

HIDDEN_NAMESPACE_END(torch, stable, xpu)
