#pragma once

#include <torch/csrc/stable/accelerator.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0
#ifdef USE_XPU

#include <sycl/sycl.hpp>

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, xpu)

class XPUStream {
 public:
  accelerator::StreamId id() const {
    return stream_.id();
  }

  torch::headeronly::DeviceType device_type() const {
    return torch::headeronly::DeviceType::XPU;
  }

  sycl::queue& queue() const {
    return *static_cast<sycl::queue*>(stream_.nativeHandle());
  }

  operator sycl::queue&() const {
    return queue();
  }

  operator sycl::queue*() const {
    return &queue();
  }

  accelerator::Stream unwrap() const {
    return stream_;
  }

  operator accelerator::Stream() const {
    return unwrap();
  }

 private:
  explicit XPUStream(accelerator::Stream stream) : stream_(std::move(stream)) {}

  friend XPUStream getStreamFromPool(
      bool is_high_priority,
      accelerator::DeviceIndex device_index);

  accelerator::Stream stream_;
};

inline XPUStream getStreamFromPool(
    bool is_high_priority = false,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_xpu_stream_from_pool(is_high_priority, device_index, &handle));
  return XPUStream(accelerator::Stream(handle));
}

// The stable pool shim supports only the boolean priority selector.
inline XPUStream getStreamFromPool(int, accelerator::DeviceIndex = -1) = delete;

HIDDEN_NAMESPACE_END(torch, stable, xpu)

#endif // USE_XPU
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0
