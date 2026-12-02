#pragma once

#include <torch/csrc/stable/accelerator.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#ifdef USE_CUDA

#include <cuda_runtime_api.h>

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, cuda)

class CUDAStream {
 public:
  accelerator::StreamId id() const {
    return stream_.id();
  }

  torch::headeronly::DeviceType device_type() const {
    return torch::headeronly::DeviceType::CUDA;
  }

  cudaStream_t stream() const {
    return static_cast<cudaStream_t>(stream_.nativeHandle());
  }

  operator cudaStream_t() const {
    return stream();
  }

  accelerator::Stream unwrap() const {
    return stream_;
  }

  operator accelerator::Stream() const {
    return unwrap();
  }

 private:
  explicit CUDAStream(accelerator::Stream stream)
      : stream_(std::move(stream)) {}

  friend CUDAStream getStreamFromPool(
      bool is_high_priority,
      accelerator::DeviceIndex device_index);

  accelerator::Stream stream_;
};

inline CUDAStream getStreamFromPool(
    bool is_high_priority = false,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_cuda_stream_handle_from_pool(
      is_high_priority, device_index, &handle));
  return CUDAStream(accelerator::Stream(handle));
}

// The stable pool shim supports only the boolean priority selector.
inline CUDAStream getStreamFromPool(
    int priority,
    accelerator::DeviceIndex device_index = -1) = delete;

HIDDEN_NAMESPACE_END(torch, stable, cuda)

#endif // USE_CUDA
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
