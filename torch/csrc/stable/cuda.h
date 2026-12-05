#pragma once

#include <torch/csrc/stable/accelerator.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_CUDA)
#include <cuda_runtime_api.h>
#endif

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, cuda)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_CUDA)

class CUDAStream {
 public:
  enum Unchecked { UNCHECKED };

  // Shares the handle with the generic stream and checks its backend.
  explicit CUDAStream(accelerator::Stream stream) : stream_(std::move(stream)) {
    STD_TORCH_CHECK(
        stream_.device_type() == torch::headeronly::DeviceType::CUDA,
        "Expected CUDA stream");
  }

  // Shares the handle. The caller must supply a CUDA stream.
  explicit CUDAStream(Unchecked /*unused*/, accelerator::Stream stream)
      : stream_(std::move(stream)) {}

  bool operator==(const CUDAStream& other) const {
    return unwrap() == other.unwrap();
  }

  bool operator!=(const CUDAStream& other) const {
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
    return torch::headeronly::DeviceType::CUDA;
  }

  // Borrows the native CUDA stream.
  cudaStream_t stream() const {
    return static_cast<cudaStream_t>(stream_.nativeHandle());
  }

  operator cudaStream_t() const {
    return stream();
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

inline CUDAStream getStreamFromPool(
    bool is_high_priority = false,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_stream_from_global_pool(
      aoti_torch_device_type_cuda(), device_index, is_high_priority, &handle));
  return CUDAStream(CUDAStream::UNCHECKED, accelerator::Stream(handle));
}

inline CUDAStream getStreamFromPool(
    int priority,
    accelerator::DeviceIndex device_index = -1) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_new_stream(
      aoti_torch_device_type_cuda(), device_index, priority, &handle));
  return CUDAStream(CUDAStream::UNCHECKED, accelerator::Stream(handle));
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_CUDA)

HIDDEN_NAMESPACE_END(torch, stable, cuda)
