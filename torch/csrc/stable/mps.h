#pragma once

#include <torch/csrc/stable/accelerator.h>

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, mps)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_MPS)

class MPSStream {
 public:
  accelerator::StreamId id() const {
    return stream_.id();
  }

  torch::headeronly::DeviceType device_type() const {
    return torch::headeronly::DeviceType::MPS;
  }

  // Shares ownership of the opaque stream handle.
  accelerator::Stream unwrap() const {
    return stream_;
  }

 private:
  // Like CUDAStream(Stream), this constructor wraps an existing stream.
  // Native MPSStream(Stream) has different behavior: it creates a new Metal
  // command queue. Keep this constructor private so only getStreamFromPool()
  // can use it to wrap a pooled stream.
  explicit MPSStream(accelerator::Stream stream) : stream_(std::move(stream)) {}

  friend MPSStream getStreamFromPool();

  accelerator::Stream stream_;
};

// at::mps returns a borrowed MPSStream*. This value wraps its stream identity
// so the native MPS type stays behind the ABI. The pool owns the native stream.
inline MPSStream getStreamFromPool() {
  StreamHandle handle = nullptr;
  // MPSGuardImpl::getNewStream ignores both the device and the priority.
  // Pass its default priority of 0.
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_new_stream(
      aoti_torch_device_type_mps(),
      /*device_index=*/-1,
      /*priority=*/0,
      &handle));
  return MPSStream(accelerator::Stream(handle));
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_MPS)

HIDDEN_NAMESPACE_END(torch, stable, mps)
