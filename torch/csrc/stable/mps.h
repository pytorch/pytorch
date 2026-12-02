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
  // Constructed only from a pool handle. The native MPSStream(Stream)
  // constructor creates a new Metal command queue.
  explicit MPSStream(accelerator::Stream stream) : stream_(std::move(stream)) {}

  friend MPSStream getStreamFromPool();

  accelerator::Stream stream_;
};

// at::mps returns a borrowed MPSStream*. This value wraps its stream identity
// so the native MPS type stays behind the ABI. The pool owns the native stream.
inline MPSStream getStreamFromPool() {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_mps_stream_from_pool(&handle));
  return MPSStream(accelerator::Stream(handle));
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0 && defined(USE_MPS)

HIDDEN_NAMESPACE_END(torch, stable, mps)
