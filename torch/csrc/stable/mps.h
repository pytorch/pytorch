#pragma once

#include <torch/csrc/stable/accelerator.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#ifdef USE_MPS

#include <utility>

HIDDEN_NAMESPACE_BEGIN(torch, stable, mps)

class MPSStream {
 public:
  accelerator::StreamId id() const {
    return stream_.id();
  }

  torch::headeronly::DeviceType device_type() const {
    return torch::headeronly::DeviceType::MPS;
  }

  accelerator::Stream unwrap() const {
    return stream_;
  }

  operator accelerator::Stream() const {
    return unwrap();
  }

 private:
  explicit MPSStream(accelerator::Stream stream) : stream_(std::move(stream)) {}

  friend MPSStream getStreamFromPool();

  accelerator::Stream stream_;
};

inline MPSStream getStreamFromPool() {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_mps_stream_from_pool(&handle));
  return MPSStream(accelerator::Stream(handle));
}

HIDDEN_NAMESPACE_END(torch, stable, mps)

#endif // USE_MPS
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
