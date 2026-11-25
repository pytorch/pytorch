#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/core/DeviceType.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/shim_utils.h>

#include <memory>

HIDDEN_NAMESPACE_BEGIN(torch, stable, accelerator)

using DeleterFnPtr = void (*)(void*);

namespace {
inline void delete_device_guard(void* ptr) {
  STABLE_TORCH_ERROR_CODE_CHECK(
      aoti_torch_delete_device_guard(reinterpret_cast<DeviceGuardHandle>(ptr)));
}

} // namespace

// This is bigger than DeviceIndex in c10/core/Device.h but it is the type we
// can converge on in this world as DeviceIndex in libtorch is not stable.
/**
 * @brief Device index type for stable ABI.
 *
 * Minimum compatible version: PyTorch 2.9.
 */
using DeviceIndex = int32_t;

using StreamId = int64_t; // this is from c10/core/Stream.h

/**
 * @brief A stable ABI version of c10::DeviceGuard.
 *
 * RAII class that sets the current device to the specified device index
 * on construction and restores the previous device on destruction.
 *
 * Minimum compatible version: PyTorch 2.9.
 */
class DeviceGuard {
 public:
  /// \private
  explicit DeviceGuard() = delete;

  /**
   * @brief Constructs a DeviceGuard that sets the current device.
   *
   * @param device_index The device index to set as the current device.
   *
   * Minimum compatible version: PyTorch 2.9.
   */
  explicit DeviceGuard(DeviceIndex device_index)
      : guard_(nullptr, delete_device_guard) {
    DeviceGuardHandle ptr = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(
        aoti_torch_create_device_guard(device_index, &ptr));
    guard_.reset(ptr);
  }

  /**
   * @brief Changes the current device to the specified device index.
   *
   * @param device_index The new device index to set.
   *
   * Minimum compatible version: PyTorch 2.9.
   */
  void set_index(DeviceIndex device_index) {
    STABLE_TORCH_ERROR_CODE_CHECK(
        aoti_torch_device_guard_set_index(guard_.get(), device_index));
  }

 private:
  std::unique_ptr<DeviceGuardOpaque, DeleterFnPtr> guard_;
};

class Stream {
 public:
  explicit Stream() = delete;

  // Construct a stable::Stream from a StreamHandle
  // Steals ownership from the StreamHandle
  explicit Stream(StreamHandle stream)
      : stream_(stream, [](StreamHandle stream) {
          STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_delete_stream(stream));
        }) {}

  StreamId id() const {
    StreamId stream_id;
    STABLE_TORCH_ERROR_CODE_CHECK(
        aoti_torch_stream_id(stream_.get(), &stream_id));
    return stream_id;
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0
  void* nativeHandle() const {
    void* native_handle = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_stream_native_handle(stream_.get(), &native_handle));
    return native_handle;
  }
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0

 private:
  std::shared_ptr<StreamOpaque> stream_;
};

inline Stream getCurrentStream(DeviceIndex device_index) {
  StreamHandle stream = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_stream(device_index, &stream));
  return Stream(stream);
}

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
// Returns a borrowed native stream handle for the selected device type.
template <torch::headeronly::DeviceType device_type>
void* getStreamFromPool(bool is_high_priority, DeviceIndex device_index) =
    delete;

#ifdef USE_CUDA
template <>
inline void* getStreamFromPool<torch::headeronly::DeviceType::CUDA>(
    bool is_high_priority,
    DeviceIndex device_index) {
  void* stream = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_cuda_stream_from_pool(is_high_priority, device_index, &stream));
  return stream;
}
#endif // USE_CUDA

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#ifdef USE_XPU
template <>
inline void* getStreamFromPool<torch::headeronly::DeviceType::XPU>(
    bool is_high_priority,
    DeviceIndex device_index) {
  void* stream = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_xpu_stream_from_pool(is_high_priority, device_index, &stream));
  return stream;
}
#endif

#ifdef USE_MPS
template <torch::headeronly::DeviceType device_type>
void* getStreamFromPool(DeviceIndex device_index) = delete;

template <>
inline void* getStreamFromPool<torch::headeronly::DeviceType::MPS>(
    DeviceIndex device_index) {
  void* stream = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_mps_stream_from_pool(device_index, &stream));
  return stream;
}
#endif // USE_MPS
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0

/**
 * @brief Gets the current device index.
 *
 * Returns the index of the currently active device for the accelerator.
 *
 * @return The current device index.
 *
 * Minimum compatible version: PyTorch 2.9.
 */
inline DeviceIndex getCurrentDeviceIndex() {
  DeviceIndex device_index;
  STABLE_TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_device_index(&device_index));
  return device_index;
}

#ifdef USE_CUDA
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
/**
 * @brief Gets the current CUDA BLAS handle.
 *
 * @param setup Forwarded to at::cuda::getCurrentCUDABlasHandle on 2.16 and
 * newer targets. Earlier targets require true.
 * @return A borrowed BLAS handle owned by PyTorch.
 *
 * Minimum compatible runtime: PyTorch 2.10.
 * Build time minimum version: PyTorch 2.16.
 *
 * This wrapper is available when USE_CUDA is defined.
 */
inline void* getCurrentCUDABlasHandle(bool setup = true) {
  void* handle = nullptr;
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_current_cuda_blas_handle_v2(setup, &handle));
#elif TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
  STD_TORCH_CHECK(
      setup, "setup=false requires targeting PyTorch 2.16 or newer");
  STABLE_TORCH_ERROR_CODE_CHECK(torch_get_current_cuda_blas_handle(&handle));
#endif
  return handle;
}
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0
#endif // USE_CUDA

HIDDEN_NAMESPACE_END(torch, stable, accelerator)
