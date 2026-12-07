#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/device_struct.h>
#include <torch/csrc/stable/device_type.h>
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

/**
 * @brief A stable ABI version of c10::Stream.
 *
 * Copies share an opaque handle to the same stream. Destroying the last
 * copy releases the handle. The native stream has a separate lifetime.
 *
 * Minimum compatible runtime: PyTorch 2.9.
 * Build time minimum version: PyTorch 2.9.
 */
class Stream {
 public:
  /// \private
  explicit Stream() = delete;

  /**
   * @brief Takes ownership of an existing stream handle.
   *
   * @param stream An owning handle transferred by the caller.
   *
   * Minimum compatible runtime: PyTorch 2.9.
   * Build time minimum version: PyTorch 2.9.
   */
  explicit Stream(StreamHandle stream)
      : stream_(stream, [](StreamHandle stream) {
          STABLE_TORCH_ERROR_CODE_CHECK(aoti_torch_delete_stream(stream));
        }) {}

  /**
   * @brief Returns the stream's ID on its device.
   *
   * Minimum compatible runtime: PyTorch 2.9.
   * Build time minimum version: PyTorch 2.9.
   */
  StreamId id() const {
    StreamId stream_id;
    STABLE_TORCH_ERROR_CODE_CHECK(
        aoti_torch_stream_id(stream_.get(), &stream_id));
    return stream_id;
  }

  /**
   * @brief Returns the borrowed stream handle owned by this wrapper.
   *
   * Minimum compatible runtime: PyTorch 2.9.
   * Build time minimum version: PyTorch 2.17.
   */
  StreamHandle get() const {
    return stream_.get();
  }

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0
  /**
   * @brief Returns a borrowed native stream handle from the backend.
   *
   * Minimum compatible runtime: PyTorch 2.13.
   * Build time minimum version: PyTorch 2.13.
   */
  void* nativeHandle() const {
    void* native_handle = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_stream_native_handle(stream_.get(), &native_handle));
    return native_handle;
  }
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0
  /**
   * @brief Returns the device associated with this stream.
   *
   * Device accessors and comparisons can throw if a shim fails or the
   * extension cannot map the runtime's device type.
   *
   * Minimum compatible runtime: PyTorch 2.17.
   * Build time minimum version: PyTorch 2.17.
   */
  Device device() const {
    int32_t type = 0;
    DeviceIndex index = -1;
    STABLE_TORCH_ERROR_CODE_CHECK(
        torch_stream_get_device(stream_.get(), &type, &index));
    return Device(torch::stable::detail::device_type_from_shim(type), index);
  }

  /**
   * @brief Returns the type of device associated with this stream.
   *
   * c10::Stream::device_type() is noexcept. This accessor can throw if the
   * shim fails or the extension cannot map the runtime's device type.
   *
   * Minimum compatible runtime: PyTorch 2.17.
   * Build time minimum version: PyTorch 2.17.
   */
  torch::headeronly::DeviceType device_type() const {
    return device().type();
  }

  /**
   * @brief Returns the index of the device associated with this stream.
   *
   * Minimum compatible runtime: PyTorch 2.17.
   * Build time minimum version: PyTorch 2.17.
   */
  DeviceIndex device_index() const {
    return device().index();
  }

  /**
   * @brief Returns true if both streams have the same device and stream ID.
   *
   * Minimum compatible runtime: PyTorch 2.17.
   * Build time minimum version: PyTorch 2.17.
   */
  bool operator==(const Stream& other) const {
    return device() == other.device() && id() == other.id();
  }

  /**
   * @brief Returns true if the streams differ in device or stream ID.
   *
   * Minimum compatible runtime: PyTorch 2.17.
   * Build time minimum version: PyTorch 2.17.
   */
  bool operator!=(const Stream& other) const {
    return !(*this == other);
  }
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

 private:
  std::shared_ptr<StreamOpaque> stream_;
};

inline Stream getCurrentStream(DeviceIndex device_index) {
  StreamHandle stream = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_stream(device_index, &stream));
  return Stream(stream);
}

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
