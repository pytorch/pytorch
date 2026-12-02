#pragma once

// This header provides C++ wrappers around commonly used CUDA API functions.
// The benefit of using C++ here is that we can raise an exception in the
// event of an error, rather than explicitly pass around error codes.  This
// leads to more natural APIs.
//
// The naming convention used here matches the naming convention of torch.cuda

#include <c10/core/Device.h>
#include <c10/core/impl/GPUTrace.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAMacros.h>
#include <cuda_runtime_api.h>
namespace c10::cuda {

class CUDAStream;

// NB: In the past, we were inconsistent about whether or not this reported
// an error if there were driver problems are not.  Based on experience
// interacting with users, it seems that people basically ~never want this
// function to fail; it should just return zero if things are not working.
// Oblige them.
// It still might log a warning for user first time it's invoked
C10_CUDA_API DeviceIndex device_count() noexcept;

// Version of device_count that throws is no devices are detected
C10_CUDA_API DeviceIndex device_count_ensure_non_zero();

C10_CUDA_API DeviceIndex current_device();

C10_CUDA_API void set_device(DeviceIndex device, const bool force = false);

C10_CUDA_API void device_synchronize();

// Streams must be on one device and in compatible capture states.
C10_CUDA_API void stream_wait_stream(CUDAStream waiter, CUDAStream source);

C10_CUDA_API void warn_or_error_on_sync();

// Raw CUDA device management functions
C10_CUDA_API cudaError_t GetDeviceCount(int* dev_count);

C10_CUDA_API cudaError_t GetDevice(DeviceIndex* device);

C10_CUDA_API cudaError_t
SetDevice(DeviceIndex device, const bool force = false);

C10_CUDA_API cudaError_t MaybeSetDevice(DeviceIndex device);

C10_CUDA_API DeviceIndex ExchangeDevice(DeviceIndex device);

C10_CUDA_API DeviceIndex MaybeExchangeDevice(DeviceIndex device);

// Makes device's primary context current on this thread, as
// SetDevice(device, /*force=*/true) does; device must already be the current
// device. ExchangeDevice and SetDevice skip cudaSetDevice when the device
// already matches, but a new thread (e.g. autograd's) can match and still have
// no current context, which driver API calls such as Triton kernel launches
// need. With the CUDA 12.8+ driver API, this first checks whether the context
// is already current, which is much cheaper than forcing cudaSetDevice. On ROCm
// it does nothing, because HIP has no separate contexts.
C10_CUDA_API void MakePrimaryContextCurrent(DeviceIndex device);

C10_CUDA_API void SetTargetDevice();

enum class SyncDebugMode { L_DISABLED = 0, L_WARN, L_ERROR };

// this is a holder for c10 global state (similar to at GlobalContext)
// currently it's used to store cuda synchronization warning state,
// but can be expanded to hold other related global state, e.g. to
// record stream usage
class WarningState {
 public:
  void set_sync_debug_mode(SyncDebugMode l) {
    sync_debug_mode = l;
  }

  SyncDebugMode get_sync_debug_mode() {
    return sync_debug_mode;
  }

 private:
  SyncDebugMode sync_debug_mode = SyncDebugMode::L_DISABLED;
};

C10_CUDA_API __inline__ WarningState& warning_state() {
  static WarningState warning_state_;
  return warning_state_;
}
// the subsequent functions are defined in the header because for performance
// reasons we want them to be inline
C10_CUDA_API void __inline__ memcpy_and_sync(
    void* dst,
    const void* src,
    int64_t nbytes,
    cudaMemcpyKind kind,
    cudaStream_t stream) {
  if (warning_state().get_sync_debug_mode() != SyncDebugMode::L_DISABLED)
      [[unlikely]] {
    warn_or_error_on_sync();
  }
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_stream_synchronization(
        c10::kCUDA, reinterpret_cast<uintptr_t>(stream));
  }
#if defined(USE_ROCM) && USE_ROCM
#if ROCM_VERSION < 71400
  // As of ROCm 6.4.1-7.13.x, HIP runtime does not raise an error during capture
  // of hipMemcpyWithStream which is a synchronous call. Thus, we add a check
  // here explicitly.
  hipStreamCaptureStatus captureStatus;
  C10_CUDA_CHECK(hipStreamGetCaptureInfo(stream, &captureStatus, nullptr));
  if (captureStatus == hipStreamCaptureStatusNone) [[likely]] {
    C10_CUDA_CHECK(hipMemcpyWithStream(dst, src, nbytes, kind, stream));
  } else {
    C10_CUDA_CHECK(hipErrorStreamCaptureUnsupported);
  }
#else // ROCM_VERSION
  // HIP reports the errors during graph capture in ROCm 7.14+
  // no StreamCaptureStatus check required
  C10_CUDA_CHECK(hipMemcpyWithStream(dst, src, nbytes, kind, stream));
#endif // ROCM_VERSION
#else
  C10_CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, kind, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
#endif
}

C10_CUDA_API void __inline__ stream_synchronize(cudaStream_t stream) {
  if (warning_state().get_sync_debug_mode() != SyncDebugMode::L_DISABLED)
      [[unlikely]] {
    warn_or_error_on_sync();
  }
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_stream_synchronization(
        c10::kCUDA, reinterpret_cast<uintptr_t>(stream));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
}

C10_CUDA_API bool hasPrimaryContext(DeviceIndex device_index);
C10_CUDA_API std::optional<DeviceIndex> getDeviceIndexWithPrimaryContext();

#ifdef USE_ROCM
// Whether hipMemImportFromShareableHandle takes a POSIX file descriptor by
// value, as CUDA does, rather than through a pointer to it. HIP 7.1 switched to
// the value, and some HIP 7.0 builds backport that without changing their
// version, so this asks the loaded runtime instead of relying on ROCM_VERSION.
C10_CUDA_API bool hipMemImportTakesFdByValue();
#endif

} // namespace c10::cuda

#ifdef USE_ROCM
// for backward-compat between hipify v1 and v2 for external projects
namespace c10::hip {
using c10::cuda::current_device;
using c10::cuda::device_count;
using c10::cuda::device_count_ensure_non_zero;
using c10::cuda::device_synchronize;
using c10::cuda::ExchangeDevice;
using c10::cuda::GetDevice;
using c10::cuda::GetDeviceCount;
using c10::cuda::getDeviceIndexWithPrimaryContext;
using c10::cuda::hasPrimaryContext;
using c10::cuda::MakePrimaryContextCurrent;
using c10::cuda::MaybeExchangeDevice;
using c10::cuda::MaybeSetDevice;
using c10::cuda::memcpy_and_sync;
using c10::cuda::set_device;
using c10::cuda::SetDevice;
using c10::cuda::SetTargetDevice;
using c10::cuda::stream_synchronize;
using c10::cuda::warn_or_error_on_sync;
} // namespace c10::hip
#endif
