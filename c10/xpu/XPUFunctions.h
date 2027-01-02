#pragma once

#include <c10/core/Device.h>
#include <c10/core/impl/GPUTrace.h>
#include <c10/xpu/XPUDeviceProp.h>
#include <c10/xpu/XPUException.h>
#include <c10/xpu/XPUMacros.h>

// The naming convention used here matches the naming convention of torch.xpu

namespace c10::xpu {

// Log a warning only once if no devices are detected.
C10_XPU_API DeviceIndex device_count();

// Throws an error if no devices are detected.
C10_XPU_API DeviceIndex device_count_ensure_non_zero();

C10_XPU_API DeviceIndex current_device();

C10_XPU_API void set_device(DeviceIndex device);

C10_XPU_API DeviceIndex exchange_device(DeviceIndex device);

C10_XPU_API DeviceIndex maybe_exchange_device(DeviceIndex to_device);

C10_XPU_API sycl::device& get_raw_device(DeviceIndex device);

C10_XPU_API sycl::context& get_device_context();

C10_XPU_API void device_synchronize(c10::DeviceIndex device = -1);

C10_XPU_API void get_device_properties(
    DeviceProp* device_prop,
    DeviceIndex device);

C10_XPU_API DeviceIndex get_device_idx_from_pointer(void* ptr);

inline void check_device_index(DeviceIndex device_index) {
  TORCH_CHECK(
      device_index >= 0 && device_index < c10::xpu::device_count(),
      "The device index is out of range. It must be in [0, ",
      static_cast<int>(c10::xpu::device_count()),
      "), but got ",
      static_cast<int>(device_index),
      ".");
}

inline void memcpy_and_sync(
    void* dst,
    const void* src,
    int64_t nbytes,
    sycl::queue& queue) {
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_stream_synchronization(
        c10::kXPU, reinterpret_cast<uintptr_t>(&queue));
  }

  C10_XPU_CHECK(queue.memcpy(dst, src, nbytes));
  C10_XPU_CHECK(queue.wait_and_throw());
}

// Registers the host memory range [ptr, ptr + size) as a USM host
// allocation. Both `ptr` and `size` must be aligned to the system page size.
C10_XPU_API void register_host_memory(void* ptr, size_t size);

// Unregisters the host memory range [ptr, ptr + size) previously registered via
// `register_host_memory`.
C10_XPU_API void unregister_host_memory(void* ptr);

} // namespace c10::xpu
