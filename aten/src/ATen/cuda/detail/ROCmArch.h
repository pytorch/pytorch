#pragma once

#if defined(USE_ROCM)

#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/util/CallOnce.h>
#include <c10/util/Exception.h>

#include <array>

namespace at::cuda::detail {

// Host-only: true if `device` is gfx1250, in either offload mode (gfx1250 or
// gfx1250-strict), so it matches device code guarded by
// __gfx1250__ || __gfx1250_strict__. Cached per device.
inline bool is_gfx1250(c10::DeviceIndex device) {
  TORCH_INTERNAL_ASSERT(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  static std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> once_flags;
  static std::array<bool, C10_COMPILE_TIME_MAX_GPUS> results{};
  c10::call_once(once_flags[device], [device] {
    results[device] = at::detail::getCUDAHooks().isGPUArch(
        {"gfx1250", "gfx1250-strict"}, device);
  });
  return results[device];
}

} // namespace at::cuda::detail

#endif // defined(USE_ROCM)
