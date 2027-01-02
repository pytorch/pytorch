#pragma once

// Device-side assert record for XPU, modelled on
// c10/cuda/CUDADeviceAssertionHost.h.
//
// How it works
//   * A failing work-item writes one entry into a small shared-USM record
//     (one record per queue, i.e. per stream) and returns. There is no
//     __assert_fail, so the driver does not abort the process and the device
//     stays usable.
//   * The record is never cleared by the host. The device appends with an
//     atomic counter (`count` = sequence number of the next failure) and only
//     writes entry `seq % kDSAMaxAssertions` if `seq - base <
//     kDSAMaxAssertions` (`base` is written by the host); later failures are
//     only counted. Inside that window every sequence number has its own
//     slot, so no two work-items ever write the same entry, however many fail
//     at once.
//   * Kernel launchers get the queue's record and a launch id from
//     dsa_prepare_launch(); the host keeps the launch registry (kernel name,
//     stream, launch site) of the last kLaunchRing launches.
//
// Off by default; enable with PYTORCH_USE_XPU_DSA=1 (or set_dsa_enabled). When
// disabled, dsa_record_for() returns nullptr and kernels fall back to a native
// SYCL_KERNEL_ASSERT.
//
// Known limitations:
//   * With the record enabled, a copy of each queue that launched a DSA kernel
//     and one shared-USM record per queue are kept for the lifetime of the
//     process (also for external streams).
//   * Kernels return early on failure, which is unsafe if the kernel later
//     hits a group barrier (same as CUDA's CUDA_KERNEL_ASSERT2).

#include <c10/core/Device.h>
#include <c10/xpu/XPUMacros.h>

#include <sycl/sycl.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <source_location>
#include <string_view>
#include <type_traits>

namespace c10::xpu {

inline constexpr std::uint32_t kDSAMaxAssertions =
    10; // like C10_CUDA_DSA_ASSERTION_COUNT
inline constexpr int kDSAMaxStrLen = 256;

// One failure. Trivially copyable: written by the device, read by the host.
struct DeviceAssertion {
  std::array<char, kDSAMaxStrLen> what; // what the kernel asserted
  std::array<char, kDSAMaxStrLen> file;
  std::array<char, kDSAMaxStrLen> func;
  uint32_t line;
  uint32_t launch_id; // serial of the launch (see dsa_register_launch)
  std::array<uint64_t, 3> global_id;
  int64_t value; // optional: offending value / bound (bounds checks)
  int64_t bound;
  // Publication flag, always written LAST. 0 while the entry is being
  // written, otherwise the sequence number + 1 of the failure it holds.
  uint32_t ready;
};

struct DeviceAssertionsData {
  uint32_t count; // sequence number of the next failure (device: fetch_add)
  uint32_t base; // first failure of the current window (host: store)
  std::array<DeviceAssertion, static_cast<std::size_t>(kDSAMaxAssertions)>
      assertions; // slot = seq % N
};

// The host and the device share these types byte for byte.
static_assert(std::is_trivially_copyable_v<DeviceAssertion>);
static_assert(std::is_standard_layout_v<DeviceAssertion>);
static_assert(std::is_trivially_copyable_v<DeviceAssertionsData>);
static_assert(std::is_standard_layout_v<DeviceAssertionsData>);

// -1: PYTORCH_USE_XPU_DSA not read yet, 0: off, 1: on. Exported so that the
// inline sync-point helpers below stay a single relaxed load.
namespace detail {
C10_XPU_API extern std::atomic<int> g_dsa_state;
C10_XPU_API bool dsa_enabled_slow();
} // namespace detail

inline bool dsa_enabled() {
  const int v = detail::g_dsa_state.load(std::memory_order_relaxed);
  return v < 0 ? detail::dsa_enabled_slow() : v == 1;
}

// Overrides the environment.
C10_XPU_API void set_dsa_enabled(bool enabled);

// Host-side registration of one launch; returns the id stored with a failure
// (a serial, never 0). Returns 0 when disabled. `kernel_name` must outlive the
// process (a string literal). The launch site is taken from `launch_site`.
C10_XPU_API uint32_t dsa_register_launch(
    std::string_view kernel_name,
    int64_t stream_id,
    std::source_location launch_site = std::source_location::current());

// Record of `queue` (allocated lazily in shared USM on `device`), nullptr when
// disabled. Keyed by queue identity, so copies of a pooled queue (which
// launchers commonly make) map to the same record. `device` must be the
// queue's device.
C10_XPU_API DeviceAssertionsData* dsa_record_for(
    const sycl::queue& queue,
    c10::DeviceIndex device);

// The two values a kernel needs; keep one as a member of the kernel functor
// and pass it to dsa_assert (see XPUDeviceAssertion.h). `record` is nullptr
// when disabled.
struct DSAKernelArgs {
  DeviceAssertionsData* record = nullptr;
  uint32_t launch_id = 0;
};

// Registers a launch and fetches the queue's record in one call (one lock).
C10_XPU_API DSAKernelArgs dsa_prepare_launch(
    const sycl::queue& queue,
    c10::DeviceIndex device,
    std::string_view kernel_name,
    int64_t stream_id,
    std::source_location launch_site = std::source_location::current());
} // namespace c10::xpu
