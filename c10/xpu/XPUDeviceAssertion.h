#pragma once

// Device-side half of the assert record. Include from SYCL kernels.
//
// A kernel functor carries a c10::xpu::DSAKernelArgs member, filled on the host
// with dsa_prepare_launch(), and asserts with
//
//   if (!c10::xpu::dsa_assert(dsa_, k >= 0 && k < n, "index out of range", i,
//   k, n)) {
//     return;
//   }
//
// Do not use it where returning would skip a later group barrier.

#include <c10/macros/Macros.h>
#include <c10/xpu/XPUDeviceAssertionHost.h>

#include <sycl/sycl.hpp>

#include <array>
#include <concepts>
#include <cstdint>
#include <source_location>
#include <string_view>

namespace c10::xpu {

template <std::size_t N>
constexpr void dsa_copy_str(std::array<char, N>& dst, std::string_view src) {
  std::size_t i = 0;
  for (; i + 1 < N && i < src.size(); ++i) {
    dst[i] = src[i];
  }
  dst[i] = '\0';
}

// Work-item ids for the failure message; overloads for the usual kernel
// arguments (sycl::id, sycl::item, sycl::nd_item).
template <int D>
inline std::array<uint64_t, 3> dsa_work_item(const sycl::id<D>& id) {
  std::array<uint64_t, 3> w{};
  for (int d = 0; d < D; ++d) {
    w[d] = id[d];
  }
  return w;
}
template <int D, bool Offset>
inline std::array<uint64_t, 3> dsa_work_item(
    const sycl::item<D, Offset>& item) {
  return dsa_work_item(item.get_id());
}
template <int D>
inline std::array<uint64_t, 3> dsa_work_item(const sycl::nd_item<D>& item) {
  std::array<uint64_t, 3> w{};
  for (int d = 0; d < D; ++d) {
    w[d] = item.get_global_id(d);
  }
  return w;
}

// Counts one failure and, if it falls into the current window, records it.
// The window is [base, base + kDSAMaxAssertions); sequence numbers inside it
// map to distinct slots, so entries have exactly one writer. An entry is
// published with a release store of seq + 1 (system scope: the host may read
// while kernels still run); ready == 0 / != seq + 1 tells the host it is not
// finished.
inline void dsa_record_failure(
    DeviceAssertionsData& rec,
    uint32_t launch_id,
    std::string_view what,
    const std::source_location& site,
    const std::array<uint64_t, 3>& work_item,
    int64_t value = 0,
    int64_t bound = 0) {
  using Ref = sycl::atomic_ref<
      uint32_t,
      sycl::memory_order::relaxed,
      sycl::memory_scope::system,
      sycl::access::address_space::global_space>;
  // acq_rel: `base` must be read after the increment is visible, which is what
  // lets the host tell which failures can have seen a stale `base` (rearm()).
  const uint32_t seq =
      Ref(rec.count).fetch_add(1u, sycl::memory_order::acq_rel);
  // Unsigned: seq < base (cannot happen unless base is stale-high) also drops.
  if (seq - Ref(rec.base).load() >= kDSAMaxAssertions) {
    return; // counted, not recorded: the host reports how many were dropped
  }
  DeviceAssertion& a = rec.assertions[seq % kDSAMaxAssertions];
  dsa_copy_str(a.what, what);
  dsa_copy_str(a.file, site.file_name());
  dsa_copy_str(a.func, site.function_name());
  a.line = site.line();
  a.launch_id = launch_id;
  a.global_id = work_item;
  a.value = value;
  a.bound = bound;
  Ref(a.ready).store(
      seq + 1u, sycl::memory_order::release, sycl::memory_scope::system);
}

// The record-off path, alone in its function: the driver's assert printer needs
// the message to be a string literal visible at the assert (see dsa_assert).
inline void dsa_abort_record_off() {
  SYCL_KERNEL_ASSERT(
      false &&
      "XPU device-side assertion failed; run with PYTORCH_USE_XPU_DSA=1 for the condition, call site and kernel");
}

// Anything dsa_work_item() understands.
template <typename T>
concept DSAWorkItemLike = requires(const T& t) {
  { dsa_work_item(t) } -> std::same_as<std::array<uint64_t, 3>>;
};

// Returns true when `cond` holds. Otherwise records the failure and returns
// false (the caller returns from the kernel). `what` is the condition text, a
// string literal; the call site comes from std::source_location.
//
// When the record is off it falls back to SYCL_KERNEL_ASSERT, which aborts
// through the driver and stays active under NDEBUG. The message is a fixed hint
// that points to PYTORCH_USE_XPU_DSA=1: the driver's assert printer needs
// string literals that are visible at the assert, and forwarding `what` or the
// std::source_location file/function names to __assert_fail segfaulted it in
// some kernel shapes.
template <DSAWorkItemLike WorkItem>
[[nodiscard]] inline bool dsa_assert(
    const DSAKernelArgs& dsa,
    bool cond,
    const char* what,
    const WorkItem& work_item,
    int64_t value = 0,
    int64_t bound = 0,
    std::source_location site = std::source_location::current()) {
  if (cond) [[likely]] {
    return true;
  }
  if (dsa.record != nullptr) {
    dsa_record_failure(
        *dsa.record,
        dsa.launch_id,
        std::string_view(what),
        site,
        dsa_work_item(work_item),
        value,
        bound);
    return false;
  }
  dsa_abort_record_off();
  return false;
}

} // namespace c10::xpu
