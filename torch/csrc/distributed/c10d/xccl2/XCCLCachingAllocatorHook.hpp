#pragma once

#ifdef USE_C10D_XCCL

#include <c10/xpu/XPUCachingAllocator.h>
#include <torch/csrc/distributed/c10d/CachingAllocatorHook.hpp>

namespace c10d::xccl2 {

class ProcessGroupXCCL;

struct XPUCachingAllocatorTraits {
  static constexpr c10::DeviceType kDeviceType = c10::DeviceType::XPU;
  static c10::xpu::XPUCachingAllocator::SnapshotInfo snapshot() {
    return c10::xpu::XPUCachingAllocator::snapshot();
  }
  static void attachAllocatorTraceTracker(
      c10::CachingDeviceAllocator::AllocatorTraceTracker tracker) {
    c10::xpu::XPUCachingAllocator::attachAllocatorTraceTracker(
        std::move(tracker));
  }
  static bool registerDefaultPoolSegments() {
    return true;
  }
};

// Registers every XPU caching allocator segment with every ProcessGroupXCCL
// (onecclCommRegister), so oneCCL skips per-operation buffer setup. Purely a
// performance optimization: collectives are correct without it.
using XCCLCachingAllocatorHook =
    ::c10d::CachingAllocatorHook<ProcessGroupXCCL, XPUCachingAllocatorTraits>;

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
