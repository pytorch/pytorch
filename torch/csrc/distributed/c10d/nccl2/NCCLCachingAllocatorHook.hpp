// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// The caching allocator hook (c10d/CachingAllocatorHook.hpp) for the nccl2
// backend: it registers private CUDA MemPool segments, except those owned
// by WindowAllocator, with every
// ProcessGroupNCCL (ncclCommRegister), and gives each new segment of a pool
// registered with register_mem_pool(symm=True) its symmetric window, which is
// collective. Default-pool segments are registered only with
// TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=1.

#pragma once

#ifdef USE_C10D_NCCL

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/csrc/distributed/c10d/CachingAllocatorHook.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/cuda/WindowAllocator.hpp>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>

namespace c10d::nccl2 {

class ProcessGroupNCCL;

struct CUDACachingAllocatorTraits {
  static constexpr c10::DeviceType kDeviceType = c10::DeviceType::CUDA;
  static c10::cuda::CUDACachingAllocator::SnapshotInfo snapshot() {
    return c10::cuda::CUDACachingAllocator::snapshot();
  }
  static void attachAllocatorTraceTracker(
      c10::CachingDeviceAllocator::AllocatorTraceTracker tracker) {
    c10::cuda::CUDACachingAllocator::attachAllocatorTraceTracker(
        std::move(tracker));
  }
  static bool ownsSegment(void* ptr, c10::DeviceIndex device) {
    return WindowAllocator::ownsSegment(ptr, device);
  }
  // Opt-in, as in nccl-legacy: each default-pool segment would cost NCCL calls
  // for every communicator on its device, made under the allocator's lock.
  static bool registerDefaultPoolSegments() {
    // Cleanup can construct this singleton too; invalid flags must not throw.
    try {
      return getCvarBool(
          {"TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
           "NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK"},
          false);
    } catch (const c10::Error& e) {
      TC_LOG(WARNING) << e.what_without_backtrace()
                      << "; default-pool NCCL memory registration is disabled.";
      return false;
    }
  }
};

using NCCLCachingAllocatorHook =
    ::c10d::CachingAllocatorHook<ProcessGroupNCCL, CUDACachingAllocatorTraits>;

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
