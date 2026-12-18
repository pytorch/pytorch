// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// CUDA caching allocator hook for the nccl2 backend. Port of torchcomms'
// NCCLCachingAllocatorHook: a process-wide singleton that watches allocator
// SEGMENT_ALLOC/SEGMENT_FREE trace events and forwards them to every
// registered ProcessGroupNCCL as register_address/deregister_address, so
// segments of private MemPools are registered with each communicator
// (ncclCommRegister, plus the collective NCCL_WIN_COLL_SYMMETRIC window for new
// segments of a pool registered with register_mem_pool(symm=True)).
// Default-pool segments are registered only with
// TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=1.

#pragma once

#ifdef USE_C10D_NCCL

#include <functional>
#include <map>
#include <mutex>
#include <set>

#include <c10/cuda/CUDACachingAllocator.h>

namespace c10d::nccl2 {

class ProcessGroupNCCL;

struct SegmentKey {
  void* addr{nullptr};
  c10::MempoolId_t pool{0, 0};
};

struct SegmentKeyLess {
  using is_transparent = void;

  bool operator()(const SegmentKey& a, const SegmentKey& b) const noexcept {
    if (a.addr != b.addr) {
      return std::less<const void*>{}(a.addr, b.addr);
    }
    return a.pool < b.pool;
  }
  bool operator()(const void* addr, const SegmentKey& b) const noexcept {
    return std::less<const void*>{}(addr, b.addr);
  }
  bool operator()(const SegmentKey& a, const void* addr) const noexcept {
    return std::less<const void*>{}(a.addr, addr);
  }
};

class NCCLCachingAllocatorHook {
 public:
  static NCCLCachingAllocatorHook& getInstance();

  void regDeregMem(const c10::cuda::CUDACachingAllocator::TraceEntry& te);
  void registerComm(ProcessGroupNCCL* comm);
  void deregisterComm(ProcessGroupNCCL* comm);

 private:
  NCCLCachingAllocatorHook();

  // Seed registeredMemMap_ with segments that existed before the hook was
  // attached, so a comm registered later still sees them.
  void registerMemPreHook();
  bool shouldTrackSegment(const c10::MempoolId_t& mempool_id) const;

  struct MemInfo {
    size_t len;
    int32_t device;
  };

  std::mutex mutex_;
  std::map<SegmentKey, MemInfo, SegmentKeyLess> registeredMemMap_;
  std::set<ProcessGroupNCCL*> registeredComms_;
  bool register_default_pool_segments_;
};

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
