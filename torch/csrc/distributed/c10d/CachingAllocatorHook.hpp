// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// Device caching allocator hook shared by the nccl2 and xccl2 backends. Port of
// torchcomms' NCCLCachingAllocatorHook: a process-wide singleton that watches
// allocator SEGMENT_ALLOC/SEGMENT_FREE trace events and forwards them to every
// registered communicator on the segment's device as
// register_address/deregister_address, so private MemPool segments other than
// those owned by a registration allocator, and default-pool segments if Traits
// asks for them, are registered with each
// communicator. The trace tracker runs under the caching allocator's
// mutex, so a collective call here blocks other allocations on the device
// until every rank makes it.
//
// Traits names the device's caching allocator:
//   static constexpr c10::DeviceType kDeviceType;
//   static SnapshotInfo snapshot();
//   static void attachAllocatorTraceTracker(AllocatorTraceTracker tracker);
//   static bool registerDefaultPoolSegments();
// Comm provides getDevice(), getCommName(), register_address(void*, size_t)
// and deregister_address(void*). If register_address also takes the segment's
// MemPool id, a new segment's pool is passed to it.

#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

#include <ATen/Context.h>
#include <c10/core/AllocatorConfig.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/util/Logging.h>

namespace c10d {

template <typename Comm, typename Traits>
class CachingAllocatorHook {
 public:
  using TraceEntry = c10::CachingDeviceAllocator::TraceEntry;

  static CachingAllocatorHook& getInstance() {
    // Leaked singleton: allocator trace trackers cannot be detached, so the
    // hook must outlive every allocator event.
    static auto* instance = new CachingAllocatorHook();
    return *instance;
  }

  void regDeregMem(const TraceEntry& te) {
    using Action = TraceEntry::Action;
    if ((te.action_ != Action::SEGMENT_ALLOC &&
         te.action_ != Action::SEGMENT_FREE) ||
        !shouldTrackSegment(te.mempool_)) {
      return;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* addr = reinterpret_cast<void*>(static_cast<uintptr_t>(te.addr_));
    if (ownsSegment(addr, te.device_)) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (te.action_ == TraceEntry::Action::SEGMENT_ALLOC) {
      TORCH_CHECK(!registeredMemMap_.count(addr), "Memory already registered");
      registeredMemMap_.emplace(addr, MemInfo{te.size_, te.device_});
      for (auto* comm : commsForDevice(te.device_)) {
        // nccl2 gives segments of register_mem_pool(symm=True) pools windows.
        if constexpr (requires {
                        comm->register_address(addr, te.size_, te.mempool_);
                      }) {
          comm->register_address(addr, te.size_, te.mempool_);
        } else {
          comm->register_address(addr, te.size_);
        }
      }
    } else if (te.action_ == TraceEntry::Action::SEGMENT_FREE) {
      TORCH_CHECK(registeredMemMap_.count(addr), "Memory not registered");
      registeredMemMap_.erase(addr);
      for (auto* comm : commsForDevice(te.device_)) {
        comm->deregister_address(addr);
      }
    }
  }

  void registerComm(Comm* comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(
        !registeredComms_.count(comm), "Communicator already registered");
    for (const auto& [addr, mem_info] : registeredMemMap_) {
      if (mem_info.device == comm->getDevice().index()) {
        comm->register_address(addr, mem_info.len);
      }
    }
    registeredComms_.insert(comm);
  }

  void deregisterComm(Comm* comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!registeredComms_.count(comm)) {
      return;
    }
    for (const auto& [addr, mem_info] : registeredMemMap_) {
      if (mem_info.device == comm->getDevice().index()) {
        comm->deregister_address(addr);
      }
    }
    registeredComms_.erase(comm);
  }

 private:
  struct MemInfo {
    size_t len;
    c10::DeviceIndex device;
  };

  CachingAllocatorHook()
      : register_default_pool_segments_(Traits::registerDefaultPoolSegments()) {
    at::globalContext().lazyInitDevice(Traits::kDeviceType);
    if (register_default_pool_segments_ &&
        c10::CachingAllocator::AcceleratorAllocatorConfig::
            use_expandable_segments()) {
      LOG(INFO) << "Not registering default-pool segments with communicators: "
                << "incompatible with " << Traits::kDeviceType
                << " allocator expandable segments.";
      register_default_pool_segments_ = false;
    }
    // Segments that exist before the tracker is attached, so a communicator
    // registered later still sees them.
    for (const auto& segment : Traits::snapshot().segments) {
      if (shouldTrackSegment(segment.owner_private_pool_id)) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        void* addr = reinterpret_cast<void*>(segment.address);
        if (!ownsSegment(addr, segment.device)) {
          registeredMemMap_.emplace(
              addr, MemInfo{segment.total_size, segment.device});
        }
      }
    }
    Traits::attachAllocatorTraceTracker(
        [](const TraceEntry& te) { getInstance().regDeregMem(te); });
  }

  static bool ownsSegment(void* ptr, c10::DeviceIndex device) {
    if constexpr (requires { Traits::ownsSegment(ptr, device); }) {
      return Traits::ownsSegment(ptr, device);
    }
    return false;
  }

  bool shouldTrackSegment(const c10::MempoolId_t& mempool_id) const {
    return register_default_pool_segments_ ||
        mempool_id != c10::MempoolId_t{0, 0};
  }

  // registeredComms_ is ordered by pointer, which differs between ranks; order
  // by group name so every rank issues its calls in the same order.
  std::vector<Comm*> commsForDevice(c10::DeviceIndex device) const {
    std::vector<Comm*> out;
    std::ranges::copy_if(
        registeredComms_, std::back_inserter(out), [&](auto* c) {
          return c->getDevice().index() == device;
        });
    std::ranges::stable_sort(out, {}, &Comm::getCommName);
    return out;
  }

  std::mutex mutex_;
  std::unordered_map<void*, MemInfo> registeredMemMap_;
  std::set<Comm*> registeredComms_;
  bool register_default_pool_segments_;
};

} // namespace c10d
