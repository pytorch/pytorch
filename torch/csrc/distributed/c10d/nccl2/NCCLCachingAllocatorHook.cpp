// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/NCCLCachingAllocatorHook.hpp>

#include <algorithm>
#include <vector>

#include <ATen/Context.h>
#include <c10/core/AllocatorConfig.h>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/cuda/RegistrationAllocator.hpp>
#include <torch/csrc/distributed/c10d/nccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

namespace c10d::nccl2 {

namespace {
// Opt-in, as in nccl-legacy: each default-pool segment would cost NCCL calls
// for every communicator on its device, made under the allocator's lock.
const std::vector<std::string> TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK = {
    "TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK",
    "NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK"};

void ncclCachingAllocatorHookFn(
    const c10::cuda::CUDACachingAllocator::TraceEntry& te) {
  NCCLCachingAllocatorHook::getInstance().regDeregMem(te);
}

// registeredComms_ is ordered by pointer, which differs between ranks. Any NCCL
// call these hooks make that waits on peers (register_address giving a segment
// of a register_mem_pool(symm=True) pool its window) must be issued in the same
// order everywhere, so order by the group name instead.
std::vector<ProcessGroupNCCL*> commsForDevice(
    const std::set<ProcessGroupNCCL*>& comms,
    c10::DeviceIndex device) {
  std::vector<ProcessGroupNCCL*> out;
  for (auto* comm : comms) {
    if (device == comm->getDevice().index()) {
      out.push_back(comm);
    }
  }
  std::stable_sort(out.begin(), out.end(), [](auto* a, auto* b) {
    return a->getCommName() < b->getCommName();
  });
  return out;
}
} // namespace

NCCLCachingAllocatorHook& NCCLCachingAllocatorHook::getInstance() {
  // Leaked singleton: allocator trace trackers cannot be detached, so the
  // hook must outlive every allocator event.
  static auto* instance = new NCCLCachingAllocatorHook();
  return *instance;
}

NCCLCachingAllocatorHook::NCCLCachingAllocatorHook()
    : register_default_pool_segments_(false) {
  // Cleanup can construct this singleton too; invalid flags must not throw.
  try {
    register_default_pool_segments_ =
        getCvarBool(TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK, false);
  } catch (const c10::Error& e) {
    TC_LOG(WARNING) << e.what_without_backtrace()
                    << "; default-pool NCCL memory registration is disabled.";
  }
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  if (register_default_pool_segments_ &&
      c10::CachingAllocator::AcceleratorAllocatorConfig::
          use_expandable_segments()) {
    TC_LOG(INFO)
        << "Ignoring TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK: default-pool "
           "NCCL memory registration is incompatible with CUDA allocator "
           "expandable segments mode.";
    register_default_pool_segments_ = false;
  }
  registerMemPreHook();
  c10::cuda::CUDACachingAllocator::attachAllocatorTraceTracker(
      &ncclCachingAllocatorHookFn);
}

bool NCCLCachingAllocatorHook::shouldTrackSegment(
    const c10::MempoolId_t& mempool_id) const {
  return register_default_pool_segments_ ||
      mempool_id != c10::MempoolId_t{0, 0};
}

void NCCLCachingAllocatorHook::registerMemPreHook() {
  auto snapshot = c10::cuda::CUDACachingAllocator::snapshot();
  for (const auto& segmentInfo : snapshot.segments) {
    if (!shouldTrackSegment(segmentInfo.owner_private_pool_id)) {
      continue;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    void* addr = reinterpret_cast<void*>(segmentInfo.address);
    if (RegistrationAllocator::ownsSegment(addr, segmentInfo.device)) {
      continue;
    }
    registeredMemMap_.emplace(
        addr, MemInfo{segmentInfo.total_size, segmentInfo.device});
  }
}

void NCCLCachingAllocatorHook::regDeregMem(
    const c10::cuda::CUDACachingAllocator::TraceEntry& te) {
  using Action = c10::cuda::CUDACachingAllocator::TraceEntry::Action;
  if ((te.action_ != Action::SEGMENT_ALLOC &&
       te.action_ != Action::SEGMENT_FREE) ||
      !shouldTrackSegment(te.mempool_)) {
    return;
  }
  // Exclude these segments before taking the hook lock under CCA's mutex.
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  void* addr = reinterpret_cast<void*>(static_cast<uintptr_t>(te.addr_));
  if (RegistrationAllocator::ownsSegment(addr, te.device_)) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (te.action_ == Action::SEGMENT_ALLOC) {
    size_t len = te.size_;
    TORCH_CHECK(
        !registeredMemMap_.count(addr), "Memory already registered with NCCL");
    registeredMemMap_.emplace(addr, MemInfo{len, te.device_});
    for (auto* comm : commsForDevice(registeredComms_, te.device_)) {
      comm->register_address(addr, len, te.mempool_);
    }
  } else {
    TORCH_CHECK(
        registeredMemMap_.count(addr), "Memory not registered with NCCL");
    registeredMemMap_.erase(addr);
    for (auto* comm : commsForDevice(registeredComms_, te.device_)) {
      comm->deregister_address(addr);
    }
  }
}

void NCCLCachingAllocatorHook::registerComm(ProcessGroupNCCL* comm) {
  std::lock_guard<std::mutex> lock(mutex_);
  TORCH_CHECK(!registeredComms_.count(comm), "Communicator already registered");
  for (const auto& [addr, mem_info] : registeredMemMap_) {
    if (mem_info.device == comm->getDevice().index()) {
      comm->register_address(addr, mem_info.len);
    }
  }
  registeredComms_.insert(comm);
}

void NCCLCachingAllocatorHook::deregisterComm(ProcessGroupNCCL* comm) {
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

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
