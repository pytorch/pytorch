#pragma once

#include <c10/core/AllocatorConfig.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAGraphMemory.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/Deprecated.h>
#include <c10/util/Exception.h>
#include <c10/util/Registry.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace c10 {

// Caching allocator will execute every registered callback if it unable to find
// block inside of already allocated area.
class C10_CUDA_API FreeMemoryCallback {
 public:
  virtual ~FreeMemoryCallback() = default;
  virtual bool Execute() = 0;
};

C10_DECLARE_REGISTRY(FreeCudaMemoryCallbacksRegistry, FreeMemoryCallback);
#define REGISTER_FREE_MEMORY_CALLBACK(name, ...) \
  C10_REGISTER_CLASS(FreeCudaMemoryCallbacksRegistry, name, __VA_ARGS__)
} // namespace c10
  //
// TODO: Turn this into an honest to goodness class. I briefly attempted to do
// this, but it was a bit irritating to figure out how to also correctly
// apply pimpl pattern so I didn't have to leak any internal implementation
// details in the header (CUDACachingAllocator could be made a pimpl, but
// you also need to appropriately define a class which is a subclass
// of Allocator. Not impossible, but required a bit more surgery than
// I wanted to do at the time.)
//
// Why is this using a namespace rather than old-style THCCachingAllocator_
// prefix?  Mostly because it made the HIPify rules easier to write; _ is
// not counted as a word boundary, so you would otherwise have to list each
// of these functions.

namespace c10::cuda::CUDACachingAllocator {

// Preserved only for BC reasons
// NOLINTNEXTLINE(misc-unused-using-decls)
using c10::CachingDeviceAllocator::AllocatorTraceTracker;
using c10::CachingDeviceAllocator::BlockInfo;
using c10::CachingDeviceAllocator::CreateContextFn;
using c10::CachingDeviceAllocator::DeviceStats;
using c10::CachingDeviceAllocator::RecordContext;
using c10::CachingDeviceAllocator::SegmentInfo;
using c10::CachingDeviceAllocator::ShareableHandle;
using c10::CachingDeviceAllocator::TraceEntry;

struct AllocatorState {
  virtual ~AllocatorState() = default;
};

struct AllocatorConfigInfo {
  double garbage_collection_threshold;
  size_t max_split_size;
  size_t pinned_num_register_threads;
  bool expandable_segments;
  bool release_lock_on_malloc;
  bool pinned_use_host_register;
  bool graph_capture_record_stream_reuse;
  std::string last_allocator_settings;
  std::vector<size_t> roundup_power2_divisions;
  size_t max_round_threshold;
  size_t max_cached_size;
};

struct SnapshotInfo {
  std::vector<CachingDeviceAllocator::SegmentInfo> segments;
  std::vector<std::vector<CachingDeviceAllocator::TraceEntry>> device_traces;
  std::vector<CachingDeviceAllocator::AnnotationEntry> external_annotations;
  AllocatorConfigInfo config_metadata;
  std::vector<CachingDeviceAllocator::HostSegmentInfo> host_segments;
  std::vector<CachingDeviceAllocator::TraceEntry> host_traces;
};

// returns the pointers freed in the pool
// and the pointers allocated. Note: a pointer
// may appear in both freed and allocated
struct CheckpointDelta {
  std::vector<void*> ptrs_freed;
  std::vector<at::DataPtr> dataptrs_allocd;
};

using OutOfMemoryObserver = std::function<void(
    int64_t device,
    size_t allocated,
    size_t device_total,
    size_t device_free)>;

// Observer called when an allocation is preemptively rejected due to
// throw_on_cudamalloc_oom policy. Parameters:
//   - device: GPU device index
//   - alloc_size: size of the rejected allocation request
//   - total_allocated: total memory allocated before the request
//   - device_total: total GPU memory
using OomRejectionObserver = std::function<void(
    int64_t device,
    size_t alloc_size,
    size_t total_allocated,
    size_t device_total)>;

// The failed allocation that an AllocFailReclaimHook gets.
struct ReclaimContext {
  c10::DeviceIndex device;
  // Stream of the failed allocation.
  cudaStream_t stream;
  // Requested size after rounding.
  size_t requested_size;
  // Bytes the allocator tried to reserve for the request.
  size_t alloc_size;
  // Bytes reserved on the device, all pools included.
  size_t total_reserved;
  // Cap from setMemoryFraction; empty when no cap is set.
  std::optional<size_t> allowed_memory_maximum;
  // Statistics of the device. Valid only during the hook call.
  const DeviceStats* stats;
  // Total memory of the device (cudaDeviceProp::totalGlobalMem).
  size_t device_total_memory;
  // True if the failed allocation is for the small pool.
  bool is_small_pool;
  // True if the failed allocation uses expandable segments.
  bool is_expandable_segments_active;
};

// A free block of the default pool that the hook can ask the allocator to
// release.
struct ReclaimCandidate {
  // Value to return from the hook. Valid only for this hook call.
  size_t id;
  // Stream that owns the block.
  cudaStream_t stream;
  // Size of the block in bytes.
  size_t size;
  // Bytes that the release gives back: the whole pages inside the block for
  // an expandable segment, or size for an unsplit segment.
  size_t reclaimable_bytes;
  // Number of blocks that went back to the free pool of this device after
  // this block. A larger value is an older free block.
  size_t age;
  bool is_expandable;
  bool is_small_pool;
  // True if releasing this block frees its whole segment.
  bool is_whole_segment;
};

// Called when an allocation fails outside CUDA graph capture (memory cap or
// device out of memory), before the allocator releases all cached blocks of
// the default pool. The candidates come only from the default pool, also when
// the failed allocation is for a private pool. Return the ids of the
// candidates to release; invalid and duplicate ids are ignored. If
// the released blocks free memory, the allocator retries the allocation once.
// If the hook returns no ids, frees too little, or throws, the allocator falls
// back to releasing all cached blocks. num_alloc_retries goes up by at most one
// for each allocation.
// The hook runs under the per-device allocator mutex. It must not take the GIL
// and must not call into the caching allocator. It can run on several devices
// at the same time.
using AllocFailReclaimHook = std::function<std::vector<size_t>(
    const ReclaimContext&,
    c10::ArrayRef<ReclaimCandidate>)>;

struct StreamSegmentSize {
  StreamSegmentSize(cudaStream_t s, bool small_, size_t sz)
      : stream(s), is_small_pool(small_), total_size(sz) {}
  cudaStream_t stream;
  bool is_small_pool;
  size_t total_size;
};

class CUDAAllocator : public DeviceAllocator {
 public:
  virtual void* raw_alloc(size_t nbytes) = 0;
  virtual void* raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) = 0;
  virtual void raw_delete(void* ptr) = 0;
  virtual void init(int device_count) = 0;
  virtual double getMemoryFraction(c10::DeviceIndex device) = 0;
  virtual void setMemoryFraction(double fraction, c10::DeviceIndex device) = 0;
  virtual std::vector<StreamSegmentSize> getExpandableSegmentSizes(
      c10::DeviceIndex device) = 0;
  virtual void enable(bool value) = 0;
  virtual bool isEnabled() const = 0;
  virtual void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) = 0;
  virtual void* getBaseAllocation(void* ptr, size_t* size) = 0;
  // Keep for BC only
  virtual void recordStream(const DataPtr& ptr, CUDAStream stream) = 0;
  void recordStream(const DataPtr& ptr, c10::Stream stream) override {
    CUDAStream cuda_stream = CUDAStream(stream);
    recordStream(ptr, cuda_stream);
  }
  virtual SnapshotInfo snapshot(
      MempoolId_t mempool_id = {0, 0},
      bool include_traces = true) = 0;
  virtual void beginAllocateToPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) = 0;
  // beginAllocateToPool with no_grow: an allocation that finds no free block
  // in the pool falls back to the enclosing scope's pool, or to the default
  // pool. A separate method, not a new argument of the one above, so that
  // existing allocator subclasses keep compiling.
  virtual void beginAllocateToPoolNoGrow(
      c10::DeviceIndex /*device*/,
      MempoolId_t /*mempool_id*/,
      std::function<bool(cudaStream_t)> /*filter*/) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support beginAllocateToPool with no_grow. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual void endAllocateToPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id) = 0;
  // Notify the allocator that a CUDA stream capture has actually started /
  // ended. Distinct from begin/endAllocateToPool, which only routes
  // allocations into a private mempool and can be invoked without an active
  // cudaStreamBeginCapture (e.g. from torch.cuda.use_mem_pool, NCCL
  // registration, or inductor cudagraph_trees warmup).
  // TODO: Migrate out-of-tree allocators and remaining direct callers to the
  // registration-aware markCaptureBegin/markCaptureEnd overloads below, then
  // remove these legacy 1-arg hooks.
  virtual void markCaptureBegin(c10::DeviceIndex /*device*/) {}
  virtual void markCaptureEnd(c10::DeviceIndex /*device*/) {}
  // Registration-aware versions; by default they call the legacy hooks above.
  virtual void markCaptureBegin(
      c10::DeviceIndex device,
      const CUDAGraphMemory::CaptureRegistration& /*registration*/) {
    markCaptureBegin(device);
  }
  virtual size_t markCaptureEnd(
      c10::DeviceIndex device,
      CaptureId_t /*capture_id*/) {
    markCaptureEnd(device);
    return 0;
  }
  // Whether the current stream on `device` is inside a CUDA graph capture.
  // The native allocator answers from the capture count kept by
  // markCaptureBegin/markCaptureEnd and only queries the driver while a
  // capture is active on that device, so eager callers pay no driver call.
  // Allocators that do not track captures fall back to the driver query.
  // The default stream's handle is nullptr, which the driver resolves
  // against the current device, so `device` is selected for the query.
  virtual bool isCaptureContext(c10::DeviceIndex device) {
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::CUDA, device));
    return c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        CaptureStatus::None;
  }
  virtual void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) = 0;
  // Whether an allocation on `stream` from the calling thread would go to the
  // private pool `mempool_id`. For allocators layered over this one.
  virtual bool wouldAllocateToPool(
      c10::DeviceIndex /*device*/,
      cudaStream_t /*stream*/,
      MempoolId_t /*mempool_id*/) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support wouldAllocateToPool. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual int getPoolUseCount(
      c10::DeviceIndex /*device*/,
      MempoolId_t /*mempool_id*/) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support getPoolUseCount. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual void createOrIncrefPool(
      c10::DeviceIndex /*device*/,
      MempoolId_t /*mempool_id*/,
      std::shared_ptr<CUDAAllocator> allocator = nullptr) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support createOrIncrefPool. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual void setUseOnOOM(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      bool use_on_oom) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support setUseOnOOM. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support setNoSplit. "
        "If you need it, please file an issue describing your use case.");
  }

  // returns true if the allocated blocks are equal to expected live
  // allocations; with include_in_flight, blocks freed while another stream
  // still uses them count as allocated
  virtual bool checkPoolLiveAllocations(
      c10::DeviceIndex /*device*/,
      MempoolId_t /*mempool_id*/,
      const std::unordered_set<void*>& /*expected_live_allocations*/,
      bool /*include_in_flight*/) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support checkPoolLiveAllocations. "
        "If you need it, please file an issue describing your use case.");
  }
  C10_DEPRECATED_MESSAGE(
      "Deprecated in 2.17, removal target 2.19; please override "
      "getShareIpcHandle instead. "
      "See https://github.com/pytorch/pytorch/issues/210008")
  virtual ShareableHandle shareIpcHandle(void* /*ptr*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, name(), " does not yet support shareIpcHandle.");
  }
  // Forwards to subclasses that override only the deprecated shareIpcHandle;
  // throws if a subclass overrides neither.
  ShareableHandle getShareIpcHandle(void* ptr) override {
    // [[deprecated]] does not fire on overrides, so warn subclass authors here.
    [[maybe_unused]] static const bool warned = [&] {
      TORCH_WARN_DEPRECATION(
          name(),
          " relies on CUDAAllocator::shareIpcHandle, which is deprecated in "
          "2.17 (removal target 2.19); please override getShareIpcHandle "
          "instead. See https://github.com/pytorch/pytorch/issues/210008")
      return true;
    }();
    C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wdeprecated-declarations")
    return shareIpcHandle(ptr);
    C10_DIAGNOSTIC_POP()
  }
  virtual bool isHistoryEnabled() {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support recordHistory. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual std::shared_ptr<GatheredContext> getContextForPointer(
      const void* ptr) {
    return nullptr;
  }
  virtual void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t alloc_trace_max_entries,
      RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) = 0;
  virtual void recordAnnotation(
      const std::vector<std::pair<std::string, std::string>>& /*md*/) {}
  virtual void pushCompileContext(std::string& md) {}
  virtual void popCompileContext() {}
  // Whether this backend records the string set via setUserMetadata onto
  // memory-history trace entries. When false, setUserMetadata is a no-op and
  // getUserMetadata always returns "".
  virtual bool supportsUserMetadata() {
    return false;
  }
  virtual void setUserMetadata(const std::string& /*metadata*/) {
    TORCH_WARN_ONCE(
        name(),
        " does not support user metadata; the value set via "
        "torch.cuda.memory._set_memory_metadata is ignored and will not "
        "appear in memory snapshots. Query "
        "torch._C._cuda_memoryMetadataSupported() to check support.");
  }
  virtual std::string getUserMetadata() {
    return "";
  }
  // Post-facto annotation: records an "annotate" trace entry for a live
  // allocation identified by its base data pointer. Unlike setUserMetadata,
  // this does not affect metadata recorded at allocation time; annotations
  // accumulate as separate trace events keyed by address.
  virtual void annotateMemory(
      const void* /*ptr*/,
      const std::string& /*metadata*/) {
    TORCH_WARN_ONCE(
        name(),
        " does not support memory annotations; the value passed to "
        "torch.cuda.memory._annotate_memory is ignored and will not "
        "appear in memory snapshots. Query "
        "torch._C._cuda_memoryMetadataSupported() to check support.");
  }
  virtual void attachOutOfMemoryObserver(OutOfMemoryObserver observer) = 0;
  virtual void attachOomRejectionObserver(OomRejectionObserver observer) = 0;
  // Sets one AllocFailReclaimHook for all devices; nullptr removes it.
  // Backends other than the native caching allocator ignore the hook.
  virtual void setAllocFailReclaimHook(AllocFailReclaimHook hook) {
    if (hook) {
      TORCH_WARN_ONCE(
          name(),
          " does not support alloc-fail reclaim hooks; the hook is ignored.");
    }
  }

  // Attached AllocatorTraceTracker callbacks will be called while the
  // per-device allocator lock is held. Any additional locks taken from within
  // the callback must be proven to always have the lock order that never
  // triggers a deadlock. In particular, Python's GIL may be held when
  // calling the allocator so it is unsafe to try to acquire the GIL in this
  // callback.
  virtual void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) = 0;

  virtual void enablePeerAccess(
      c10::DeviceIndex dev,
      c10::DeviceIndex dev_to_access) = 0;

  // memory not allocated from cudaMalloc cannot be copied
  // across devices using cudaMemcpyAsync if peer to peer access is disabled.
  // instead it requires cudaMemcpyAsyncPeer
  //  with P2P Enabled, all combinations work
  //  with P2P Disabled:
  //                       cudaMalloc cudaMallocAsync/cuMemMap
  // cudaMemcpyAsyncPeer   works      works
  // cudaMemcpyAsync       works      error

  // This function performs chooses to use the Peer version of
  // memcpy if required based on where the allocated put dst/src.
  virtual cudaError_t memcpyAsync(
      void* dst,
      int dstDevice,
      const void* src,
      int srcDevice,
      size_t count,
      cudaStream_t stream,
      bool p2p_enabled) = 0;
  virtual std::shared_ptr<AllocatorState> getCheckpointState(
      c10::DeviceIndex device,
      MempoolId_t id) = 0;
  virtual CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex device,
      std::shared_ptr<AllocatorState> pps) = 0;
  // See DeviceCachingAllocator::restore_expandable_segment.
  virtual void restoreExpandableSegment(
      c10::DeviceIndex device,
      cudaStream_t stream,
      MempoolId_t mempool_id,
      bool is_small,
      size_t address,
      size_t reserve_size,
      size_t segment_size,
      Expandable_Segments_Handle_Type handle_type,
      const std::vector<std::pair<size_t, size_t>>& mapped_ranges) {
    TORCH_CHECK(
        false,
        name(),
        " does not support restoreExpandableSegment. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual DataPtr allocateWithAddress(size_t size, void* addr) {
    TORCH_CHECK(
        false,
        name(),
        " does not yet support allocateWithAddress. "
        "If you need it, please file an issue describing your use case.");
  }
  virtual std::string name() = 0;
  std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex device) override {
    c10::DeviceGuard device_guard({at::kCUDA, device});
    size_t free = 0;
    size_t total = 0;
    C10_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return {free, total};
  }
};

// Allocator object, statically initialized
// See BackendInitializer in CUDACachingAllocator.cpp.
// Atomic loads on x86 are just normal loads,
// (atomic stores are different), so reading this value
// is no different than loading a pointer.
C10_CUDA_API extern std::atomic<CUDAAllocator*> allocator;

inline CUDAAllocator* get() {
  return allocator.load();
}

// Called directly by clients.
inline void* raw_alloc(size_t nbytes) {
  return get()->raw_alloc(nbytes);
}

inline void* raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) {
  return get()->raw_alloc_with_stream(nbytes, stream);
}

inline void raw_delete(void* ptr) {
  get()->raw_delete(ptr);
}

inline void init(int device_count) {
  get()->init(device_count);
}

inline double getMemoryFraction(c10::DeviceIndex device) {
  return get()->getMemoryFraction(device);
}

inline void setMemoryFraction(double fraction, c10::DeviceIndex device) {
  get()->setMemoryFraction(fraction, device);
}

inline std::vector<StreamSegmentSize> getExpandableSegmentSizes(
    c10::DeviceIndex device) {
  return get()->getExpandableSegmentSizes(device);
}

inline void emptyCache(MempoolId_t mempool_id = {0, 0}) {
  get()->emptyCache(mempool_id);
}

inline void enable(bool value) {
  get()->enable(value);
}

inline bool isEnabled() {
  return get()->isEnabled();
}

inline void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) {
  get()->cacheInfo(device, largestBlock);
}

inline void* getBaseAllocation(void* ptr, size_t* size) {
  return get()->getBaseAllocation(ptr, size);
}

inline void recordStream(const DataPtr& dataPtr, CUDAStream stream) {
  get()->recordStream(dataPtr, stream);
}

inline c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
    c10::DeviceIndex device) {
  return get()->getDeviceStats(device);
}

inline void resetAccumulatedStats(c10::DeviceIndex device) {
  get()->resetAccumulatedStats(device);
}

inline void resetPeakStats(c10::DeviceIndex device) {
  get()->resetPeakStats(device);
}

inline SnapshotInfo snapshot(
    MempoolId_t mempool_id = {0, 0},
    bool include_traces = true) {
  return get()->snapshot(mempool_id, include_traces);
}

inline std::shared_ptr<AllocatorState> getCheckpointState(
    c10::DeviceIndex device,
    MempoolId_t id) {
  return get()->getCheckpointState(device, id);
}

inline CheckpointDelta setCheckpointPoolState(
    c10::DeviceIndex device,
    std::shared_ptr<AllocatorState> pps) {
  return get()->setCheckpointPoolState(device, std::move(pps));
}

inline DataPtr allocateWithAddress(size_t size, void* addr) {
  return get()->allocateWithAddress(size, addr);
}

inline void restoreExpandableSegment(
    c10::DeviceIndex device,
    cudaStream_t stream,
    MempoolId_t mempool_id,
    bool is_small,
    size_t address,
    size_t reserve_size,
    size_t segment_size,
    Expandable_Segments_Handle_Type handle_type,
    const std::vector<std::pair<size_t, size_t>>& mapped_ranges) {
  get()->restoreExpandableSegment(
      device,
      stream,
      mempool_id,
      is_small,
      address,
      reserve_size,
      segment_size,
      handle_type,
      mapped_ranges);
}

// CUDAGraph interactions
inline void beginAllocateToPool(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter,
    bool no_grow = false) {
  if (no_grow) {
    get()->beginAllocateToPoolNoGrow(device, mempool_id, std::move(filter));
  } else {
    get()->beginAllocateToPool(device, mempool_id, std::move(filter));
  }
}

inline void endAllocateToPool(c10::DeviceIndex device, MempoolId_t mempool_id) {
  get()->endAllocateToPool(device, mempool_id);
}

inline void markCaptureBegin(c10::DeviceIndex device) {
  get()->markCaptureBegin(device);
}

inline void markCaptureEnd(c10::DeviceIndex device) {
  get()->markCaptureEnd(device);
}

inline bool isCaptureContext(c10::DeviceIndex device) {
  return get()->isCaptureContext(device);
}

inline void recordHistory(
    bool enabled,
    CreateContextFn context_recorder,
    size_t alloc_trace_max_entries,
    RecordContext when,
    bool clearHistory,
    const std::vector<std::string>& skip_actions) {
  get()->recordHistory(
      enabled,
      context_recorder,
      alloc_trace_max_entries,
      when,
      clearHistory,
      skip_actions);
}

inline void recordAnnotation(
    const std::vector<std::pair<std::string, std::string>>& md) {
  get()->recordAnnotation(md);
}

inline void pushCompileContext(std::string& md) {
  get()->pushCompileContext(md);
}

inline void popCompileContext() {
  get()->popCompileContext();
}

inline bool isHistoryEnabled() {
  return get()->isHistoryEnabled();
}

inline std::shared_ptr<GatheredContext> getContextForPointer(const void* ptr) {
  return get()->getContextForPointer(ptr);
}

inline bool checkPoolLiveAllocations(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    const std::unordered_set<void*>& expected_live_allocations,
    bool include_in_flight = false) {
  return get()->checkPoolLiveAllocations(
      device, mempool_id, expected_live_allocations, include_in_flight);
}

inline void attachOutOfMemoryObserver(OutOfMemoryObserver observer) {
  get()->attachOutOfMemoryObserver(std::move(observer));
}

inline void attachOomRejectionObserver(OomRejectionObserver observer) {
  get()->attachOomRejectionObserver(std::move(observer));
}

// See CUDAAllocator::setAllocFailReclaimHook.
inline void setAllocFailReclaimHook(AllocFailReclaimHook hook) {
  get()->setAllocFailReclaimHook(std::move(hook));
}

inline void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) {
  get()->attachAllocatorTraceTracker(std::move(tracker));
}

inline void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) {
  get()->releasePool(device, mempool_id);
}
inline void createOrIncrefPool(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    std::shared_ptr<CUDAAllocator> allocator_ptr = nullptr) {
  get()->createOrIncrefPool(device, mempool_id, std::move(allocator_ptr));
}
inline void setUseOnOOM(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    bool use_on_oom) {
  get()->setUseOnOOM(device, mempool_id, use_on_oom);
}
inline void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) {
  get()->setNoSplit(device, mempool_id);
}
inline int getPoolUseCount(c10::DeviceIndex device, MempoolId_t mempool_id) {
  return get()->getPoolUseCount(device, mempool_id);
}

// Not part of CUDA_ALLOCATOR_BACKEND_INTERFACE
C10_DEPRECATED_MESSAGE(
    "Deprecated in 2.17, removal target 2.19; please use "
    "c10::getDeviceAllocator(c10::kCUDA)->getIpcDevPtr(handle) instead. "
    "See https://github.com/pytorch/pytorch/issues/210008")
inline std::shared_ptr<void> getIpcDevPtr(std::string handle) {
  return c10::getDeviceAllocator(c10::kCUDA)->getIpcDevPtr(std::move(handle));
}

C10_DEPRECATED_MESSAGE(
    "Deprecated in 2.17, removal target 2.19; please use "
    "c10::getDeviceAllocator(c10::kCUDA)->getShareIpcHandle(ptr) instead. "
    "See https://github.com/pytorch/pytorch/issues/210008")
inline ShareableHandle shareIpcHandle(void* ptr) {
  return c10::getDeviceAllocator(c10::kCUDA)->getShareIpcHandle(ptr);
}

inline std::string name() {
  return get()->name();
}

inline cudaError_t memcpyAsync(
    void* dst,
    int dstDevice,
    const void* src,
    int srcDevice,
    size_t count,
    cudaStream_t stream,
    bool p2p_enabled) {
  return get()->memcpyAsync(
      dst, dstDevice, src, srcDevice, count, stream, p2p_enabled);
}

inline void enablePeerAccess(
    c10::DeviceIndex dev,
    c10::DeviceIndex dev_to_access) {
  get()->enablePeerAccess(dev, dev_to_access);
}

inline bool supportsUserMetadata() {
  return get()->supportsUserMetadata();
}

inline void setUserMetadata(const std::string& metadata) {
  get()->setUserMetadata(metadata);
}

inline std::string getUserMetadata() {
  return get()->getUserMetadata();
}

inline void annotateMemory(const void* ptr, const std::string& metadata) {
  get()->annotateMemory(ptr, metadata);
}

// Tag (or, with an empty class, untag) a CUDA stream with an opaque reserve
// class. Expandable segments created for a tagged stream size their virtual
// address reservation from the per-class reserve in PYTORCH_CUDA_ALLOC_CONF
// (see expandable_segments_reserve_by_class / expandable_segments_reserve). The
// class string is opaque to core: downstream callers own the vocabulary. An
// untagged stream (or the empty class) uses the full historical reserve.
//
// Contract: the tag is keyed by the raw cudaStream_t handle and persists until
// overwritten or cleared. Streams from getStreamFromPool come from a shared,
// round-robin pool, so tagging such a stream applies the class to every user of
// that handle and to the (shared) expandable segments created on it. Tag only
// streams whose (device, stream) identity you control for the intended
// lifetime, and clear the tag (empty class) if the handle may later be reused
// for an unrelated purpose.
C10_CUDA_API void setExpandableSegmentReserveClassForStream(
    cudaStream_t stream,
    const std::string& reserve_class);
C10_CUDA_API std::string getExpandableSegmentReserveClassForStream(
    cudaStream_t stream);

// Registers a code-side default reserve, expressed as a fraction of total
// device memory, for a reserve class. Lets serving layers opt their stream
// classes into a downsized reserve by default without depending on
// CUDAAllocatorConfig. Explicit operator config (via PYTORCH_CUDA_ALLOC_CONF)
// wins; see the precedence note on
// CUDAAllocatorConfig::set_default_reserve_for_class.
C10_CUDA_API void setDefaultExpandableSegmentReserveFractionForClass(
    const std::string& reserve_class,
    double fraction);

// Process-wide expandable-segment virtual-address gauges, for observability
// (ODS) and out-of-VM diagnostics: total VA bytes reserved by all live
// ExpandableSegments, and the number of live segments. Cheap relaxed-atomic
// reads; safe to call at any time.
C10_CUDA_API size_t getExpandableSegmentsReservedBytes();
C10_CUDA_API size_t getExpandableSegmentsCount();

// True if `ptr` is the start of a live block of the native caching allocator
// whose memory the allocator mapped itself (cudaMalloc or an expandable
// segment). False for memory from a MemPool's custom allocator, which maps it
// however it likes (e.g. device-only), and for pointers the native allocator
// does not own. This is a free function rather than a CUDAAllocator virtual on
// purpose: only the native allocator can answer it, and keeping it off the
// vtable adds no contract for pluggable or out-of-tree allocators.
C10_CUDA_API bool isMappedByNativeAllocator(const void* ptr);

} // namespace c10::cuda::CUDACachingAllocator

namespace c10::cuda {
// Keep BC only
using c10::CaptureId_t;
using c10::MempoolId_t;
} // namespace c10::cuda
