#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <mutex>
#include <optional>
#include <utility>

#include <torch/csrc/cuda/CUDAPluggableAllocator.h>

namespace torch::cuda::CUDAPluggableAllocator {

int device_count = 0;

void custom_raw_deleter(void* ptr);

_AllocationMetadata::_AllocationMetadata() : size(0), device_idx(-1) {}

_AllocationMetadata::_AllocationMetadata(
    size_t size,
    c10::DeviceIndex device_idx,
    cudaStream_t stream)
    : size(size), device_idx(device_idx), stream(stream) {}

// This is a fast API to just register allocators
// based on function pointers (ie. external .so libraries)
// This avoids having to link against libtorch for C++ based custom allocators
// And also use this from python
CUDAPluggableAllocator::CUDAPluggableAllocator(
    std::function<void*(size_t, int, cudaStream_t)> alloc_fn,
    std::function<void(void*, size_t, int, cudaStream_t)> free_fn)
    : alloc_fn_(std::move(alloc_fn)), free_fn_(std::move(free_fn)) {}

CUDAPluggableAllocator::CUDAPluggableAllocator(CUDAPluggableAllocator& other)
    : alloc_fn_(other.alloc_fn_),
      free_fn_(other.free_fn_),
      init_fn_(other.init_fn_),
      reset_fn_(other.reset_fn_),
      memory_fraction_fn_(other.memory_fraction_fn_),
      base_alloc_fn_(other.base_alloc_fn_),
      record_stream_fn_(other.record_stream_fn_),
      begin_allocate_to_pool_fn_(other.begin_allocate_to_pool_fn_),
      end_allocate_to_pool_fn_(other.end_allocate_to_pool_fn_),
      relase_pool_fn_(other.relase_pool_fn_) {}

void CUDAPluggableAllocator::set_init_fn(std::function<void(int)> init_fn) {
  init_fn_ = std::move(init_fn);
}

void CUDAPluggableAllocator::set_reset_fn(std::function<void()> reset_fn) {
  reset_fn_ = std::move(reset_fn);
}

void CUDAPluggableAllocator::set_memory_fraction_fn(
    std::function<void(double, int)> memory_fraction_fn) {
  memory_fraction_fn_ = std::move(memory_fraction_fn);
}

void CUDAPluggableAllocator::set_base_alloc_fn(
    std::function<void*(void*, size_t*)> base_alloc_fn) {
  base_alloc_fn_ = std::move(base_alloc_fn);
}

void CUDAPluggableAllocator::set_record_stream_fn(
    std::function<void(void* ptr, cudaStream_t stream)> record_stream_fn) {
  record_stream_fn_ = std::move(record_stream_fn);
}

void CUDAPluggableAllocator::set_begin_allocate_to_pool(
    std::function<
        void(int, c10::cuda::MempoolId_t, std::function<bool(cudaStream_t)>)>
        capture_begin_fn) {
  begin_allocate_to_pool_fn_ = std::move(capture_begin_fn);
}

void CUDAPluggableAllocator::set_end_allocate_to_pool_fn(
    std::function<void(int, c10::cuda::MempoolId_t)> capture_about_to_end_fn) {
  end_allocate_to_pool_fn_ = std::move(capture_about_to_end_fn);
}

void CUDAPluggableAllocator::set_release_pool(
    std::function<void(int, c10::cuda::MempoolId_t)> capture_destroy_fn) {
  relase_pool_fn_ = std::move(capture_destroy_fn);
}

void* CUDAPluggableAllocator::malloc(
    size_t size,
    c10::DeviceIndex device,
    cudaStream_t stream) {
  void* r = alloc_fn_(size, device, stream);
  {
    const std::lock_guard<std::mutex> lock(allocator_mutex_);
    allocation_metadata_.emplace(r, _AllocationMetadata(size, device, stream));
  }
  return r;
}

c10::DataPtr CUDAPluggableAllocator::allocate(size_t size) {
  c10::DeviceIndex device = -1;
  C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device);
  void* r = this->malloc(size, device, stream);
  c10::DataPtr data_ptr = {
      r, r, raw_deleter(), c10::Device(c10::DeviceType::CUDA, device)};
  return data_ptr;
}

c10::DeleterFnPtr CUDAPluggableAllocator::raw_deleter() const {
  return &custom_raw_deleter;
}

void* CUDAPluggableAllocator::raw_alloc(size_t nbytes) {
  c10::DeviceIndex device = -1;
  C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device);
  return malloc(nbytes, device, stream);
}

void* CUDAPluggableAllocator::raw_alloc_with_stream(
    size_t nbytes,
    cudaStream_t stream) {
  c10::DeviceIndex device = -1;
  C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
  return malloc(nbytes, device, stream);
}

void CUDAPluggableAllocator::raw_delete(void* ptr) {
  cudaStream_t stream{};
  c10::DeviceIndex device_idx = -1;
  size_t size = 0;
  {
    const std::lock_guard<std::mutex> lock(allocator_mutex_);
    TORCH_CHECK(
        allocation_metadata_.count(ptr),
        "Trying to free a pointer not allocated here");
    _AllocationMetadata& metadata = allocation_metadata_[ptr];
    size = metadata.size;
    device_idx = metadata.device_idx;
    stream = metadata.stream;
    allocation_metadata_.erase(ptr);
  }
  free_fn_(ptr, size, device_idx, stream);
}

void CUDAPluggableAllocator::init(int device_count) {
  if (init_fn_) {
    init_fn_(device_count);
  }
  initialized_ = true;
}

bool CUDAPluggableAllocator::initialized() {
  return initialized_;
}

double CUDAPluggableAllocator::getMemoryFraction(c10::DeviceIndex device) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support getMemoryFraction. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::setMemoryFraction(
    double fraction,
    c10::DeviceIndex device) {
  if (memory_fraction_fn_) {
    memory_fraction_fn_(fraction, device);
  }
}

std::vector<c10::cuda::CUDACachingAllocator::StreamSegmentSize>
CUDAPluggableAllocator::getExpandableSegmentSizes(c10::DeviceIndex device) {
  TORCH_CHECK(
      false,
      "CUDAMallocAsyncAllocator does not yet support getExpandableSegmentSizes.");
}

void CUDAPluggableAllocator::emptyCache(
    /*unused*/ c10::cuda::MempoolId_t mempool_id) {
  if (reset_fn_) {
    reset_fn_();
  }
}

void CUDAPluggableAllocator::cacheInfo(
    c10::DeviceIndex device,
    size_t* largestBlock) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support cacheInfo. "
      "If you need it, please file an issue describing your use case.");
}

void* CUDAPluggableAllocator::getBaseAllocation(void* ptr, size_t* size) {
  if (base_alloc_fn_) {
    return base_alloc_fn_(ptr, size);
  } else {
    return ptr;
  }
}

void CUDAPluggableAllocator::recordStream(
    const c10::DataPtr& ptr,
    c10::cuda::CUDAStream stream) {
  if (record_stream_fn_) {
    record_stream_fn_(ptr.get(), stream);
  }
}

c10::CachingDeviceAllocator::DeviceStats CUDAPluggableAllocator::getDeviceStats(
    c10::DeviceIndex device) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support getDeviceStats. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support resetAccumulatedStats. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::resetPeakStats(c10::DeviceIndex device) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support resetPeakStats. "
      "If you need it, please file an issue describing your use case.");
}

c10::cuda::CUDACachingAllocator::SnapshotInfo CUDAPluggableAllocator::snapshot(
    c10::cuda::MempoolId_t mempool_id,
    bool include_traces) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support snapshot. "
      "If you need it, please file an issue describing your use case.");
}

c10::cuda::CUDACachingAllocator::ShareableHandle CUDAPluggableAllocator::
    shareIpcHandle(void* ptr) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support shareIPcHandle. "
      "If you need it, please file an issue describing your use case.");
}

std::shared_ptr<void> CUDAPluggableAllocator::getIpcDevPtr(std::string handle) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support getIpcDevPtr. "
      "If you need it, please file an issue describing your use case.");
}

// CUDAGraph interactions
void CUDAPluggableAllocator::beginAllocateToPool(
    c10::DeviceIndex device,
    c10::cuda::MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter) {
  if (begin_allocate_to_pool_fn_) {
    begin_allocate_to_pool_fn_(device, mempool_id, std::move(filter));
  }
}

void CUDAPluggableAllocator::endAllocateToPool(
    c10::DeviceIndex device,
    c10::cuda::MempoolId_t mempool_id) {
  if (end_allocate_to_pool_fn_) {
    end_allocate_to_pool_fn_(device, mempool_id);
  }
}

void CUDAPluggableAllocator::releasePool(
    c10::DeviceIndex device,
    c10::cuda::MempoolId_t mempool_id) {
  if (relase_pool_fn_) {
    relase_pool_fn_(device, mempool_id);
  }
}

void CUDAPluggableAllocator::recordHistory(
    bool enabled,
    c10::cuda::CUDACachingAllocator::CreateContextFn context_recorder,
    size_t alloc_trace_max_entries,
    c10::cuda::CUDACachingAllocator::RecordContext when,
    bool clearHistory,
    const std::vector<std::string>& skip_actions) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support recordHistory. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::attachOutOfMemoryObserver(
    c10::cuda::CUDACachingAllocator::OutOfMemoryObserver observer) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support attachOutOfMemoryObserver. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::attachOomRejectionObserver(
    c10::cuda::CUDACachingAllocator::OomRejectionObserver observer) {
  TORCH_CHECK_NOT_IMPLEMENTED(
      false,
      "CUDAPluggableAllocator does not yet support attachOomRejectionObserver. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::attachAllocatorTraceTracker(
    c10::cuda::CUDACachingAllocator::AllocatorTraceTracker tracker) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not support attachAllocatorTraceTracker. "
      "attachAllocatorTraceTracker is only used inside Pytorch.");
}

std::shared_ptr<c10::cuda::CUDACachingAllocator::AllocatorState>
CUDAPluggableAllocator::getCheckpointState(
    c10::DeviceIndex device,
    at::cuda::MempoolId_t id) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support getCheckpointState. "
      "If you need it, please file an issue describing your use case.");
}

c10::cuda::CUDACachingAllocator::CheckpointDelta CUDAPluggableAllocator::
    setCheckpointPoolState(
        c10::DeviceIndex device,
        std::shared_ptr<c10::cuda::CUDACachingAllocator::AllocatorState> pps) {
  TORCH_CHECK(
      false,
      "CUDAPluggableAllocator does not yet support setCheckpointPoolState. "
      "If you need it, please file an issue describing your use case.");
}

void CUDAPluggableAllocator::enablePeerAccess(
    c10::DeviceIndex dev,
    c10::DeviceIndex dev_to_access) {
  c10::cuda::CUDAGuard device_guard(dev);
  cudaError_t err = cudaDeviceEnablePeerAccess(dev_to_access, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    // ignore and clear the error if access was already enabled
    (void)cudaGetLastError();
  } else {
    C10_CUDA_CHECK(err);
  }
}

cudaError_t CUDAPluggableAllocator::memcpyAsync(
    void* dst,
    int dstDevice,
    const void* src,
    int srcDevice,
    size_t count,
    cudaStream_t stream,
    bool p2p_enabled) {
  return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

std::string CUDAPluggableAllocator::name() {
  return "pluggable";
}

void CUDAPluggableAllocator::copy_data(
    void* dest,
    const void* src,
    std::size_t count) const {
  C10_CUDA_CHECK(cudaMemcpyAsync(
      dest,
      src,
      count,
      cudaMemcpyDeviceToDevice,
      c10::cuda::getCurrentCUDAStream()));
}

std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
    current_custom_allocator;

std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
getCurrentAllocator() {
  auto* current = c10::cuda::CUDACachingAllocator::allocator.load();
  if (current_custom_allocator && current_custom_allocator.get() == current) {
    return current_custom_allocator;
  }
  // e.g. the native caching allocator, which is never destroyed: a handle
  // that does not own it, so that it can be made current again
  return std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>(
      current, [](c10::cuda::CUDACachingAllocator::CUDAAllocator*) {});
}

// TODO: add more functions in the argument
std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
createCustomAllocator(
    std::function<void*(size_t, int, cudaStream_t)> alloc_fn,
    std::function<void(void*, size_t, int, cudaStream_t)> free_fn) {
  std::shared_ptr<CUDAPluggableAllocator> allocator(
      new CUDAPluggableAllocator(std::move(alloc_fn), std::move(free_fn)));
  allocator->init(device_count);
  return allocator;
}

// Also after memory has been allocated, but not while a CUDA graph capture or
// a use_mem_pool scope is open. A CUDAPluggableAllocator's memory is freed
// through whichever allocator is current when it is freed
// (custom_raw_deleter), which may be the native caching allocator (it cannot
// free that memory). So:
// - A pluggable allocator may receive frees of memory allocated before it
//   became current.
// - Memory it allocates may be freed after it is swapped away. To work around
//   this, return a deleter that frees to itself instead of the current
//   allocator.
// - An allocator should not be deleted while storages it made are alive; they
//   keep a pointer to it.
void changeCurrentAllocator(
    const std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>&
        allocator) {
  TORCH_CHECK(allocator, "change_current_allocator needs an allocator");
  c10::cuda::CUDACachingAllocator::allocator.store(allocator.get());
  current_custom_allocator = allocator;
}

void custom_raw_deleter(void* ptr) {
  current_custom_allocator->raw_delete(ptr);
}

namespace {

namespace CCA = c10::cuda::CUDACachingAllocator;
using c10::cuda::CaptureId_t;
using c10::cuda::MempoolId_t;
using c10::cuda::CUDAGraphMemory::CaptureRegistration;

// The DataPtr context of a tensor made by the allocator a capture routes to.
struct Owned {
  std::shared_ptr<CCA::CUDAAllocator> allocator;
  void* ptr;
};

void deleteOwned(void* ctx) {
  std::unique_ptr<Owned> owned(static_cast<Owned*>(ctx));
  owned->allocator->raw_delete(owned->ptr);
}

// The allocator torch.cuda.memory._route_capture_allocations makes current,
// through change_current_allocator, around a CUDA graph capture into a given
// pool. It sends the tensor allocations that the caching allocator (the
// allocator it replaces) would place into that pool for that capture to the
// given allocator, one call per allocation at its exact size, and forwards
// the calls the capture and the code inside it need to the caching allocator.
// The rest are CUDAPluggableAllocator's: "not supported" (e.g. memory
// snapshots), or a silent no-op (e.g. emptyCache, which torch.cuda.graph
// calls before the capture). Add them here as they are needed.
class CaptureRoutingAllocator final : public CUDAPluggableAllocator {
 public:
  CaptureRoutingAllocator() : CUDAPluggableAllocator(nullptr, nullptr) {}

  void arm(std::shared_ptr<CCA::CUDAAllocator> allocator, MempoolId_t pool) {
    TORCH_CHECK(
        allocator,
        "routing a CUDA graph capture's allocations needs an allocator");
    TORCH_CHECK(
        pool.first != 0 || pool.second != 0,
        "routing a CUDA graph capture's allocations needs the capture's pool "
        "(torch.cuda.graph_pool_handle())");
    const c10::DeviceIndex device = c10::cuda::current_device();
    TORCH_CHECK(
        !c10::cuda::captureIdMayInitCtx(
             c10::cuda::getCurrentCUDAStream(device).stream())
             .has_value(),
        "a capture's allocations must be routed from before the capture "
        "begins");
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(
        !route_, "a CUDA graph capture's allocations are already being routed");
    auto* current = CCA::allocator.load();
    TORCH_CHECK(
        current != this && current->name() == "native",
        "routing a CUDA graph capture's allocations requires the native CUDA caching "
        "allocator, but the current allocator is '",
        current->name(),
        "'");
    native_.store(current);
    route_ = Route{std::move(allocator), pool, device};
  }
  // Idempotent.
  RoutingOutcome disarm() {
    std::optional<Route> released; // dropped after the lock: may run Python
    std::lock_guard<std::mutex> lock(mutex_);
    released = std::move(route_);
    route_.reset();
    if (!released) {
      return {};
    }
    return {released->capture.has_value(), released->other_capture};
  }

  c10::DataPtr allocate(size_t size) override {
    const c10::DeviceIndex device = c10::cuda::current_device();
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(device).stream();
    auto allocator = claimant(size, device, stream);
    if (!allocator) {
      return native()->allocate(size);
    }
    void* ptr = nullptr;
    {
      // as for the caching allocator's own segments during a capture
      // (cudaMallocMaybeCapturing): the allocator may cudaMalloc
      c10::cuda::CUDAStreamCaptureModeGuard mode{cudaStreamCaptureModeRelaxed};
      ptr = allocator->raw_alloc_with_stream(size, stream);
    }
    TORCH_CHECK_WITH(
        OutOfMemoryError,
        ptr != nullptr,
        "CUDA out of memory: the CUDA graph allocator returned null for ",
        size,
        " bytes");
    return {
        ptr,
        new Owned{std::move(allocator), ptr},
        &deleteOwned,
        c10::Device(c10::DeviceType::CUDA, device)};
  }
  void recordStream(const c10::DataPtr& ptr, c10::cuda::CUDAStream stream)
      override {
    // A tensor of the allocator the capture routes to: that allocator handles
    // the stream use (a CUDAPluggableAllocator passes it to its
    // record_stream_fn, if set). After routing ends, the caching allocator
    // ignores memory it does not own.
    if (ptr.get_deleter() == &deleteOwned) {
      static_cast<Owned*>(ptr.get_context())
          ->allocator->recordStream(ptr, stream);
      return;
    }
    native()->recordStream(ptr, stream);
  }

  using CCA::CUDAAllocator::markCaptureBegin;
  using CCA::CUDAAllocator::markCaptureEnd;
  // The routed capture's registration, and whether another capture began or
  // ended while routing (a conditional node's body, a capture on another
  // thread), which is not supported yet: disarm reports it, and
  // _route_capture_allocations raises when it ends.
  void markCaptureBegin(
      c10::DeviceIndex device,
      const CaptureRegistration& registration) override {
    native()->markCaptureBegin(device, registration);
    std::optional<MempoolId_t> pool;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!route_ || route_->ended) {
        return;
      }
      if (!route_->capture && !registration.parent_capture_id &&
          route_->device == device) {
        pool = route_->pool;
      }
    }
    // The routed capture is the capture into the routed pool: CUDAGraph's
    // capture_begin registers it on its capturing stream, which is current.
    // (Not under mutex_: the query takes the caching allocator's mutex.)
    const bool routed = pool &&
        native()->wouldAllocateToPool(
            device, c10::cuda::getCurrentCUDAStream(device).stream(), *pool);
    std::lock_guard<std::mutex> lock(mutex_);
    if (route_ && !route_->ended) {
      if (routed && !route_->capture) {
        route_->capture = registration.capture_id;
      } else {
        route_->other_capture = true;
      }
    }
  }
  size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id)
      override {
    const size_t invalid_frees = native()->markCaptureEnd(device, capture_id);
    std::lock_guard<std::mutex> lock(mutex_);
    if (route_ && !route_->ended) {
      if (route_->capture == capture_id && route_->device == device) {
        route_->ended = true;
      } else {
        route_->other_capture = true;
      }
    }
    return invalid_frees;
  }

  // The caching allocator's, for the calls the capture and the code inside it
  // make: the capture's pool scope and those opened inside it (use_mem_pool,
  // NCCL and symmetric memory pools), raw allocations (and their deleter),
  // MemPools made or released and their options, device-to-device copies and
  // peer access, statistics, and the backend name.
#define TO_NATIVE(ret, name, params, args) \
  ret name params override {               \
    return native()->name args;            \
  }
  TO_NATIVE(
      void,
      beginAllocateToPool,
      (c10::DeviceIndex device,
       MempoolId_t mempool_id,
       std::function<bool(cudaStream_t)> filter),
      (device, mempool_id, std::move(filter)))
  TO_NATIVE(
      void,
      endAllocateToPool,
      (c10::DeviceIndex device, MempoolId_t mempool_id),
      (device, mempool_id))
  TO_NATIVE(void*, raw_alloc, (size_t nbytes), (nbytes))
  TO_NATIVE(
      void*,
      raw_alloc_with_stream,
      (size_t nbytes, cudaStream_t stream),
      (nbytes, stream))
  TO_NATIVE(void, raw_delete, (void* ptr), (ptr))
  TO_NATIVE(c10::DeleterFnPtr, raw_deleter, () const, ())
  TO_NATIVE(
      void,
      createOrIncrefPool,
      (c10::DeviceIndex device,
       MempoolId_t mempool_id,
       std::shared_ptr<CCA::CUDAAllocator> allocator),
      (device, mempool_id, std::move(allocator)))
  TO_NATIVE(
      int,
      getPoolUseCount,
      (c10::DeviceIndex device, MempoolId_t mempool_id),
      (device, mempool_id))
  TO_NATIVE(
      void,
      releasePool,
      (c10::DeviceIndex device, MempoolId_t mempool_id),
      (device, mempool_id))
  TO_NATIVE(
      void,
      setUseOnOOM,
      (c10::DeviceIndex device, MempoolId_t mempool_id, bool use_on_oom),
      (device, mempool_id, use_on_oom))
  TO_NATIVE(
      void,
      setNoSplit,
      (c10::DeviceIndex device, MempoolId_t mempool_id),
      (device, mempool_id))
  TO_NATIVE(
      cudaError_t,
      memcpyAsync,
      (void* dst,
       int dstDevice,
       const void* src,
       int srcDevice,
       size_t count,
       cudaStream_t stream,
       bool p2p_enabled),
      (dst, dstDevice, src, srcDevice, count, stream, p2p_enabled))
  TO_NATIVE(
      void,
      enablePeerAccess,
      (c10::DeviceIndex dev, c10::DeviceIndex dev_to_access),
      (dev, dev_to_access))
  TO_NATIVE(
      c10::CachingDeviceAllocator::DeviceStats,
      getDeviceStats,
      (c10::DeviceIndex device),
      (device))
  TO_NATIVE(std::string, name, (), ())
#undef TO_NATIVE

 private:
  struct Route {
    std::shared_ptr<CCA::CUDAAllocator> allocator;
    MempoolId_t pool;
    c10::DeviceIndex device;
    // the routed capture, once it has begun; ended when it has ended
    std::optional<CaptureId_t> capture;
    bool ended = false;
    // another capture began or ended meanwhile
    bool other_capture = false;
  };
  CCA::CUDAAllocator* native() const {
    return native_.load(std::memory_order_relaxed);
  }

  // The routed-to allocator, if the caching allocator would place an
  // allocation of `size` on `stream` of `device` into the routed pool for the
  // routed capture: no newer pool scope takes it, and the stream is capturing
  // into that capture, not into a child capture (a conditional node's body)
  // that shares the pool. Otherwise null.
  std::shared_ptr<CCA::CUDAAllocator> claimant(
      size_t size,
      c10::DeviceIndex device,
      cudaStream_t stream) {
    if (size == 0) {
      return nullptr;
    }
    std::shared_ptr<CCA::CUDAAllocator> allocator;
    MempoolId_t pool;
    CaptureId_t capture{};
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!route_ || route_->device != device || !route_->capture ||
          route_->ended) {
        return nullptr;
      }
      allocator = route_->allocator;
      pool = route_->pool;
      capture = *route_->capture;
    }
    const auto stream_capture = c10::cuda::captureIdMayInitCtx(stream);
    if (!stream_capture.has_value() || *stream_capture != capture) {
      return nullptr;
    }
    // (not under mutex_: the query takes the caching allocator's mutex)
    if (!native()->wouldAllocateToPool(device, stream, pool)) {
      return nullptr;
    }
    return allocator;
  }

  // the caching allocator, which this allocator replaces
  std::atomic<CCA::CUDAAllocator*> native_{nullptr};
  std::mutex mutex_;
  std::optional<Route> route_;
};

// Never deleted: storages created while it is current keep a raw pointer to
// it (the resize rule dynamic_casts it, and storage ops like _lazy_clone call
// it). A handle that does not own it is what change_current_allocator gets.
CaptureRoutingAllocator& captureRouting() {
  static auto* allocator = new CaptureRoutingAllocator();
  return *allocator;
}

} // namespace

std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
armCaptureRouting(
    std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator> allocator,
    c10::cuda::MempoolId_t pool) {
  auto& routing = captureRouting();
  routing.arm(std::move(allocator), pool);
  return std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>(
      &routing, [](c10::cuda::CUDACachingAllocator::CUDAAllocator*) {});
}

RoutingOutcome disarmCaptureRouting() {
  return captureRouting().disarm();
}

} // namespace torch::cuda::CUDAPluggableAllocator
