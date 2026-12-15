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
  return current_custom_allocator;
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

void changeCurrentAllocator(
    const std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>&
        allocator) {
  TORCH_CHECK(
      !c10::cuda::CUDACachingAllocator::allocator.load()->initialized(),
      "Can't swap an already initialized allocator");
  c10::cuda::CUDACachingAllocator::allocator.store(allocator.get());
  current_custom_allocator = allocator;
}

c10::cuda::CUDACachingAllocator::CUDAAllocator* swapCurrentAllocator(
    c10::cuda::CUDACachingAllocator::CUDAAllocator* allocator) {
  return c10::cuda::CUDACachingAllocator::allocator.exchange(allocator);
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

// The current allocator between beginCaptureRouting and endCaptureRouting. A
// tensor allocation that the caching allocator would place into the routed
// pool goes to the routed allocator at its exact size; the calls below are
// forwarded to the caching allocator, and the rest keep
// CUDAPluggableAllocator's behavior.
class CaptureRouter final : public CUDAPluggableAllocator {
 public:
  CaptureRouter() : CUDAPluggableAllocator(nullptr, nullptr) {}

  void begin(std::shared_ptr<CCA::CUDAAllocator> allocator, MempoolId_t pool) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* current = CCA::allocator.load();
    TORCH_CHECK(
        current != this && current->name() == "native",
        "routing a CUDA graph capture's allocations requires the native CUDA "
        "caching allocator to be current (one routing at a time), but the "
        "current allocator is '",
        current == this ? "the capture router" : current->name(),
        "'");
    // (otherwise the router would report it uninitialized, and the public
    // changeCurrentAllocator could replace the router while routing)
    TORCH_CHECK(
        current->initialized(),
        "routing a CUDA graph capture's allocations requires CUDA to be "
        "initialized");
    // (does not create a CUDA context)
    TORCH_CHECK(
        !c10::cuda::hasPrimaryContext(c10::cuda::current_device()) ||
            c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                c10::cuda::CaptureStatus::None,
        "routing a CUDA graph capture's allocations must begin before the "
        "capture begins, not during a CUDA graph capture");
    native_.store(current);
    route_ = Route{std::move(allocator), pool};
    // (under mutex_: two begins can't both swap)
    swapCurrentAllocator(this);
  }
  // Idempotent. Returns whether a conditional node began while routing.
  // Always makes the caching allocator current again, also mid-capture on an
  // error path.
  bool end() {
    std::optional<Route> released; // dropped after the lock: may run Python
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (CCA::allocator.load() == this) {
        swapCurrentAllocator(native());
      }
      released = std::move(route_);
      route_.reset();
    }
    return released && released->conditional;
  }

  c10::DataPtr allocate(size_t size) override {
    const c10::DeviceIndex device = c10::cuda::current_device();
    const cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream(device).stream();
    auto allocator = claimant(size, device, stream);
    if (!allocator) {
      return native()->allocate(size);
    }
    void* ptr = allocator->raw_alloc_with_stream(size, stream);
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
  void markCaptureBegin(
      c10::DeviceIndex device,
      const CaptureRegistration& registration) override {
    native()->markCaptureBegin(device, registration);
    if (registration.parent_capture_id) {
      // a conditional node's body, which shares the pool: not supported yet
      std::lock_guard<std::mutex> lock(mutex_);
      if (route_) {
        route_->conditional = true;
      }
    }
  }
  size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id)
      override {
    return native()->markCaptureEnd(device, capture_id);
  }

  // The caching allocator's, for the calls the capture and the code inside it
  // make. ~MemPool calls setUseOnOOM (a throw there would terminate), and
  // enablePeerAccess runs once per device pair (a miss would last).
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
      enablePeerAccess,
      (c10::DeviceIndex dev, c10::DeviceIndex dev_to_access),
      (dev, dev_to_access))
  TO_NATIVE(
      c10::CachingDeviceAllocator::DeviceStats,
      getDeviceStats,
      (c10::DeviceIndex device),
      (device))
  TO_NATIVE(std::string, name, (), ())
  // (the public changeCurrentAllocator refuses while the caching allocator is
  // initialized, and CUDA's lazy init may run while routing)
  TO_NATIVE(bool, initialized, (), ())
  TO_NATIVE(void, init, (int devices), (devices))
#undef TO_NATIVE

 private:
  struct Route {
    std::shared_ptr<CCA::CUDAAllocator> allocator;
    MempoolId_t pool;
    bool conditional = false;
  };
  CCA::CUDAAllocator* native() const {
    return native_.load(std::memory_order_relaxed);
  }

  // The routed allocator if the caching allocator would place an allocation
  // on `stream` into the routed pool. Its pool scope only takes the
  // capture's own streams, so this means: the routed capture, while it runs.
  std::shared_ptr<CCA::CUDAAllocator> claimant(
      size_t size,
      c10::DeviceIndex device,
      cudaStream_t stream) {
    if (size == 0) {
      return nullptr;
    }
    std::shared_ptr<CCA::CUDAAllocator> allocator;
    MempoolId_t pool;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!route_) {
        return nullptr;
      }
      allocator = route_->allocator;
      pool = route_->pool;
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
// it).
CaptureRouter& captureRouter() {
  static auto* router = new CaptureRouter();
  return *router;
}

} // namespace

void beginCaptureRouting(
    std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator> allocator,
    c10::cuda::MempoolId_t pool) {
  captureRouter().begin(std::move(allocator), pool);
}

bool endCaptureRouting() {
  return captureRouter().end();
}

} // namespace torch::cuda::CUDAPluggableAllocator
