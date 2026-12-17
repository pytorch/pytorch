// The capture router of torch.cuda.MemoryPlannedGraph (private): between
// torch._C._cuda_beginCaptureRouting(allocator, pool) and
// _cuda_endCaptureRouting(), a router is the current CUDA allocator. It sends
// the tensor allocations the caching allocator would place into `pool` (a CUDA
// graph capture's) to `allocator`, and everything else to the caching
// allocator.

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>
#include <torch/csrc/utils/pybind.h>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace torch::cuda::capture_router {

namespace {

namespace CCA = c10::cuda::CUDACachingAllocator;
using c10::cuda::CaptureId_t;
using c10::cuda::MempoolId_t;
using c10::cuda::CUDAGraphMemory::CaptureRegistration;
using torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator;

// The DataPtr context of a tensor made by the allocator a capture routes to.
struct Owned {
  std::shared_ptr<CCA::CUDAAllocator> allocator;
  void* ptr;
};

void deleteOwned(void* ctx) {
  std::unique_ptr<Owned> owned(static_cast<Owned*>(ctx));
  owned->allocator->raw_delete(owned->ptr);
}

// The current allocator between _cuda_beginCaptureRouting and
// _cuda_endCaptureRouting. A tensor allocation that the caching allocator
// would place into the routed pool goes to the routed allocator at its exact
// size; the calls below are forwarded to the caching allocator, and the rest
// keep CUDAPluggableAllocator's behavior.
class CaptureRouter final : public CUDAPluggableAllocator {
 public:
  CaptureRouter() : CUDAPluggableAllocator(nullptr, nullptr) {}

  void begin(std::shared_ptr<CCA::CUDAAllocator> allocator, MempoolId_t pool) {
    TORCH_CHECK_VALUE(
        allocator != nullptr,
        "routing a CUDA graph capture's allocations requires an allocator, "
        "got None");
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
    // (under mutex_: two begins can't both swap)
    CCA::CUDAAllocator* expected = current;
    TORCH_CHECK(
        CCA::allocator.compare_exchange_strong(expected, this),
        "routing a CUDA graph capture's allocations: the current CUDA "
        "allocator changed while routing began");
    route_ = Route{std::move(allocator), pool};
  }
  // Idempotent. Returns whether a conditional node began while routing.
  // Always makes the caching allocator current again, also mid-capture on an
  // error path.
  bool end() {
    std::optional<Route> released; // dropped after the lock: may run Python
    {
      std::lock_guard<std::mutex> lock(mutex_);
      CCA::CUDAAllocator* expected = this;
      CCA::allocator.compare_exchange_strong(expected, native());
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
    if (!registration.parent_capture_id) {
      return;
    }
    // A conditional node's body, which shares its parent's pool: not supported
    // yet in the routed capture. Another capture's conditional node (e.g. an
    // unrouted capture on another thread) is not ours. The body's pool scope
    // is already open and takes only its primary stream (the parent's stream
    // no longer matches it), so ask about that stream.
    std::optional<MempoolId_t> pool;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (route_) {
        pool = route_->pool;
      }
    }
    // (not under mutex_: the query takes the caching allocator's mutex)
    if (!pool ||
        !native()->wouldAllocateToPool(
            device, registration.primary_stream, *pool)) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (route_ && route_->pool == *pool) {
      route_->conditional = true;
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
  TO_NATIVE(void, resetPeakStats, (c10::DeviceIndex device), (device))
  TO_NATIVE(void, resetAccumulatedStats, (c10::DeviceIndex device), (device))
  TO_NATIVE(double, getMemoryFraction, (c10::DeviceIndex device), (device))
  TO_NATIVE(
      void,
      setMemoryFraction,
      (double fraction, c10::DeviceIndex device),
      (fraction, device))
  TO_NATIVE(bool, isHistoryEnabled, (), ())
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

// Python bindings (private): torch._C._cuda_beginCaptureRouting(allocator,
// pool), before a capture into `pool` begins, and
// torch._C._cuda_endCaptureRouting(), after it ends. End is idempotent and
// returns whether a conditional node began meanwhile (not supported yet).
// NOLINTNEXTLINE(misc-use-internal-linkage)
void initCaptureRouterBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_cuda_beginCaptureRouting",
      [](std::shared_ptr<CCA::CUDAAllocator> allocator, MempoolId_t pool) {
        captureRouter().begin(std::move(allocator), pool);
      },
      py::arg("allocator"),
      py::arg("pool"));
  m.def("_cuda_endCaptureRouting", [] { return captureRouter().end(); });
}

} // namespace torch::cuda::capture_router
