#include <ATen/cuda/CachingHostAllocator.h>

#include <ATen/cuda/CUDAEvent.h>
#include <c10/core/thread_pool.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/util/Gauge.h>

#include <cuda_runtime_api.h>
#include <cstdlib>
#include <future>
#include <memory>

namespace at::cuda {
namespace {

using Block = HostBlock<CUDAStream>;

struct CUDACachingHostAllocatorImpl
    : public CachingHostAllocatorImpl<CUDAStream, CUDAEventPool::Event> {
  void free(void* ctx) override {
    using Base = CachingHostAllocatorImpl<CUDAStream, CUDAEventPool::Event>;
    try {
      Base::free(ctx);
    } catch (...) {
      if (!c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::
              pinned_free_catch_all()) {
        TORCH_WARN("Exception in pinned allocator free(), rethrowing");
        throw;
      }
      // pinned_free_catch_all is enabled: suppress the exception to prevent
      // it from escaping through ~StorageImpl() (implicitly noexcept), which
      // would cause std::terminate. Allows graceful shutdown to proceed.
      STATIC_GAUGE(pytorch.CUDACachingHostAllocator.free_fail_catch_all)
          .record(1);
      TORCH_WARN("Suppressed exception in pinned allocator free()");
    }
  }

 private:
  ska::flat_hash_map<void*, bool> use_host_register;

  void allocate_host_memory(size_t size, void** ptr) override {
    // try allocating from reserve segment first before calling into expensive APIs
    if (get_reserve_segment().initialized()) {
      *ptr = get_reserve_segment().allocate(size);
      if (*ptr != nullptr) {
        return;
      }
    }
    allocate_host_memory_slowpath(size, ptr);
  }

  void allocate_host_mem_pool_memory(size_t size, void** ptr) override {
    // The reserve segment is shared by all pools and was placed by whichever
    // thread allocated first, so skip it. Still create it on first use, as
    // allocate_host_memory does, so that free_block never creates it.
    get_reserve_segment();
#if defined(USE_ROCM) && ROCM_VERSION >= 70200
    // Without NumaUser, HIP takes the pages from the NUMA node nearest the
    // current device, whichever thread allocates. Before ROCm 7.2, NumaUser
    // fails the allocation where get_mempolicy is blocked (Docker's default
    // seccomp profile).
    allocate_host_memory_slowpath(size, ptr, hipHostMallocNumaUser);
#else
    allocate_host_memory_slowpath(size, ptr);
#endif
  }

  void allocate_host_memory_with_allocator(
      HostMemPoolAllocator& allocator,
      size_t size,
      void** ptr) override {
    // See allocate_host_memory_slowpath. CUDA calls in the allocator then do
    // not create a context on the current device.
    at::OptionalDeviceGuard device_guard;
    auto primary_ctx_device_index =
        c10::cuda::getDeviceIndexWithPrimaryContext();
    if (primary_ctx_device_index.has_value()) {
      device_guard.reset_device(
          at::Device(at::DeviceType::CUDA, *primary_ctx_device_index));
    }

    auto start = std::chrono::steady_clock::now();
    {
      // Relaxed while a capture is registered, as in
      // allocate_host_memory_slowpath, so that the allocator may call
      // cudaHostAlloc or cudaHostRegister.
      std::optional<at::cuda::CUDAStreamCaptureModeGuard> capture_mode;
      if (C10_UNLIKELY(any_capture_underway())) {
        capture_mode.emplace(cudaStreamCaptureModeRelaxed);
      }
      void* p = allocator.allocate(size);
      TORCH_CHECK(
          p != nullptr,
          "The allocator of a host mem pool failed to allocate ",
          size,
          " bytes");
      // Device memory, or memory that is not pinned, cannot back a pinned
      // tensor.
      cudaPointerAttributes attr{};
      cudaError_t err = cudaPointerGetAttributes(&attr, p);
      if (err != cudaSuccess) {
        (void)cudaGetLastError(); // clear CUDA error
      }
      if (err != cudaSuccess || attr.type != cudaMemoryTypeHost) {
        allocator.free(p, size);
        TORCH_CHECK(
            false,
            "The allocator of a host mem pool returned ",
            p,
            ", which is not pinned host memory. It must return memory from "
            "cudaHostAlloc, memory registered with cudaHostRegister, or memory "
            "from a CUDA memory pool on the host.");
      }
      *ptr = p;
    }
    auto end = std::chrono::steady_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      stats_.host_alloc_time.increase(duration.count());
    }
  }

  void allocate_host_memory_slowpath(
      size_t size,
      void** ptr,
      unsigned int flags = cudaHostAllocDefault) {
    // Pinned memory pointers allocated by any device can be directly used by
    // any other device, regardless of the current device at the time of
    // allocation, since we assume unified addressing. So we grab any existing
    // primary context, if available. See pytorch/pytorch#21081.
    // This can be a large performance hit if we cross NUMA nodes by allocating
    // and pinning memory on one side of the NUMA node and then using it on the
    // other side. Thankfully, we use one process per GPU, so we don't run into
    // this issue.
    at::OptionalDeviceGuard device_guard;
    auto primary_ctx_device_index =
        c10::cuda::getDeviceIndexWithPrimaryContext();
    if (primary_ctx_device_index.has_value()) {
      device_guard.reset_device(
          at::Device(at::DeviceType::CUDA, *primary_ctx_device_index));
    }

    auto start = std::chrono::steady_clock::now();
    bool use_register = c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::pinned_use_cuda_host_register();
    if (use_register) {
      allocWithCudaHostRegister(ptr, size);
    } else {
      // Use cudaHostAlloc for allocating pinned memory (global lock in driver).
      // Relaxed while a capture is registered, as in query_event: a capture on
      // any thread, or on another stream of this thread, would otherwise
      // reject the call and be invalidated.
      if (C10_UNLIKELY(any_capture_underway())) {
        at::cuda::CUDAStreamCaptureModeGuard g{cudaStreamCaptureModeRelaxed};
        C10_CUDA_CHECK(cudaHostAlloc(ptr, size, flags));
      } else {
        C10_CUDA_CHECK(cudaHostAlloc(ptr, size, flags));
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    // Update the statistics on the time spent on cudaHostAlloc/hostRegister
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(use_host_register.count(*ptr) == 0);
      use_host_register[*ptr] = use_register;
      stats_.host_alloc_time.increase(duration.count());
    }
  }

  void free_block(Block* block) override {
    if (block->allocator_) {
      free_block_with_allocator(block);
      return;
    }
    // We never free blocks from the reserve segment
    if (get_reserve_segment().initialized()) {
      // Check if the block is from the reserve segment
      if (get_reserve_segment().owns(block->ptr_)) {
        return;
      }
    }

    free_block_slowpath(block);
  }

  void free_block_with_allocator(Block* block) {
    auto start = std::chrono::steady_clock::now();
    {
      at::cuda::CUDAStreamCaptureModeGuard g{cudaStreamCaptureModeRelaxed};
      block->allocator_->free(block->ptr_, block->size_);
    }
    auto end = std::chrono::steady_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      stats_.host_free_time.increase(duration.count());
    }
  }

  void free_block_slowpath(Block* block) {
    auto start = std::chrono::steady_clock::now();
    // Users may change the allocator config at will. torch unit tests do this.
    // However, allocations using cudaHostRegister should use corresponding
    // cudaHostUnregister and similarly for cudaHostAlloc / cudaFreeHost.
    void* ptr = block->ptr_;
    bool use_register = false;
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(use_host_register.count(ptr) == 1);
      use_register = use_host_register[ptr];
      // Erase before freeing: a concurrent allocation can get ptr back as soon
      // as it is freed, and inserts its own entry.
      use_host_register.erase(ptr);
    }
    at::cuda::CUDAStreamCaptureModeGuard capture_mode{cudaStreamCaptureModeRelaxed};
    if (use_register) {
      AT_CUDA_CHECK(cudaHostUnregister(ptr));
      // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
      std::free(ptr);
    } else {
      AT_CUDA_CHECK(cudaFreeHost(ptr));
    }
    auto end = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    // Update the statistics on the time spent on cudaFreeHost/hostUnregister
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      stats_.host_free_time.increase(duration.count());
    }
  }

  void record_stream(
      std::optional<std::vector<CUDAEventPool::Event>>& events,
      CUDAStream stream) override {
    auto event = create_event_internal(stream.device_index());
    event->record(stream);
    events->push_back(std::move(event));
  }

  bool query_event(CUDAEventPool::Event& event) override {
    // Relaxed, so that a capture on this thread, or a global-mode capture on
    // another thread, does not reject the query. Switching modes serializes
    // threads in the driver, so do it only while a capture is registered with
    // this allocator (begin_allocate_to_pool).
    if (C10_UNLIKELY(any_capture_underway())) {
      at::cuda::CUDAStreamCaptureModeGuard g{cudaStreamCaptureModeRelaxed};
      return event->query();
    }
    return event->query();
  }

  CUDAEventPool::Event create_event_internal(DeviceIndex idx) {
    // Leak the event pool to avoid shutdown issue.
    static auto* event_pool = new CUDAEventPool();
    return event_pool->get(idx);
  }

  PinnedReserveSegment& get_reserve_segment() {
    static auto reserve_segment = [&]() {
      if (c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::pinned_reserve_segment_size_mb() > 0) {
        void *ptr;
        size_t sz = c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::pinned_reserve_segment_size_mb() * 1024 * 1024;
        allocate_host_memory_slowpath(sz, &ptr);
        return PinnedReserveSegment(ptr, sz);
      } else {
        return PinnedReserveSegment();
      }
    } ();
    return reserve_segment;
  }

  TaskThreadPool* getThreadPool() {
    static TaskThreadPool* pool = new TaskThreadPool(
        static_cast<int>(c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::
            pinned_max_register_threads()));
    return pool;
  }

  void mapPagesForRegister(
      const void* ptr,
      size_t size,
      size_t i,
      size_t numThreads,
      size_t pageSize) {
    uintptr_t start = (uintptr_t)ptr + (size * i / numThreads);
    uintptr_t end = start + (size / numThreads);
    if (i == (numThreads - 1)) {
      end = (uintptr_t)ptr + size;
    }

    // pre-fault/map the pages by setting the first byte of the page
    uintptr_t alignedStart =
        ((start + pageSize - 1) & ~(pageSize - 1));
    for (uintptr_t p = alignedStart; p < end; p += pageSize) {
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      memset((void*)p, 0, 1);
    }
  }

  void allocWithCudaHostRegister(void** ptr, size_t roundSize) {
    // Here we do regular allocation, pre-fault/map the pages, and then do
    // cudaHostRegister with GPU mapping flags to lock the pages, so we
    // can minimize the cost for the cuda global lock.
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
    std::unique_ptr<void, decltype(&std::free)> guard(
        std::malloc(roundSize), &std::free);
    TORCH_CHECK(
        guard != nullptr,
        "Failed to allocate ",
        roundSize,
        " bytes of host memory for cudaHostRegister");
    void* mem = guard.get();

    // Parallelize the mapping/registering of pages to reduce wall time
    size_t pageSize = (1 << 12); // 4kB pages
    size_t numMapThreads = c10::cuda::CUDACachingAllocator::
        CUDAAllocatorConfig::pinned_num_register_threads();
    if ((numMapThreads > 1) && (roundSize >= (pageSize * numMapThreads))) {
      // parallelize the mapping of pages with a threadpool
      auto* pool = getThreadPool();
      std::vector<std::promise<void>> promises;
      std::vector<std::future<void>> futures;
      promises.reserve(numMapThreads);
      futures.reserve(numMapThreads);

      for (size_t i = 0; i < numMapThreads; i++) {
        promises.emplace_back();
        futures.push_back(promises[i].get_future());
        auto task = [this,
                     i,
                     mem,
                     roundSize,
                     numMapThreads,
                     pageSize,
                     &promises]() mutable {
          mapPagesForRegister(
              mem,
              roundSize,
              i, // thread task-id
              numMapThreads,
              pageSize);
          // set the promise when mapping pages are done
          promises[i].set_value();
        };
        pool->run(task);
      }
      for (auto& future : futures) {
        future.wait();
      }
    } else {
      // Map pages in the same thread
      mapPagesForRegister(mem, roundSize, 0, 1, pageSize);
    }

    // Register the mapped pages using cudaHostRegister, relaxed while a
    // capture is registered, as for cudaHostAlloc.
    if (C10_UNLIKELY(any_capture_underway())) {
      at::cuda::CUDAStreamCaptureModeGuard g{cudaStreamCaptureModeRelaxed};
      AT_CUDA_CHECK(cudaHostRegister(mem, roundSize, cudaHostRegisterDefault));
    } else {
      AT_CUDA_CHECK(cudaHostRegister(mem, roundSize, cudaHostRegisterDefault));
    }

    *ptr = guard.release();
  }

  CUDAStream get_current_stream() const override {
    // get_current_stream() is called in contexts (such as allocation)
    // where a device may not already be set. Set it before
    // continuing.
    at::OptionalDeviceGuard device_guard;
    auto primary_ctx_device_index =
        c10::cuda::getDeviceIndexWithPrimaryContext();
    if (primary_ctx_device_index.has_value()) {
      device_guard.reset_device(
          at::Device(at::DeviceType::CUDA, *primary_ctx_device_index));
    }
    return at::cuda::getCurrentCUDAStream();
  }

  bool stream_is_capturing(CUDAStream s) const override {
    return s.is_capturing();
  }
};

DECLARE_HOST_ALLOCATOR(
    CUDACachingHostAllocator,
    CUDACachingHostAllocatorImpl,
    raw_local_deleter,
    caching_host_allocator)

REGISTER_HOST_ALLOCATOR(at::kCUDA, &caching_host_allocator)

} // anonymous namespace
} // namespace at::cuda
