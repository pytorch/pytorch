#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/AllocatorConfig.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/RingBuffer.h>
#include <c10/core/Stream.h>
#include <c10/core/thread_pool.h>
#include <c10/util/ApproximateClock.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/llvmMathExtras.h>
#include <iostream>
#include <optional>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <vector>
#include <mutex>
#include <shared_mutex>
#include <c10/util/irange.h>

namespace at {

using c10::CachingAllocator::Stat;
using c10::CachingAllocator::DurationStat;

// True while the process is exiting. Only ever true on Windows, where other
// threads are already dead by the time static destructors run.
TORCH_API bool isProcessTerminating();

// Allocates and frees the memory of a host mem pool's blocks in place of the
// backend's default (HostAllocator::create_pool).
struct HostMemPoolAllocator {
  virtual ~HostMemPoolAllocator() = default;
  // Returns nullptr on failure.
  virtual void* allocate(size_t size) = 0;
  // size is the size that allocate got.
  virtual void free(void* ptr, size_t size) = 0;
};

/**
 * HostBlock is typically a fundamental memory block used in pinned memory. It
 * is likely related to Event and Stream of device runtime. It is probably a
 * base struct or interface that can be inherited and extended by each backend.
 */
template <typename S>
struct HostBlock {
  // constructor for search key
  HostBlock(size_t size) : size_(size) {}

  HostBlock(size_t size, void* ptr) : size_(size), ptr_(ptr) {}

  std::mutex mutex_;
  size_t size_{0}; // block size in bytes
  void* ptr_{nullptr}; // memory address
  // Atomic because get_free_block sets it under the free-list mutex while
  // getSegments reads it under block->mutex_; all other accesses hold
  // block->mutex_.  Relaxed ordering suffices: it is an independent flag.
  std::atomic<bool> allocated_{false}; // in-use flag
  // Unrounded size of the current (or, once cached, the last) allocation.
  // Atomic for the same reason as allocated_: written outside block->mutex_
  // while getSegments may read it.
  std::atomic<size_t> requested_size_{0};
  size_t event_count_{0}; // number of related events
  ska::flat_hash_set<S> streams_; // streams on which the block was used
  c10::MempoolId_t owning_pool_{0,0}; // never changes after construction, so we don't need a mutex to guard this
  // The HostBlockPool of owning_pool_, also fixed at construction. A pool is
  // erased only once it has no blocks, so it outlives the block.
  void* owning_block_pool_{nullptr};
  // The allocator of owning_pool_ (HostBlockPool::allocator_), if it has one.
  // free_block frees the block through it. Kept in the block because
  // free_block runs once the block is detached (PendingHostFrees), when its
  // pool may already be erased.
  std::shared_ptr<HostMemPoolAllocator> allocator_;
  // Pool of the capture during which this block was allocated, or (0, 0). If a
  // stream used the block, it is not reused until that pool loses its last
  // reference (reclaim_capture_blocks_under_lock).
  c10::MempoolId_t capture_owner_{0, 0};
  bool was_allocated_during_stream_capture_;
  std::shared_ptr<c10::GatheredContext> context_when_allocated_;
};

template <typename B>
struct alignas(hardware_destructive_interference_size) FreeBlockList {
  std::mutex mutex_;
  std::deque<B*> list_;
};

namespace {
  // Max cached block sizes: (1 << MAX_SIZE_INDEX) bytes
  // NOLINTNEXTLINE(misc-definitions-in-headers)
  constexpr size_t MAX_SIZE_INDEX = 64;
}

// A large reserved pinned memory segment that is created in advance which is used
// to allocate small pinned memory requests to avoid calling into expensive APIs.
// We never free this memory and move up the pointer as we allocate new blocks
// and when blocks are freed, they are cached in the free lists.
struct PinnedReserveSegment {
  PinnedReserveSegment(void *start, size_t size) : start_(start), size_(size),
    current_ptr_(start_), initialized_(true) {}

  PinnedReserveSegment() : start_(nullptr), size_(0), current_ptr_(nullptr), initialized_(false) {}

  bool initialized() {
    return initialized_;
  }

  void* allocate(size_t bytes) {
    std::lock_guard<std::mutex> guard(mutex_);

    // Round up the requested size to 4KB boundary for all including the small ones.
    size_t rounded_bytes = (bytes + 4096 - 1) & ~(4096 - 1);

    if (((uint8_t*)current_ptr_ + rounded_bytes) > ((uint8_t*)start_ + size_)) {
      return nullptr;
    }

    void* ptr = current_ptr_;
    current_ptr_ = (uint8_t*)current_ptr_ + rounded_bytes;
    return ptr;
  }

  bool owns(void* ptr) {
    return ptr >= start_ && ptr < (uint8_t*)start_ + size_;
  }

  std::mutex mutex_;
  void* start_;
  size_t size_;
  void* current_ptr_;
  bool initialized_;
};

// Struct containing memory allocator summary statistics for host.
struct TORCH_API HostStats {
  // COUNT: total allocations (active)
  Stat active_requests;
  // SUM: bytes allocated/reserved by this memory allocator. (active)
  Stat active_bytes;
  // COUNT: total allocations (active + free)
  Stat allocations;
  // SUM: bytes allocated/reserved by this memory allocator. This accounts
  // for both free and in-use blocks.
  Stat allocated_bytes;

  // SUM: time spent in cudaHostAlloc/cudaHostRegister in microseconds
  DurationStat host_alloc_time;

  // SUM: time spent in cudaHostFree/cudaHostUnregister in microseconds
  DurationStat host_free_time;

  // COUNT: number of times cudaHostAlloc/cudaHostRegister was called because
  // the request could not be satisfied from existing free blocks.
  int64_t num_host_alloc = 0; // This is derived from segment or timing

  // COUNT: number of times cudaHostFree/cudaHostUnregister was called.
  int64_t num_host_free = 0; // This is derived from segment or timing

  // Count of cudaHostAlloc/cudaHostRegister per bucket
  std::vector<int64_t> bucket_allocation = std::vector<int64_t>(MAX_SIZE_INDEX);
};

// Struct containing memory allocator summary statistics for host, as they
// are staged for reporting. This is a temporary struct that is used to
// avoid locking the allocator while collecting stats.
struct alignas(hardware_destructive_interference_size) HostStatsStaged {
  std::mutex timing_mutex_;
  std::mutex allocations_mutex_;
  // COUNT: total allocations (active + free)
  // LOCK: access to this stat is protected by allocations_mutex_
  Stat allocations;
  // SUM: bytes allocated/reserved by this memory allocator. This accounts
  // for both free and in-use blocks.
  // LOCK: access to this stat is protected by allocations_mutex_
  Stat allocated_bytes;
  // SUM: time spent in cudaHostAlloc/cudaHostRegister
  // LOCK: access to this stat is protected by the timing_mutex_
  DurationStat host_alloc_time;
  // SUM: time spent in cudaHostFree/cudaHostUnregister
  // LOCK: access to this stat is protected by the timing_mutex_
  DurationStat host_free_time;
};

using c10::CachingDeviceAllocator::HostSegmentInfo;

/**
 * Note [HostAllocator design]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * We have three key data structures - the free list which stores blocks that
 * are not currently used, the block list which stores all blocks that have been
 * allocated, and the event queue which stores runtime events and their
 * corresponding blocks.
 *
 * Each of these are protected by a separate mutex. The key design principles
 * are to 1) only hold each mutex for the minimal amount of time possible, 2)
 * never do any possible expensive operations (such as CUDA runtime API calls)
 * while holding the lock.
 *
 * Lock ordering (outer to inner):
 *   instance_mutex_ > pool.blocks_mutex_ > pool.free_list_[i].mutex_
 *                                        > block->mutex_
 *                                                                    > alloc_trace_lock (RingBuffer)
 * events_mutex_ is independent: never held together with the above.
 * stats_.allocations_mutex_ is innermost: nothing is taken while holding it.
 * When empty_cache() erases a private pool, it holds that pool's
 * free_list_[i].mutex_ together with default_pool_'s.
 * free_block() is called with no allocator lock held, since it can block for a
 * long time (cudaFreeHost waits for the work already queued on the current
 * device): reclamation operations take blocks out of their pools with
 * detach_block() under the pool locks and return them in a PendingHostFrees,
 * which frees them once the locks are released.
 * frees_mutex_ is independent: never held together with another lock.
 * active_routes_ is an atomic written under instance_mutex_. thread_routes_ is
 * thread-local and needs no lock.
 * external_registrations_mutex_ is independent: never nested with another
 * lock. Released before record_trace() so it does not nest the RingBuffer
 * lock either.
 * profiling_mutex_ is independent: held only in recordHistory() to
 * serialize writers; readers use atomic loads with no mutex.
 * Profiling state (record_history_, context_recorder_, record_context_) uses
 * std::atomic for lock-free reads on the allocate()/free() fast path.
 * recordHistory() serializes writers via profiling_mutex_.  Ordering
 * invariant: context_recorder_ is stored before record_context_ (with
 * release on record_context_), so an acquire load of record_context_
 * guarantees visibility of the matching context_recorder_.  When disabling,
 * record_context_ is set to NEVER before record_history_ is cleared;
 * context_recorder_ is intentionally left as-is (it is a static function
 * pointer) to avoid racing with readers that already passed the
 * record_context_ gate.
 *
 * There are four public methods: allocate, free, record_event and empty_cache.
 *   1) In the allocate path, we first check to see if we can service our
 * request from this free list, and otherwise we create a new block with
 * allocate_host_memory.
 *   2) In the free path, we insert events (if required) into the event queue,
 * and if possible insert our block back into the free list. In allocate, we
 * first eagerly query events until we find one that is not ready, and insert
 * the corresponding block onto the free list if all the events recorded for a
 * block are ready.
 *   3) In the record_event path, we simply insert the given stream into the set
 * of streams tracked by the specified block. This set of streams is then
 * consumed in the free path.
 *   4) In the empty_cache path, we flush any available blocks into the free
 * list. Remove all element of free list, then remove them from block list and,
 * once the locks are released, release the associated pinned memory allocation
 * via free_block.
 *
 * We generalize the caching host allocator into two parts: interface and
 * implementation. For any new backend looking to integrate with host allocator
 * and reuse caching mechanism, these two parts are necessary to be specialized.
 *
 * For the implementation, we provide a CachingHostAllocatorImpl struct
 * to abstract the caching mechanism. Any backend needs to provide a customized
 * implementation by specializing its own public functions and the related
 * runtime functions. Its template parameter S represents runtime Stream, E
 * denotes runtime Event, B indicates the fundamental memory block.
 *
 * For the interface, we provide a CachingHostAllocatorInterface struct as an
 * interface. Any backend needs to derive its own host allocator from this
 * interface. Its template parameter T refers to an implementation that
 * inherited from CachingHostAllocatorImpl.
 *
 * So this design can share the caching mechanism across each backend, and
 * provide flexibility to each backend. A backend can choose to follow this
 * implementation or reuse them by extending and overriding them as necessary.
 * Taking CUDA as an example, it specializes runtime related functions to reuse
 * the caching mechanism. Additionally, it extends the allocator's functionality
 * by adding the allocWithCudaHostRegister function to support page-locking the
 * memory range used by CUDA. Of course, you can also refer to
 * XPUCachingHostAllocator, which is a host caching allocator supported on XPU
 * backend, to implement a basic host caching allocator.
 *
 * Some of the invariants here are less strict than they could be - for example,
 * we do not enforce that free(Block* block) => block->event_count == 0. This is
 * for compatibility reasons, and we can explore enforcing these in subsequent
 * versions.
 *
 * Note that this caching host allocator does not split larger allocations into
 * smaller blocks, unlike the caching device allocator.
 *
 * Besides the default pool there are private pools. A capture routes the
 * allocations of its streams to a pool (begin_allocate_to_pool). A thread
 * routes its own allocations to a host mem pool, one that create_pool made
 * (begin_allocate_current_thread_to_pool); a host mem pool is never a
 * capture's pool. A host mem pool may have its own allocator (create_pool),
 * which then provides the memory of all its blocks. When a capture and a route
 * both match, the newest wins, as in the device allocator. A block allocated on
 * a capturing stream and then used by any stream is not reused until the
 * capture's pool loses its last reference (reclaim_capture_blocks_under_lock).
 * Once a pool has no owner left (release_pool) and no thread is routed to it,
 * it becomes freeable: empty_cache() frees its cached blocks, and erases it
 * once it has no blocks. A host mem pool has its cached blocks freed and is
 * erased right away if it can be, like a device MemPool; blocks still in use
 * or waiting for events go at a later empty_cache().
 *
 * In order to gather statistics about caching host allocator while minimally
 * impacting performance, we stage the stats before reporting them. Per-bucket
 * stats live in each pool and are collected under the free list mutexes that
 * allocation and free already hold. The allocator-wide counters in
 * HostStatsStaged change only when a block is created or destroyed, and have
 * their own mutexes. getStats adds up the staged stats of all pools.
 */

// Generic per-pool structures for the host caching allocator. These are
// templated so they can reference the allocator's template parameters B and E.
template <typename S_, typename E_, typename B_>
struct HostBlockPool {
  HostBlockPool() = default;
  HostBlockPool(const HostBlockPool&) = delete;
  HostBlockPool& operator=(const HostBlockPool&) = delete;

  alignas(hardware_destructive_interference_size) std::mutex blocks_mutex_;
  ska::flat_hash_set<B_*> blocks_; // all blocks in this pool
  ska::flat_hash_map<void*, B_*> ptr_to_block_;

  // Per-size free lists guarded by their own mutexes.
  alignas(hardware_destructive_interference_size) std::vector<FreeBlockList<B_>> free_list_ =
      std::vector<FreeBlockList<B_>>(MAX_SIZE_INDEX);

  // Per-bucket stats. They are guarded by free_list_[index].mutex_, which is
  // per pool, so each pool needs its own.
  // COUNT: number of allocations per bucket (active)
  std::vector<Stat> active_bucket_stats = std::vector<Stat>(MAX_SIZE_INDEX);
  // SUM: bytes of allocation per bucket (active)
  std::vector<Stat> active_bytes_bucket_stats = std::vector<Stat>(MAX_SIZE_INDEX);
  // COUNT: number of allocations per bucket (active + free)
  std::vector<Stat> allocation_bucket_stats = std::vector<Stat>(MAX_SIZE_INDEX);
  // SUM: bytes of allocation per bucket (active + free)
  std::vector<Stat> allocated_bytes_bucket_stats = std::vector<Stat>(MAX_SIZE_INDEX);

  // Events pending for blocks in this pool.
  alignas(hardware_destructive_interference_size) std::mutex events_mutex_;
  std::deque<std::pair<E_, B_*>> events_;

  // If set, allocates the memory of this pool's blocks in place of the
  // backend's default (create_pool). Set at creation; moved out only when the
  // pool is erased.
  std::shared_ptr<HostMemPoolAllocator> allocator_;
};

// The HostBlockPool owned by one HostPrivatePool cannot share blocks
// with any other HostPrivatePool. This invariant is necessary to
// implement cuda graph capture correctly, which depends upon virtual
// addresses staying alive for the duration of a graph's existence.
template <typename S_, typename E_, typename B_>
struct HostPrivatePool {
  explicit HostPrivatePool(c10::MempoolId_t id_) : id(id_) {}
  HostPrivatePool(const HostPrivatePool&) = delete;
  HostPrivatePool& operator=(const HostPrivatePool&) = delete;

  c10::MempoolId_t id;
  // References from owners: graphs (begin_allocate_to_pool, retain_pool), and
  // the HostMemPool that made it routable.
  int use_count{1};
  // Made by create_pool: threads route to it, and it is never a capture's
  // pool. Its new blocks come from blocks.allocator_ if set, otherwise from
  // allocate_host_mem_pool_memory.
  bool is_host_mem_pool{false};
  // Open thread routes to this pool, over all threads.
  int route_count{0};
  HostBlockPool<S_, E_, B_> blocks;
};


template <
    typename S,
    typename E,
    typename B = HostBlock<S>>
struct CachingHostAllocatorImpl {

  using BlockPool = HostBlockPool<S, E, B>;
  using PrivatePool = HostPrivatePool<S, E, B>;
  using TraceEntry = c10::CachingDeviceAllocator::TraceEntry;
  using RecordContext = c10::CachingDeviceAllocator::RecordContext;
  using CreateContextFn = c10::CachingDeviceAllocator::CreateContextFn;

  // Owns blocks that detach_block() took out of their pools. Reclamation
  // operations construct it before taking any allocator lock, so that if they
  // throw, the locks are released before the destructor frees the blocks
  // (ignoring errors). Otherwise the caller calls free() with no allocator
  // lock held, see Note [HostAllocator design].
  class PendingHostFrees {
   public:
    explicit PendingHostFrees(CachingHostAllocatorImpl& allocator)
        : allocator_(&allocator) {}
    PendingHostFrees(const PendingHostFrees&) = delete;
    PendingHostFrees& operator=(const PendingHostFrees&) = delete;
    PendingHostFrees(PendingHostFrees&& other) noexcept
        : allocator_(other.allocator_),
          blocks_(std::exchange(other.blocks_, {})),
          allocators_to_release_(std::exchange(other.allocators_to_release_, {})) {}
    PendingHostFrees& operator=(PendingHostFrees&&) = delete;
    ~PendingHostFrees() {
      free_blocks();
    }

    void add(B* block) {
      blocks_.push_back(block);
      if (retry_waits_for(block)) {
        allocator_->frees_started_++;
      }
    }

    void add(const std::deque<B*>& blocks) {
      blocks_.insert(blocks_.end(), blocks.begin(), blocks.end());
      allocator_->frees_started_ +=
          static_cast<size_t>(std::count_if(blocks.begin(), blocks.end(), retry_waits_for));
    }

    // Keeps the allocator of an erased pool until the blocks are freed. Its
    // last reference must not go under an allocator lock: destroying a Python
    // allocator takes the GIL.
    void release_after_frees(std::shared_ptr<HostMemPoolAllocator> allocator) {
      if (allocator) {
        allocators_to_release_.push_back(std::move(allocator));
      }
    }

    // Frees every block, then rethrows the first error.
    void free() {
      if (auto error = free_blocks()) {
        std::rethrow_exception(error);
      }
    }

   private:
    // Whether a failed allocation waits for the free of block before it
    // retries (frees_started_, frees_finished_). Not for a block of a pool
    // with its own allocator: its free can block on a lock that the waiting
    // thread holds (the GIL, for Python callbacks). Such frees run after the
    // others of the same batch.
    static bool retry_waits_for(B* block) {
      return !block->allocator_;
    }

    std::exception_ptr free_blocks() {
      if (blocks_.empty()) {
        allocators_to_release_.clear();
        return nullptr;
      }
      auto blocks = std::exchange(blocks_, {});
      auto waited_end = std::partition(blocks.begin(), blocks.end(), retry_waits_for);
      std::exception_ptr error;
      auto free_one = [&](B* block) {
        // Separate tries: a failed trace must not skip the free.
        try {
          // Before free_block(), after which the address can be allocated again.
          allocator_->record_trace(
              TraceEntry::SEGMENT_FREE,
              reinterpret_cast<size_t>(block->ptr_),
              block->size_,
              nullptr,
              block->owning_pool_,
              nullptr);
        } catch (...) {
          if (!error) {
            error = std::current_exception();
          }
        }
        try {
          allocator_->free_block(block);
        } catch (...) {
          if (!error) {
            error = std::current_exception();
          }
        }
        delete block;
      };
      std::for_each(blocks.begin(), waited_end, [&](B* block) {
        free_one(block);
        allocator_->frees_finished_++;
      });
      {
        // Under the mutex, so that an allocation between checking
        // frees_finished_ and waiting does not miss it.
        std::lock_guard<std::mutex> g(allocator_->frees_mutex_);
        allocator_->frees_finished_cv_.notify_all();
      }
      std::for_each(waited_end, blocks.end(), free_one);
      allocators_to_release_.clear();
      return error;
    }

    CachingHostAllocatorImpl* allocator_;
    std::vector<B*> blocks_;
    std::vector<std::shared_ptr<HostMemPoolAllocator>> allocators_to_release_;
  };

  // A route of a thread to a host mem pool, see thread_routes_.
  struct ThreadRoute {
    CachingHostAllocatorImpl* owner;
    c10::MempoolId_t id;
    BlockPool* pool;
    uint64_t seq; // order of entry among all scopes; the newest scope wins
  };

  // A capture's routing scope. `first`/`second` keep the old pair spelling.
  struct CaptureScope {
    CaptureScope(c10::MempoolId_t id, std::function<bool(c10::Stream)> filter, uint64_t s)
        : first(id), second(std::move(filter)), seq(s) {}
    c10::MempoolId_t first;
    std::function<bool(c10::Stream)> second;
    uint64_t seq;
  };

  virtual ~CachingHostAllocatorImpl() {
    if (active_) {
      active_ = false;
      // At Windows process exit the background thread is already dead, so
      // waiting for it would hang forever. Skipping the wait is safe.
      if (isProcessTerminating()) {
        return;
      }
      getBackgroundThreadPool()->waitWorkComplete();
    }
  }

  // return data_ptr and block pair.
  virtual std::pair<void*, void*> allocate(size_t size) {
    if (size == 0) {
      return {nullptr, nullptr};
    }

    // Gather context before acquiring the pinned memory allocator's
    // blocks_mutex_ to avoid holding it during potential GIL acquisition.
    auto context = maybeGatherContext(
        c10::CachingDeviceAllocator::RecordContext::STATE);

    auto&& [mempool_id, pool, host_mem_pool, capture_owner] =
        get_allocation_pool_for_current_stream();

    // If we are using background threads, we can process events in the
    // background. Private pools never use the background thread: their
    // events are processed here, by the threads that allocate from them.
    if (!(pinned_use_background_threads() &&
          mempool_id.first == 0 && mempool_id.second == 0)) {
      reclaim_completed_blocks(pool, context).free();
    }

    // Round up the allocation to the nearest power of two to improve reuse.
    // These power of two sizes are also used to index into the free list.
    const auto roundSize = [&]() -> size_t {
      const auto max_cached_size = pinned_max_cached_size();
      if (size <= pinned_max_round_threshold() && size <= max_cached_size) {
        const auto rounded = c10::llvm::PowerOf2Ceil(size);
        return rounded <= max_cached_size ? rounded : size;
      }
      return size;
    }();

    // First, try to allocate from the free list of the chosen pool
    auto* block = get_free_block(roundSize, pool);
    if (block) {
      block->was_allocated_during_stream_capture_ = current_stream_is_capturing_fast_path();
      block->capture_owner_ = block->was_allocated_during_stream_capture_
          ? capture_owner : c10::MempoolId_t{0, 0};
      block->requested_size_.store(size, std::memory_order_relaxed);
      if (record_history_.load(std::memory_order_relaxed)) [[unlikely]] {
        // getSegments can read context_when_allocated_ concurrently; hold the
        // block mutex to write it (see maybe_cache_block).
        std::lock_guard<std::mutex> g(block->mutex_);
        block->context_when_allocated_ = std::move(context);
        record_trace(
            TraceEntry::ALLOC,
            reinterpret_cast<size_t>(block->ptr_),
            size,
            nullptr,
            mempool_id,
            block->context_when_allocated_);
      } else if (context || block->context_when_allocated_) {
        // Recording is off so no ALLOC trace, but a stale non-null context can
        // survive here (maybe_cache_block only resets it while recording) and a
        // racing getSegments may read it, so lock whenever we actually write.
        // The guard's unlocked reads are safe: we solely own the block here.
        std::lock_guard<std::mutex> g(block->mutex_);
        block->context_when_allocated_ = std::move(context);
      }
      return {block->ptr_, reinterpret_cast<void*>(block)};
    }

    // Check in the recently freed blocks with pending events to see if we
    // can reuse them. Call get_free_block again after processing events
    if (pinned_use_background_threads()) {
      // Launch the background thread and process events in a loop.
      static bool background_thread_flag [[maybe_unused]] = [this] {
        active_ = true;
        getBackgroundThreadPool()->run([&]() {
          while (active_) {
            // Background thread conservatively processes default pool
            // events only. Private pools never use a background
            // thread because cuda stream capture does not benefit
            // from asynchronous event processing.
            reclaim_completed_blocks(default_pool_, nullptr).free();
            std::this_thread::sleep_for(std::chrono::microseconds(100));
          }
        });
        return true;
      }();
    }

    // Slow path: if we can't allocate from the cached free list, we need
    // to create a new block.
    void* ptr = nullptr;
    auto allocate_memory = [&] {
      if (pool.allocator_) {
        allocate_host_memory_with_allocator(*pool.allocator_, roundSize, &ptr);
      } else if (host_mem_pool) {
        allocate_host_mem_pool_memory(roundSize, &ptr);
      } else {
        allocate_host_memory(roundSize, &ptr);
      }
    };
    auto frees_finished = frees_finished_.load();
    try {
      allocate_memory();
    } catch (const c10::Error&) {
      // Other threads free blocks with no allocator lock held, so the memory
      // this needs may still be on its way back. Wait until as many frees have
      // finished as had started, then retry once. None of these frees returns
      // memory to a pool's own allocator.
      auto frees_started = frees_started_.load();
      if (pool.allocator_ || frees_started == frees_finished) {
        throw;
      }
      {
        std::unique_lock<std::mutex> g(frees_mutex_);
        frees_finished_cv_.wait(
            g, [&] { return frees_finished_.load() >= frees_started; });
      }
      allocate_memory();
    }

    record_trace(
        TraceEntry::SEGMENT_ALLOC,
        reinterpret_cast<size_t>(ptr),
        roundSize,
        nullptr,
        mempool_id,
        context);

    // Then, create a new block.
    block = new B(roundSize, ptr);
    block->allocated_.store(true, std::memory_order_relaxed);
    block->requested_size_.store(size, std::memory_order_relaxed);
    block->owning_pool_ = mempool_id;
    block->owning_block_pool_ = &pool;
    block->allocator_ = pool.allocator_;
    block->was_allocated_during_stream_capture_ = current_stream_is_capturing_fast_path();
    block->capture_owner_ = block->was_allocated_during_stream_capture_
        ? capture_owner : c10::MempoolId_t{0, 0};
    block->context_when_allocated_ = std::move(context);
    add_allocated_block(block, pool);

    record_trace(
        TraceEntry::ALLOC,
        reinterpret_cast<size_t>(block->ptr_),
        size,
        nullptr,
        mempool_id,
        block->context_when_allocated_);
    return {block->ptr_, reinterpret_cast<void*>(block)};
  }

  virtual void free(void* ctx) {
    if (!ctx) {
      return;
    }

    // Note: we can assume that free is correctly paired with alloc, and thus we
    // do not need to look up the ctx in blocks_.
    auto* block = reinterpret_cast<B*>(ctx);

    auto context = maybeGatherContext(
        c10::CachingDeviceAllocator::RecordContext::ALL);

    record_trace(
        TraceEntry::FREE_REQUESTED,
        reinterpret_cast<size_t>(block->ptr_),
        block->requested_size_.load(std::memory_order_relaxed),
        nullptr,
        block->owning_pool_,
        context ? context : block->context_when_allocated_);

    std::optional<std::vector<E>> events;
    ska::flat_hash_set<S> streams;
    bool allocated_during_capture = false;
    {
      std::lock_guard<std::mutex> g(block->mutex_);
      block->allocated_.store(false, std::memory_order_relaxed);
      allocated_during_capture = block->was_allocated_during_stream_capture_;
      if (block->streams_.empty()) {
        TORCH_INTERNAL_ASSERT(block->event_count_ == 0);
      } else {
        events = std::vector<E>();
        events->reserve(block->streams_.size());
        block->event_count_ += block->streams_.size();
        // Move out streams to avoid holding the mutex during event recording
        streams = std::move(block->streams_);
        block->streams_.clear();
      }
    }

    // cudaEventRecord() does not work for indicating when a block can
    // be reused while stream capture is happening, since no actual
    // GPU work happens during stream capture.
    if (!allocated_during_capture) {
      // Event recording must be done outside the mutex to avoid potential
      // deadlocks (e.g., when Python GIL is involved)
      //
      // free() is reached from ~StorageImpl, so a throw here would cross a
      // noexcept destructor and terminate. Leaving event_count_ elevated
      // retires the block permanently, as the capture path below also does.
      try {
        for (auto stream : streams) {
          record_stream(events, stream);
        }
      } catch ([[maybe_unused]] const std::exception& e) {
        TORCH_WARN_ONCE(
            "Failed to record an event while freeing a pinned host block; "
            "the block will not be reused: ",
            e.what());
      } catch (...) {
        TORCH_WARN_ONCE(
            "Failed to record an event while freeing a pinned host block; "
            "the block will not be reused");
      }
    }

    if (!events.has_value()) {
      auto& pool = pool_from_block(block);
      cache_or_reclaim_block(block, pool, context).free();
    } else if (allocated_during_capture) {
      // pass: No events are ever recorded during stream capture.

      // If the block was ever used, block->event_count_ will be above
      // 0 and thus can never be recycled by
      // process_events_for_specific_size. It stays out of reuse until
      // the pool of its capture (capture_owner_) loses its last
      // reference, see reclaim_capture_blocks_under_lock. "Leaking"
      // memory like this is intentional to avoid subtle cuda graph
      // problems described here:
      // https://github.com/pytorch/pytorch/pull/161583#issuecomment-3229885771

      // Otherwise, if the block was never used, block->event_count_
      // will be 0 and thus process_events_for_specific_size can
      // return this block.
    } else {
      // restore these events that record by used streams.
      auto& pool = pool_from_block(block);
      std::lock_guard<std::mutex> g(pool.events_mutex_);
      for (auto&& event : *events) {
        pool.events_.emplace_front(std::move(event), block);
      }
    }
  }

  virtual bool record_event(void* ptr, void* ctx, c10::Stream s) {
    B *block = nullptr;
    if (block_exists(ctx)) {
      block = reinterpret_cast<B*>(ctx);
    } else {
      block = get_block_from_ptr(ptr);
    }
    if (block == nullptr) {
      return false;
    }
    S stream = S(s);
    std::lock_guard<std::mutex> gb(block->mutex_);
    TORCH_INTERNAL_ASSERT(block->allocated_.load(std::memory_order_relaxed));
    block->streams_.insert(stream);
    return true;
  }

  // TODO: Make this take a pool id like in CUDACachingAllocator
  virtual void empty_cache() {
    reclaim_default_pool_cache().free();
    reclaim_released_pools().free();
  }

 private:
  // Moves the blocks of pool whose events completed to its free list, and
  // returns those too large to cache.
  PendingHostFrees reclaim_completed_blocks(
      BlockPool& pool,
      const std::shared_ptr<c10::GatheredContext>& context) {
    PendingHostFrees frees{*this};
    process_events(pool, context, frees);
    return frees;
  }

  PendingHostFrees cache_or_reclaim_block(
      B* block,
      BlockPool& pool,
      const std::shared_ptr<c10::GatheredContext>& context) {
    PendingHostFrees frees{*this};
    maybe_cache_block(block, pool, context, frees);
    return frees;
  }

  PendingHostFrees reclaim_default_pool_cache() {
    PendingHostFrees frees{*this};
    process_events(default_pool_, nullptr, frees);
    detach_cached_blocks(default_pool_, frees);
    return frees;
  }

  // Returns the cached blocks of released pools, and erases the pools left
  // with no blocks.
  PendingHostFrees reclaim_released_pools() {
    PendingHostFrees frees{*this};
    {
      std::unique_lock<std::shared_mutex> lg(instance_mutex_);
      for (auto it = graph_pools_freeable_.begin(); it != graph_pools_freeable_.end();) {
        if (empty_released_pool_under_lock(*it->second, frees)) {
          it = graph_pools_freeable_.erase(it);
        } else {
          ++it;
        }
      }
    }
    return frees;
  }

  PendingHostFrees release_pool_and_reclaim(c10::MempoolId_t pool_id) {
    PendingHostFrees frees{*this};
    {
      std::unique_lock<std::shared_mutex> lg(instance_mutex_);
      auto* pp = graph_pools_.at(pool_id).get();
      TORCH_INTERNAL_ASSERT(pp != nullptr);
      auto uc = --(pp->use_count);
      TORCH_INTERNAL_ASSERT(uc >= 0);
      if (uc == 0) {
        reclaim_capture_blocks_under_lock(pool_id, frees);
        if (pp->route_count == 0) {
          make_freeable_under_lock(*pp, frees);
        }
      }
    }
    return frees;
  }

  PendingHostFrees end_route_and_reclaim(c10::MempoolId_t pool_id) {
    PendingHostFrees frees{*this};
    {
      std::unique_lock<std::shared_mutex> lg(instance_mutex_);
      auto& pp = *graph_pools_.at(pool_id);
      active_routes_.fetch_sub(1, std::memory_order_relaxed);
      if (--pp.route_count == 0 && pp.use_count == 0) {
        make_freeable_under_lock(pp, frees);
      }
    }
    return frees;
  }

 public:
  inline size_t size_index(size_t size) {
    return c10::llvm::Log2_64_Ceil(size);
  }

  virtual bool pinned_use_background_threads() {
    return c10::CachingAllocator::AcceleratorAllocatorConfig::
        pinned_use_background_threads();
  }

  virtual void copy_data(void* dest [[maybe_unused]], const void* src [[maybe_unused]], std::size_t count [[maybe_unused]]) const {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for copy_data");
  }

  HostStats getStats() {
    HostStats stats;

    // To keep getStats lightweight we do *not* flush any available blocks
    // into the free_list. This may skew the stats a bit.

    // These are all the host allocations, not taking into account caching and
    // free lists.
    {
      std::lock_guard<std::mutex> g(stats_.allocations_mutex_);
      stats.allocations = stats_.allocations;
      stats.allocated_bytes = stats_.allocated_bytes;
      stats.num_host_alloc = stats.allocations.allocated;
      stats.num_host_free = stats.allocations.freed;
    }

    // Bucket stats need to be merged with the slow-path stats. We do this in
    // a best effort manner, since we can't really replay the cached events per bucket.
    for_each_bucket([&](BlockPool& pool, size_t i) {
      add_stats(stats.active_requests, pool.active_bucket_stats[i]);
      add_stats(stats.active_bytes, pool.active_bytes_bucket_stats[i]);
      stats.bucket_allocation[i] += pool.allocation_bucket_stats[i].allocated;
    });

    // Get the timing stats
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);

      stats.host_alloc_time = stats_.host_alloc_time;
      stats.host_free_time = stats_.host_free_time;
    }

    return stats;
  }

  void resetAccumulatedStats() {
    {
      std::lock_guard<std::mutex> g(stats_.allocations_mutex_);
      stats_.allocations.reset_accumulated();
      stats_.allocated_bytes.reset_accumulated();
    }
    for_each_bucket([](BlockPool& pool, size_t i) {
      pool.active_bucket_stats[i].reset_accumulated();
      pool.active_bytes_bucket_stats[i].reset_accumulated();
      pool.allocation_bucket_stats[i].reset_accumulated();
      pool.allocated_bytes_bucket_stats[i].reset_accumulated();
    });

    // Also reset timing stats
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      stats_.host_alloc_time.reset_accumulated();
      stats_.host_free_time.reset_accumulated();
    }
  }

  void resetPeakStats() {
    {
      std::lock_guard<std::mutex> g(stats_.allocations_mutex_);
      stats_.allocations.reset_peak();
      stats_.allocated_bytes.reset_peak();
    }
    for_each_bucket([](BlockPool& pool, size_t i) {
      pool.active_bucket_stats[i].reset_peak();
      pool.active_bytes_bucket_stats[i].reset_peak();
      pool.allocation_bucket_stats[i].reset_peak();
      pool.allocated_bytes_bucket_stats[i].reset_peak();
    });

    // Also reset timing stats
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      stats_.host_alloc_time.reset_peak();
      stats_.host_free_time.reset_peak();
    }
  }

 private:
  // Since pools and buckets are measured independently, we add up their peaks
  // to estimate the total peak. This is not strictly correct, but it is the
  // best approximation we can get after the fact.
  static void add_stats(Stat& accumulator, const Stat& other) {
    accumulator.allocated += other.allocated;
    accumulator.current += other.current;
    accumulator.freed += other.freed;
    accumulator.peak += other.peak;
  }

  // Calls fn(pool, i) for every bucket i of every pool, holding that bucket's
  // free list mutex.
  template <typename F>
  void for_each_bucket(const F& fn) {
    std::shared_lock<std::shared_mutex> lg(instance_mutex_);
    auto visit = [&](BlockPool& pool) {
      for (const auto i : c10::irange(pool.free_list_.size())) {
        std::lock_guard<std::mutex> g(pool.free_list_[i].mutex_);
        fn(pool, i);
      }
    };
    visit(default_pool_);
    for (auto& [_, private_pool] : graph_pools_) {
      visit(private_pool->blocks);
    }
  }

  virtual void add_allocated_block(B* block, BlockPool& pool) {
    std::lock_guard<std::mutex> g(pool.blocks_mutex_);
    pool.blocks_.insert(block);
    {
      std::lock_guard<std::mutex> sg(stats_.allocations_mutex_);
      stats_.allocations.increase(1);
      stats_.allocated_bytes.increase(block->size_);
    }
    pool.ptr_to_block_.insert({block->ptr_, block});

    // Unfortunately, we have to, on the slow path, quickly
    // lock the bucket to record the allocation. This should
    // be a rare event once the cache is warmed up.
    auto size = block->size_;
    auto index = size_index(size);
    {
      std::lock_guard<std::mutex> g(pool.free_list_[index].mutex_);
      pool.allocation_bucket_stats[index].increase(1);
      pool.allocated_bytes_bucket_stats[index].increase(size);
      pool.active_bucket_stats[index].increase(1);
      pool.active_bytes_bucket_stats[index].increase(size);
    }
  }

  virtual B* get_free_block(size_t size, BlockPool& pool) {
    auto index = size_index(size);
    std::lock_guard<std::mutex> g(pool.free_list_[index].mutex_);
    // A bucket normally holds only exact-power-of-two blocks, since allocate
    // rounds every request up to a power of two. But requests above
    // pinned_max_round_threshold skip rounding while still being cached, so a
    // single Log2_64_Ceil bucket can hold blocks of differing (unrounded)
    // sizes. Returning a block smaller than the request would overflow the
    // buffer, so scan for one that is large enough.
    auto& list = pool.free_list_[index].list_;
    for (auto it = list.rbegin(); it != list.rend(); ++it) {
      B* block = *it;
      if (block->size_ >= size) {
        list.erase(std::next(it).base());
        block->allocated_.store(true, std::memory_order_relaxed);
        pool.active_bucket_stats[index].increase(1);
        pool.active_bytes_bucket_stats[index].increase(block->size_);
        return block;
      }
    }
    return nullptr;
  }

  virtual void process_events(BlockPool& pool,
                              const std::shared_ptr<c10::GatheredContext>& context,
                              PendingHostFrees& frees) {
    process_events_for_specific_size(-1, pool, context, frees);
  }

  // If size is -1, process all events from backwards until the last unready
  // event. Otherwise, process events for a specific size and on first ready block
  // is found, add it to the free list and return.
  virtual void process_events_for_specific_size(int64_t size, BlockPool& pool,
                                                const std::shared_ptr<c10::GatheredContext>& context,
                                                PendingHostFrees& frees) {
    size_t event_count = 0;
    size_t max_events = 0;
    {
      std::lock_guard<std::mutex> g(pool.events_mutex_);
      max_events = pool.events_.size();
    }

    while (true) {
      // Avoid calling cudaEventDestroy while holding a mutex, so move
      // intermediate events out of the lock into this object.
      // process the last event
      std::optional<std::pair<E, B*>> processed;
      {
        std::lock_guard<std::mutex> g(pool.events_mutex_);
        if (!pool.events_.empty()) {
          processed = std::move(pool.events_.back());
          pool.events_.pop_back();
        }
      }

      if (!processed) {
        return;
      }

      if (size != -1) {
        if (event_count++ > max_events) {
          {
            std::lock_guard<std::mutex> g(pool.events_mutex_);
            pool.events_.push_front(std::move(*processed));
          }
          return;
        }
        if (size != (int64_t)processed->second->size_) {
          // if we are processing a specific size, and the size of the block
          // doesn't match, we can't use it.
          {
            std::lock_guard<std::mutex> g(pool.events_mutex_);
            pool.events_.push_front(std::move(*processed));
          }
          continue;
        }
      }

      // otherwise, query the event
      {
        // now, see if we can handle this element
        auto& event = processed->first;
        if (!query_event(event)) {
          // push the event onto the back if it's not ready.
          {
            std::lock_guard<std::mutex> g(pool.events_mutex_);
            if (size == -1) {
              pool.events_.push_back(std::move(*processed));
              return;
            } else {
              pool.events_.push_front(std::move(*processed));
              continue;
            }
          }
        }
      }

      // Process the events.
      TORCH_INTERNAL_ASSERT(processed);
      auto* block = processed->second;
      bool available = false;
      {
        std::lock_guard<std::mutex> g(block->mutex_);
        TORCH_INTERNAL_ASSERT(!block->allocated_.load(std::memory_order_relaxed));
        block->event_count_--;
        if (block->event_count_ == 0) {
          available = true;
        }
      }

      if (available) {
        maybe_cache_block(block, pool, context, frees);
        if (size != -1) {
          return;
        }
      }
    }
  }

  TaskThreadPool* getBackgroundThreadPool() {
    static TaskThreadPool* pool = new TaskThreadPool(1);
    return pool;
  }

  // Puts block on the pool's free list or, if it is too large to cache,
  // detaches it into frees.
  void maybe_cache_block(B* block, BlockPool& pool,
                         const std::shared_ptr<c10::GatheredContext>& context,
                         PendingHostFrees& frees) {
    if (record_history_.load(std::memory_order_relaxed)) [[unlikely]] {
      // Unlike other record_trace call sites (where the block is exclusively
      // owned by the calling thread, e.g., just allocated or being freed by
      // sole owner), here the block is transitioning from event-pending to
      // free and can be concurrently read (e.g., by getSegments).  The
      // fine-grained per-block locking in the host allocator (vs. a single
      // allocator lock in CUDACachingAllocator) means we must hold the
      // block mutex to safely read/reset context_when_allocated_.
      std::lock_guard<std::mutex> g(block->mutex_);
      record_trace(
          TraceEntry::FREE_COMPLETED,
          reinterpret_cast<size_t>(block->ptr_),
          block->requested_size_.load(std::memory_order_relaxed),
          nullptr,
          block->owning_pool_,
          context ? context : block->context_when_allocated_);
      block->context_when_allocated_.reset();
    }

    auto size = block->size_;
    auto index = size_index(size);

    if (size > pinned_max_cached_size()) {
      // empty_cache() erases a pool once blocks_ is empty, so blocks_mutex_
      // must be released last.
      std::lock_guard<std::mutex> gb(pool.blocks_mutex_);
      std::lock_guard<std::mutex> gf(pool.free_list_[index].mutex_);
      // Add first, so that the block stays in the pool if that throws.
      frees.add(block);
      detach_block(block, pool, /*is_active=*/true);
    } else {
      std::lock_guard<std::mutex> g(pool.free_list_[index].mutex_);
      pool.free_list_[index].list_.push_back(block);
      pool.active_bucket_stats[index].decrease(1);
      pool.active_bytes_bucket_stats[index].decrease(size);
    }
  }

  // Remove a block from the pool and update stats, after which no other thread
  // can reach it. Caller must hold both pool.blocks_mutex_ and
  // pool.free_list_[index].mutex_, and have added the block to a
  // PendingHostFrees.
  // When is_active is true, also decrements active stats (for blocks going
  // directly from in-use to freed without being cached first).
  void detach_block(B* block, BlockPool& pool, bool is_active) {
    auto size = block->size_;
    auto index = size_index(size);

    pool.blocks_.erase(block);
    pool.ptr_to_block_.erase(block->ptr_);

    {
      std::lock_guard<std::mutex> g(stats_.allocations_mutex_);
      stats_.allocations.decrease(1);
      stats_.allocated_bytes.decrease(size);
    }
    pool.allocation_bucket_stats[index].decrease(1);
    pool.allocated_bytes_bucket_stats[index].decrease(size);
    if (is_active) {
      pool.active_bucket_stats[index].decrease(1);
      pool.active_bytes_bucket_stats[index].decrease(size);
    }
  }

  // Moves the cached blocks of pool into frees, see detach_block().
  void detach_cached_blocks(BlockPool& pool, PendingHostFrees& frees) {
    for (size_t i = 0; i < pool.free_list_.size(); ++i) {
      std::scoped_lock lock(pool.free_list_[i].mutex_, pool.blocks_mutex_);
      auto& list = pool.free_list_[i].list_;
      // Add first, so that the blocks stay in the pool if that throws.
      frees.add(list);
      for (auto* block : list) {
        detach_block(block, pool, /*is_active=*/false);
      }
      list.clear();
    }
  }

  // Moves the cache of a released private pool into frees. Once the pool
  // has no blocks left, erases it from graph_pools_ and returns true; the
  // caller then removes it from graph_pools_freeable_. instance_mutex_ must be
  // held exclusively.
  bool empty_released_pool_under_lock(PrivatePool& pp, PendingHostFrees& frees) {
    process_events(pp.blocks, nullptr, frees);
    detach_cached_blocks(pp.blocks, frees);
    // blocks_ is guarded by blocks_mutex_, not instance_mutex_: a
    // concurrent free() can be detaching this pool's last block
    // (maybe_cache_block above pinned_max_cached_size). It releases
    // blocks_mutex_ last, so seeing blocks_ empty means it is done with
    // the pool.
    bool no_blocks = [&] {
      std::lock_guard<std::mutex> g(pp.blocks.blocks_mutex_);
      return pp.blocks.blocks_.empty();
    }();
    if (!no_blocks) {
      return false;
    }
    // Move the pool's bucket stats to default_pool_, so that erasing it
    // leaves the totals reported by getStats() unchanged.
    auto& pool = pp.blocks;
    auto& dst = default_pool_;
    for (const auto i : c10::irange(pool.free_list_.size())) {
      std::scoped_lock lock(pool.free_list_[i].mutex_, dst.free_list_[i].mutex_);
      add_stats(dst.active_bucket_stats[i], pool.active_bucket_stats[i]);
      add_stats(dst.active_bytes_bucket_stats[i], pool.active_bytes_bucket_stats[i]);
      add_stats(dst.allocation_bucket_stats[i], pool.allocation_bucket_stats[i]);
      add_stats(dst.allocated_bytes_bucket_stats[i], pool.allocated_bytes_bucket_stats[i]);
    }
    frees.release_after_frees(std::move(pool.allocator_));
    auto id = pp.id; // erasing destroys pp
    auto erase_count = graph_pools_.erase(id);
    TORCH_INTERNAL_ASSERT(erase_count == 1);
    return true;
  }

  // Called under the exclusive instance_mutex_ once pp has no owner and no
  // thread route left. A graph pool waits for empty_cache(). A host mem pool
  // has its cache moved into frees at once, even during a capture, since
  // free_block runs in relaxed capture mode.
  void make_freeable_under_lock(PrivatePool& pp, PendingHostFrees& frees) {
    auto id = pp.id;
    bool inserted = graph_pools_freeable_.insert({id, &pp}).second;
    TORCH_INTERNAL_ASSERT(inserted);
    if (pp.is_host_mem_pool && empty_released_pool_under_lock(pp, frees)) {
      graph_pools_freeable_.erase(id);
    }
  }

  virtual size_t pinned_max_round_threshold() const {
    return c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_max_round_threshold();
  }

  virtual size_t pinned_max_cached_size() const {
    return c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_max_cached_size();
  }

 public:
  void begin_allocate_to_pool(
      c10::MempoolId_t pool_id,
      std::function<bool(c10::Stream)> filter) {
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    auto it = graph_pools_.find(pool_id);
    TORCH_CHECK(
        it == graph_pools_.end() || !it->second->is_host_mem_pool,
        "Pool (", pool_id.first, ", ", pool_id.second,
        ") belongs to a HostMemPool and cannot be used as a graph capture pool");
    create_or_incref_pool_under_lock(pool_id);
    for (auto it2 = captures_underway_.begin(); it2 != captures_underway_.end();
         ++it2) {
      TORCH_CHECK(
          it2->first != pool_id,
          "beginAllocateToPool: already recording to mempool_id");
    }
    captures_underway_.emplace_back(
        pool_id, std::move(filter),
        next_scope_seq_.fetch_add(1, std::memory_order_relaxed));
    captures_underway_empty_.store(false, std::memory_order_relaxed);
    active_routes_.fetch_add(1, std::memory_order_relaxed);
  }

  void end_allocate_to_pool(c10::MempoolId_t pool_id) {
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    for (auto it = captures_underway_.begin(); it != captures_underway_.end();
         ++it) {
      if (it->first == pool_id) {
        captures_underway_.erase(it);
        captures_underway_empty_.store(captures_underway_.empty(), std::memory_order_relaxed);
        active_routes_.fetch_sub(1, std::memory_order_relaxed);
        return;
      }
    }
    TORCH_CHECK(false, "endAllocatePool: not currently recording to mempool_id");
  }

  void create_or_incref_pool_under_lock(c10::MempoolId_t pool_id) {
    auto it = graph_pools_.find(pool_id);
    if (it == graph_pools_.end()) {
      graph_pools_.emplace(pool_id, std::make_unique<PrivatePool>(pool_id));
    } else {
      TORCH_INTERNAL_ASSERT(it->second->use_count > 0);
      it->second->use_count++;
    }
  }

  void release_pool(c10::MempoolId_t pool_id) {
    release_pool_and_reclaim(pool_id).free();
  }

  // Takes a reference on a host mem pool for a graph that routes to it during
  // capture, as the device allocator does for use_mem_pool. False if pool_id
  // is not a host mem pool, or was already released.
  bool retain_pool(c10::MempoolId_t pool_id) {
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    auto it = graph_pools_.find(pool_id);
    if (it == graph_pools_.end() || !it->second->is_host_mem_pool ||
        it->second->use_count == 0) {
      return false;
    }
    it->second->use_count++;
    return true;
  }

  void create_pool(
      c10::MempoolId_t pool_id,
      std::shared_ptr<HostMemPoolAllocator> allocator = nullptr) {
    TORCH_CHECK(
        pool_id != c10::MempoolId_t({0, 0}),
        "create_pool: (0, 0) is the default pool");
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    auto pp = std::make_unique<PrivatePool>(pool_id);
    pp->is_host_mem_pool = true;
    pp->blocks.allocator_ = std::move(allocator);
    bool inserted = graph_pools_.emplace(pool_id, std::move(pp)).second;
    TORCH_CHECK(
        inserted, "create_pool: pool (", pool_id.first, ", ", pool_id.second,
        ") already exists");
  }

  void begin_allocate_current_thread_to_pool(c10::MempoolId_t pool_id) {
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    auto it = graph_pools_.find(pool_id);
    TORCH_CHECK(
        it != graph_pools_.end() && it->second->is_host_mem_pool &&
            it->second->use_count > 0,
        "Pool (", pool_id.first, ", ", pool_id.second,
        ") is not a live HostMemPool");
    auto& pp = *it->second;
    if (!thread_routes_) {
      // Registers the cleanup at thread exit. A block-scope thread_local is
      // registered when control first passes through it. A discarded-value
      // use of a namespace- or class-scope one is not enough on Windows:
      // MSVC and clang-cl drop it at /O2 and the destructor never runs.
      static thread_local ThreadRoutesCleanup thread_routes_cleanup;
      (void)thread_routes_cleanup;
      thread_routes_ = new std::vector<ThreadRoute>();
    }
    thread_routes_->push_back(
        {this, pool_id, &pp.blocks,
         next_scope_seq_.fetch_add(1, std::memory_order_relaxed)});
    ++pp.route_count;
    active_routes_.fetch_add(1, std::memory_order_relaxed);
  }

  void end_allocate_current_thread_to_pool(c10::MempoolId_t pool_id) {
    auto* r = innermost_route();
    TORCH_CHECK(
        r != nullptr && r->id == pool_id,
        "Pool (", pool_id.first, ", ", pool_id.second,
        ") is not the innermost HostMemPool the current thread is routed to: "
        "routes must end in the reverse order of their begin, on the thread "
        "that began them");
    thread_routes_->erase(thread_routes_->begin() + (r - thread_routes_->data()));
    end_route_and_reclaim(pool_id).free();
  }

  int get_pool_use_count(c10::MempoolId_t pool_id) {
    std::shared_lock<std::shared_mutex> lg(instance_mutex_);
    auto it = graph_pools_.find(pool_id);
    return it == graph_pools_.end()
        ? 0
        : it->second->use_count + it->second->route_count;
  }

  bool is_host_mem_pool(c10::MempoolId_t pool_id) {
    std::shared_lock<std::shared_mutex> lg(instance_mutex_);
    auto it = graph_pools_.find(pool_id);
    return it != graph_pools_.end() && it->second->is_host_mem_pool;
  }

 private:
  // The newest scope that matches wins, as in the device allocator: a capture
  // begun inside a thread route takes the capturing stream, and a route begun
  // inside a capture takes it back. Returns (pool id, pool, is a host mem pool,
  // id of the capture that matches the current stream or (0, 0)).
  std::tuple<c10::MempoolId_t, BlockPool&, bool, c10::MempoolId_t>
  get_allocation_pool_for_current_stream() {
    constexpr c10::MempoolId_t kNone{0, 0};
    if (active_routes_.load(std::memory_order_relaxed) == 0) [[likely]] {
      return {kNone, default_pool_, false, kNone};
    }
    ThreadRoute* r = innermost_route();
    if (!captures_underway_empty_.load(std::memory_order_relaxed)) {
      std::shared_lock<std::shared_mutex> lg(instance_mutex_);
      S stream = get_current_stream();
      for (auto it = captures_underway_.rbegin(); it != captures_underway_.rend(); ++it) {
        if (!it->second(stream)) {
          continue;
        }
        auto id = it->first;
        if (r != nullptr && r->seq > it->seq) {
          return {r->id, *r->pool, true, id};
        }
        auto pit = graph_pools_.find(id);
        TORCH_INTERNAL_ASSERT(pit != graph_pools_.end());
        if (!stream_is_capturing(stream)) [[unlikely]] {
          TORCH_WARN_ONCE("CachingHostAllocator is allocating to private pool (",
                          id.first, ",", id.second,
                          ") but the current stream is not capturing.");
        }
        return {id, pit->second->blocks, false, id};
      }
    }
    if (r != nullptr) {
      return {r->id, *r->pool, true, kNone};
    }
    return {kNone, default_pool_, false, kNone};
  }

  // Called when graph_id's pool loses its last reference (see
  // HostPrivatePool::use_count). Makes the blocks that captures into it kept
  // out of reuse available again; blocks still in use follow the normal free
  // path from now on. instance_mutex_ must be held.
  void reclaim_capture_blocks_under_lock(c10::MempoolId_t graph_id, PendingHostFrees& frees) {
    std::vector<std::pair<B*, BlockPool*>> ready;
    {
      auto scan = [&](BlockPool& pool) {
        std::lock_guard<std::mutex> gb(pool.blocks_mutex_);
        for (auto* block : pool.blocks_) {
          std::lock_guard<std::mutex> g(block->mutex_);
          if (block->capture_owner_ != graph_id) {
            continue;
          }
          block->capture_owner_ = {0, 0};
          block->was_allocated_during_stream_capture_ = false;
          if (!block->allocated_.load(std::memory_order_relaxed) &&
              block->event_count_ > 0) {
            block->event_count_ = 0;
            ready.emplace_back(block, &pool);
          }
        }
      };
      scan(default_pool_);
      for (auto& [_, pp] : graph_pools_) {
        scan(pp->blocks);
      }
    }
    for (auto& [block, pool] : ready) {
      maybe_cache_block(block, *pool, nullptr, frees);
    }
  }

  // The calling thread's innermost route to this allocator, or null.
  ThreadRoute* innermost_route() {
    if (thread_routes_) {
      for (auto r = thread_routes_->rbegin(); r != thread_routes_->rend(); ++r) {
        if (r->owner == this) {
          return &*r;
        }
      }
    }
    return nullptr;
  }

  // Ends a route that an exiting thread left open. Unlike
  // end_allocate_current_thread_to_pool() it frees nothing, so no device call
  // runs at thread exit: a pool it leaves with no owner and no route is freed
  // by the next empty_cache().
  void end_abandoned_route(c10::MempoolId_t pool_id) {
    std::unique_lock<std::shared_mutex> lg(instance_mutex_);
    auto& pp = *graph_pools_.at(pool_id);
    active_routes_.fetch_sub(1, std::memory_order_relaxed);
    if (--pp.route_count == 0 && pp.use_count == 0) {
      graph_pools_freeable_.insert({pool_id, &pp});
    }
  }

  // Takes no lock, so that free() does not wait while empty_cache() holds
  // instance_mutex_ (see HostBlock::owning_block_pool_).
  BlockPool& pool_from_block(B* block) {
    return *static_cast<BlockPool*>(block->owning_block_pool_);
  }

  B* get_block_from_ptr(void *ptr) {
    std::shared_lock<std::shared_mutex> lk(instance_mutex_);
    {
      std::lock_guard<std::mutex> lk(default_pool_.blocks_mutex_);
      if (default_pool_.ptr_to_block_.count(ptr)) {
        return default_pool_.ptr_to_block_.at(ptr);
      }
    }
    if (graph_pools_.empty()) [[likely]] {
      return nullptr;
    } else {
      for (auto &&[_, private_pool]: graph_pools_) {
        BlockPool& pool = private_pool->blocks;
        std::lock_guard<std::mutex> lk(pool.blocks_mutex_);
        if (pool.ptr_to_block_.count(ptr)) {
          return pool.ptr_to_block_.at(ptr);
        }
      }
      return nullptr;
    }
  }

  bool block_exists(void *block_) {
    B *block = reinterpret_cast<B*>(block_);
    std::shared_lock<std::shared_mutex> lk(instance_mutex_);
    {
      std::lock_guard<std::mutex> lk(default_pool_.blocks_mutex_);
      if (default_pool_.blocks_.count(block)) {
        return true;
      }
    }
    if (graph_pools_.empty()) [[likely]] {
      return false;
    } else {
      for (auto &&[_, private_pool]: graph_pools_) {
        BlockPool& pool = private_pool->blocks;
        std::lock_guard<std::mutex> lk(pool.blocks_mutex_);
        if (pool.blocks_.count(block)) {
          return true;
        }
      }
      return false;
    }
  }

protected:
  // We want to keep the non stream capture case as fast as possible,
  // since memory allocation is often in the critical path in non
  // stream capture code. This function will skip the overhead of
  // locking on instance_mutex_, two virtual function calls, and a
  // call into the CUDA API in order to prevent overheads whenever
  // possible.
  bool current_stream_is_capturing_fast_path() const {
    // Stream capture can allocate only to private pools. If there
    // are no private pools for which capture is currently underway,
    // then by modus tollens the current stream is not capturing.
    if (captures_underway_empty_.load(std::memory_order_relaxed)) [[likely]] {
      return false;
    }
    return stream_is_capturing(get_current_stream());
  }

  // Whether a capture routes to a private pool (begin_allocate_to_pool) on
  // any thread.
  bool any_capture_underway() const {
    return !captures_underway_empty_.load(std::memory_order_relaxed);
  }

private:
  /* These following functions are runtime-related. */

  // Allocate page-locked memory on the host.
  virtual void allocate_host_memory(size_t size, void** ptr) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "Not implemented for allocate_host_memory");
  }

  // Allocates the memory of a new block of a host mem pool, for a thread routed
  // to it. A backend that carves blocks out of memory shared by all pools
  // (CUDA's pinned reserve segment) must allocate afresh here, so that the
  // memory comes from the calling thread.
  virtual void allocate_host_mem_pool_memory(size_t size, void** ptr) {
    allocate_host_memory(size, ptr);
  }

  // Allocates the memory of a new block of a pool that has its own allocator
  // (create_pool). free_block must free such a block through
  // block->allocator_.
  virtual void allocate_host_memory_with_allocator(
      HostMemPoolAllocator& allocator, size_t size, void** ptr) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "Not implemented for allocate_host_memory_with_allocator");
  }

  // Free block and release the pointer contained in block.
  virtual void free_block(B* block) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for free_block");
  }

  // Record an event on stream and store event into events.
  virtual void record_stream(std::optional<std::vector<E>>& events, S stream) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for record_stream");
  }

  // Query event if it is completed.
  virtual bool query_event(E& event) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for query_event");
  }

  virtual S get_current_stream() const {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for get_current_stream");
  }

  virtual bool stream_is_capturing(S s) const {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for stream_is_capturing");
  }

  std::shared_ptr<c10::GatheredContext> maybeGatherContext(
      RecordContext level) {
    if (record_context_.load(std::memory_order_acquire) < level) {
      return nullptr;
    }
    return context_recorder_.load(std::memory_order_relaxed)();
  }

  void record_trace(
      TraceEntry::Action action,
      size_t addr,
      size_t size,
      void* stream_ptr,
      c10::MempoolId_t mempool_id,
      std::shared_ptr<c10::GatheredContext> context) {
    if (!record_history_.load(std::memory_order_relaxed)) [[likely]] {
      return;
    }
    TraceEntry te(
        action,
        /*device=*/-1,
        addr,
        size,
        stream_ptr,
        mempool_id,
        c10::getApproximateTime(),
        record_context_.load(std::memory_order_relaxed) >= RecordContext::ALLOC
            ? std::move(context)
            : nullptr);
    trace_buffer_.insertEntries(te);
  }

 public:
  void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t max_entries,
      RecordContext when,
      bool clearHistory) {
    std::lock_guard<std::mutex> g(profiling_mutex_);
    if (enabled) {
      context_recorder_.store(context_recorder, std::memory_order_relaxed);
      record_context_.store(when, std::memory_order_release);
      record_history_.store(true, std::memory_order_release);
      trace_buffer_.setMaxEntries(max_entries);
    } else {
      record_history_.store(false, std::memory_order_release);
      record_context_.store(RecordContext::NEVER, std::memory_order_release);
    }
    if (clearHistory) {
      trace_buffer_.clear();
    }
  }

  bool isHistoryEnabled() const {
    return record_history_.load(std::memory_order_relaxed);
  }

  std::vector<TraceEntry> getTraces() {
    auto tsc_to_ns = clock_converter_.makeConverter();
    auto tsc_to_us = [=](c10::approx_time_t t_approx) {
      return tsc_to_ns(t_approx) / 1000;
    };
    std::vector<TraceEntry> result;
    trace_buffer_.getEntries(result);
    for (auto& te : result) {
      te.time_.t_ = tsc_to_us(te.time_.approx_t_);
    }
    return result;
  }

  std::vector<HostSegmentInfo> getSegments() {
    std::vector<HostSegmentInfo> result;
    auto collect_from_pool = [&](BlockPool& pool) {
      std::lock_guard<std::mutex> g(pool.blocks_mutex_);
      for (auto* block : pool.blocks_) {
        HostSegmentInfo seg;
        seg.address = reinterpret_cast<size_t>(block->ptr_);
        seg.size = block->size_;
        seg.requested_size =
            block->requested_size_.load(std::memory_order_relaxed);
        seg.owner_private_pool_id = block->owning_pool_;
        {
          std::lock_guard<std::mutex> gb(block->mutex_);
          seg.allocated = block->allocated_.load(std::memory_order_relaxed);
          seg.active = seg.allocated || (block->event_count_ > 0);
          seg.context_when_allocated = block->context_when_allocated_;
        }
        result.push_back(std::move(seg));
      }
    };
    collect_from_pool(default_pool_);
    {
      std::shared_lock<std::shared_mutex> lg(instance_mutex_);
      for (auto& [_, private_pool] : graph_pools_) {
        collect_from_pool(private_pool->blocks);
      }
    }
    {
      std::lock_guard<std::mutex> g(external_registrations_mutex_);
      for (const auto& [ptr, reg] : external_registrations_) {
        HostSegmentInfo seg;
        seg.address = reinterpret_cast<size_t>(ptr);
        seg.size = reg.size;
        seg.requested_size = reg.size;
        seg.allocated = true;
        seg.active = true;
        seg.owner_private_pool_id = c10::MempoolId_t{0, 0};
        seg.context_when_allocated = reg.context_when_allocated;
        result.push_back(std::move(seg));
      }
    }
    return result;
  }

  // Record memory trace entries for memory pinned outside of the host
  // caching allocator (e.g. via direct cudaHostRegister/cudaHostUnregister
  // bindings). The pointer/size are recorded as a single-block segment in
  // the host trace; these registrations do not appear in getSegments().
  void recordExternalRegister(void* ptr, size_t size) {
    if (!record_history_.load(std::memory_order_relaxed)) {
      return;
    }
    auto context = maybeGatherContext(RecordContext::STATE);
    {
      std::lock_guard<std::mutex> g(external_registrations_mutex_);
      external_registrations_[ptr] = ExternalRegistration{size, context};
    }
    record_trace(
        TraceEntry::SEGMENT_ALLOC,
        reinterpret_cast<size_t>(ptr),
        size,
        nullptr,
        c10::MempoolId_t{0, 0},
        nullptr);
    record_trace(
        TraceEntry::ALLOC,
        reinterpret_cast<size_t>(ptr),
        size,
        nullptr,
        c10::MempoolId_t{0, 0},
        std::move(context));
  }

  void recordExternalUnregister(void* ptr) {
    size_t size = 0;
    std::shared_ptr<c10::GatheredContext> alloc_context;
    {
      std::lock_guard<std::mutex> g(external_registrations_mutex_);
      auto it = external_registrations_.find(ptr);
      if (it == external_registrations_.end()) {
        return;
      }
      size = it->second.size;
      alloc_context = std::move(it->second.context_when_allocated);
      external_registrations_.erase(it);
    }
    auto free_context = maybeGatherContext(RecordContext::ALL);
    record_trace(
        TraceEntry::FREE_REQUESTED,
        reinterpret_cast<size_t>(ptr),
        size,
        nullptr,
        c10::MempoolId_t{0, 0},
        std::move(free_context));
    record_trace(
        TraceEntry::FREE_COMPLETED,
        reinterpret_cast<size_t>(ptr),
        size,
        nullptr,
        c10::MempoolId_t{0, 0},
        std::move(alloc_context));
    record_trace(
        TraceEntry::SEGMENT_FREE,
        reinterpret_cast<size_t>(ptr),
        size,
        nullptr,
        c10::MempoolId_t{0, 0},
        nullptr);
  }

 private:
  struct ExternalRegistration {
    size_t size;
    std::shared_ptr<c10::GatheredContext> context_when_allocated;
  };

  // instance variables

  // instance_mutex_ protects graphs_pools_, graph_pools_freeable_,
  // and captures_underway_, as well as the use_count and route_count fields
  // of PrivatePools in graph_pools_ and graph_pools_freeable_.  We use a
  // shared mutex because we want to allow for multiple private pools
  // to be allocated to concurrently.  Does not protect default_pool_,
  // which has its own mutex.
  alignas(hardware_destructive_interference_size) mutable std::shared_mutex instance_mutex_;

  // We manually maintain the invariant that captures_underway_empty_
  // == captures_underway_.empty() outside of zones guarded by
  // instance_mutex_. This trick allows for us to check whether any
  // captures are currently underway without ever taking a lock on
  // instance_mutex_ (which guards captures_underway_), which is much
  // more expensive than a relaxed memory load on this atomic. Read
  // more here:
  // https://github.com/pytorch/pytorch/pull/167507#discussion_r2586418965
  // It is important to use only "relaxed" loads and stores.
  std::atomic<bool> captures_underway_empty_{true};

  // captures_underway_.size() plus the open thread routes of all threads.
  // Modified under instance_mutex_ and read relaxed, so an allocation pays one
  // load when there is no route anywhere. A thread always sees its own routes:
  // its increment stays in every later value until its own decrement.
  std::atomic<size_t> active_routes_{0};

  // Routes of this thread from begin_allocate_current_thread_to_pool,
  // innermost last, or null before the first one. route_count keeps `pool`
  // alive while its route is open. All instances of this class share them
  // (e.g. in tests), so each route names its allocator, which must outlive
  // the thread's routes. Unlike a thread_local vector, the pointer stays
  // valid in the destructors of other thread_locals, which run after
  // ThreadRoutesCleanup and may allocate.
  static inline thread_local std::vector<ThreadRoute>* thread_routes_ = nullptr;

  // Ends the routes that a thread leaves open when it exits, so that their
  // pools are not kept alive for good. begin_allocate_current_thread_to_pool
  // constructs it on a thread's first route. Routes begun after it ran, from
  // the destructor of another thread_local, are not ended.
  struct ThreadRoutesCleanup {
    ~ThreadRoutesCleanup() {
      auto* routes = thread_routes_;
      if (routes == nullptr) {
        return;
      }
      thread_routes_ = nullptr;
      for (auto r = routes->rbegin(); r != routes->rend(); ++r) {
        r->owner->end_abandoned_route(r->id);
      }
      delete routes;
    }
  };

  // Private pools for captures and host mem pools
  ska::flat_hash_map<c10::MempoolId_t, std::unique_ptr<PrivatePool>, c10::MempoolIdHash>
      graph_pools_;

  ska::flat_hash_map<c10::MempoolId_t, PrivatePool*, c10::MempoolIdHash>
      graph_pools_freeable_;

  // Track active capture contexts requesting allocations to specific pools
  std::vector<
      CaptureScope> captures_underway_;

  // Entry order of capture scopes and thread routes (see CaptureScope::seq).
  std::atomic<uint64_t> next_scope_seq_{1};

  // corresponds to c10::MempoolId_t{0,0}
  BlockPool default_pool_;

  // Blocks added to a PendingHostFrees, and blocks whose free was attempted,
  // so that a failed allocation can wait for the frees in flight. Frees
  // through a pool's own allocator are not counted
  // (PendingHostFrees::retry_waits_for).
  std::atomic<size_t> frees_started_{0};
  std::atomic<size_t> frees_finished_{0};
  std::mutex frees_mutex_;
  std::condition_variable frees_finished_cv_;

  // Indicates whether the event-processing thread pool is active.
  // Set to false in the destructor to signal background threads to stop.
  std::atomic<bool> active_{false};

  // Memory profiling state -- see lock ordering comment above.
  std::mutex profiling_mutex_;
  std::atomic<bool> record_history_{false};
  std::atomic<CreateContextFn> context_recorder_{nullptr};
  std::atomic<RecordContext> record_context_{RecordContext::NEVER};
  c10::RingBuffer<TraceEntry> trace_buffer_;
  c10::ApproximateClockToUnixTimeConverter clock_converter_;

  // Tracks pointer + size for memory pinned outside the caching allocator
  // (e.g. via direct cudaHostRegister bindings). Only populated when
  // recording is active so that this map cannot grow without bound.
  std::mutex external_registrations_mutex_;
  ska::flat_hash_map<void*, ExternalRegistration> external_registrations_;

protected:
  alignas(hardware_destructive_interference_size) HostStatsStaged stats_;
};

struct TORCH_API HostAllocator : public at::Allocator {
  // Associates the pinned memory allocation with a stream to track
  // dependencies. This ensures the memory won't be reused until the stream's
  // operations complete
  virtual bool record_event(void* ptr, void* ctx, c10::Stream stream) = 0;

  // Frees all cached pinned memory and returns it to the system, clearing the
  // allocator's internal cache. If another call runs concurrently, this one can
  // return before the blocks that the other took out of the cache are freed.
  virtual void empty_cache() = 0;

  // Returns comprehensive statistics about the allocator's memory usage,
  // allocation patterns, and timing metrics
  virtual HostStats get_stats() = 0;

  // Resets the cumulative allocation statistics
  virtual void reset_accumulated_stats() = 0;

  // Resets the peak memory usage metrics
  virtual void reset_peak_stats() = 0;

  virtual void begin_allocate_to_pool(
      c10::MempoolId_t /*pool_id*/,
      std::function<bool(c10::Stream)> /*filter*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for begin_allocate_to_pool");
  }

  virtual void end_allocate_to_pool(c10::MempoolId_t /*pool_id*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for end_allocate_to_pool");
  }

  virtual void release_pool(c10::MempoolId_t /*pool_id*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for release_pool");
  }

  // Creates a host mem pool holding one reference, which release_pool drops.
  // Take pool_id from the backend's graph pool id counter (for CUDA,
  // at::cuda::MemPool::graph_pool_handle), so it does not collide with an
  // existing pool. It cannot be a capture's pool (begin_allocate_to_pool),
  // but graphs that route to it during capture hold it (retain_pool). Once no
  // reference and no thread route is left, the call that dropped the last one
  // (release_pool or end_allocate_current_thread_to_pool) frees its cached
  // blocks, with no allocator lock held. Blocks still in use or waiting for
  // events are freed by a later empty_cache().
  // If allocator is set, the memory of the pool's blocks comes from it, and
  // goes back to it, instead of the backend's default. For CUDA, it must
  // return pinned host memory.
  virtual void create_pool(
      c10::MempoolId_t /*pool_id*/,
      std::shared_ptr<HostMemPoolAllocator> /*allocator*/ = nullptr) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for create_pool");
  }

  // Routes the calling thread's allocations to a host mem pool until the
  // matching end call on the same thread. Several threads may route to one
  // pool, and routes nest: the innermost wins, and they must end in reverse
  // order. Against a capture's routing (begin_allocate_to_pool) the newest
  // wins: a capture begun inside the route takes its streams, and a route
  // begun inside a capture takes them back. Routes that a thread leaves open
  // when it exits are ended then.
  virtual void begin_allocate_current_thread_to_pool(
      c10::MempoolId_t /*pool_id*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "Not implemented for begin_allocate_current_thread_to_pool");
  }

  virtual void end_allocate_current_thread_to_pool(
      c10::MempoolId_t /*pool_id*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false, "Not implemented for end_allocate_current_thread_to_pool");
  }

  // References from owners plus open thread routes, or 0 if pool_id is not a
  // live pool.
  virtual int get_pool_use_count(c10::MempoolId_t /*pool_id*/) {
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Not implemented for get_pool_use_count");
  }

  // A graph that routes to the host mem pool pool_id during capture takes a
  // reference on it. Returns false if pool_id is not a live host mem pool.
  virtual bool retain_pool(c10::MempoolId_t /*pool_id*/) {
    return false;
  }

  // Whether pool_id names a pool made by create_pool.
  virtual bool is_host_mem_pool(c10::MempoolId_t /*pool_id*/) {
    return false;
  }

  virtual void record_history(
      bool /*enabled*/,
      c10::CachingDeviceAllocator::CreateContextFn /*context_recorder*/,
      size_t /*max_entries*/,
      c10::CachingDeviceAllocator::RecordContext /*when*/,
      bool /*clearHistory*/) {}

  virtual bool is_history_enabled() const {
    return false;
  }

  virtual std::vector<HostSegmentInfo> get_segments() {
    return {};
  }

  virtual std::vector<c10::CachingDeviceAllocator::TraceEntry> get_traces() {
    return {};
  }

  // Records a memory trace event for memory pinned outside of the caching
  // allocator (e.g. via direct cudaHostRegister). Default no-op for
  // allocators that do not implement memory tracing.
  virtual void record_external_register(void* /*ptr*/, size_t /*size*/) {}
  virtual void record_external_unregister(void* /*ptr*/) {}
};

template <typename T, c10::DeleterFnPtr deleteFunc>
struct CachingHostAllocatorInterface : public HostAllocator {
  CachingHostAllocatorInterface() : impl_(std::make_unique<T>()) {}

  at::DataPtr allocate(size_t size) override {
    auto ptr_and_ctx = impl_->allocate(size);
    return {
        ptr_and_ctx.first,
        ptr_and_ctx.second,
        deleteFunc, // Use the template parameter deleter function
        at::DeviceType::CPU};
  }

  void free(void* ctx) {
    impl_->free(ctx);
  }

  bool record_event(void* ptr, void* ctx, c10::Stream stream) override {
    return impl_->record_event(ptr, ctx, stream);
  }

  void empty_cache() override {
    impl_->empty_cache();
  }

  void copy_data(void* dest, const void* src, std::size_t count)
      const override {
    impl_->copy_data(dest, src, count);
  }

  HostStats get_stats() override {
    return impl_->getStats();
  }

  void reset_accumulated_stats() override {
    impl_->resetAccumulatedStats();
  }

  void reset_peak_stats() override {
    impl_->resetPeakStats();
  }

  void begin_allocate_to_pool(
      c10::MempoolId_t pool_id,
      std::function<bool(c10::Stream)> filter) override {
    impl_->begin_allocate_to_pool(pool_id, std::move(filter));
  }

  void end_allocate_to_pool(c10::MempoolId_t pool_id) override {
    impl_->end_allocate_to_pool(pool_id);
  }

  void release_pool(c10::MempoolId_t pool_id) override {
    impl_->release_pool(pool_id);
  }

  void create_pool(
      c10::MempoolId_t pool_id,
      std::shared_ptr<HostMemPoolAllocator> allocator = nullptr) override {
    impl_->create_pool(pool_id, std::move(allocator));
  }

  void begin_allocate_current_thread_to_pool(c10::MempoolId_t pool_id) override {
    impl_->begin_allocate_current_thread_to_pool(pool_id);
  }

  void end_allocate_current_thread_to_pool(c10::MempoolId_t pool_id) override {
    impl_->end_allocate_current_thread_to_pool(pool_id);
  }

  int get_pool_use_count(c10::MempoolId_t pool_id) override {
    return impl_->get_pool_use_count(pool_id);
  }

  bool retain_pool(c10::MempoolId_t pool_id) override {
    return impl_->retain_pool(pool_id);
  }

  bool is_host_mem_pool(c10::MempoolId_t pool_id) override {
    return impl_->is_host_mem_pool(pool_id);
  }

  void record_history(
      bool enabled,
      c10::CachingDeviceAllocator::CreateContextFn context_recorder,
      size_t max_entries,
      c10::CachingDeviceAllocator::RecordContext when,
      bool clearHistory) override {
    impl_->recordHistory(enabled, context_recorder, max_entries, when,
                         clearHistory);
  }

  bool is_history_enabled() const override {
    return impl_->isHistoryEnabled();
  }

  std::vector<HostSegmentInfo> get_segments() override {
    return impl_->getSegments();
  }

  std::vector<c10::CachingDeviceAllocator::TraceEntry> get_traces() override {
    return impl_->getTraces();
  }

  void record_external_register(void* ptr, size_t size) override {
    impl_->recordExternalRegister(ptr, size);
  }

  void record_external_unregister(void* ptr) override {
    impl_->recordExternalUnregister(ptr);
  }

  std::unique_ptr<T> impl_;
};

#define DECLARE_HOST_ALLOCATOR(name, impl, deleter, instance)       \
  void deleter(void* ptr);                                          \
  struct name final                                                 \
      : public at::CachingHostAllocatorInterface<impl, deleter> {}; \
  static name instance;                                                    \
  void deleter(void* ptr) {                                         \
    instance.free(ptr);                                             \
  }

/**
 * Set the host allocator for DeviceType `device_type`. This allocator manages
 * pinned memory on the host that can be accessed efficiently by the specified
 * device type. Note that this function is not thread-safe.
 */
TORCH_API void setHostAllocator(
    at::DeviceType device_type,
    at::HostAllocator* allocator,
    uint8_t priority = 0);

TORCH_API at::HostAllocator* getHostAllocator(at::DeviceType device_type);

template <DeviceType device_type>
struct HostAllocatorRegistry {
  explicit HostAllocatorRegistry(HostAllocator* allocator) {
    at::setHostAllocator(device_type, allocator);
  }
};

#define REGISTER_HOST_ALLOCATOR(device_type, allocator) \
  namespace {                                           \
  static at::HostAllocatorRegistry<device_type>         \
      g_host_allocator_registry_instance(allocator);    \
  }

} // namespace at
