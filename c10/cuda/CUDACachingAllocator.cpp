#include <c10/cuda/CUDACachingAllocator.h>

#include <c10/core/RingBuffer.h>
#include <c10/core/impl/GPUTrace.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/PeerToPeerAccess.h>
#include <c10/cuda/impl/CUDAGraphMemory.h>
#include <c10/util/Gauge.h>
#include <c10/util/Logging.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/SmallVector.h>
#include <c10/util/UniqueVoidPtr.h>
#include <c10/util/env.h>
#include <c10/util/error.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/hash.h>
#include <c10/util/static_tracepoint.h>

#if defined(PYTORCH_C10_DRIVER_API_SUPPORTED) || defined(USE_ROCM)
#if defined(PYTORCH_C10_DRIVER_API_SUPPORTED)
#include <c10/cuda/driver_api.h>
#endif
#ifndef _WIN32
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#else
#include <process.h>
#endif
#endif

#include <c10/util/Exception.h>
#include <c10/util/irange.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <ranges>
#include <set>
#include <stack>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

TORCH_SDT_DEFINE_SEMAPHORE(malloc)
TORCH_SDT_DEFINE_SEMAPHORE(free)
TORCH_SDT_DEFINE_SEMAPHORE(gpu_reserved_memory_increase)

// add these definitions so that we can compile with CUDA < 12.3
// borrowed from
// https://github.com/NVIDIA/nccl/blob/3ea7eedf3b9b94f1d9f99f4e55536dfcbd23c1ca/src/include/p2p.h#L20
#if CUDA_VERSION < 12030
#define CU_MEM_HANDLE_TYPE_FABRIC ((CUmemAllocationHandleType)0x8ULL)
#define CU_IPC_HANDLE_SIZE 64
typedef struct CUmemFabricHandle_st {
  // NOLINTNEXTLINE(*-avoid-c-arrays)
  unsigned char data[CU_IPC_HANDLE_SIZE];
} CUmemFabricHandle_v1;
typedef CUmemFabricHandle_v1 CUmemFabricHandle;
#endif

#if defined(USE_ROCM) && ROCM_VERSION >= 100000
static_assert(sizeof(CUmemFabricHandle) == sizeof(hipMemFabricHandle_t));
#endif

namespace c10 {

// NOLINTNEXTLINE(misc-use-internal-linkage)
C10_DEFINE_REGISTRY(FreeCudaMemoryCallbacksRegistry, FreeMemoryCallback)

namespace cuda::CUDACachingAllocator {

using namespace c10::CachingAllocator;
using namespace c10::CachingDeviceAllocator;

namespace {
// Process-wide expandable-segment virtual-address gauges. Bumped in the
// ExpandableSegment ctor (after a successful reservation) and dtor; read by
// getExpandableSegmentsReservedBytes()/getExpandableSegmentsCount() for ODS and
// out-of-VM diagnostics. Relaxed atomics: plain counters, not used for
// synchronization.
std::atomic<size_t> g_expandable_segments_reserved_bytes{0};
std::atomic<size_t> g_expandable_segments_count{0};
} // namespace

#if defined(PYTORCH_C10_DRIVER_API_SUPPORTED) || defined(USE_ROCM)
static int get_self_pid() {
#ifdef _WIN32
  return _getpid();
#else
  return getpid();
#endif // _WIN32
}
#endif // defined(PYTORCH_C10_DRIVER_API_SUPPORTED) || defined(USE_ROCM)

namespace Native {

//
// Yet another caching allocator for CUDA device allocations.
//
// - Allocations are associated with a stream. Once freed, blocks can be
//   re-allocated on the same stream, but not on any other stream.
// - The allocator attempts to find the smallest cached block that will fit the
//   requested size. If the block is larger than the requested size, it may be
//   split. If no block is found, the allocator will delegate to cudaMalloc.
// - If the cudaMalloc fails, the allocator will attempt to free one cached
//   block of sufficient size that is not split and retry the allocation.
//   If this also fails, the allocator will attempt to free all cached blocks
//   that are not split and retry the allocation.
// - Large (>1MB) and small allocations are stored in separate pools.
//   Small requests are packed into 2MB buffers. Large requests will use the
//   smallest available free block or allocate a new block using cudaMalloc.
// - To reduce fragmentation, requests between 1MB and 10MB will allocate and
//   split a 20MB block, if no free block of sufficient size is available.
// - To further reduce fragmentation, blocks >= max_split_size are not allowed
//   to be split. These oversize cached blocks will still satisfy requests
//   within 1MB of the oversize cached block size.
//
// With this allocator, allocations and frees should logically be considered
// "usages" of the memory segment associated with streams, just like kernel
// launches. The programmer must insert the proper synchronization if memory
// segments are used from multiple streams.
//
// The library provides a recordStream() function to help insert the correct
// synchronization when allocations are used on multiple streams. This will
// ensure that the block is not reused before each recorded stream completes
// work.
//

/**
 * Note [Interaction with CUDA graph capture]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Graph capture performs a dry run of a region of execution, freezing all CUDA
 * work (and virtual addresses used during that work) into a "graph." The graph
 * may be "replayed" like a single giant kernel, with greatly reduced CPU
 * overhead as well as modestly improved GPU performance.
 *
 * Because capture bakes in memory addresses, the memory used during capture
 * must be available for the graph to use during replay. DeviceCachingAllocator
 * assigns and frees memory eagerly and dynamically, so if we're not careful
 * about managing graphs' memory, at replay time those memory addresses could be
 * used by other tensors.
 *
 * To guarantee a graph's baked in addresses are safe to reuse in replay,
 * DeviceAllocator satisfies allocations from a graph-private memory pool during
 * capture, and doesn't begin cudaFreeing those addresses until the graph is
 * destroyed.
 *
 * Within the private pool, allocations are freed and reassigned as usual during
 * capture. Memory regions will be used in a consistent order during replay. So
 * a private pool doesn't use memory more wastefully than the default pools
 * during capture, but it does reserve its high-water mark of used memory away
 * from the default pools as long as the capture(s) it served survive
 * (regardless whether those captures are idle or replaying).
 *
 * CUDAGraph's requests for private pools are mediated by
 * DeviceAllocator::notifyCaptureBegin,
 *                  notifyCaptureAboutToEnd,
 *                  notifyCaptureEnded,
 *                  notifyCaptureDestroy.
 */

// counter to track order for Mempool Registration
static std::atomic<int32_t> registration_counter_global{-1};

static char SHAREABLE_HANDLE_VERSION = 3;
enum ShareableHandleType : char {
  SHAREABLE_CUDA_MALLOC = 'c',
  SHAREABLE_CUDA_EXPANDABLE_SEGMENT = 'e'
};

namespace {

using stream_set = ska::flat_hash_set<cuda::CUDAStream>;

void decrease_stat_array(
    StatArray& stat_array,
    size_t amount,
    const StatTypes& stat_types) {
  for_each_selected_stat_type(
      stat_types, [&stat_array, amount](size_t stat_type) {
        stat_array[stat_type].decrease(amount);
      });
}

struct Block;
struct PrivatePool;

struct BlockComparatorSizeCounterAddress {
  bool operator()(const Block* a, const Block* b) const;
};

struct BlockComparatorAddress {
  bool operator()(const Block* a, const Block* b) const;
};

struct BlockPool {
  BlockPool(bool small, PrivatePool* private_pool = nullptr)
      : is_small(small), owner_PrivatePool(private_pool) {}

  // Do not insert or erase a Block from blocks/blocks_by_addr directly; use
  // insert_into_blocks()/erase_from_blocks() instead.
  std::set<Block*, BlockComparatorSizeCounterAddress> blocks;
  std::set<Block*, BlockComparatorAddress> blocks_by_addr;
  std::set<Block*, BlockComparatorAddress> unmapped;
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const bool is_small;
  PrivatePool* owner_PrivatePool;
  int64_t get_free_blocks_call_count{0};

  // Add a Block into blocks set with updating gc counter.
  std::pair<decltype(blocks)::iterator, bool> insert_into_blocks(Block* block);
  size_t erase_from_blocks(Block* block);

  MempoolId_t owner_MempoolId() const;
};

struct ExpandableSegment;

struct Block {
  c10::DeviceIndex device; // gpu
  cudaStream_t stream; // allocation stream
  CaptureId_t capture_id{0}; // capture in which this allocation was made
  stream_set stream_uses; // streams on which the block was used
  int32_t registration_counter{-1};
  size_t size; // block size in bytes
  size_t requested_size; // memory originally requested
  BlockPool* pool{nullptr}; // owning memory pool
  void* ptr{nullptr}; // memory address
  bool allocated{false}; // in-use flag
  bool mapped{true}; // is the virtual address range this Block references
                     // backed by physical pages. Always true when
                     // expandable_segment_ is null. When false
                     // This Block will be aligned to the segment size
                     // of its expandable_segment_.
  Block* prev{nullptr}; // prev block if split from a larger allocation
  Block* next{nullptr}; // next block if split from a larger allocation
  int event_count{0}; // number of outstanding CUDA events
  int64_t gc_count_base{0}; // get_free_blocks_call_count when Block is inserted
  std::shared_ptr<GatheredContext> context_when_allocated;
  // only set for the first block in the segment (when prev == null)
  // this records the frame information when cudaMalloc was called
  // whereas context_when_allocated records the last time we handed this
  // memory out from our cache.
  std::shared_ptr<GatheredContext> context_when_segment_allocated;

  ExpandableSegment* expandable_segment_{nullptr};

  Block(
      c10::DeviceIndex device,
      cudaStream_t stream,
      size_t size,
      BlockPool* pool,
      void* ptr)
      : device(device),
        stream(stream),
        size(size),
        requested_size(0),
        pool(pool),
        ptr(ptr) {}

  // constructor for search key
  // Use the default value for registration_counter and not modify
  // registration_counter_global, because the search key is just a
  // dummy placeholder.
  Block(c10::DeviceIndex device, cudaStream_t stream, size_t size)
      : device(device), stream(stream), size(size), requested_size(0) {}

  size_t gc_count() {
    TORCH_INTERNAL_ASSERT(pool);
    return static_cast<int>(pool->get_free_blocks_call_count - gc_count_base);
  }

  bool is_split() const {
    return (prev != nullptr) || (next != nullptr);
  }
  void splice(Block* before, Block* after) {
    if (before) {
      TORCH_INTERNAL_ASSERT(before->next == after);
      before->next = this;
    }
    prev = before;
    if (after) {
      TORCH_INTERNAL_ASSERT(after->prev == before);
      after->prev = this;
    }
    next = after;
  }
};

std::pair<decltype(BlockPool::blocks)::iterator, bool> BlockPool::
    insert_into_blocks(Block* block) {
  block->gc_count_base = get_free_blocks_call_count;
  auto inserted = blocks.insert(block);
  auto inserted_by_addr = blocks_by_addr.insert(block);
  TORCH_INTERNAL_ASSERT(inserted.second == inserted_by_addr.second);
  return inserted;
}

size_t BlockPool::erase_from_blocks(Block* block) {
  auto erased = blocks.erase(block);
  auto erased_by_addr = blocks_by_addr.erase(block);
  TORCH_INTERNAL_ASSERT(erased == erased_by_addr);
  return erased;
}

struct SegmentRange {
  char* ptr;
  size_t size;
  SegmentRange(void* p, size_t s) : ptr(static_cast<char*>(p)), size(s) {}
};

#if !defined(USE_ROCM) && defined(PYTORCH_C10_DRIVER_API_SUPPORTED) || \
    defined(USE_ROCM)

/*
Note [Expandable Segments]

Rationale

For large (>2MB) allocations, the allocator calls cudaMalloc to get allocations
that are the same size as what the user requests. In the future, parts of these
allocations can be reused for other requests if they are free. This works well
when the program makes many requests of exactly the same size or of sizes that
even multiples of that size. Many deep learning models follow this behavior.
However, one common exception is when the batch size changes slightly from one
iteration to the next, e.g. in batched inference. When the program runs
initially with batch size N, it will make allocations appropriate for that size.
If in the future, it runs at size N - 1, the existing allocations will still be
big enough. However, if it runs at size N + 1, then it will have to make new
allocations that are slightly larger. Not all the tensors are the same size.
Some might be (N + 1)*A and others (N + 1)*A*B where A and B are some non-batch
dimensions in the model. Because the allocator reuses existing allocations when
they are big enough, some number of (N + 1)*A allocations will actually fit in
the already existing N*B*A segments, though not perfectly. As the model runs it
will partially fill up all of these segments leaving unusable free slices of
memory at the end of these segments. The allocator at some point will need to
cudaMalloc a new (N + 1)*A*B segment. If there is not enough memory, there is
now no way to recover the slices of memory that are free at the end of existing
segments. With models 50+ layers deep, this pattern might repeat 50+ times
creating many slivers.

Approach

Expandable segments allows the allocator to create a segment initially and then
expand its size later when more memory is needed. Instead of making one segment
per allocation, it tries to make one segment (per stream) that grows as
necessary. Now when the N + 1 case runs, the allocations will tile nicely into
the one large segment until it fills up. Then more memory is requested and
appended to the end of the segment. This process does not create as many slivers
of unusable memory, so it is more likely to succeed at finding this memory.

Implementation

The expandable_segments:True option is used to enable/disable this behavior. We
use cuda's low-level memory APIs, which are similar to mmap, to extend the
memory segments. These APIs separate the allocation of physical memory
(cuMemCreate) from the allocation of virtual address space (cuMemAddressReserve)
and the associate between them cuMemMap/cuMemSetAccess.

When we allocate a new segment, we allocate enough address space to map
basically the entire physical memory of the GPU (there is 256TiB of address
space), but we only map enough physical memory to handle the current amount of
memory needed by the program. As more is requested, we add more physical memory
to the segment. This can work at the granularity of GPU pages which are 2MiB
currently.

If we end up out of memory, we can unmap all the memory in our segment
corresponding to empty physical pages, and return it to CUDA for use at another
address in the segment or in a segment for a different stream.

A current limitation of CUDA's API is that physical memory
(CUmemGenericAllocationHandle) cannot be split up after it is mapped even if the
handle holds multiple GPU pages. The cost to map/unmap memory is proportional to
the number of physical memory chunks that were allocated (mapping 10 separately
allocated 2MiB pages takes 10x time compared to mapping one 20MiB physical
allocation of 10 pages).  Changing memory mappings also appears to involve at
least some synchronous actions with the GPU and so should be considered an
expensive operation. To limit overhead, we use 2MiB pages for our small pool and
20MiB pages for our large pool. Initially allocation using expandable_blocks
will be slower than cudaMalloc, though still in the milliseconds range for
mapping the entire memory.

When mapping new memory to expand the segment, we look for the lowest address at
which we can fit a new allocation by adding new pages. Normally this will be at
the end of the block. But if have previously unmapped blocks earlier in the
segment during an OOM, it will first try to fill in those gaps to keep the
segment as a single block. By allocating at the lowest address we encourage
the split up parts of the block to merge into a single block again, reducing
fragmentation potential.

Allocation of blocks in the segment uses the same best-fit heuristics of the
rest of the allocator.

Expandable blocks can be enabled/disabled throughout the run of a program. When
disabled, the allocator will not put new allocations in an expandable block.

Limitations

* Slightly slower initial memory allocation speed.
* IPC of cuda tensors (e.g. for multiprocess dataloaders) is not supported.
However, it is possible to temporarily disable (expandable_segments:False) the
bevhavior for allocator tensors that need to be used cross-process.
* CUDA runtime APIs related to sharing memory across process
(cudaDeviceEnablePeerAccess) do not work for memory allocated with cuMemMap.
Instead these mapping have to be done manually. The allocator now has an
`enablePeerAccess` method to do this.
*/

// Address space to reserve for a segment that may still grow: 1 1/8 of device
// memory, less any downsizing configured for the stream's reserve class.
static size_t growableReserveBytes(
    c10::DeviceIndex device,
    std::optional<cudaStream_t> stream) {
  cudaDeviceProp prop{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  // we allocate enough address space for 1 1/8 the total memory on the GPU.
  // This allows for some cases where we have to unmap pages earlier in the
  // segment to put them at the end.
  const size_t full_reserve = prop.totalGlobalMem + prop.totalGlobalMem / 8;
  // Serving streams may be tagged with a reserve class to downsize their VA
  // reservation (see PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve*).
  // Untagged streams keep the full reserve, so this path is a byte-for-byte
  // no-op unless reserve config is set. A single allocation cannot span
  // segments, so the reserve is raised to the floor, and the result is capped
  // at the historical full reserve (see clamp_reserve_bytes).
  if (!stream.has_value()) {
    return full_reserve;
  }
  const std::string reserve_class =
      getExpandableSegmentReserveClassForStream(*stream);
  // Single locked snapshot so a concurrent setAllocatorSettings() re-parse
  // cannot compose an inconsistent (reserve, class_known, floor) view.
  const auto decision =
      CUDAAllocatorConfig::expandable_segments_reserve_decision(
          reserve_class, prop.totalGlobalMem);
  if (decision.reserve_bytes.has_value() && !reserve_class.empty() &&
      !decision.class_known) {
    static std::mutex warn_mutex;
    static ska::flat_hash_set<std::string> warned;
    std::lock_guard<std::mutex> lock(warn_mutex);
    if (warned.insert(reserve_class).second) {
      TORCH_WARN(
          "expandable_segments reserve class '",
          reserve_class,
          "' has no configured reserve in "
          "expandable_segments_reserve_by_class; using the default reserve.");
    }
  }
  return CUDAAllocatorConfig::clamp_reserve_bytes(decision, full_reserve);
}
/*
Note [Expandable Segment Reserved Address]
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A segment normally lets the driver pick where to reserve its address range. A
caller rebuilding state recorded by an earlier process needs the *same* address
instead: a CUDA graph's kernel arguments embed device pointers verbatim,
sometimes inside opaque packed structs, so the memory has to come back where it
was rather than be relocated.

`requested_addr` asks for one. The address only has to be *recorded*, not
predictable in advance, so the normal allocation path is unchanged; restoring
fails if the range is no longer free in the new process.

The trap: cuMemAddressReserve returns CUDA_SUCCESS while silently ignoring a
hint it cannot honor, so compare the returned pointer instead of trusting the
status.
*/

struct ExpandableSegment {
  ExpandableSegment(
      c10::DeviceIndex device,
      std::optional<cudaStream_t> stream,
      size_t segment_size,
      std::vector<c10::DeviceIndex> peers,
      // If set, reserve exactly max_handles * segment_size bytes of virtual
      // address space. Otherwise, derive the reservation size from device
      // memory and allocator settings.
      //
      // IPC imports pass the number of imported handles because they cannot
      // grow. Restoration passes the saved reservation's capacity to reproduce
      // its size. These slots need not all have physical memory mapped.
      std::optional<size_t> max_handles = std::nullopt,
      // When set, reserve at this exact address rather than letting the driver
      // choose, and fail rather than fall back. See
      // Note [Expandable Segment Reserved Address].
      std::optional<size_t> requested_addr = std::nullopt,
      // False for segments imported from fabric handles: HIP rejects host
      // access on them.
      // TODO: remove this workaround once ROCM-34167 is fixed.
      bool host_access = true)
      : device_(device),
        stream_(stream),
        // 2MB for small pool, 20MB for large pool
        segment_size_(segment_size),
        peers_(std::move(peers)) {
    mapped_size_ = 0;
    // Not in the initializer list: CUDA never reads host_access_, and clang's
    // -Wunused-private-field flags fields that are only initialized there.
    host_access_ = host_access;
    max_handles_ = max_handles.has_value()
        ? *max_handles
        : numSegments(growableReserveBytes(device_, stream));
    const size_t reserve_bytes = segment_size_ * max_handles_;
    // Log expandable-segment VA context immediately BEFORE the (unchanged)
    // driver check throws, so an out-of-virtual-memory crash is self-explaining
    // in task logs. Built only on the failure branch -> perf-neutral on
    // success.
    auto logVaExhaustion = [&](const char* err_str) {
      LOG(ERROR)
          << "[ExpandableSegmentVA] Failed to reserve " << reserve_bytes
          << " bytes (~" << (reserve_bytes >> 30)
          << " GiB) of virtual address space for an expandable CUDA segment on device "
          << static_cast<int>(device_) << " (driver reported: " << err_str
          << "). This process already holds " << getExpandableSegmentsCount()
          << " live expandable segment(s) reserving "
          << getExpandableSegmentsReservedBytes()
          << " bytes of virtual address space. This is virtual-address-space "
             "(VSZ) exhaustion from expandable segments, not physical GPU OOM. "
             "Reduce it via PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve / "
             "expandable_segments_reserve_by_class, or by using fewer CUDA streams.";
    };
#ifdef USE_ROCM
    TORCH_CHECK(
        !requested_addr.has_value(),
        "reserving an expandable segment at a requested address is not supported on ROCm");
    hipError_t reserve_err =
        hipMemAddressReserve(&ptr_, reserve_bytes, 0ULL, 0, 0ULL);
    if (reserve_err != hipSuccess) [[unlikely]] {
      const char* err_str = hipGetErrorString(reserve_err);
      logVaExhaustion(err_str ? err_str : "unknown error");
    }
    C10_CUDA_CHECK(reserve_err);
#else
    CUresult reserve_err = DriverAPI::get()->cuMemAddressReserve_(
        &ptr_, reserve_bytes, 0ULL, requested_addr.value_or(0), 0ULL);
    if (reserve_err != CUDA_SUCCESS) [[unlikely]] {
      const char* err_str = nullptr;
      DriverAPI::get()->cuGetErrorString_(reserve_err, &err_str);
      logVaExhaustion(err_str ? err_str : "unknown error");
    }
    C10_CUDA_DRIVER_CHECK(reserve_err);
    // A hint is advisory: the driver reports success having placed the
    // reservation elsewhere, so the caller only got its address if this
    // matches. Throwing skips the destructor, so free the stray range here.
    if (requested_addr.has_value() && ptr_ != *requested_addr) {
      const CUdeviceptr placed = ptr_;
      C10_CUDA_DRIVER_CHECK(
          DriverAPI::get()->cuMemAddressFree_(placed, reserve_bytes));
      TORCH_CHECK(
          false,
          "could not reserve the recorded expandable segment address ",
          *requested_addr,
          "; the driver placed the reservation at ",
          placed,
          " instead");
    }
#endif
    // Reservation succeeded (a failure would have thrown above): publish
    // gauges.
    g_expandable_segments_reserved_bytes.fetch_add(
        reserve_bytes, std::memory_order_relaxed);
    g_expandable_segments_count.fetch_add(1, std::memory_order_relaxed);
  }
  ExpandableSegment(const ExpandableSegment&) = delete;
  ExpandableSegment(ExpandableSegment&&) = delete;
  ExpandableSegment operator=(const ExpandableSegment&) = delete;
  ExpandableSegment operator=(ExpandableSegment&&) = delete;

  // Physical pages that were unmapped but not released, so a later map() on
  // the same device can reuse them instead of paying for release + create.
  // cuMemRelease and cuMemCreate take a host-wide driver lock, which makes
  // them the dominant cost of moving pages when every rank on a host does it.
  struct SparePage {
    CUmemGenericAllocationHandle handle;
    size_t size;
  };
  using SparePages = std::vector<SparePage>;

  static void releaseSpare(SparePages& spare) {
    // Runs from a scope guard, so it must not throw.
    for (const auto& page : spare) {
#ifdef USE_ROCM
      C10_CUDA_CHECK_WARN(hipMemRelease(page.handle));
#else
      const auto status = DriverAPI::get()->cuMemRelease_(page.handle);
      if (status != CUDA_SUCCESS) {
        LOG(ERROR) << "expandable_segments: cuMemRelease of a recycled page "
                   << "failed with " << status << "; the page leaks.";
      }
#endif
    }
    spare.clear();
  }

  // begin must be aligned to segment_size_.
  // returns the actual range mapped, which may be
  // greater than requested if size is not aligned to segment_size_.
  // return size of 0 indicates OOM
  SegmentRange map(SegmentRange range, SparePages* spare = nullptr) {
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);
    TORCH_INTERNAL_ASSERT(ptr() + begin * segment_size_ == range.ptr);
    if (begin == end) {
      return rangeFromHandles(begin, end);
    }

    if (end > handles_.size()) {
      handles_.resize(end);
    }
    for (auto i : c10::irange(begin, end)) {
      TORCH_INTERNAL_ASSERT(!handles_.at(i));
      if (spare && !spare->empty() && spare->back().size == segment_size_) {
        handles_.at(i) = Handle{.handle = spare->back().handle};
        spare->pop_back();
        continue;
      }
      CUmemGenericAllocationHandle handle = 0;
      CUmemAllocationProp prop = {};
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      if (ipcEnabled()) {
        if (cuda::get_fabric_access(device_)) {
#if defined(USE_ROCM) && ROCM_VERSION >= 100000
          prop.requestedHandleType = hipMemHandleTypeFabric;
#elif !defined(USE_ROCM)
          prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
#endif
        } else {
#ifdef USE_ROCM
          prop.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
#else
          prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#endif
        }
      }
      int flag = 0;
#ifndef USE_ROCM
      C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuDeviceGetAttribute_(
          &flag,
          CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
          device_));
#endif
      if (flag)
        prop.allocFlags.gpuDirectRDMACapable = 1;
      prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      // NOLINTNEXTLINE(bugprone-signed-char-misuse)
      prop.location.id = static_cast<int>(device_);
#ifdef USE_ROCM
      auto status = hipMemCreate(&handle, segment_size_, &prop, 0);
#else
      auto status =
          DriverAPI::get()->cuMemCreate_(&handle, segment_size_, &prop, 0);
#endif
      if (status != CUDA_SUCCESS) {
        if (status == CUDA_ERROR_OUT_OF_MEMORY) {
          {
            size_t device_free = 0;
            size_t device_total = 0;
            (void)cudaMemGetInfo(&device_free, &device_total);
            LOG(WARNING)
                << "expandable_segments: memory mapping failed with OOM on device "
                << static_cast<int>(device_) << " while trying to map "
                << segment_size_ << " bytes (free: " << device_free
                << ", total: " << device_total << ").";
          }
#ifdef USE_ROCM
          // hipMemCreate above returned hipErrorOutOfMemory and treated it
          // like a sticky runtime error. Which means we need to clear it.
          // Unlike the corresponding CUDA Driver API.
          (void)hipGetLastError();
#endif
          for (auto j : c10::irange(begin, i)) {
            auto& maybe_handle = handles_.at(j);
            TORCH_INTERNAL_ASSERT(maybe_handle.has_value());
            auto h = *maybe_handle;
            maybe_handle = std::nullopt;
#ifdef USE_ROCM
            C10_CUDA_CHECK(hipMemRelease(h.handle));
#else
            C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemRelease_(h.handle));
#endif
          }
          trimHandles();
          return rangeFromHandles(begin, begin);
        }
#ifdef USE_ROCM
        C10_CUDA_CHECK(status);
#else
        C10_CUDA_DRIVER_CHECK(status);
#endif
      }
      handles_.at(i) = Handle{.handle = handle};
    }
    mapAndSetAccess(begin, end);
    return rangeFromHandles(begin, end);
  }

  // unmaps all the completely empty segment_size_ segments between
  // [begin, begin + size), returns the offset where the range begin,
  // and the actual size unmapped (multiple of segment_size_)
  SegmentRange unmap(SegmentRange range) {
    auto begin = segmentRight(range.ptr);
    auto end = segmentLeft(range.ptr + range.size);
    if (begin >= end) {
      return SegmentRange{range.ptr, 0};
    }
    unmapHandles(begin, end);
    mapped_size_ -= (end - begin) * segment_size_;
    return rangeFromHandles(begin, end);
  }

  // Like unmap, but hands the pages to spare while their old addresses stay
  // mapped, so kernels still queued against them keep working. The range
  // stays reserved until releaseAliases unmaps it.
  SegmentRange detach(SegmentRange range, size_t max_size, SparePages* spare) {
    TORCH_INTERNAL_ASSERT(!ipcEnabled());
    auto begin = segmentRight(range.ptr);
    auto end = segmentLeft(range.ptr + range.size);
    if (begin >= end) {
      return SegmentRange{range.ptr, 0};
    }
    if (max_size < (end - begin) * segment_size_) {
      begin = end - numSegments(max_size);
      if (begin == end) {
        return SegmentRange{range.ptr, 0};
      }
    }
    for (auto i : c10::irange(begin, end)) {
      auto& h = handles_.at(i);
      TORCH_INTERNAL_ASSERT(
          h.has_value() && h->mapped && !h->aliased && !h->shareable_handle);
      spare->push_back(SparePage{.handle = h->handle, .size = segment_size_});
      h->aliased = true;
    }
    mapped_size_ -= (end - begin) * segment_size_;
    return rangeFromHandles(begin, end);
  }

  // Unmaps a range from detach. The caller must know the GPU is done with it.
  void releaseAliases(SegmentRange range) {
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);
    for (auto i : c10::irange(begin, end)) {
      TORCH_INTERNAL_ASSERT(handles_.at(i) && handles_.at(i)->aliased);
      handles_.at(i) = std::nullopt;
    }
    cuda::CUDAGuard device_guard(device_);
#ifdef USE_ROCM
    C10_CUDA_CHECK(hipMemUnmap(range.ptr, range.size));
#else
    C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemUnmap_(
        reinterpret_cast<CUdeviceptr>(range.ptr), range.size));
#endif
    trimHandles();
  }

  // Setup IPC sharing for range.
  // Returns the (larger) range that was actually shared.
  // Serializes data to std::ostream that can be passed to the
  // other process, and then restored as an exapandable segment
  // via ExpandableSegment::fromShared(istream);
  SegmentRange share(SegmentRange range, std::ostream& buf) {
    TORCH_CHECK(
        ipcEnabled(),
        "Cannot share an expandable_segments allocation: IPC handles are ",
        "disabled. Set TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC=1 or disable ",
        "expandable_segments for cross-process tensors.");
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);

    ShareHeader header{};
    header.pid = get_self_pid();
    header.segment_size = segment_size_;
    header.num_handles = end - begin;
    header.handle_type = cuda::get_fabric_access(device_)
        ? Expandable_Segments_Handle_Type::FABRIC_HANDLE
        : Expandable_Segments_Handle_Type::POSIX_FD;

    buf.write(reinterpret_cast<const char*>(&header), sizeof(ShareHeader));
    for (auto i : c10::irange(begin, end)) {
      auto& maybe_handle = handles_.at(i);
      TORCH_INTERNAL_ASSERT(maybe_handle.has_value());
      auto& handle = *maybe_handle;
      if (header.handle_type !=
          Expandable_Segments_Handle_Type::FABRIC_HANDLE) {
        if (!handle.shareable_handle) {
          int fd = 0;
#ifdef USE_ROCM
          C10_CUDA_CHECK(hipMemExportToShareableHandle(
              &fd, handle.handle, hipMemHandleTypePosixFileDescriptor, 0));
#else
          C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemExportToShareableHandle_(
              &fd, handle.handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
#endif
          handle.shareable_handle = fd;
          LOG(INFO) << "use posix fd to share expandable segments.";
        }
        const int fd = std::get<int>(*handle.shareable_handle);
        buf.write(reinterpret_cast<const char*>(&fd), sizeof(fd));
      } else {
#if defined(USE_ROCM) && ROCM_VERSION < 100000
        TORCH_INTERNAL_ASSERT(
            false, "expandable segment with fabric handle not supported");
#else
        if (!handle.shareable_handle) {
          CUmemFabricHandle fabric_handle{};
#ifdef USE_ROCM
          C10_CUDA_CHECK(hipMemExportToShareableHandle(
              &fabric_handle, handle.handle, hipMemHandleTypeFabric, 0));
#else
          C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemExportToShareableHandle_(
              &fabric_handle, handle.handle, CU_MEM_HANDLE_TYPE_FABRIC, 0));
#endif
          handle.shareable_handle = fabric_handle;
          LOG(INFO) << "use fabric handle to share expandable segments.";
        }
        const auto& exported =
            std::get<CUmemFabricHandle>(*handle.shareable_handle);
        buf.write(reinterpret_cast<const char*>(&exported), sizeof(exported));
#endif
      }
    }
    return rangeFromHandles(begin, end);
  }

  static std::unique_ptr<ExpandableSegment> fromShared(
      c10::DeviceIndex device,
      std::vector<c10::DeviceIndex> peers,
      std::istream& buf) {
    ShareHeader header{};
    buf.read(reinterpret_cast<char*>(&header), sizeof(ShareHeader));
    TORCH_CHECK(
        header.handle_type == Expandable_Segments_Handle_Type::POSIX_FD ||
            (header.handle_type ==
                 Expandable_Segments_Handle_Type::FABRIC_HANDLE &&
             cuda::get_fabric_access(device)),
        "Unsupported expandable_segments IPC handle type ",
        static_cast<int>(header.handle_type),
        " on device ",
        static_cast<int>(device),
        ". Set expandable_segments:False in the exporting process to share "
        "without expandable segment handles.");
    TORCH_CHECK(
        header.num_handles > 0,
        "IPC share header describes an empty expandable segment");
    auto segment = std::make_unique<ExpandableSegment>(
        device,
        std::nullopt,
        header.segment_size,
        std::move(peers),
        header.num_handles,
        /*requested_addr=*/std::nullopt,
        // Device-only access is safe for imported segments: the only host read
        // of device memory is the direct scalar read in
        // _local_scalar_dense_cuda_impl, which requires this allocator's
        // raw_deleter, and IPC-rebuilt storages install their own deleter
        // (_new_shared_cuda).
        /*host_access=*/header.handle_type !=
            Expandable_Segments_Handle_Type::FABRIC_HANDLE);
// older build setups (e.g. multiwheels) do not have this syscall, added 2020
// but the kernel on the system might still support it.
#ifndef _WIN32
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif
#endif // !_WIN32
    if (header.handle_type != Expandable_Segments_Handle_Type::FABRIC_HANDLE) {
#ifdef _WIN32
      TORCH_CHECK(
          false, "IPC expandable segments are not supported on Windows");
#else
      auto pidfd = syscall(SYS_pidfd_open, header.pid, 0);
      TORCH_CHECK(
          pidfd != -1 || errno != ENOSYS,
          "The kernel on this machine does not support the pidfd_open syscall needed to use IPC for CUDA tensors when expandable_segments:True is set. "
          "Consider using expandable_segments:False via torch.cuda.memory._set_allocator_settings('expandable_segments:False') for this allocation.");
      TORCH_CHECK(pidfd != -1, "pidfd_open:", c10::utils::str_error(errno));
      auto close_pidfd =
          c10::make_scope_exit([&pidfd]() { close(static_cast<int>(pidfd)); });
      for (auto i : c10::irange(header.num_handles)) {
        (void)i;
        int fd = 0;
        buf.read(reinterpret_cast<char*>(&fd), sizeof(int));
        auto myfd = syscall(SYS_pidfd_getfd, pidfd, fd, 0);
        if (myfd == -1) {
          auto err = errno;
          TORCH_CHECK(
              err != ENOSYS,
              "The kernel on this machine does not support the pidfd_getfd syscall needed to use IPC for CUDA tensors when expandable_segments:True is set. "
              "Consider using expandable_segments:False via torch.cuda.memory._set_allocator_settings('expandable_segments:False') for this allocation.");
          TORCH_CHECK(false, "pidfd_getfd: ", c10::utils::str_error(err));
        }
        // close myfd on every path, including the import throwing below
        auto close_myfd =
            c10::make_scope_exit([&myfd]() { close(static_cast<int>(myfd)); });
        CUmemGenericAllocationHandle handle = 0;
#ifdef USE_ROCM
        void* myfd_handle = c10::cuda::hipMemImportTakesFdByValue()
            ? reinterpret_cast<void*>(static_cast<uintptr_t>(myfd))
            : static_cast<void*>(&myfd);
        C10_CUDA_CHECK(hipMemImportFromShareableHandle(
            &handle, myfd_handle, hipMemHandleTypePosixFileDescriptor));
#else
        C10_CUDA_DRIVER_CHECK_MSG(
            DriverAPI::get()->cuMemImportFromShareableHandle_(
                &handle,
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                (void*)(uintptr_t)myfd,
                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
            " fabric_info: {",
            get_nvml_fabric_info(device),
            "}");
#endif
        LOG(INFO) << "use posix fd to import expandable segments.";
        segment->handles_.emplace_back(handle);
      }
#endif // !_WIN32
    } else {
#if defined(USE_ROCM) && ROCM_VERSION < 100000
      TORCH_INTERNAL_ASSERT(
          false, "expandable segment with fabric handle not supported");
#elif defined(_WIN32)
      TORCH_CHECK(
          false, "IPC expandable segments are not supported on Windows");
#else
      for (auto i : c10::irange(header.num_handles)) {
        (void)i;
        CUmemFabricHandle fabric_handle;
        buf.read(
            reinterpret_cast<char*>(&fabric_handle), sizeof(CUmemFabricHandle));
        CUmemGenericAllocationHandle handle = 0;
#ifdef USE_ROCM
        auto err = hipMemImportFromShareableHandle(
            &handle, &fabric_handle, hipMemHandleTypeFabric);
        if (err != hipSuccess) {
          C10_CUDA_CLEAR_ERROR();
          TORCH_CHECK(
              false,
              "Importing an expandable segment fabric handle from pid ",
              header.pid,
              " on device ",
              static_cast<int>(device),
              " failed: ",
              hipGetErrorString(err),
              ". The exporting process may be in a different UALink domain; "
              "set expandable_segments:False in the exporting process to "
              "share without fabric handles.");
        }
#else
        C10_CUDA_DRIVER_CHECK_MSG(
            DriverAPI::get()->cuMemImportFromShareableHandle_(
                &handle,
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                (void*)&fabric_handle,
                CU_MEM_HANDLE_TYPE_FABRIC),
            " fabric_info: {",
            get_nvml_fabric_info(device),
            "}");
#endif
        LOG(INFO) << "use fabric handle to import expandable segments.";
        segment->handles_.emplace_back(handle);
      }
#endif
    }
    segment->mapAndSetAccess(0, header.num_handles);
    return segment;
  }

  char* ptr() const {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<char*>(ptr_);
  }

  size_t size() const {
    return max_handles_ * segment_size_;
  }

  cudaStream_t getStream() {
    return stream_.value_or(nullptr);
  }

  size_t getMappedSize() const {
    return mapped_size_;
  }

  size_t getSegmentSize() const {
    return segment_size_;
  }

  // Mirrors the handle type map() requests and share() reports.
  Expandable_Segments_Handle_Type getHandleType() const {
    if (!ipcEnabled()) {
      return Expandable_Segments_Handle_Type::UNSPECIFIED;
    }
    return cuda::get_fabric_access(device_)
        ? Expandable_Segments_Handle_Type::FABRIC_HANDLE
        : Expandable_Segments_Handle_Type::POSIX_FD;
  }

  static bool ipcEnabled() {
#ifdef _WIN32
    return false;
#else
    // In fbcode, IPC handle types for expandable segments are disabled by
    // default because some jobs were failing (see
    // https://github.com/pytorch/pytorch/pull/132890), but can be explicitly
    // enabled via environment variable when IPC functionality is required
    // (e.g., for multi-process communication with CTran). In non-fbcode
    // builds, IPC handle types are enabled by default.
#ifdef FBCODE_CAFFE2
    constexpr bool default_enable_ipc = false;
#else
    constexpr bool default_enable_ipc = true;
#endif
    static const bool enabled =
        c10::utils::check_env("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC")
            .value_or(default_enable_ipc);
    return enabled;
#endif // _WIN32
  }

  void addPeer(c10::DeviceIndex device) {
    peers_.push_back(device);
    forEachAllocatedRange(
        [&](size_t begin, size_t end) { setAccess(device, begin, end); });
  }

  ~ExpandableSegment() {
    forEachAllocatedRange(
        [&](size_t begin, size_t end) { unmapHandles(begin, end); });
#ifdef USE_ROCM
    C10_CUDA_CHECK(hipMemAddressFree(ptr_, segment_size_ * max_handles_));
#else
    C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemAddressFree_(
        ptr_, segment_size_ * max_handles_));
#endif
    // Decrement only after a successful free (the checks above throw on
    // failure), so the gauges never under-report VA that is still reserved by
    // the driver.
    g_expandable_segments_reserved_bytes.fetch_sub(
        segment_size_ * max_handles_, std::memory_order_relaxed);
    g_expandable_segments_count.fetch_sub(1, std::memory_order_relaxed);
  }

 private:
  void setAccess(c10::DeviceIndex device, size_t begin, size_t end) {
#if defined(USE_ROCM) && (ROCM_VERSION >= 70200)
    std::array<CUmemAccessDesc, 2> desc{};
    // HIP rejects host access on memory imported from fabric handles (seen on
    // ROCm 10.1 through 10.3). Only fabric imports go without it: POSIX fd
    // imports accept host access from ROCm 10.2 on.
    // TODO: remove this workaround once ROCM-34167 is fixed.
    const int num_desc = host_access_ ? 2 : 1;
    desc[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
    desc[1].location.id = 0; // ignored
    desc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#else
    constexpr int num_desc = 1;
    std::array<CUmemAccessDesc, num_desc> desc{};
#endif
    desc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    // NOLINTNEXTLINE(bugprone-signed-char-misuse)
    desc[0].location.id = static_cast<int>(device);
    desc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#ifdef USE_ROCM
    C10_CUDA_CHECK(hipMemSetAccess(
        ptr() + begin * segment_size_,
        (end - begin) * segment_size_,
        &desc[0],
        num_desc));
#else
    C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemSetAccess_(
        ptr_ + begin * segment_size_,
        (end - begin) * segment_size_,
        &desc[0],
        num_desc));
#endif
  }

  void mapAndSetAccess(size_t begin, size_t end) {
    for (auto i : c10::irange(begin, end)) {
      auto& maybe_handle = handles_.at(i);
      TORCH_INTERNAL_ASSERT(maybe_handle.has_value());
#ifdef USE_ROCM
      C10_CUDA_CHECK(hipMemMap(
          ptr() + i * segment_size_,
          segment_size_,
          0,
          maybe_handle->handle,
          0ULL));
#else
      C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemMap_(
          ptr_ + i * segment_size_,
          segment_size_,
          0,
          maybe_handle->handle,
          0ULL));
#endif
      maybe_handle->mapped = true;
    }
    mapped_size_ += (end - begin) * segment_size_;
    setAccess(device_, begin, end);
    for (auto p : peers_) {
      setAccess(p, begin, end);
    }
  }

  void unmapHandles(size_t begin, size_t end) {
    // note: unlike cudaFree, MemUnmap and MemRelease do
    // not appear to synchronize in all cases, so we have to wait for the
    // stream to finish before this memory is truly free.

    // cannot call c10::cuda::stream_synchronize because
    // it might grab the GIL which can lead to a deadlock
    // Locking order must be GIL -> Allocator Lock
    cuda::CUDAGuard device_guard(device_);
    if (stream_) {
      C10_CUDA_CHECK(cudaStreamSynchronize(*stream_));
    } else {
      C10_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (auto i : c10::irange(begin, end)) {
      auto& maybe_handle = handles_.at(i);
      TORCH_INTERNAL_ASSERT(maybe_handle.has_value());
      Handle h = *maybe_handle;
      TORCH_INTERNAL_ASSERT(!h.aliased);
      maybe_handle = std::nullopt;
      if (h.mapped) {
#ifdef USE_ROCM
        C10_CUDA_CHECK(hipMemUnmap(ptr() + segment_size_ * i, segment_size_));
#else
        C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemUnmap_(
            ptr_ + segment_size_ * i, segment_size_));
#endif
      }
      if (h.shareable_handle) {
#ifndef _WIN32
        // shareable_handle also holds CUmemFabricHandle for fabric segments;
        // std::get_if skips those (no fd to close) instead of throwing.
        if (auto* fd = std::get_if<int>(&*h.shareable_handle)) {
          close(*fd);
        }
#endif
      }
#ifdef USE_ROCM
      C10_CUDA_CHECK(hipMemRelease(h.handle));
#else
      C10_CUDA_DRIVER_CHECK(DriverAPI::get()->cuMemRelease_(h.handle));
#endif
    }
    trimHandles();
  }
  void trimHandles() {
    auto it = std::ranges::find_if(
        std::views::reverse(handles_),
        [](const std::optional<Handle>& opt) { return opt.has_value(); });
    handles_.erase(it.base(), handles_.end());
  }
  void forEachAllocatedRange(const std::function<void(size_t, size_t)>& fn) {
    size_t start = 0;
    for (auto i : c10::irange(handles_.size())) {
      if (handles_.at(i) && (i == 0 || !handles_.at(i - 1))) {
        start = i;
      }
      if (handles_.at(i) && (i + 1 == handles_.size() || !handles_.at(i + 1))) {
        fn(start, i + 1);
      }
    }
  }
  size_t numSegments(size_t size) {
    return (size + segment_size_ - 1) / segment_size_;
  }
  size_t segmentLeft(char* p) {
    auto size = p - ptr();
    return size / segment_size_;
  }
  size_t segmentRight(char* p) {
    auto size = p - ptr();
    return numSegments(size);
  }
  SegmentRange rangeFromHandles(size_t begin, size_t end) {
    return SegmentRange(
        ptr() + segment_size_ * begin, segment_size_ * (end - begin));
  }
  c10::DeviceIndex device_;
  std::optional<cudaStream_t> stream_;
  CUdeviceptr ptr_{};
  size_t segment_size_;
  size_t mapped_size_;
  size_t max_handles_;
  bool host_access_ = true;
  struct Handle {
    CUmemGenericAllocationHandle handle;
    std::optional<std::variant<int, CUmemFabricHandle>> shareable_handle;
    // False for handles imported via fromShared but not yet cuMemMap'd, so
    // unmapHandles can skip cuMemUnmap on ranges that were never mapped.
    bool mapped = false;
    // Set by detach: the address is still mapped, but the handle now belongs
    // to another mapping and must not be released from here.
    bool aliased = false;
  };
  struct ShareHeader {
    // Explicit padding preserves the v3 layout and stable byte-string keys.
    int32_t pid = 0;
    uint32_t padding = 0;
    size_t segment_size = 0;
    size_t num_handles = 0;
    Expandable_Segments_Handle_Type handle_type =
        Expandable_Segments_Handle_Type::UNSPECIFIED;
    uint32_t padding_end = 0;
  };
  static_assert(std::has_unique_object_representations_v<ShareHeader>);
  std::vector<std::optional<Handle>> handles_;
  // devices on which this memory should be mapped in addition
  // to the device where the physical memory lives (device_).
  std::vector<c10::DeviceIndex> peers_;
};
#else
struct ExpandableSegment {
  ExpandableSegment(
      c10::DeviceIndex device,
      std::optional<cudaStream_t> stream,
      size_t segment_size,
      std::vector<c10::DeviceIndex> peers,
      std::optional<size_t> max_handles = std::nullopt,
      std::optional<size_t> requested_addr = std::nullopt) {
    TORCH_INTERNAL_ASSERT(false, "expandable segment not supported");
  }
  static bool ipcEnabled() {
    return false;
  }
  struct SparePage {
    size_t size;
  };
  using SparePages = std::vector<SparePage>;
  static void releaseSpare(SparePages& /*spare*/) {}
  SegmentRange map(
      SegmentRange /*range*/,
      SparePages* /*spare*/ = nullptr) {
    return SegmentRange(nullptr, 0);
  }
  SegmentRange unmap(SegmentRange range) {
    return SegmentRange(nullptr, 0);
  }
  SegmentRange detach(
      SegmentRange /*range*/,
      size_t /*max_size*/,
      SparePages* /*spare*/) {
    return SegmentRange(nullptr, 0);
  }
  void releaseAliases(SegmentRange /*range*/) {}
  SegmentRange share(SegmentRange range, std::ostream& ss) {
    return SegmentRange(nullptr, 0);
  }
  static std::unique_ptr<ExpandableSegment> fromShared(
      c10::DeviceIndex device,
      std::vector<c10::DeviceIndex> peers,
      std::istream& buf) {
    return {};
  }
  char* ptr() const {
    return nullptr;
  }
  size_t size() const {
    return 0;
  }
  cudaStream_t getStream() {
    return nullptr;
  }

  size_t getMappedSize() const {
    return 0;
  }

  size_t getSegmentSize() const {
    return 0;
  }
  Expandable_Segments_Handle_Type getHandleType() const {
    return Expandable_Segments_Handle_Type::UNSPECIFIED;
  }
  void addPeer(c10::DeviceIndex device) {}
};
#endif

// BlockState, BlockPoolState, and PrivatePoolState contain the information
// needed to reconstruct a private pool to a previous state. See note
// [Checkpointing PrivatePoolState]
struct BlockState {
  c10::DeviceIndex device = 0;
  cudaStream_t stream = nullptr;
  stream_set stream_uses;
  size_t size = 0;
  void* ptr = nullptr;
  bool allocated = false;
  int64_t gc_count_base = 0;
  // maintain invariant that event_count == 0 ;
  // history will be left alone in checkpoint

  explicit BlockState(Block* block);
};

struct SegmentState {
  std::vector<BlockState> blocks;
  bool is_small = false;

  explicit SegmentState(Block* head);
};

struct PrivatePoolState : AllocatorState {
  // omitting use_count, and cudaMalloc_count as they remain the same
  MempoolId_t owner_id = {0, 0};

  std::vector<SegmentState> segments;

  PrivatePoolState(
      MempoolId_t pool_id,
      const std::vector<Block*>& private_pool_head_blocks);
};

struct RestoreResult {
  std::vector<void*> allocations_freed;
  std::vector<Block*> allocations_created;
};

bool BlockComparatorSizeCounterAddress::operator()(
    const Block* a,
    const Block* b) const {
  if (a->stream != b->stream) {
    return std::less<>{}(a->stream, b->stream);
  }
  if (a->size != b->size) {
    return a->size < b->size;
  }
  if (a->registration_counter != b->registration_counter) {
    return a->registration_counter < b->registration_counter;
  }
  return std::less<>{}(a->ptr, b->ptr);
}

bool BlockComparatorAddress::operator()(const Block* a, const Block* b) const {
  if (a->stream != b->stream) {
    return std::less<>{}(a->stream, b->stream);
  }
  return std::less<>{}(a->ptr, b->ptr);
}

// Info about OOM rejection, used to defer observer callbacks outside of lock
struct OomRejectionInfo {
  bool rejected{false};
  size_t alloc_size{0};
  size_t total_allocated{0};
  size_t device_total{0};
};

struct AllocParams {
  AllocParams(
      c10::DeviceIndex device,
      size_t size,
      cudaStream_t stream,
      BlockPool* pool,
      size_t alloc_size,
      bool is_expandable_segments_active)
      : search_key(device, stream, size),
        pool(pool),
        alloc_size(alloc_size),
        is_expandable_segments_active(is_expandable_segments_active) {}

  c10::DeviceIndex device() const {
    return search_key.device;
  }
  cudaStream_t stream() const {
    return search_key.stream;
  }
  size_t size() const {
    return search_key.size;
  }

  Block search_key;
  BlockPool* pool;
  size_t alloc_size;
  bool is_expandable_segments_active;
  Block* block{nullptr};
  StatTypes stat_types = {false};
  cudaError_t err{cudaSuccess};
  bool custom_allocator_failed{false};
  OomRejectionInfo oom_rejection_info;
};

// Note: cudaEventCreate when concurrently invoked from multiple threads can be
// very expensive (at least on certain device/driver combinations). Thus, we a)
// serialize event creation at a per-device level, and b) pool the events to
// avoid constantly calling cudaEventCreate/cudaEventDestroy. This results in
// significant improvements in multithreaded workloads with high allocation
// rates.
class EventPool {
 public:
  using Event = std::unique_ptr<cudaEvent_t, std::function<void(cudaEvent_t*)>>;
  // TODO: Explicit device count
  EventPool() : pools_(at::cuda::device_count()) {}

  Event get(c10::DeviceIndex device) {
    TORCH_INTERNAL_ASSERT(0 <= device);
    TORCH_INTERNAL_ASSERT(device < static_cast<int>(pools_.size()));
    auto& pool = pools_[device];
    auto destructor = [&pool](cudaEvent_t* event) {
      std::lock_guard<std::mutex> g(pool.mutex_);
      pool.event_pool_.push_back(std::unique_ptr<cudaEvent_t>(event));
    };

    // Try to acquire an event from the per-device pool.
    {
      std::lock_guard<std::mutex> g(pool.mutex_);
      if (!pool.event_pool_.empty()) {
        auto* event = pool.event_pool_.back().release();
        pool.event_pool_.pop_back();
        return Event(event, destructor);
      }
    }
    // otherwise, allocate a new event that will be returned to the pool on
    // destruction.
    auto new_ptr = std::make_unique<cudaEvent_t>();
    C10_CUDA_CHECK(
        cudaEventCreateWithFlags(new_ptr.get(), cudaEventDisableTiming));

    return Event(new_ptr.release(), destructor);
  }

  void empty_cache() {
    for (auto& pool : pools_) {
      std::lock_guard<std::mutex> g(pool.mutex_);
      pool.event_pool_.clear();
    }
  }

 private:
  struct PerDevicePool {
    alignas(hardware_destructive_interference_size) std::mutex mutex_;
    std::vector<std::unique_ptr<cudaEvent_t>> event_pool_;
  };
  std::vector<PerDevicePool> pools_;
};

// CUDA graphs helper
struct PrivatePool {
  explicit PrivatePool(
      MempoolId_t id,
      std::shared_ptr<CUDAAllocator> allocator = nullptr)
      : id(std::move(id)),
        allocator_(std::move(allocator)),
        large_blocks(/*small=*/false, this),
        small_blocks(/*small=*/true, this) {}
  PrivatePool(const PrivatePool&) = delete;
  PrivatePool(PrivatePool&&) = delete;
  PrivatePool& operator=(const PrivatePool&) = delete;
  PrivatePool& operator=(PrivatePool&&) = delete;
  ~PrivatePool() = default;

  MempoolId_t id{0, 0};
  // Number of live graphs using this pool
  int use_count{1};
  // Number of unfreed cudaMallocs made for this pool. When use_count and
  // cudaMalloc_count drop to zero, we can delete this PrivatePool from
  // graph_pools.
  int cudaMalloc_count{0};
  // Instead of maintaining private BlockPools here, I could stuff all blocks
  // (private or no) into the top-level large_blocks and small_blocks, and
  // distinguish private blocks by adding a "pool id" check above the stream
  // check in BlockComparator. BlockComparator is performance- critical though,
  // I'd rather not add more logic to it.
  std::shared_ptr<CUDAAllocator> allocator_;
  BlockPool large_blocks;
  BlockPool small_blocks;

 public:
  CUDAAllocator* allocator() {
    return allocator_.get();
  }
};

MempoolId_t BlockPool::owner_MempoolId() const {
  if (owner_PrivatePool) {
    return owner_PrivatePool->id;
  } else {
    return {0, 0};
  }
}

BlockState::BlockState(Block* block)
    : device(block->device),
      stream(block->stream),
      stream_uses(block->stream_uses),
      size(block->size),
      ptr(block->ptr),
      allocated(block->allocated),
      gc_count_base(block->gc_count_base) {
  TORCH_CHECK(
      block->event_count == 0,
      "Events should have synchronized when checkpointing block");
}

SegmentState::SegmentState(Block* head) {
  TORCH_INTERNAL_ASSERT(head->prev == nullptr && head->pool != nullptr);
  is_small = head->pool->is_small;

  for (Block* curr = head; curr != nullptr; curr = curr->next) {
    blocks.emplace_back(curr);
  }
}

PrivatePoolState::PrivatePoolState(
    MempoolId_t pool_id,
    const std::vector<Block*>& private_pool_head_blocks)
    : owner_id(std::move(pool_id)) {
  for (Block* head : private_pool_head_blocks) {
    segments.emplace_back(head);
  }
}

cudaError_t allocPrimitive(void** ptr, size_t size, AllocParams& p) {
  if (p.pool->owner_PrivatePool && p.pool->owner_PrivatePool->allocator()) {
    *ptr = p.pool->owner_PrivatePool->allocator()->raw_alloc_with_stream(
        size, p.stream());
    p.custom_allocator_failed = *ptr == nullptr;
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
  } else {
    return C10_CUDA_ERROR_HANDLED(cudaMalloc(ptr, size));
  }
}

cudaError_t cudaMallocMaybeCapturing(void** ptr, size_t size, AllocParams& p) {
  if (at::cuda::currentStreamCaptureStatusMayInitCtx() ==
      at::cuda::CaptureStatus::None) {
    return allocPrimitive(ptr, size, p);
  } else {
    // It's ok to capture cudaMallocs, as long as we never cudaFree those
    // addresses before replay.
    // Capturing cudaMalloc behaves nicely: it gives the graph new VA,
    // but is ignored (won't leakily allocate new memory) in replays.
    at::cuda::CUDAStreamCaptureModeGuard g{cudaStreamCaptureModeRelaxed};
    return allocPrimitive(ptr, size, p);
  }
}

using c10::RingBuffer;
} // anonymous namespace
} // namespace Native

static std::string reportProcessMemoryInfo(const cudaDeviceProp& prop) {
#ifdef PYTORCH_C10_DRIVER_API_SUPPORTED
  void* nvml_handle = DriverAPI::get_nvml_handle();
  if (!nvml_handle) {
    return "";
  }
  static bool nvml_init [[maybe_unused]] = []() {
    return NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_();
  }();
  if (!nvml_init) {
    TORCH_WARN_ONCE(
        "nvmlInit_v2 failed; omitting per-process memory info from CUDA "
        "out-of-memory messages.");
    return "";
  }

  // NOLINTNEXTLINE(*-c-arrays)
  char pci_id[80];
  snprintf(
      pci_id,
      sizeof(pci_id),
      NVML_DEVICE_PCI_BUS_ID_FMT,
      prop.pciDomainID,
      prop.pciBusID,
      prop.pciDeviceID);

  nvmlDevice_t nvml_device = nullptr;
  if (NVML_SUCCESS !=
      DriverAPI::get()->nvmlDeviceGetHandleByPciBusId_v2_(
          pci_id, &nvml_device)) {
    TORCH_WARN_ONCE(
        "nvmlDeviceGetHandleByPciBusId failed; omitting per-process memory "
        "info from CUDA out-of-memory messages.");
    return "";
  }

  std::vector<nvmlProcessInfo_v1_t> procs(8);
  unsigned int size = procs.size();
  nvmlReturn_t r{};
  while ((r = DriverAPI::get()->nvmlDeviceGetComputeRunningProcesses_(
              nvml_device, &size, procs.data())) ==
         NVML_ERROR_INSUFFICIENT_SIZE) {
    procs.resize(size);
  }
  if (NVML_SUCCESS != r) {
    TORCH_WARN_ONCE(
        "nvmlDeviceGetComputeRunningProcesses failed; omitting per-process "
        "memory info from CUDA out-of-memory messages. This is expected on "
        "platforms with partial NVML support such as Tegra/Jetson.");
    return "";
  }
  unsigned int self_pid = get_self_pid();
  std::stringstream ss;
  ss << "";
  for (auto i : c10::irange(size)) {
    auto& proc = procs[i];
    if (self_pid == proc.pid) {
      ss << "Including non-PyTorch memory, this process";
    } else {
      ss << "Process " << proc.pid;
    }
    ss << " has " << format_size(proc.usedGpuMemory) << " memory in use. ";
  }
  return std::move(ss).str();
#else
  return "";
#endif
}

namespace Native {

class DeviceCachingAllocator {
 private:
  using DeferredCustomFree = std::pair<std::shared_ptr<CUDAAllocator>, void*>;

  static void drain_deferred_custom_frees(
      std::vector<DeferredCustomFree> frees) {
    std::exception_ptr first_exception;
    for (auto& [allocator, ptr] : frees) {
      try {
        allocator->raw_delete(ptr);
      } catch (...) {
        if (!first_exception) {
          first_exception = std::current_exception();
        }
      }
    }
    if (first_exception) {
      std::rethrow_exception(first_exception);
    }
  }

  static void drain_deferred_custom_frees_noexcept(
      std::vector<DeferredCustomFree> frees) noexcept {
    try {
      drain_deferred_custom_frees(std::move(frees));
    } catch (const std::exception& e) {
      LOG(ERROR) << "Exception while releasing a custom CUDA MemPool: "
                 << e.what();
    } catch (...) {
      LOG(ERROR) << "Unknown exception while releasing a custom CUDA MemPool";
    }
  }

  void drain_deferred_custom_frees_outside_lock(
      std::unique_lock<std::recursive_mutex>& lock) {
    auto frees = std::exchange(deferred_custom_frees_, {});
    if (frees.empty()) {
      return;
    }
    auto relock = c10::make_scope_exit([&]() { lock.lock(); });
    lock.unlock();
    drain_deferred_custom_frees_noexcept(std::move(frees));
  }

  // lock around all operations
  mutable std::recursive_mutex mutex;

  // Custom frees selected while holding mutex. A drain must exchange this into
  // a local batch before unlocking so another thread cannot steal or append to
  // the batch being freed.
  std::vector<DeferredCustomFree> deferred_custom_frees_;

  // device statistics
  DeviceStats stats;

  c10::DeviceIndex device_id;

  // unallocated cached blocks larger than 1 MB
  BlockPool large_blocks;

  // unallocated cached blocks 1 MB or smaller
  BlockPool small_blocks;

  // allocated or in use by a stream. Holds all active allocations,
  // whether they came from graph_pools or one of the BlockPools above.
  ska::flat_hash_set<Block*> active_blocks;

  // Active pool-diversion scopes. Each entry routes allocations matching
  // its filter into a private mempool. Populated by beginAllocateToPool /
  // endAllocateToPool from any caller that wants such routing — including
  // CUDAGraph capture, torch.cuda.use_mem_pool, ProcessGroupNCCL
  // registration, inductor cudagraph_trees warmup, and the allocator's own
  // try_mempool_fallback. Note: a non-empty list does NOT imply an active
  // CUDA stream capture; for that, see capture_tracker_ below.
  // Most of the time it's empty, so malloc can short-circuit on the hot path.
  std::vector<std::pair<MempoolId_t, std::function<bool(cudaStream_t)>>>
      allocation_scopes_;

  // Graph-specific capture state. CCA retains ownership of allocator Blocks.
  CUDAGraphMemory::CaptureTracker capture_tracker_;

  // tracks which pools we can use as a last resort before ooming
  ska::flat_hash_set<MempoolId_t, MempoolIdHash> use_on_oom_pools;

  // tracks which pools should not split a segment
  ska::flat_hash_set<MempoolId_t, MempoolIdHash> no_split_pools;

  // Map of blocks whose freeing is deferred until after CUDA graph capture.
  //   - Key: Block* to be freed.
  //   - Value: List of "empty nodes" inserted as free markers during capture.
  //     If the vector is empty, the block must always be deferred until capture
  //     ends.
  ska::flat_hash_map<Block*, std::vector<cudaGraphNode_t>> deferred_blocks;

  // Incremental reverse-traversal state cached per graph.
  // We never re-traverse nodes we've already seen
  struct GraphReuseContext {
    ska::flat_hash_map<cudaStream_t, ska::flat_hash_set<cudaGraphNode_t>>
        visited;
  };
  ska::flat_hash_map<MempoolId_t, CaptureId_t, MempoolIdHash>
      mempool_to_capture_id;
  ska::flat_hash_map<CaptureId_t, GraphReuseContext> graph_reuse_context;

  // outstanding cuda events
  ska::flat_hash_map<
      cuda::CUDAStream,
      std::deque<std::pair<EventPool::Event, Block*>>>
      cuda_events;

  // record used memory.
  size_t total_allocated_memory = 0;

  // Pages unmapped by the recycler, waiting for the mapping that follows it.
  // Empty outside try_allocate_expandable_block.
  ExpandableSegment::SparePages recycled_pages_;

  // Blocks whose pages were handed to a new mapping by alias_block while
  // their own addresses stay mapped. Each is allocated, so nothing merges into
  // or maps over it, until its fence, recorded on its stream when its pages
  // were taken, completes and the address is unmapped.
  struct AliasedBlock {
    Block* block;
    EventPool::Event fence;
  };
  std::vector<AliasedBlock> aliased_blocks_;
  // Lifetime high-water of allocated bytes. Unlike stats.allocated_bytes peak,
  // resetPeakStats() does not touch it, since telemetry calls that every
  // reporting interval.
  size_t allocated_high_water_{0};
  // Same, for the large pool only: the budget leaves the small pool out.
  size_t large_allocated_high_water_{0};
  // Last cudaMemGetInfo sample, for the headroom check.
  size_t headroom_device_total_{0};
  size_t headroom_other_used_{0};

  cudaDeviceProp device_prop{};

  // maximum amount of memory that device is allowed to
  // allocate. This is set iff memory fraction is less than 1
  std::optional<size_t> allowed_memory_maximum{std::nullopt};

  // all live expandable segments
  std::vector<ExpandableSegment*> expandable_segments_;
  std::vector<c10::DeviceIndex> devices_with_peer_access_;

  bool record_history = false;
  std::unordered_set<TraceEntry::Action> skip_actions_list;

  std::atomic<CreateContextFn> context_recorder_;
  RecordContext record_context_ = RecordContext::NEVER;

  // Ring buffer for memory snapshot TraceEntry's
  RingBuffer<TraceEntry> alloc_buffer;

  // Members specific to CUDA graphs

  // Private pools for CUDA graphs
  ska::flat_hash_map<MempoolId_t, std::unique_ptr<PrivatePool>, MempoolIdHash>
      graph_pools;
  // Pools no longer referenced by any graph. Their BlockPools are eligible for
  // free_blocks. Can't be a vector or deque because we might erase entries in
  // any order. Could be an std::list, but we don't care much, access and
  // insert/erase are rare.
  ska::flat_hash_map<MempoolId_t, PrivatePool*, MempoolIdHash>
      graph_pools_freeable;

  // XXX - maybe we should generalize and have multiple events
  std::vector<OutOfMemoryObserver> oom_observers_;
  std::vector<OomRejectionObserver> oom_rejection_observers_;

  std::vector<AllocatorTraceTracker> trace_trackers_;

  // mapping from block to a stream_set, containing streams on which the block
  // was used while cudagraph capturing
  std::unordered_map<Block*, stream_set> block_to_cudagraph_stream_uses;

  // thread local compile context for each device
  static thread_local std::stack<std::string> compile_context;

  // Thread local user metadata recorded on memory history trace entries.
  // Note: being a static member, this is per-thread process-wide state, NOT
  // per-device state; setUserMetadata on any DeviceCachingAllocator instance
  // affects trace entries for all devices used by the calling thread. This is
  // intentional: metadata labels a region of source code, not a device.
  static thread_local std::string user_metadata;

  // Tag recorded as internal_metadata_ on trace entries emitted while it is
  // set (see malloc_with_address). Guarded by mutex, which the setter holds
  // across the tagged region.
  std::string internal_metadata_tag;

 public:
  explicit DeviceCachingAllocator(c10::DeviceIndex id)
      : device_id(id),
        large_blocks(/*small=*/false),
        small_blocks(/*small=*/true) {
    C10_CUDA_CHECK(cudaGetDeviceProperties(&device_prop, id));

    setMemoryFraction(CUDAAllocatorConfig::per_process_memory_fraction());
    stats.max_split_size =
        static_cast<int64_t>(AcceleratorAllocatorConfig::max_split_size());
    context_recorder_.store(nullptr);
  }

  void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t alloc_buffer_max_entries,
      RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    TORCH_CHECK(when == RecordContext::NEVER || context_recorder);
    record_history = enabled;

    // Convert string list to action enum set
    skip_actions_list.clear();
    for (const auto& action_str : skip_actions) {
      auto action = parseTraceEntryAction(action_str);
      skip_actions_list.insert(action);
    }

    context_recorder_.store(record_history ? context_recorder : nullptr);
    alloc_buffer.setMaxEntries(alloc_buffer_max_entries);
    record_context_ = enabled ? when : RecordContext::NEVER;
    if (!enabled || clearHistory) {
      alloc_buffer.clear();
    }
  }

  bool isHistoryEnabled() const {
    return record_history;
  }

  void pushCompileContext(std::string& md) {
    compile_context.push(md);
  }

  void popCompileContext() {
    if (!compile_context.empty()) {
      compile_context.pop();
    }
  }

  void setUserMetadata(const std::string& metadata) {
    user_metadata = metadata;
  }

  std::string getUserMetadata() {
    return user_metadata;
  }

  void annotateMemory(Block* block, const std::string& metadata) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    record_trace(
        TraceEntry::ANNOTATE,
        int64_t(block->ptr),
        block->requested_size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        maybeGatherContext(RecordContext::ALLOC),
        metadata);
  }

  bool checkPoolLiveAllocations(
      MempoolId_t mempool_id,
      const std::unordered_set<void*>& expected_live_allocations) const {
    std::unique_lock<std::recursive_mutex> lock(mutex);

    PrivatePool* pool = nullptr;
    auto pool_it = graph_pools.find(mempool_id);
    TORCH_CHECK(pool_it != graph_pools.end(), "Could not find pool of id");
    pool = pool_it->second.get();

    TORCH_INTERNAL_ASSERT(pool != nullptr);

    size_t allocated_pool_blocks = 0;

    for (Block* b : active_blocks) {
      TORCH_INTERNAL_ASSERT(b != nullptr);
      TORCH_INTERNAL_ASSERT(b->pool != nullptr);
      if (b->allocated && b->pool->owner_PrivatePool == pool) {
        if (!expected_live_allocations.contains(b->ptr)) {
          return false;
        }

        allocated_pool_blocks += 1;
      }
    }

    return allocated_pool_blocks == expected_live_allocations.size();
  }

  void attachOutOfMemoryObserver(OutOfMemoryObserver observer) {
    oom_observers_.emplace_back(std::move(observer));
  }

  void attachOomRejectionObserver(OomRejectionObserver observer) {
    oom_rejection_observers_.emplace_back(std::move(observer));
  }

  void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    trace_trackers_.emplace_back(std::move(tracker));
  }

  // Must be called outside of `mutex` or deadlocks are possible with Python
  std::shared_ptr<GatheredContext> maybeGatherContext(RecordContext level) {
    if (record_context_ < level) {
      return nullptr;
    }
    return context_recorder_.load()();
  }

  Block* get_free_block_containing_address(
      BlockPool& pool,
      size_t size,
      cudaStream_t stream,
      void* addr) {
    const auto requested_addr = reinterpret_cast<uintptr_t>(addr);
    Block search_key(device_id, stream, 0);
    search_key.ptr = addr;
    auto it = pool.blocks_by_addr.upper_bound(&search_key);
    if (it == pool.blocks_by_addr.begin()) {
      return nullptr;
    }
    --it;
    if ((*it)->stream != stream) {
      return nullptr;
    }
    Block* block = *it;
    const auto block_begin = reinterpret_cast<uintptr_t>(block->ptr);
    // check block_begin <= requested_addr < requested_addr + size <=
    // block_begin + block->size
    if (requested_addr < block_begin) {
      return nullptr;
    }
    // use offset to avoid overflow or underflow
    const auto offset = requested_addr - block_begin;
    if ((offset > block->size) || (size > block->size - offset)) {
      return nullptr;
    }
    pool.erase_from_blocks(block);
    return block;
  }

  void prepare_for_malloc(
      const std::shared_ptr<GatheredContext>& context,
      cudaStream_t stream,
      bool has_active_captures) {
    // Deferred frees span streams; a noncapturing request must not drain them.
    if (!has_active_captures) [[likely]] {
      // Processes end-of-life events for outstanding allocations used on
      // multiple streams (checks if their GPU-side uses are complete and
      // recycles their memory if so)
      //
      // Q. Why skip process_events if a graph capture might be underway?
      // A. process_events involves cudaEventQueries, illegal during CUDA graph
      //    capture.
      //    Dumb simple solution: defer reclaiming these allocations until after
      //    capture. Cross-stream memory use is uncommon, so the deferral's
      //    effect on memory use during capture should be small.
      //
      // Note: user mempools (via use_mem_pool) are also in allocation_scopes_
      // but do NOT involve graph capture, so process_events is safe for them.
      process_events(context);
    } else {
      if (CUDAAllocatorConfig::graph_capture_record_stream_reuse()) {
        // We check if there is some block that is safe to reuse on this stream
        free_safe_blocks_in_capture(context, stream);
      }
    }
  }

  // All public methods (except the above) acquire the allocator mutex.
  // Thus, do not call a public method from another public method.

  Block* malloc(size_t orig_size, cudaStream_t stream) {
    // done outside the lock because we don't know what locks the recorder needs
    // to have...
    auto context = maybeGatherContext(RecordContext::STATE);
    std::unique_lock<std::recursive_mutex> lock(mutex);
    // On exceptional exits, detach the pending queue while the mutex is still
    // held, then invoke the external frees after unlocking.
    auto deferred_free_cleanup = c10::make_scope_exit([&]() noexcept {
      if (!lock.owns_lock()) {
        return;
      }
      auto frees = std::exchange(deferred_custom_frees_, {});
      lock.unlock();
      drain_deferred_custom_frees_noexcept(std::move(frees));
    });

    const bool has_active_captures =
        C10_UNLIKELY(capture_tracker_.hasActiveCaptures());
    const auto allocation_context = has_active_captures
        ? capture_tracker_.allocationContext(stream)
        : CUDAGraphMemory::AllocationContext{};
    const cudaStream_t block_reuse_stream =
        has_active_captures ? capture_tracker_.reuseStream(stream) : stream;
    prepare_for_malloc(context, stream, has_active_captures);

    size_t size = round_size(orig_size);
    auto& pool = get_pool(size, stream);
    const size_t alloc_size = get_allocation_size(size);
    bool active_user_pool =
        pool.owner_PrivatePool && pool.owner_PrivatePool->allocator();
    // The expandable segments are only active on the default pool.
    bool is_expandable_segments_active =
        CUDAAllocatorConfig::expandable_segments() && !active_user_pool;
    AllocParams params(
        device_id,
        size,
        block_reuse_stream,
        &pool,
        alloc_size,
        is_expandable_segments_active);
    params.stat_types = get_stat_types_for_pool(pool);

#if TORCH_HAVE_SDT
    // `allocated` is cumulative, so its delta is the memory newly reserved by
    // this call even if the retry path below releases cached blocks.
    const auto& reserved_stat =
        stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)];
    const int64_t reserved_before = reserved_stat.allocated;
#endif

    // First, try to get a block from the existing pool.
    bool block_found =
        // Search pool
        get_free_block(params)
        // Trigger callbacks and retry search
        || (trigger_free_memory_callbacks(params) && get_free_block(params));

    // Can't reuse an existing block; try to get a new one.
    if (!block_found) {
      // Do garbage collection if the flag is set. Not during graph capture:
      // cudaFree invalidates it.
      if (allowed_memory_maximum.has_value() &&
          AcceleratorAllocatorConfig::garbage_collection_threshold() > 0.0 &&
          !is_capture_context()) [[unlikely]] {
        garbage_collect_cached_blocks(context);
        drain_deferred_custom_frees_outside_lock(lock);
      }

      // Attempt allocate
      // WARNING: alloc_block may release the allocator lock when calling
      // cudaMalloc. So far this function has not modified allocator state, but
      // keep in mind that any observed allocator state may change across calls
      // to alloc_block since it may release the lock.
      block_found = alloc_block(params, false, context, lock);

      // If allocation was rejected by OOM policy, skip retry chain and fail
      // immediately
      if (!block_found && params.oom_rejection_info.rejected) {
        // Skip retry chain - will be handled below in the !block_found path
      } else if (!block_found) {
        // Normal retry chain: try various strategies to free memory and retry
        // Try to use memory pools that have opted in as overflow before
        // expensive memory freeing operations.
        block_found = try_mempool_fallback(
            params, size, stream, device_id, alloc_size, stats);

        // Free enough available cached blocks to satisfy alloc and retry.
        if (!block_found &&
            release_available_cached_blocks(params, context, lock)) {
          block_found = alloc_block(params, false, context, lock);
        }

        // Free all non-split cached blocks and retry alloc. Only skip this
        // during actual graph capture; user mempools should be able to reclaim
        // cached memory.
        if (!block_found && C10_LIKELY(!is_capture_context())) {
          release_cached_blocks(context, {0, 0});
          drain_deferred_custom_frees_outside_lock(lock);
          block_found = alloc_block(params, true, context, lock);
        }
      }
    }

    if (!block_found) {
      // For any error code other than cudaErrorMemoryAllocation,
      // alloc_block should have thrown an exception already.
      TORCH_INTERNAL_ASSERT(params.err == cudaErrorMemoryAllocation);

      // Handle OOM rejection separately - return nullptr instead of throwing
      // This allows callers to handle rejection gracefully without crashing
      if (params.oom_rejection_info.rejected) {
        if (!oom_rejection_observers_.empty()) {
          auto observers_local = oom_rejection_observers_;
          auto rejection_info = params.oom_rejection_info;
          auto device = device_id;

          // Release lock before dispatching observers
          lock.unlock();

          // Dispatch observers asynchronously to minimize latency impact on
          // rejection path
          std::thread([observers_local = std::move(observers_local),
                       rejection_info,
                       device]() {
            try {
              for (const auto& observer : observers_local) {
                observer(
                    device,
                    rejection_info.alloc_size,
                    rejection_info.total_allocated,
                    rejection_info.device_total);
              }
            } catch (const std::exception& e) {
              LOG(ERROR) << "Exception in OOM rejection observer: " << e.what();
            } catch (...) {
              LOG(ERROR) << "Unknown exception in OOM rejection observer";
            }
          }).detach();
        } else {
          lock.unlock();
        }

        return nullptr;
      }

      size_t device_free = 0;
      size_t device_total = 0;
      C10_CUDA_CHECK(cudaMemGetInfo(&device_free, &device_total));
      std::string allowed_info;

      if (allowed_memory_maximum.has_value()) {
        allowed_info =
            format_size(allowed_memory_maximum.value()) + " allowed; ";
      }

      std::string proc_info = reportProcessMemoryInfo(device_prop);

      record_trace(
          TraceEntry::OOM,
          device_free,
          params.size(),
          params.stream(),
          params.device(),
          params.pool->owner_MempoolId(),
          std::move(context));
      stats.num_ooms += 1;

      c10::reportOutOfMemoryToProfiler(
          static_cast<int64_t>(size),
          stats.allocated_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
              .current,
          stats.reserved_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
              .current,
          c10::Device(c10::DeviceType::CUDA, device_id));

      auto allocated_bytes =
          stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)]
              .current;
      auto reserved_bytes =
          stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)]
              .current;
      auto observers_local = oom_observers_;

      size_t allocated_in_private_pools = 0;
      auto get_size_block = [](const BlockPool& pool) {
        size_t res = 0;
        for (const auto& block : pool.blocks) {
          res += block->size;
        }
        return res;
      };
      for (const auto& p : graph_pools) {
        allocated_in_private_pools += get_size_block(p.second->large_blocks);
        allocated_in_private_pools += get_size_block(p.second->small_blocks);
      }

      std::string private_pool_msg;

      if (allocated_in_private_pools > 0) {
        private_pool_msg = "with " + format_size(allocated_in_private_pools) +
            " allocated in private pools (e.g., CUDA Graphs), ";
      }

      // Make sure we do not have the device lock before calling our
      // observers which might need hold the GIL
      // It is safe to release at this point because will no longer
      // be reading any allocator state.

      lock.unlock();

      for (const auto& obs : observers_local) {
        obs(device_id,
            alloc_size,
            allowed_memory_maximum.value_or(device_total),
            device_free);
      }

      // "total capacity": total global memory on GPU
      // "allowed": memory is allowed to use, which set by fraction.
      // "already allocated": memory allocated by the program using the
      //                      caching allocator
      // "free": free memory as reported by the CUDA API
      // "cached": memory held by the allocator but not used by the program
      //
      // The "allocated" amount  does not include memory allocated outside
      // of the caching allocator, such as memory allocated by other programs
      // or memory held by the driver.
      //
      // The sum of "allocated" + "free" + "cached" may be less than the
      // total capacity due to memory held by the driver and usage by other
      // programs.
      //
      // Note that at this point free_cached_blocks has already returned all
      // possible "cached" memory to the driver. The only remaining "cached"
      // memory is split from a larger block that is partially in-use.
      //
      // With expandable segments a single allocation cannot span segments, so a
      // request larger than this stream's per-segment reserve fails even when
      // the device has room -- which is otherwise baffling, since the message
      // above will report plenty free. Only advise raising the reserve when the
      // request would actually fit on the device; for a genuinely oversized
      // request the reserve is not the problem.
      std::string expandable_reserve_msg;
      if (CUDAAllocatorConfig::expandable_segments() &&
          alloc_size <= device_prop.totalGlobalMem) {
        const std::string reserve_class =
            getExpandableSegmentReserveClassForStream(stream);
        const size_t total = device_prop.totalGlobalMem;
        const size_t reserve = CUDAAllocatorConfig::clamp_reserve_bytes(
            CUDAAllocatorConfig::expandable_segments_reserve_decision(
                reserve_class, total),
            total + total / 8);
        if (reserve < alloc_size) {
          expandable_reserve_msg =
              " This allocation exceeds the expandable-segment reserve of " +
              format_size(reserve) +
              (reserve_class.empty()
                   ? std::string(" for this stream")
                   : " for stream reserve class '" + reserve_class + "'") +
              ", and a single allocation cannot span expandable segments."
              " Raise PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve or"
              " expandable_segments_reserve_by_class (or unset it) so that a"
              " segment is at least " +
              format_size(alloc_size) + ".";
        }
      }
      TORCH_CHECK_WITH(
          OutOfMemoryError,
          false,
          "CUDA out of memory. Tried to allocate ",
          format_size(alloc_size),
          ". GPU ",
          static_cast<int>(device_id),
          " has a total capacity of ",
          format_size(device_total),
          " of which ",
          format_size(device_free),
          " is free. ",
          proc_info,
          allowed_info,
          "Of the allocated memory ",
          format_size(allocated_bytes + allocated_in_private_pools),
          " is allocated by PyTorch, ",
          private_pool_msg,
          "and ",
          format_size(
              reserved_bytes - allocated_bytes - allocated_in_private_pools),
          " is reserved by PyTorch but unallocated.",
          CUDAAllocatorConfig::expandable_segments()
              // Suppressed when the reserve-specific hint below applies: that
              // one says to RAISE the reserve, so the generic "you may be
              // over-reserving, reduce it" advice would contradict it.
              ? (!expandable_reserve_msg.empty()
                     ? ""
                     : " expandable_segments is enabled. If instead the process"
                       " is running out of virtual address space (VSZ),"
                       " expandable segments may be over-reserving VA (each"
                       " segment reserves ~9/8 of device memory, times the"
                       " number of streams); reduce it via"
                       " PYTORCH_CUDA_ALLOC_CONF expandable_segments_reserve /"
                       " expandable_segments_reserve_by_class.")
              : " If reserved but unallocated memory is large try setting"
                " PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid"
                " fragmentation.  See documentation for Memory Management "
                " (https://docs.pytorch.org/docs/stable/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)",
          expandable_reserve_msg,
          params.custom_allocator_failed
              ? " The custom allocator backing this MemPool returned nullptr."
                " Check preceding allocator warnings or logs for the underlying"
                " cause. This can indicate an allocator-specific error or memory"
                " constraint, even when device-wide free memory is available."
              : "");
    }

    bool split_remainder = should_split(
        params.block, params.size(), params.is_expandable_segments_active);
    Block* block = alloc_found_block(
        params, orig_size, std::move(context), split_remainder);
#if TORCH_HAVE_SDT
    if (TORCH_SDT_IS_ENABLED(gpu_reserved_memory_increase)) {
      const int64_t reserved_increase =
          reserved_stat.allocated - reserved_before;
      if (reserved_increase > 0) {
        TORCH_SDT_WITH_SEMAPHORE(
            gpu_reserved_memory_increase,
            block->ptr,
            device_id,
            orig_size,
            size,
            reserved_increase,
            reinterpret_cast<uintptr_t>(stream));
      }
    }
#endif
    if (has_active_captures) {
      capture_tracker_.recordAllocation(block, allocation_context);
    }
    return block;
  }

  Block* mallocWithAddress(size_t orig_size, cudaStream_t stream, void* addr) {
    const auto requested_addr = reinterpret_cast<uintptr_t>(addr);
    TORCH_CHECK(
        requested_addr % kMinBlockSize == 0,
        "mallocWithAddress: addr must be aligned to kMinBlockSize (",
        kMinBlockSize,
        " bytes), got ",
        addr);

    // done outside the lock because we don't know what locks the recorder needs
    // to have.
    auto context = maybeGatherContext(RecordContext::STATE);
    std::unique_lock<std::recursive_mutex> lock(mutex);
    const bool has_active_captures =
        C10_UNLIKELY(capture_tracker_.hasActiveCaptures());
    const auto allocation_context = has_active_captures
        ? capture_tracker_.allocationContext(stream)
        : CUDAGraphMemory::AllocationContext{};
    prepare_for_malloc(context, stream, has_active_captures);

    const size_t size = round_size(orig_size);
    const cudaStream_t block_reuse_stream =
        has_active_captures ? capture_tracker_.reuseStream(stream) : stream;

    // The same block pool is used for both prefix block and requested block.
    // Prefix block may have a significantly larger size than requested block
    // when multiple small blocks coalesced into a large prefix block.
    auto& pool = get_pool(size, stream);
    Block* containing_block =
        get_free_block_containing_address(pool, size, block_reuse_stream, addr);
    if (!containing_block) {
      return nullptr;
    }

    const bool active_user_pool =
        pool.owner_PrivatePool && pool.owner_PrivatePool->allocator();
    const bool is_expandable_segments_active =
        CUDAAllocatorConfig::expandable_segments() && !active_user_pool;
    const auto stat_types = get_stat_types_for_pool(pool);
    const auto block_begin = reinterpret_cast<uintptr_t>(containing_block->ptr);
    const size_t prefix_size = requested_addr - block_begin;

    // mallocWithAddress may allocate both prefix block and requested block,
    // and free prefix block later. This adds a fake malloc/free pair for
    // prefix block. Tag the resulting trace entries for better memory
    // visualization, without touching the user-set metadata.
    internal_metadata_tag = "mallocWithAddress";
    auto clear_internal_metadata =
        c10::make_scope_exit([this]() { internal_metadata_tag.clear(); });

    Block* prefix_block = nullptr;
    Block* requested_source = containing_block;
    if (prefix_size > 0) {
      AllocParams prefix_params(
          device_id,
          prefix_size,
          block_reuse_stream,
          &pool,
          get_allocation_size(prefix_size),
          is_expandable_segments_active);
      prefix_params.stat_types = stat_types;
      prefix_params.block = containing_block;
      prefix_block = alloc_found_block(
          prefix_params,
          prefix_size,
          context,
          true /* always split for prefix */);
      requested_source = prefix_block->next;
      // alloc_found_block re-inserts the split remainder into the pool. We have
      // to manually erase the requested_source.
      pool.erase_from_blocks(requested_source);
    }

    AllocParams requested_params(
        device_id,
        size,
        block_reuse_stream,
        &pool,
        get_allocation_size(size),
        is_expandable_segments_active);
    requested_params.stat_types = stat_types;
    requested_params.block = requested_source;
    bool split_remainder =
        should_split(requested_source, size, is_expandable_segments_active);
    Block* requested_block = alloc_found_block(
        requested_params, orig_size, std::move(context), split_remainder);
    if (prefix_block) {
      free_locked(prefix_block, nullptr);
    }
    if (has_active_captures) {
      capture_tracker_.recordAllocation(requested_block, allocation_context);
    }
    return requested_block;
  }

  bool try_mempool_fallback(
      AllocParams& params,
      size_t size,
      cudaStream_t stream,
      c10::DeviceIndex device_idx,
      size_t alloc_size,
      DeviceStats& device_stats) {
    bool block_found = false;
    // if already trying to use a mempool, then just oom
    bool active_pool = params.pool->owner_PrivatePool;
    if (!active_pool) {
      for (MempoolId_t mempool_id : use_on_oom_pools) {
        auto tid = std::this_thread::get_id();
        auto filter = [tid](cudaStream_t) {
          return std::this_thread::get_id() == tid;
        };
        beginAllocateToPool(mempool_id, filter);
        auto& mempool = get_pool(size, stream);
        AllocParams mempool_params(
            device_idx, size, stream, &mempool, alloc_size, false);
        mempool_params.stat_types = get_stat_types_for_pool(mempool);
        block_found = get_free_block(mempool_params);
        endAllocateToPool(mempool_id);
        releasePool(mempool_id);
        if (block_found) {
          params = mempool_params;
          break;
        }
      }
    }
    return block_found;
  }

  Block* alloc_found_block(
      const AllocParams& params,
      size_t orig_size,
      std::shared_ptr<GatheredContext> context,
      bool split_remainder) {
    auto size = params.size();
    auto device = params.device();
    auto pool = params.pool;
    auto stream = params.stream();

    TORCH_INTERNAL_ASSERT(
        params.err == cudaSuccess && params.block != nullptr &&
        params.block->ptr != nullptr);
    Block* block = params.block;
    Block* remaining = nullptr;

    const bool already_split = block->is_split();
    if (split_remainder) {
      remaining = block;

      block = new Block(device, stream, size, pool, block->ptr);
      block->expandable_segment_ = remaining->expandable_segment_;
      block->registration_counter = remaining->registration_counter;
      block->prev = remaining->prev;
      if (block->prev) {
        block->prev->next = block;
      }
      block->next = remaining;

      remaining->prev = block;
      remaining->ptr = static_cast<char*>(remaining->ptr) + size;
      remaining->size -= size;
      // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
      bool inserted = pool->insert_into_blocks(remaining).second;
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(inserted);

      if (already_split && !block->expandable_segment_) {
        // An already-split inactive block is being shrunk by size bytes.
        decrease_stat_array(
            stats.inactive_split_bytes, block->size, params.stat_types);
      } else if (!block->expandable_segment_) {
        // A new split inactive block is being created from a previously unsplit
        // block, size remaining->size bytes.
        for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
          stats.inactive_split_bytes[stat_type].increase(remaining->size);
          stats.inactive_split[stat_type].increase(1);
        });
      }

    } else if (already_split && !block->expandable_segment_) {
      // An already-split block is becoming active
      for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
        stats.inactive_split_bytes[stat_type].decrease(block->size);
        stats.inactive_split[stat_type].decrease(1);
      });
    }

    block->allocated = true;
    block->requested_size = orig_size;
    block->capture_id = capture_tracker_.hasActiveCaptures()
        ? captureIdMayInitCtx(stream).value_or(0)
        : 0;

    block->context_when_allocated = std::move(context);
    record_trace(
        TraceEntry::ALLOC,
        int64_t(block->ptr),
        orig_size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        block->context_when_allocated);

    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
    bool inserted = active_blocks.insert(block).second;
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(inserted);

    for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
      stats.allocation[stat_type].increase(1);
      stats.allocated_bytes[stat_type].increase(block->size);
      stats.active[stat_type].increase(1);
      stats.active_bytes[stat_type].increase(block->size);
      stats.requested_bytes[stat_type].increase(block->requested_size);
    });
    if (block->size >= AcceleratorAllocatorConfig::max_split_size())
      stats.oversize_allocations.increase(1);
    allocated_high_water_ = std::max(allocated_high_water_, current_allocated());
    large_allocated_high_water_ = std::max(
        large_allocated_high_water_, large_pool_stat(stats.allocated_bytes));

    auto allocated_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.allocated_bytes);
    allocated_bytes_gauge.record(
        stats.allocated_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    c10::reportMemoryUsageToProfiler(
        block->ptr,
        static_cast<int64_t>(block->size),
        stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        c10::Device(c10::DeviceType::CUDA, device));

    return block;
  }

  struct CaptureInfo {
    cudaGraph_t graph{};
    CaptureId_t capture_id{0};
    const cudaGraphNode_t* terminals{nullptr};
    size_t num_terminals{0};
    cudaStreamCaptureStatus status{cudaStreamCaptureStatusNone};
  };

  CaptureInfo stream_get_capture_info(cudaStream_t stream) const {
    CaptureInfo info{};
#if (defined(CUDA_VERSION) && CUDA_VERSION >= 13000)
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo(
        stream,
        &info.status,
        &info.capture_id,
        &info.graph,
        &info.terminals,
        nullptr,
        &info.num_terminals));
#else
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(
        stream,
        &info.status,
        &info.capture_id,
        &info.graph,
        &info.terminals,
        &info.num_terminals));
#endif
    return info;
  }

  // Record "free marker" of the CUDA graph for all streams that
  // have used the block, including the allocation stream. These nodes mark the
  // last use of the block in the capture graph. Returns a vector of the
  // inserted nodes, or an empty vector if any stream is not capturing.
  std::vector<cudaGraphNode_t> record_free_markers(Block* block) {
    // Is is possible to have the same marker recorded multiple times, so we use
    // a set to avoid duplicates
    ska::flat_hash_set<cudaGraphNode_t> markers;
    cudaGraph_t owning_graph = nullptr;

    auto try_record = [&](cudaStream_t s) -> bool {
      auto info = stream_get_capture_info(s);
      if (info.status == cudaStreamCaptureStatusNone) {
        return false; // not capturing on this stream -> must defer
      }

      if (owning_graph == nullptr) {
        owning_graph = info.graph;
      }
      TORCH_INTERNAL_ASSERT(
          info.graph == owning_graph,
          "All streams in the same capture should agree on the graph");

      // Use current terminals as the free markers for the stream
      for (const auto i : c10::irange(info.num_terminals)) {
        auto terminal = info.terminals[i];
        markers.insert(terminal);
      }
      owning_graph = info.graph; // all streams in the same capture should agree
      return true;
    };

    // If any stream is not currently capturing, return an empty node vector.
    // An empty vector indicates that the block should be deferred for freeing
    // until after capture.

    // Allocation stream
    if (!try_record(block->stream)) {
      return {};
    }
    // Any extra streams that used this block
    for (const auto& s : block->stream_uses) {
      if (!try_record(s.stream())) {
        return {};
      }
    }
    return std::vector<cudaGraphNode_t>(markers.begin(), markers.end());
  }

  // Returns the set of "reusable" free markers in the current
  // CUDA graph capture. A free marker is considered reusable if it is a
  // predecessor of every terminal node.
  // This ensures that all future captured work will occur after the free
  // marker, making it safe to reuse.
  void update_visited(
      const CaptureInfo& info,
      ska::flat_hash_set<cudaGraphNode_t>& visited) {
    // This is the versioned cudaGraphNodeGetDependencies helper function.
    auto node_get_dependencies =
        [](cudaGraphNode_t n, cudaGraphNode_t* deps, size_t* count) -> void {
#if (defined(CUDA_VERSION) && CUDA_VERSION >= 13000)
      if (deps == nullptr) {
        C10_CUDA_CHECK(cudaGraphNodeGetDependencies(n, deps, nullptr, count));
      } else {
        SmallVector<cudaGraphEdgeData> edgeData;
        edgeData.resize(*count);
        C10_CUDA_CHECK(
            cudaGraphNodeGetDependencies(n, deps, edgeData.data(), count));
      }
#else
      C10_CUDA_CHECK(cudaGraphNodeGetDependencies(n, deps, count));
#endif
    };

    // Helper to retrieve all parent nodes (dependencies) of a given node.
    auto get_parents =
        [&](cudaGraphNode_t node) -> std::vector<cudaGraphNode_t> {
      size_t count = 0;

      node_get_dependencies(node, nullptr, &count);
      std::vector<cudaGraphNode_t> out(count);
      if (count) {
        node_get_dependencies(node, out.data(), &count);
        out.resize(count);
      }
      return out;
    };

    // For each terminal node, perform a reverse DFS to count, for each free
    // marker, how many terminals it can reach (i.e., for how many terminals it
    // is a predecessor). A free marker is reusable if it is a predecessor of
    // all terminal nodes.
    std::deque<cudaGraphNode_t> dfs;
    for (const auto i : c10::irange(info.num_terminals)) {
      dfs.push_back(info.terminals[i]);
    }

    while (!dfs.empty()) {
      auto v = dfs.back();
      dfs.pop_back();

      if (visited.count(v)) {
        continue;
      }
      visited.insert(v);

      auto parents = get_parents(v);
      for (auto p : parents) {
        dfs.push_back(p);
      }
    }
  }

  // A block is considered reusable during CUDA graph capture if every free
  // marker associated with the block is a predecessor of every
  // terminal node.
  //
  // This ensures that any new operation added to the graph will be attached
  // after all terminal nodes, which themselves are after all free markers. As a
  // result, all future work is guaranteed to occur after the block's last use
  // on every stream, so the block's previous lifetime ends before any new
  // lifetime begins. This check relies solely on the DAG topology and does not
  // require event queries, making it safe to use during capture.
  void free_safe_blocks_in_capture(
      const std::shared_ptr<GatheredContext>& context,
      cudaStream_t stream) {
    auto info = stream_get_capture_info(stream);

    // If there are no reusable empty nodes (e.g., not currently capturing),
    // there is nothing to do.
    if (info.status == cudaStreamCaptureStatusNone || info.num_terminals == 0) {
      return;
    }
    if (graph_reuse_context.find(info.capture_id) ==
        graph_reuse_context.end()) {
      bool found = false;
      // Search allocation_scopes_ in LIFO order.
      for (auto& [pool_id, scope] : std::views::reverse(allocation_scopes_)) {
        if (scope(stream)) {
          auto graph_pool = graph_pools.find(pool_id);
          TORCH_INTERNAL_ASSERT(
              graph_pool != graph_pools.end(),
              "Could not find graph pool for capture.");
          auto mempool_id = graph_pool->first;
          graph_reuse_context[info.capture_id] = GraphReuseContext{};
          mempool_to_capture_id[mempool_id] = info.capture_id;
          found = true;
          break;
        }
      }
      TORCH_INTERNAL_ASSERT(
          found, "Could not find memory pool id for capture.");
    }
    auto& graph_context = graph_reuse_context[info.capture_id];
    auto& visited = graph_context.visited[stream];
    update_visited(info, visited);

    std::vector<Block*> blocks_to_erase;
    for (auto& [block, markers] : deferred_blocks) {
      // Skip this block if it has no markers, as we defer its freeing until
      // after graph capture. Also skip if the block was not allocated on the
      // current stream; such blocks will be freed when
      // free_safe_blocks_in_capture is attempted on that stream.
      if (markers.empty() || block->stream != stream) {
        continue;
      }

      bool is_reusable = true;
      for (auto m : markers) {
        if (!visited.count(m)) {
          is_reusable = false;
          break;
        }
      }

      if (is_reusable) {
        // Clear stream uses since the graph ensures proper synchronization.
        // No need to insert events.
        block->stream_uses.clear();

        free_block(block, context);
        blocks_to_erase.push_back(block);
      }
    }

    // Remove blocks that were freed from the deferred_blocks map.
    for (auto* block : blocks_to_erase) {
      deferred_blocks.erase(block);
    }
  }

  void free_locked(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    if (C10_UNLIKELY(capture_tracker_.hasActiveCaptures())) {
      capture_tracker_.recordFree(
          block, cuda::getCurrentCUDAStream(device_id).stream());
    }
    block->allocated = false;

    // following logic might modifying underlying Block, causing the size
    // changed. We store ahead for reporting
    auto orig_block_ptr = block->ptr;
    auto orig_block_size = block->size;

    StatTypes stat_types = get_stat_types_for_pool(*block->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.allocation[stat_type].decrease(1);
      stats.allocated_bytes[stat_type].decrease(block->size);
    });
    auto allocated_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.allocated_bytes);
    allocated_bytes_gauge.record(
        stats.allocated_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    record_trace(
        TraceEntry::FREE_REQUESTED,
        int64_t(block->ptr),
        block->requested_size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_allocated);

    if (block->size >= AcceleratorAllocatorConfig::max_split_size())
      stats.oversize_allocations.decrease(1);

    // If the block has been used on more than one stream, handle accordingly.
    if (!block->stream_uses.empty()) {
      if (is_capture_context()) [[unlikely]] {
        if (CUDAAllocatorConfig::graph_capture_record_stream_reuse()) {
          // record_free_markers returns a vector of free markers,
          // or an empty vector if any associated stream is not currently
          // capturing. The empty vector means that we will defer the free until
          // capture is finished.
          deferred_blocks.emplace(block, record_free_markers(block));
        } else {
          // If graph_capture_record_stream_reuse is not enabled, always defer
          // the free until capture is finished.
          deferred_blocks.emplace(block, std::vector<cudaGraphNode_t>{});
        }
      } else {
        // If not in a capture, insert events for the block.
        insert_events(block);
      }
    } else {
      free_block(block, context);
    }

    c10::reportMemoryUsageToProfiler(
        orig_block_ptr,
        -static_cast<int64_t>(orig_block_size),
        stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        c10::Device(c10::DeviceType::CUDA, block->device));
  }

  void free(Block* block) {
    std::shared_ptr<GatheredContext> context =
        maybeGatherContext(RecordContext::ALL);
    std::lock_guard<std::recursive_mutex> lock(mutex);
    free_locked(block, context);
  }

  void* getBaseAllocation(Block* block, size_t* outSize) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    TORCH_CHECK(
        !block->expandable_segment_,
        "Tensors allocated with expandable_segments:True cannot be shared between processes. Consider using expandable_segments:False in data loading workers via torch.cuda.memory._set_allocator_settings('expandable_segments:False')");
    while (block->prev) {
      block = block->prev;
    }
    void* basePtr = block->ptr;
    if (outSize) {
      size_t size = 0;
      while (block) {
        size += block->size;
        block = block->next;
      }
      *outSize = size;
    }
    return basePtr;
  }

  ShareableHandle shareIpcHandle(Block* block) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::ostringstream ss;
    ss.put(SHAREABLE_HANDLE_VERSION);
    ptrdiff_t offset = 0;
    if (!block->expandable_segment_) {
      ss.put(SHAREABLE_CUDA_MALLOC);
      Block* base_block = block;
      while (base_block->prev) {
        base_block = base_block->prev;
      }
      offset = static_cast<const char*>(block->ptr) -
          static_cast<const char*>(base_block->ptr);
      cudaIpcMemHandle_t handle{};
      C10_CUDA_CHECK(cudaIpcGetMemHandle(&handle, base_block->ptr));
      ss.write(reinterpret_cast<const char*>(&handle), CUDA_IPC_HANDLE_SIZE);
    } else {
      ss.put(SHAREABLE_CUDA_EXPANDABLE_SEGMENT);
      auto full_range = block->expandable_segment_->share(
          SegmentRange(block->ptr, block->size), ss);
      offset = static_cast<const char*>(block->ptr) - full_range.ptr;
    }
    return ShareableHandle{.offset = offset, .handle = std::move(ss).str()};
  }

  void recordStream(Block* block, cuda::CUDAStream stream) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (stream.stream() == block->stream) {
      // ignore uses on the allocation stream, since those don't require any
      // special synchronization
      return;
    }
    if (C10_UNLIKELY(capture_tracker_.hasActiveCaptures())) {
      if (capture_tracker_.reuseStream(stream.stream()) == block->stream) {
        // Ignore uses in the allocation's reuse domain, since they don't
        // require separate stream-lifetime tracking.
        return;
      }
    }
    block->stream_uses.insert(stream);
    if (is_capture_context()) [[unlikely]] {
      block_to_cudagraph_stream_uses[block].insert(stream);
    }
  }

  /** get memory fraction limiting maximum allocated memory **/
  double getMemoryFraction() {
    if (!allowed_memory_maximum.has_value()) {
      return 1.0;
    }

    return static_cast<double>(allowed_memory_maximum.value()) /
        static_cast<double>(device_prop.totalGlobalMem);
  }

  /** set memory fraction to limit maximum allocated memory **/
  void setMemoryFraction(double fraction) {
    TORCH_CHECK(
        0 <= fraction && fraction <= 1,
        "invalid fraction:",
        fraction,
        ". Please set within [0, 1].");
    allowed_memory_maximum = std::nullopt;
    if (fraction < 1.0) {
      allowed_memory_maximum = static_cast<size_t>(std::round(
          fraction * static_cast<double>(device_prop.totalGlobalMem)));
    }
  }

  /** get expandable segment size for all the streams on device **/
  std::vector<StreamSegmentSize> getExpandableSegmentSizes() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::vector<StreamSegmentSize> sizes;
    for (auto& segment : expandable_segments_) {
      if (!segment->getStream()) {
        continue;
      }
      sizes.emplace_back(
          segment->getStream(),
          segment->getSegmentSize() == kSmallBuffer,
          segment->getMappedSize());
    }
    return sizes;
  }

  /** returns cached blocks to the system allocator **/
  void emptyCache(MempoolId_t mempool_id) {
    auto context = maybeGatherContext(RecordContext::ALL);
    std::vector<DeferredCustomFree> frees;
    try {
      std::lock_guard<std::recursive_mutex> lock(mutex);
      auto detach_deferred_frees = c10::make_scope_exit(
          [&]() { frees = std::exchange(deferred_custom_frees_, {}); });
      release_cached_blocks(context, mempool_id);
    } catch (...) {
      drain_deferred_custom_frees_noexcept(std::move(frees));
      throw;
    }
    drain_deferred_custom_frees(std::move(frees));
  }

  /** Retrieves size of largest unused block held by the memory cache **/
  void cacheInfo(size_t* largest) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (*largest ==
        0) { // make an initial guess if a zero *largest is passed in
      size_t tmp_bytes = 0;
      C10_CUDA_CHECK(cudaMemGetInfo(
          largest, // Use free memory as an optimistic initial guess of *largest
          &tmp_bytes));
    }
    cache_info_aux(large_blocks, largest);
    cache_info_aux(small_blocks, largest);
    for (const auto& gp : graph_pools) {
      cache_info_aux(gp.second->large_blocks, largest);
      cache_info_aux(gp.second->small_blocks, largest);
    }
  }

  /** Returns a copy of the memory allocator stats **/
  DeviceStats getStats() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return stats;
  }

  /** Resets the historical accumulation stats for the device **/
  void resetAccumulatedStats() {
    std::lock_guard<std::recursive_mutex> lock(mutex);

    for (const auto statType :
         c10::irange(static_cast<size_t>(StatType::NUM_TYPES))) {
      stats.allocation[statType].reset_accumulated();
      stats.segment[statType].reset_accumulated();
      stats.active[statType].reset_accumulated();
      stats.inactive_split[statType].reset_accumulated();
      stats.allocated_bytes[statType].reset_accumulated();
      stats.reserved_bytes[statType].reset_accumulated();
      stats.active_bytes[statType].reset_accumulated();
      stats.inactive_split_bytes[statType].reset_accumulated();
      stats.requested_bytes[statType].reset_accumulated();
    }
    for (auto& [_, stat_array] : stats.reserved_bytes_by_private_pools) {
      for (const auto statType :
           c10::irange(static_cast<size_t>(StatType::NUM_TYPES))) {
        stat_array[statType].reset_accumulated();
      }
    }

    stats.num_alloc_retries = 0;
    stats.num_ooms = 0;
    stats.num_sync_all_streams = 0;
    stats.num_device_alloc = 0;
    stats.num_device_free = 0;
    stats.num_oom_rejections = 0;
    stats.oversize_allocations.reset_accumulated();
    stats.oversize_segments.reset_accumulated();
  }

  /** Resets the historical peak stats for the device **/
  void resetPeakStats() {
    std::lock_guard<std::recursive_mutex> lock(mutex);

    for (const auto statType :
         c10::irange(static_cast<size_t>(StatType::NUM_TYPES))) {
      stats.allocation[statType].reset_peak();
      stats.segment[statType].reset_peak();
      stats.active[statType].reset_peak();
      stats.inactive_split[statType].reset_peak();
      stats.allocated_bytes[statType].reset_peak();
      stats.reserved_bytes[statType].reset_peak();
      stats.active_bytes[statType].reset_peak();
      stats.inactive_split_bytes[statType].reset_peak();
      stats.requested_bytes[statType].reset_peak();
    }
    for (auto& [_, stat_array] : stats.reserved_bytes_by_private_pools) {
      for (const auto statType :
           c10::irange(static_cast<size_t>(StatType::NUM_TYPES))) {
        stat_array[statType].reset_peak();
      }
    }
    stats.oversize_allocations.reset_peak();
    stats.oversize_segments.reset_peak();
  }

  /* Checkpoint the state of a private pool necessary to return it to its
   * current state */
  std::unique_ptr<PrivatePoolState> getCheckpointState(MempoolId_t id) {
    auto context = maybeGatherContext(RecordContext::ALL);
    std::lock_guard<std::recursive_mutex> lock(mutex);
    insert_events_deferred_until_no_capture(context);

    auto pool = graph_pools.find(id);
    if (pool != graph_pools.end()) {
      auto private_pool_head_blocks =
          get_private_pool_head_blocks(pool->second.get());
      return std::make_unique<PrivatePoolState>(id, private_pool_head_blocks);
    } else if (graph_pools_freeable.count(id)) {
      TORCH_CHECK(false, "Not expected to checkpoint freeable graph");
    } else {
      TORCH_CHECK(false, "Could not find pool of id");
    }
  }

  void freeBlocksAllocatedToPool(PrivatePool* private_pool, RestoreResult& rr) {
    auto pool_blocks = get_private_pool_head_blocks(private_pool);

    std::vector<Block*> head_blocks;
    for (Block* block : pool_blocks) {
      if (block->prev == nullptr) {
        head_blocks.push_back(block);
      }
    }

    for (Block* block : head_blocks) {
      Block* curr = block;

      while (curr) {
        // When we free a block, its pointer should never change
        // only its adjacent blocks, so free, then look at pointer
        if (curr->allocated) {
          TORCH_CHECK(
              curr->event_count == 0,
              "Events should have synchronized when setting checkpointed block");
          rr.allocations_freed.push_back(curr->ptr);
          free(curr);
          TORCH_CHECK(!curr->allocated)
        }
        curr = curr->next;
      }
    }

    for (Block* b : get_private_pool_head_blocks(private_pool)) {
      Block* curr = b;
      while (curr) {
        TORCH_CHECK(!curr->allocated);
        curr = curr->next;
      }
    }
  }

  // checkpoint the state of an allocation that may have been
  // split into multiple blocks
  void setSegmentStateToCheckpoint(
      Block* block,
      SegmentState& segment,
      const std::shared_ptr<GatheredContext>& context,
      RestoreResult& rr) {
    Block* curr_block = block;
    Block* last_block = block;

    TORCH_INTERNAL_ASSERT(block->pool);
    BlockPool& pool = *block->pool;
    const auto segment_len = segment.blocks.size();

    auto is_unmapped_tail = [](Block* b) {
      return b->next == nullptr && !b->mapped && !b->allocated;
    };

    // allocate all blocks in the segment
    for (const auto i : c10::irange(segment_len)) {
      // Note [Last block when restoring checkpoint state]
      // The last block in expandable segment is one of the following cases:
      // - case 1: a unmapped tail containing the remaining amount of available
      //      unmapped virtual address space.
      // - case 2: segment has grown larger since we record the checkpoint.
      //      After we allocate all blocks in checkpoint, there should still
      //      be 1 block for extra mapped memory followed by another block
      //      for the unmapped tail.
      if (i == segment_len - 1 && curr_block->expandable_segment_) {
        bool valid_structure =
            /* case 1*/ is_unmapped_tail(curr_block) ||
            /* case 2*/
            (curr_block->mapped && !curr_block->allocated && curr_block->next &&
             is_unmapped_tail(curr_block->next));
        TORCH_CHECK(
            valid_structure,
            "Invalid expandable segment structure during checkpoint restore");
        continue;
      }

      auto& block_state = segment.blocks.at(i);
      AllocParams params(
          block_state.device,
          block_state.size,
          block_state.stream,
          &pool,
          block_state.size,
          curr_block->expandable_segment_ != nullptr);
      pool.erase_from_blocks(curr_block);
      params.block = curr_block;
      params.stat_types = get_stat_types_for_pool(pool);

      // splitting a block depends on `max_split_size`, which may have changed
      // between when checkpoint was taken and now, so we make sure to recreate
      // the behavior from the checkpoint. Keep splitting as long as there is
      // space left in the block because the block is already the size of how it
      // appears in the segment, so any leftover space belongs to the next
      // block.
      bool split = curr_block->size > block_state.size;

      // curr_block will become next pointer if it is split, so reassign with
      // the returned value
      curr_block = alloc_found_block(params, block_state.size, context, split);

      TORCH_CHECK(curr_block->ptr == block_state.ptr);
      TORCH_CHECK(curr_block->size == block_state.size);

      last_block = curr_block;
      curr_block = curr_block->next;

      TORCH_CHECK((curr_block != nullptr) == ((i + 1) < (segment_len)));
    }

    while (last_block->prev) {
      last_block = last_block->prev;
    }

    // free blocks that are not allocated in the checkpoint
    curr_block = last_block;

    for (size_t i = 0; i < segment_len; ++i, curr_block = curr_block->next) {
      if (i == segment_len - 1 && curr_block->expandable_segment_) {
        // See Note [Last block when restoring checkpoint state]
        bool valid_structure =
            /* case 1*/ is_unmapped_tail(curr_block) ||
            /* case 2*/
            (curr_block->mapped && !curr_block->allocated && curr_block->next &&
             is_unmapped_tail(curr_block->next));
        TORCH_CHECK(
            valid_structure,
            "Invalid expandable segment structure during checkpoint restore");
        continue;
      }

      auto& block_state = segment.blocks.at(i);
      TORCH_INTERNAL_ASSERT(curr_block != nullptr);

      if (block_state.allocated) {
        rr.allocations_created.push_back(curr_block);
        continue;
      }

      free(curr_block);

      TORCH_CHECK(curr_block->ptr == block_state.ptr);
      TORCH_CHECK(curr_block->allocated == block_state.allocated);

      // See Note [Last block when restoring checkpoint state]
      // The last mapped block (i == segment_len - 2) may merge with extra
      // mapped memory from segment growth, making it larger than checkpoint
      bool is_last_mapped =
          (i == segment_len - 2) && curr_block->expandable_segment_;
      TORCH_CHECK(
          curr_block->size == block_state.size ||
          (is_last_mapped && curr_block->size >= block_state.size));
    }
  }

  /**
   * Note [Checkpointing PrivatePoolState]
   *
   * Refer above to Note [Interaction with CUDA graph capture]. Allocations made
   * during graph capture are made from a separate private pool. During graph
   * capture allocations behave as usual. During graph replay the allocator
   * state does not change even as new tensors are created. The private pool
   * will not free its blocks to the main caching allocator until cuda graph use
   * is finished to prevent an allocation from eager clobbering the memory from
   * a live but unaccounted for tensor that was created during replay.
   *
   * `make_graphed_callables`, a series of separate callables chained in
   * successive cuda graphs, can share a memory pool because after a cuda graph
   * recording the allocations in the shared private pool exactly reflect the
   * tensors that are allocated.
   *
   * We would like to extend callable chaining to support a graphed callable
   * tree. In this scenario, we have a tree of callable chains which will be
   * captured with cuda graphs. In the diagram below, we have a tree with four
   * callables, A, B, C, and D. Suppose we have captured, and subsequently
   * replayed, A, B, and C. Then on a new invocation, we replay A and B, but
   * would now like to record D. At this point the private pool will not reflect
   * any of the live tensors created during graph replay. Allocations made
   * during a new recording with the pool could overwrite those live tensors.
   *
   * In order to record a new graph capture after replaying prior callables in
   * the tree, we need the allocator to reflect the state of the live tensors.
   * We checkpoint the state of the private pool after each recording, and then
   * reapply it when we are starting a new recording chain. Additionally, we
   * must free the allocations for any tensors that died between the end of our
   * previous graph replaying and our new recording. All of the allocated
   * segments that existed in the checkpointed state must still exist in the
   * pool. There may also exist new allocated blocks.
   * (TODO : link note [live tensors between iterations] when it exists). For
   * every block that is currently allocated but no allocated in the snapshot,
   * we will return a pointer to their block.
   *.
   *
   *
   *  ---------------> A ---------------> B ---------------> C
   *                                      |
   *                                      |
   *                                      |
   *                                      |
   *                                      ╰ ---------------> D
   */
  RestoreResult setCheckpointPoolState(PrivatePoolState& pps) {
    // To reset the caching allocator state we will
    // - Free all the blocks currently allocated to the pool (see [live tensors
    // between iterations])
    // - Allocate all the blocks in a checkpointed segment, whether they are
    // live or not
    // - Free the blocks in a checkpointed segment which are not live
    // This could be optimized, but it nicely reuses exiting apis, and this
    // is not on the hot path.

    // following `done outside the lock because we don't know what locks the
    // recorder needs to have...`

    std::shared_ptr<GatheredContext> context =
        maybeGatherContext(RecordContext::STATE);

    std::lock_guard<std::recursive_mutex> lock(mutex);

    RestoreResult rr;

    TORCH_CHECK(
        !graph_pools_freeable.count(pps.owner_id),
        "Not expected to checkpoint freeable graph");

    auto pool = graph_pools.find(pps.owner_id);
    TORCH_CHECK(pool != graph_pools.end(), "Could not find private pool id");

    PrivatePool* private_pool = pool->second.get();

    freeBlocksAllocatedToPool(private_pool, rr);

    std::unordered_map<void*, Block*> ptrs_to_blocks;
    // at this point, all of the blocks should be free, so they will all be in
    // the block set
    for (Block* block : private_pool->small_blocks.blocks) {
      ptrs_to_blocks[block->ptr] = block;
    }
    for (Block* block : private_pool->large_blocks.blocks) {
      ptrs_to_blocks[block->ptr] = block;
    }

    for (auto& segment : pps.segments) {
      auto ptr = segment.blocks.at(0).ptr;
      TORCH_CHECK(ptrs_to_blocks.contains(ptr), " could not find ", ptr)
      auto block = ptrs_to_blocks[ptr];

      setSegmentStateToCheckpoint(block, segment, context, rr);
    }
    return rr;
  }

  /** Dump a complete snapshot of the memory held by the allocator. Potentially
   * VERY expensive. **/
  std::vector<SegmentInfo> snapshot(MempoolId_t mempool_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);

    std::vector<Block*> all_blocks;

    if (mempool_id.first != 0 || mempool_id.second != 0) {
      // If there is an active mempool, we find the corresponding PrivatePool
      // in graph_pools and only return the blocks from it.
      auto pool = graph_pools.find(mempool_id);
      if (pool != graph_pools.end()) {
        // Not get_private_pool_head_blocks: in an expandable segment, a mapped
        // run after an unmapped hole has a prev but is reported on its own.
        const PrivatePool* pp = pool->second.get();
        for (Block* b : get_all_blocks()) {
          if (b->pool == &pp->small_blocks || b->pool == &pp->large_blocks) {
            all_blocks.push_back(b);
          }
        }
      }
    } else {
      // When snapshot is called with non-default mempool_id, we return
      // all the blocks in the CUDACachingAllocator (as returned by
      // get_all_blocks).
      all_blocks = get_all_blocks();
    }

    size_t total_active = 0;
    std::vector<SegmentInfo> result;

    for (const Block* const head_block : all_blocks) {
      // For expandable segments, we report one segment for each contiguous
      // mapped range of memory
      if (head_block->prev && head_block->prev->mapped) {
        continue;
      }
      result.emplace_back();
      SegmentInfo& segment_info = result.back();
      segment_info.device = head_block->device;
      segment_info.address = reinterpret_cast<size_t>(head_block->ptr);
      segment_info.stream = reinterpret_cast<void*>(head_block->stream);
      segment_info.is_large = (!head_block->pool->is_small);
      segment_info.is_expandable = head_block->expandable_segment_;
      if (head_block->expandable_segment_) {
        segment_info.expandable_segment_base =
            reinterpret_cast<size_t>(head_block->expandable_segment_->ptr());
        segment_info.expandable_reservation_size =
            head_block->expandable_segment_->size();
        segment_info.expandable_segment_size =
            head_block->expandable_segment_->getSegmentSize();
        segment_info.expandable_segment_handle_type =
            static_cast<int>(head_block->expandable_segment_->getHandleType());
      }
      segment_info.context_when_allocated =
          head_block->context_when_segment_allocated;
      MempoolId_t id = head_block->pool->owner_MempoolId();
      if ((mempool_id.first == 0 && mempool_id.second == 0) ||
          id == mempool_id) {
        segment_info.owner_private_pool_id = id;
      }
      segment_info.registration_counter = head_block->registration_counter;

      const Block* block = head_block;
      while (block != nullptr && block->mapped) {
        segment_info.blocks.emplace_back();
        BlockInfo& block_info = segment_info.blocks.back();

        block_info.size = block->size;
        block_info.requested_size = block->requested_size;
        block_info.allocated = block->allocated;
        block_info.active = block->allocated || (block->event_count > 0) ||
            !block->stream_uses.empty();

        segment_info.total_size += block_info.size;
        if (block_info.allocated) {
          segment_info.allocated_size += block_info.size;
        }
        if (block_info.active) {
          segment_info.active_size += block_info.size;
          segment_info.requested_size += block_info.requested_size;
        }
        block_info.context_when_allocated = block->context_when_allocated;
        block = block->next;
      }
      total_active += segment_info.active_size;
    }

    std::ranges::sort(result, [](const SegmentInfo& a, const SegmentInfo& b) {
      return a.address < b.address;
    });

    record_trace(
        TraceEntry::SNAPSHOT, 0, total_active, nullptr, 0, mempool_id, nullptr);
    return result;
  }

  std::vector<TraceEntry> trace(
      const std::function<time_t(approx_time_t)>& tsc_to_us) const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::vector<TraceEntry> result;
    alloc_buffer.getEntries(result);

    // Convert all the timestamps from tsc to epoch time in microseconds.
    for (auto& te : result) {
      te.time_.t_ = tsc_to_us(te.time_.approx_t_);
    }
    return result;
  }

  // This function takes the size and number of divisions argument and rounds
  // up the size argument for the nearest power-of-2 division.
  // For example, if we need to round-up 1200 and number of divisions is 4,
  // the size 1200 lies between 1024 and 2048 and if we do 4 divisions between
  // them, the values are 1024, 1280, 1536, and 1792. So the function will
  // return 1280 as the nearest ceiling of power-2 division.
  static size_t roundup_power2_next_division(size_t size, size_t divisions) {
    if (std::has_single_bit(size)) {
      return size;
    }

    TORCH_CHECK(divisions >= 2, "Only 2 or more divisions are supported");

    // divide the space between these 2's power into equal divisions
    // If division is zero, return the power-of-2 ceiling.
    size_t power2_floor = std::bit_floor(size);
    size_t power2_division = power2_floor >> (std::bit_width(divisions) - 1);
    if (power2_division == 0) [[unlikely]] {
      return (power2_floor << 1);
    }
    size_t round_size_floor = size & (~(power2_division - 1));
    return (round_size_floor == size) ? size
                                      : round_size_floor + power2_division;
  }

  static size_t round_size(size_t size) {
    if (size < kMinBlockSize) {
      return kMinBlockSize;
    } else {
      auto divisions =
          AcceleratorAllocatorConfig::roundup_power2_divisions(size);
      if (divisions > 1 && size > (kMinBlockSize * divisions)) {
        return roundup_power2_next_division(size, divisions);
      } else {
        return kMinBlockSize * ((size + kMinBlockSize - 1) / kMinBlockSize);
      }
    }
  }

  void createOrIncrefPool(
      MempoolId_t mempool_id,
      std::shared_ptr<CUDAAllocator> allocator) {
    // Create a PrivatePool object if it does not exist yet
    // and increment its use_count
    std::lock_guard<std::recursive_mutex> lock(mutex);
    create_or_incref_pool(mempool_id, std::move(allocator));
  }

  void setUseOnOOM(MempoolId_t mempool_id, bool use_on_oom) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (use_on_oom) {
      use_on_oom_pools.insert(mempool_id);
    } else {
      use_on_oom_pools.erase(mempool_id);
    }
  }

  void setNoSplit(MempoolId_t mempool_id) {
    // Choose if this pool should not split a segment
    std::lock_guard<std::recursive_mutex> lock(mutex);
    no_split_pools.insert(mempool_id);
  }

  // See Note [Interaction with CUDA graph capture]

  // Routes allocations matching `filter` into the private mempool
  // identified by `mempool_id` for the duration of the matching
  // endAllocateToPool call. Callers include CUDAGraph::capture_begin (during
  // real CUDA stream capture), torch.cuda.use_mem_pool, ProcessGroupNCCL
  // registration, inductor cudagraph_trees warmup, and the allocator's own
  // try_mempool_fallback. Note: this does NOT signal that a CUDA stream
  // capture is in progress — see markCaptureBegin for that.
  void beginAllocateToPool(
      MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    create_or_incref_pool(mempool_id);
    for (auto it = allocation_scopes_.begin(); it != allocation_scopes_.end();
         ++it) {
      TORCH_CHECK(
          it->first != mempool_id,
          "beginAllocateToPool: already recording to mempool_id");
    }
    allocation_scopes_.emplace_back(mempool_id, std::move(filter));
  }

  // Ends the allocation-routing scope opened by beginAllocateToPool for
  // this mempool_id. See beginAllocateToPool for the full caller list.
  void endAllocateToPool(MempoolId_t mempool_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);

    if (CUDAAllocatorConfig::graph_capture_record_stream_reuse()) {
      // Remove stream reuse context and mapping for this capture, if present.
      if (!graph_reuse_context.empty()) {
        auto capture_id = mempool_to_capture_id[mempool_id];
        auto graph_context = graph_reuse_context[capture_id];
        for (auto& [stream, _] : graph_context.visited) {
          TORCH_INTERNAL_ASSERT(
              stream_get_capture_info(stream).status ==
                  cudaStreamCaptureStatusNone,
              "This stream should not be capturing when the capture is ended");
        }
        graph_reuse_context.erase(capture_id);
        mempool_to_capture_id.erase(mempool_id);
      }

      // Free deferred blocks associated with the ended pool, if any.
      // cudaStreamEndCapture would have failed if any stream used during
      // capture hadn't been joined back, so all stream uses on these
      // blocks are known to be complete and we can safely clear them.
      if (!deferred_blocks.empty()) {
        auto pool_it = graph_pools.find(mempool_id);
        if (pool_it != graph_pools.end()) {
          auto* private_pool = pool_it->second.get();
          auto context = maybeGatherContext(RecordContext::ALL);
          std::vector<Block*> blocks_to_erase;
          for (auto& [block, markers] : deferred_blocks) {
            if (block->pool->owner_PrivatePool == private_pool) {
              // At capture end, handle blocks associated with non-capturing
              // streams. Remove only stream uses introduced during capture
              // (guaranteed complete), and for any leftover pre-capture uses,
              // insert events to track their completion. This aligns with
              // insert_events_deferred_until_no_capture semantics.
              remove_cudagraph_stream_uses(block);
              if (block->stream_uses.empty()) {
                free_block(block, context);
              } else {
                // Pre-capture stream uses remain; record events so
                // process_events can free the block once they complete.
                insert_events(block);
                // block->event_count should likely be non-zero here since
                // block->stream_uses is not empty. Defensive: still free if
                // event_count is zero, but this should be rare.
                if (block->event_count == 0) {
                  free_block(block, context);
                }
              }
              // Must erase from deferred_blocks regardless of which branch we
              // took.
              blocks_to_erase.push_back(block);
            }
          }
          for (auto* b : blocks_to_erase) {
            deferred_blocks.erase(b);
          }
        }
      }
    }

    for (auto it = allocation_scopes_.begin(); it != allocation_scopes_.end();
         ++it) {
      if (it->first == mempool_id) {
        allocation_scopes_.erase(it);
        return;
      }
    }
    TORCH_CHECK(
        false, "endAllocatePool: not currently recording to mempool_id");
  }

  // Called by CUDAGraph after cudaStreamBeginCapture succeeds. Tracks real
  // captures separately from the pool-routing list `allocation_scopes_`, so
  // that allocator paths gated on "is a capture in progress" can distinguish
  // a real capture (where cudaEventQuery / cudaStreamSynchronize are illegal)
  // from a private mempool diversion (where they are fine). Assumes
  // begin/end for one capture are not racing each other.
  void markCaptureBegin() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    capture_tracker_.captureBegin();
  }

  void markCaptureBegin(
      const CUDAGraphMemory::CaptureRegistration& registration) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    capture_tracker_.captureBegin(registration);
  }

  // Called by CUDAGraph after cudaStreamEndCapture.
  void markCaptureEnd() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    capture_tracker_.captureEnd();
  }

  size_t markCaptureEnd(CaptureId_t capture_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return capture_tracker_.captureEnd(capture_id);
  }

  // Public entry to is_capture_context() for callers outside the allocator
  // that must refuse host-blocking work under capture (e.g. symmetric
  // memory allocation). Cheap when no capture is active on this device.
  bool isCaptureContext() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (!capture_tracker_.hasActiveCaptures()) [[likely]] {
      return false;
    }
    // The default stream's handle is nullptr, which the driver resolves
    // against the current device, so select this device for the query.
    c10::cuda::CUDAGuard guard(device_id);
    return is_capture_context();
  }

  // Called by CUDAGraph::reset, MemPool::~MemPool(), and by CUDAGraph during
  // capture to drop the extra reference a conditional node's re-routing takes.
  void releasePool(MempoolId_t mempool_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    // When a graph releases its pool, we can't blindly delete and cudaFree
    // the mempool its capture used, because
    //  1. other graph(s) might share the same pool
    //  2. the user might still hold references to output tensors allocated
    //  during capture.
    // To handle 1 and 2, we track the number of graphs using this particular
    // mempool. When the count reaches 0, we tell free_cached_blocks it may now
    // cudaFree blocks from this graph's pool when it discovers they're unused
    // (unsplit).
    auto pp = get_private_pool(mempool_id);
    auto uc = --(pp->use_count);
    TORCH_INTERNAL_ASSERT(uc >= 0);
    if (uc == 0) {
      // Allows free_cached_blocks to begin cudaFreeing this pool's memory,
      // and makes sure this pool wasn't somehow made freeable already.
      // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
      bool inserted = graph_pools_freeable.insert({mempool_id, pp}).second;
      TORCH_INTERNAL_ASSERT(inserted);
      no_split_pools.erase(mempool_id);
    }
  }

  int getPoolUseCount(MempoolId_t mempool_id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto pp = get_private_pool(mempool_id);
    return pp->use_count;
  }

  void addPeerAccess(c10::DeviceIndex dev_to_access) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (std::ranges::find(devices_with_peer_access_, dev_to_access) !=
        devices_with_peer_access_.end()) {
      return;
    }
    devices_with_peer_access_.push_back(dev_to_access);
    for (auto& es : expandable_segments_) {
      es->addPeer(dev_to_access);
    }
  }
  std::vector<c10::DeviceIndex> peers() const {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    return devices_with_peer_access_;
  }

  bool hasAllocatedExpandableSegments() const {
    return !expandable_segments_.empty();
  }

  // Re-create an expandable segment at an address a previous process recorded,
  // and map the byte ranges it had mapped, leaving them as free blocks in
  // `mempool_id`'s pool. Together with _resize_with_addr_ this puts a tensor
  // back at its original address, which is what replaying a serialized CUDA
  // graph needs: the graph's kernel arguments embed device pointers verbatim.
  // `reserve_size` and `segment_size` are the original reservation's, reused
  // rather than taken from this process's settings: a downsized reservation
  // stays downsized, and one mapped in, say, 40 MB segments keeps mapping in
  // 40 MB segments. `handle_type` is the type the original handles were
  // exportable as. Restored memory gets this process's handle type like any
  // other allocation, but memory that could be shared with another process
  // (fabric for multi-node NVLink) must still be shareable, rather than failing
  // later when a peer tries to import it. `mapped_ranges` are (offset from the
  // segment base, length) pairs and must be sorted, non-adjacent and
  // segment_size-aligned.
  void restore_expandable_segment(
      cudaStream_t stream,
      MempoolId_t mempool_id,
      bool is_small,
      size_t address,
      size_t reserve_size,
      size_t segment_size,
      Expandable_Segments_Handle_Type handle_type,
      const std::vector<std::pair<size_t, size_t>>& mapped_ranges) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    TORCH_CHECK(
        CUDAAllocatorConfig::expandable_segments(),
        "restoring expandable segments requires PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True");

    BlockPool* pool = nullptr;
    if (mempool_id.first != 0 || mempool_id.second != 0) {
      TORCH_CHECK(
          graph_pools.find(mempool_id) != graph_pools.end(),
          "no live memory pool with id (",
          mempool_id.first,
          ", ",
          mempool_id.second,
          "); create it first (e.g. torch.cuda.MemPool) so it outlives the restored segment");
      PrivatePool* pp = get_private_pool(mempool_id);
      TORCH_CHECK(
          !pp->allocator(),
          "cannot restore an expandable segment into a memory pool with a custom allocator");
      pool = is_small ? &pp->small_blocks : &pp->large_blocks;
    } else {
      pool = is_small ? &small_blocks : &large_blocks;
    }

    TORCH_CHECK(
        !is_small || segment_size == kSmallBuffer,
        "a small-pool expandable segment must use ",
        kSmallBuffer,
        " byte segments, not ",
        segment_size);
    TORCH_CHECK(
        segment_size > 0 && reserve_size > 0 &&
            reserve_size % segment_size == 0,
        "a ",
        reserve_size,
        " byte expandable reservation cannot be made of ",
        segment_size,
        " byte segments");
    // A reservation with nothing mapped would never be released: release_blocks
    // only visits mapped blocks.
    TORCH_CHECK(
        !mapped_ranges.empty(),
        "restoring an expandable segment needs at least one mapped range");
    // Ranges are a snapshot's maximal mapped runs, so never adjacent. Requiring
    // that keeps each one a separate block: one cudaMalloc_count each, matched
    // by one unmap.
    std::optional<size_t> prev_end;
    for (const auto& [offset, length] : mapped_ranges) {
      TORCH_CHECK(
          offset % segment_size == 0 && length % segment_size == 0,
          "mapped range (",
          offset,
          ", ",
          length,
          ") is not aligned to the ",
          segment_size,
          " byte segment size");
      TORCH_CHECK(
          length > 0 && (!prev_end || offset > *prev_end) &&
              length <= reserve_size && offset <= reserve_size - length,
          "mapped ranges must be non-empty, sorted, non-adjacent and fit in a ",
          reserve_size,
          " byte expandable segment; got (",
          offset,
          ", ",
          length,
          ")");
      prev_end = offset + length;
    }
    TORCH_CHECK(
        handle_type == Expandable_Segments_Handle_Type::UNSPECIFIED ||
            handle_type == Expandable_Segments_Handle_Type::POSIX_FD ||
            handle_type == Expandable_Segments_Handle_Type::FABRIC_HANDLE,
        "unknown expandable segment handle type ",
        static_cast<int>(handle_type));
    if (handle_type != Expandable_Segments_Handle_Type::UNSPECIFIED) {
      TORCH_CHECK(
          ExpandableSegment::ipcEnabled(),
          "the expandable segment at ",
          address,
          " was saved with shareable handles, but this process creates none; "
          "set TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC=1");
    }
    if (handle_type == Expandable_Segments_Handle_Type::FABRIC_HANDLE) {
      TORCH_CHECK(
          cuda::get_fabric_access(device_id),
          "the expandable segment at ",
          address,
          " was saved with fabric handles, but device ",
          static_cast<int>(device_id),
          " has no fabric access here");
    }
    expandable_segments_.emplace_back(new ExpandableSegment(
        device_id,
        stream,
        segment_size,
        devices_with_peer_access_,
        reserve_size / segment_size,
        address));
    ExpandableSegment* es = expandable_segments_.back();

    Block* whole = new Block(device_id, stream, es->size(), pool, es->ptr());
    whole->mapped = false;
    whole->expandable_segment_ = es;
    whole->registration_counter =
        registration_counter_global.fetch_add(1, std::memory_order_relaxed) + 1;
    pool->unmapped.insert(whole);

    const auto base = reinterpret_cast<uintptr_t>(es->ptr());
    try {
      for (const auto& [offset, length] : mapped_ranges) {
        // Look the containing unmapped block up by address rather than caching
        // a pointer: map_block merges neighbours, which deletes Blocks.
        Block search_key(device_id, stream, 0);
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        search_key.ptr = reinterpret_cast<void*>(base + offset);
        auto it = pool->unmapped.upper_bound(&search_key);
        TORCH_INTERNAL_ASSERT(it != pool->unmapped.begin());
        --it;
        Block* containing = *it;
        const auto block_begin = reinterpret_cast<uintptr_t>(containing->ptr);
        TORCH_INTERNAL_ASSERT(
            block_begin <= base + offset &&
            base + offset + length <= block_begin + containing->size);
        Block* target =
            split_unmapped_block(containing, base + offset - block_begin);
        TORCH_CHECK_WITH(
            OutOfMemoryError,
            map_block(target, length, nullptr),
            "failed to map ",
            length,
            " bytes at offset ",
            offset,
            " of a restored expandable segment");
        // alloc_block counts one per mapped block, and unmap_block asserts on
        // the way down, so a restored mapping has to be counted the same way.
        if (pool->owner_PrivatePool) {
          pool->owner_PrivatePool->cudaMalloc_count++;
        }
      }
    } catch (...) {
      // Leave nothing behind, so that a retry (say after freeing memory) can
      // reserve this address again: release_blocks only visits mapped blocks,
      // so it would never free a reservation left partly or wholly unmapped.
      std::vector<Block*> mapped;
      for (Block* b : pool->blocks) {
        if (b->expandable_segment_ == es) {
          mapped.push_back(b);
        }
      }
      for (Block* b : mapped) {
        unmap_block(b, nullptr);
      }
      Block* head = nullptr;
      for (Block* b : pool->unmapped) {
        if (b->expandable_segment_ == es && !b->prev) {
          head = b;
          break;
        }
      }
      TORCH_INTERNAL_ASSERT(head);
      while (head->next) {
        try_merge_blocks(head, head->next, *pool);
      }
      release_expandable_segment(head);
      throw;
    }
  }

 private:
  // All private methods do not acquire the allocator mutex.

  std::vector<Block*> get_all_blocks() const {
    std::vector<Block*> blocks;
    blocks.insert(
        blocks.end(), small_blocks.blocks.begin(), small_blocks.blocks.end());
    blocks.insert(
        blocks.end(), large_blocks.blocks.begin(), large_blocks.blocks.end());
    for (const auto& gp : graph_pools) {
      blocks.insert(
          blocks.end(),
          gp.second->small_blocks.blocks.begin(),
          gp.second->small_blocks.blocks.end());
      blocks.insert(
          blocks.end(),
          gp.second->large_blocks.blocks.begin(),
          gp.second->large_blocks.blocks.end());
    }
    blocks.insert(blocks.end(), active_blocks.begin(), active_blocks.end());
    return blocks;
  }

  std::vector<Block*> get_private_pool_head_blocks(PrivatePool* pool) const {
    std::vector<Block*> blocks;
    for (Block* b : active_blocks) {
      if ((b->pool == &pool->small_blocks || b->pool == &pool->large_blocks) &&
          b->prev == nullptr) {
        blocks.push_back(b);
      }
    }

    for (Block* b : pool->small_blocks.blocks) {
      if (b->prev == nullptr) {
        blocks.push_back(b);
      }
    }
    for (Block* b : pool->large_blocks.blocks) {
      if (b->prev == nullptr) {
        blocks.push_back(b);
      }
    }

    return blocks;
  }

  void create_or_incref_pool(
      MempoolId_t mempool_id,
      std::shared_ptr<CUDAAllocator> allocator = nullptr) {
    auto it = graph_pools.find(mempool_id);
    if (it == graph_pools.end()) {
      // mempool_id does not reference an existing pool.
      // Make a new pool for CUDAGraph capture or torch.cuda.use_mem_pool
      // usage. use_count is initially 1, which means the pool is
      // being used since somebody called createOrIncrefPool.
      graph_pools.emplace(
          mempool_id,
          std::make_unique<PrivatePool>(mempool_id, std::move(allocator)));
    } else {
      // mempool_id references an existing pool, which the current CUDAGraph
      // capture or torch.cuda.use_mem_pool will
      // share. Check this pool is live (at least one other capture already
      // references it). Increment it to establish the usage.
      TORCH_INTERNAL_ASSERT(it->second->use_count > 0);
      TORCH_INTERNAL_ASSERT(!allocator);
      it->second->use_count++;
    }
  }

  PrivatePool* get_private_pool(MempoolId_t mempool_id) const {
    auto it = graph_pools.find(mempool_id);
    TORCH_INTERNAL_ASSERT(it != graph_pools.end());
    return it->second.get();
  }

  // returns the smallest possible address in any segment
  // where there is enough free address space to fit size
  // may be composed of free and unmapped segments
  // returns nullptr if no segment can ever be large enough to fit size, i.e.
  // size exceeds the per-stream expandable-segment reserve
  // Of the free/unmapped runs that can hold size, the one that needs the
  // fewest newly mapped bytes. Sets map_bytes to those bytes, or to the whole
  // rounded request when no run fits, and fills window with the run's blocks.
  // NOLINTNEXTLINE(facebook-hte-NullableReturn)
  Block* best_expandable_window(
      c10::DeviceIndex device,
      cudaStream_t stream,
      BlockPool* pool,
      size_t size,
      size_t* map_bytes,
      c10::SmallVector<Block*, 8>* window) {
    Block key(device, stream, 0);
    const size_t page = pool->is_small
        ? kSmallBuffer
        : AcceleratorAllocatorConfig::large_segment_size();
    auto allocatable = [](Block* b) {
      return b && !b->allocated && b->event_count == 0 &&
          b->stream_uses.empty();
    };
    Block* best = nullptr;
    size_t best_bytes = std::numeric_limits<size_t>::max();
    for (auto it = pool->unmapped.lower_bound(&key);
         it != pool->unmapped.end() && (*it)->stream == stream;
         ++it) {
      Block* c = *it;
      if (allocatable(c->prev)) {
        c = c->prev;
      }
      size_t bytes = 0;
      size_t lacking = 0;
      for (Block* b = c; bytes < size && allocatable(b); b = b->next) {
        if (!b->mapped) {
          const size_t take = std::min(b->size, size - bytes);
          lacking += (take + page - 1) / page * page;
        }
        bytes += b->size;
      }
      if (bytes >= size && lacking < best_bytes) {
        best = c;
        best_bytes = lacking;
      }
    }
    if (best && window) {
      size_t bytes = 0;
      for (Block* b = best; bytes < size; b = b->next) {
        window->push_back(b);
        bytes += b->size;
      }
    }
    if (map_bytes) {
      *map_bytes = best ? best_bytes : (size + page - 1) / page * page;
    }
    return best;
  }

  Block* find_expandable_block(
      c10::DeviceIndex device,
      cudaStream_t stream,
      BlockPool* pool,
      size_t size) {
    Block key(device, stream, 0);
    if (recycle_enabled() && !pool->owner_PrivatePool) {
      if (Block* best = best_expandable_window(
              device, stream, pool, size, nullptr, nullptr)) {
        return best;
      }
    }

    auto allocatable = [](Block* b) {
      return b && !b->allocated && b->event_count == 0 &&
          b->stream_uses.empty();
    };
    auto has_available_address_space = [&](Block* b) {
      size_t bytes = 0;
      while (bytes < size && allocatable(b)) {
        bytes += b->size;
        b = b->next;
      }
      return bytes >= size;
    };
    for (auto it = pool->unmapped.lower_bound(&key);
         it != pool->unmapped.end() && (*it)->stream == stream;
         ++it) {
      Block* c = *it;
      // we found the lowest address of an unmapped segment
      // but there might be a free segment we can also use
      // right before it
      if (allocatable(c->prev)) {
        c = c->prev;
      }
      if (has_available_address_space(c)) {
        return c;
      }
    }
    auto segment_size = pool->is_small
        ? kSmallBuffer
        : AcceleratorAllocatorConfig::large_segment_size();
    expandable_segments_.emplace_back(new ExpandableSegment(
        device, stream, segment_size, devices_with_peer_access_));

    ExpandableSegment* es = expandable_segments_.back();
    // A single allocation cannot span expandable segments, so if even a fresh
    // segment is smaller than `size` no segment can ever satisfy the request.
    // Report "no block" rather than returning a candidate that violates the
    // contract above: the caller then fails the allocation through the normal
    // OOM path, which notifies out-of-memory observers, counts the OOM, and
    // retries after releasing cached blocks.
    if (es->size() < size) {
      expandable_segments_.pop_back();
      delete es;
      return nullptr;
    }
    Block* candidate = new Block(device, stream, es->size(), pool, es->ptr());
    candidate->mapped = false;
    candidate->expandable_segment_ = es;
    candidate->registration_counter =
        registration_counter_global.fetch_add(1, std::memory_order_relaxed) + 1;
    pool->unmapped.insert(candidate);
    return candidate;
  }

  bool map_block(
      Block* to_map,
      size_t size,
      const std::shared_ptr<GatheredContext>& ctx) {
    TORCH_INTERNAL_ASSERT(!to_map->mapped && size <= to_map->size);
    TORCH_INTERNAL_ASSERT(
        !to_map->context_when_allocated); // unmapped blocks should not keep
                                          // history
    auto mapped_range = to_map->expandable_segment_->map(
        SegmentRange{to_map->ptr, size}, &recycled_pages_);
    // failed to map the memory
    if (mapped_range.size == 0) {
      return false;
    }
    TORCH_INTERNAL_ASSERT(
        mapped_range.ptr == to_map->ptr && mapped_range.size >= size);

    BlockPool& pool = *to_map->pool;
    pool.unmapped.erase(to_map);
    to_map->mapped = true;

    if (mapped_range.size < to_map->size) {
      // to_map -> remaining -> to_map->next(?)
      Block* remaining = new Block(
          to_map->device,
          to_map->stream,
          to_map->size - mapped_range.size,
          &pool,
          static_cast<char*>(to_map->ptr) + mapped_range.size);
      remaining->mapped = false;
      remaining->expandable_segment_ = to_map->expandable_segment_;
      remaining->registration_counter = to_map->registration_counter;
      remaining->splice(to_map, to_map->next);
      pool.unmapped.insert(remaining);
      to_map->size = mapped_range.size;
    }

    try_merge_blocks(to_map, to_map->prev, pool);
    try_merge_blocks(to_map, to_map->next, pool);

    pool.insert_into_blocks(to_map);

    // update statistics
    total_allocated_memory += mapped_range.size;
    StatTypes stat_types = get_stat_types_for_pool(*to_map->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.reserved_bytes[stat_type].increase(mapped_range.size);
      if (to_map->pool->owner_PrivatePool) {
        auto _mempool_id = to_map->pool->owner_MempoolId();
        stats.reserved_bytes_by_private_pools[_mempool_id][stat_type].increase(
            mapped_range.size);
      }
    });
    auto reserved_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.reserved_bytes);
    reserved_bytes_gauge.record(
        stats.reserved_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    stats.num_device_alloc++;
    record_trace(
        TraceEntry::SEGMENT_MAP,
        int64_t(mapped_range.ptr),
        mapped_range.size,
        to_map->stream,
        to_map->device,
        to_map->pool->owner_MempoolId(),
        ctx);
    if (!to_map->prev && !to_map->context_when_segment_allocated) {
      to_map->context_when_segment_allocated = ctx;
    }

    return true;
  }

  // Split an unmapped block so that a block starts exactly at `offset` bytes
  // into it, and return that block. The caller holds the allocator mutex.
  Block* split_unmapped_block(Block* block, size_t offset) {
    TORCH_INTERNAL_ASSERT(!block->mapped && offset < block->size);
    if (offset == 0) {
      return block;
    }
    BlockPool& pool = *block->pool;
    pool.unmapped.erase(block);
    Block* tail = new Block(
        block->device,
        block->stream,
        block->size - offset,
        &pool,
        static_cast<char*>(block->ptr) + offset);
    tail->mapped = false;
    tail->expandable_segment_ = block->expandable_segment_;
    tail->registration_counter = block->registration_counter;
    block->size = offset;
    tail->splice(block, block->next);
    pool.unmapped.insert(block);
    pool.unmapped.insert(tail);
    return tail;
  }

  // Reads a non-negative MiB count from the environment. Unset or malformed
  // values read as 0 (disabled) rather than throwing from inside malloc.
  static size_t env_mib(const char* name) {
    const auto val = c10::utils::get_env(name);
    if (!val.has_value() || val->empty()) {
      return 0;
    }
    size_t mib = 0;
    const char* last = val->data() + val->size();
    const auto [ptr, ec] = std::from_chars(val->data(), last, mib);
    if (ec != std::errc() || ptr != last ||
        mib > (std::numeric_limits<size_t>::max() >> 20)) {
      LOG(WARNING) << name << "=" << *val
                   << " is not a non-negative integer; treating it as 0.";
      return 0;
    }
    return mib << 20;
  }

  // Reserved bytes allowed above the allocated high-water before the
  // allocator recycles free pages instead of growing. 0 disables recycling.
  static size_t recycle_budget() {
    static const size_t budget = env_mib("PYTORCH_CUDA_RECYCLE_BUDGET_MB");
    return budget;
  }

  // Device memory to keep free. Growth that would cut into it recycles idle
  // pages instead, so recycling costs nothing until the device is nearly
  // full. 0 disables.
  static size_t recycle_headroom() {
    static const size_t headroom = env_mib("PYTORCH_CUDA_RECYCLE_HEADROOM_MB");
    return headroom;
  }

  // Recycled pages keep their handles, which are created without IPC handle
  // types, so recycling is off when segments export them.
  static bool recycle_enabled() {
    return (recycle_budget() > 0 || recycle_headroom() > 0) &&
        !ExpandableSegment::ipcEnabled();
  }

  // Bytes of a `bytes`-byte mapping that would come out of the headroom.
  // Asks the driver only once the last sample of memory used outside this
  // allocator puts the mapping within twice the headroom of capacity.
  size_t headroom_shortfall(size_t bytes) {
    const size_t headroom = recycle_headroom();
    if (headroom_device_total_ != 0 &&
        total_allocated_memory + bytes + headroom_other_used_ + 2 * headroom <=
            headroom_device_total_) {
      return 0;
    }
    size_t free = 0;
    size_t total = 0;
    {
      c10::cuda::CUDAGuard device_guard(device_id);
      C10_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    }
    headroom_device_total_ = total;
    const size_t used = total - free;
    headroom_other_used_ =
        used > total_allocated_memory ? used - total_allocated_memory : 0;
    return bytes + headroom > free ? std::min(bytes, bytes + headroom - free)
                                   : 0;
  }

  size_t current_allocated() const {
    return static_cast<size_t>(
        stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)]
            .current);
  }

  template <typename StatArray>
  static size_t large_pool_stat(const StatArray& stat) {
    return static_cast<size_t>(
        stat[static_cast<size_t>(StatType::LARGE_POOL)].current);
  }

  // Large-pool reserved size that a mapping for `request` more allocated
  // bytes may not push past without recycling first. The small pool does not
  // count against the budget.
  size_t recycle_limit(size_t request) const {
    return std::max(
               large_allocated_high_water_,
               large_pool_stat(stats.allocated_bytes) + request) +
        recycle_budget();
  }

  // Bytes of a mapped_size-byte mapping for a size-byte request that would
  // push reserved past its budget or cut into the headroom.
  size_t recycle_shortfall(size_t size, size_t mapped_size) {
    size_t needed = 0;
    if (recycle_budget() > 0) {
      const size_t limit = recycle_limit(size);
      const size_t reserved = large_pool_stat(stats.reserved_bytes);
      if (reserved + mapped_size > limit) {
        needed = reserved + mapped_size - limit;
      }
    }
    if (recycle_headroom() > 0 && mapped_size > 0) {
      needed = std::max(needed, headroom_shortfall(mapped_size));
    }
    return needed;
  }

  /**
   * Unmap free-but-mapped pages so they can be re-mapped where they are
   * actually needed, instead of growing reserved memory.
   *
   * An expandable segment decouples physical pages from address space, and a
   * free block holds no live data, so moving its pages costs only page-table
   * work -- no copying. Without this the allocator grows the segment even when
   * tens of GiB sit free in the same pool, and because reserved is a
   * high-water mark that is only released by emptyCache(), that growth is
   * permanent.
   *
   * Only the bytes that would push reserved past its budget or cut into the
   * headroom are unmapped, or with whole_mapping every page the mapping
   * lacks, and the physical pages are kept in recycled_pages_ for the mapping
   * that follows. Page moves take a host-wide driver lock, so their volume is
   * the whole cost of this policy.
   *
   * Returns bytes unmapped. Recycling strictly reduces mapped memory, so
   * failing to find enough simply falls through to normal growth: this can
   * never turn an allocation that would have succeeded into an OOM.
   */
  size_t recycle_free_mapped_pages(
      BlockPool& pool,
      cudaStream_t stream,
      size_t size,
      const std::shared_ptr<GatheredContext>& ctx,
      bool whole_mapping = false) {
    // CUDA graph pools keep their memory at fixed addresses for replay, and
    // their accounting assumes pages only leave through release, not reuse.
    // While any graph is capturing, recording or waiting on events can
    // invalidate the capture, so nothing is recycled, the same way malloc
    // skips process_events then.
    if (!recycle_enabled() || pool.owner_PrivatePool ||
        capture_tracker_.hasActiveCaptures()) {
      return 0;
    }
    // The small pool's 2 MiB pages cost as much to move as large ones for a
    // sliver of the memory, so it only recycles to stay off a flush.
    if (pool.is_small && !whole_mapping) {
      return 0;
    }
    // Reserved is a ratchet, so only a mapping that pushes it past its limit
    // changes the peak; below that the pages are already paid for. The range
    // the mapping lands in often starts with free pages that are already
    // mapped, so only the whole pages it lacks count, and none of its own
    // pages may be taken to fill it.
    size_t mapped_size = 0;
    c10::SmallVector<Block*, 8> window;
    best_expandable_window(
        device_id, stream, &pool, size, &mapped_size, &window);
    const size_t needed =
        whole_mapping ? mapped_size : recycle_shortfall(size, mapped_size);
    if (needed == 0) {
      return 0;
    }
    std::vector<Block*> candidates = idle_mapped_blocks(pool);
    for (Block* block : window) {
      auto it = std::find(candidates.begin(), candidates.end(), block);
      if (it != candidates.end()) {
        candidates.erase(it);
      }
    }
    // Same stream first, since stream order already puts the new owner's
    // kernels after the old ones. Then largest-first, to touch as few blocks
    // as possible.
    std::sort(
        candidates.begin(), candidates.end(), [stream](Block* a, Block* b) {
          if ((a->stream == stream) != (b->stream == stream)) {
            return a->stream == stream;
          }
          return a->size > b->size;
        });
    const size_t mapped_before = total_allocated_memory;
    for (Block* block : candidates) {
      const size_t unmapped = mapped_before - total_allocated_memory;
      if (unmapped >= needed) {
        break;
      }
      // The fence alias_block records on another stream follows every kernel
      // queued there before the free, so waiting on it orders the new owner
      // after them on the GPU.
      if (alias_block(block, ctx, needed - unmapped) > 0 &&
          block->stream != stream) {
        C10_CUDA_CHECK(
            cudaStreamWaitEvent(stream, *aliased_blocks_.back().fence, 0));
      }
    }
    return mapped_before - total_allocated_memory;
  }

  std::vector<Block*> idle_mapped_blocks(BlockPool& pool) {
    std::vector<Block*> blocks;
    for (Block* block : pool.blocks) {
      if (block->expandable_segment_ && block->mapped && !block->allocated &&
          block->event_count == 0 && block->stream_uses.empty()) {
        blocks.push_back(block);
      }
    }
    return blocks;
  }

  // Moves the last pages of a free block, up to max_size, to recycled_pages_
  // without waiting for its stream, and parks the block until a fence
  // recorded on its stream now completes. Returns bytes moved. The caller
  // must order the stream that maps the pages after that fence.
  size_t alias_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context,
      size_t max_size) {
    auto range = block->expandable_segment_->detach(
        SegmentRange{block->ptr, block->size}, max_size, &recycled_pages_);
    if (range.size == 0) {
      return 0;
    }
    block->pool->erase_from_blocks(block);
    split_off_range(block, range);
    block->allocated = true;
    block->mapped = false;
    block->requested_size = 0;
    auto fence = create_event_internal(device_id);
    C10_CUDA_CHECK(cudaEventRecord(*fence, block->stream));
    aliased_blocks_.push_back({block, std::move(fence)});
    record_unmap(block, context);
    return range.size;
  }

  // Returns an aliased block whose old address is unmapped to the pool.
  void finish_alias_release(Block* block) {
    block->allocated = false;
    try_merge_blocks(block, block->prev, *block->pool);
    try_merge_blocks(block, block->next, *block->pool);
    block->pool->unmapped.insert(block);
  }

  // Unmaps the old addresses of aliased blocks whose fence completed, or all
  // of them after waiting when wait is set.
  void release_aliased_blocks(bool wait) {
    // Fences on one stream complete in order, so once one is pending the
    // later ones on that stream need no query.
    c10::SmallVector<cudaStream_t, 4> pending;
    auto done = std::remove_if(
        aliased_blocks_.begin(), aliased_blocks_.end(), [&](AliasedBlock& a) {
          if (wait) {
            C10_CUDA_CHECK(cudaEventSynchronize(*a.fence));
          } else {
            if (std::find(pending.begin(), pending.end(), a.block->stream) !=
                pending.end()) {
              return false;
            }
            cudaError_t err = C10_CUDA_ERROR_HANDLED(cudaEventQuery(*a.fence));
            if (err == cudaErrorNotReady) {
              (void)cudaGetLastError();
              pending.push_back(a.block->stream);
              return false;
            }
            C10_CUDA_CHECK(err);
          }
          a.block->expandable_segment_->releaseAliases(
              SegmentRange{a.block->ptr, a.block->size});
          finish_alias_release(a.block);
          return true;
        });
    aliased_blocks_.erase(done, aliased_blocks_.end());
  }

  Block* try_allocate_expandable_block(
      c10::DeviceIndex device,
      cudaStream_t stream,
      BlockPool* pool,
      size_t size,
      const std::shared_ptr<GatheredContext>& ctx) {
    // Aliased blocks hold no memory, only addresses, so they are returned to
    // the pool only when a mapping might want those addresses.
    if (!aliased_blocks_.empty() && !capture_tracker_.hasActiveCaptures()) {
      release_aliased_blocks(/*wait=*/false);
    }
    // Recycle before growing. Must run before find_expandable_block, since
    // recycling mutates the pool and would invalidate its returned candidate.
    recycle_free_mapped_pages(*pool, stream, size, ctx);
    // Pages the mapping below did not take, including on failure, must not
    // outlive this call: they are not counted in reserved memory.
    auto release_spare = c10::make_scope_exit(
        [this]() { ExpandableSegment::releaseSpare(recycled_pages_); });

    Block* candidate = find_expandable_block(device, stream, pool, size);
    if (!candidate) {
      // No segment can ever be large enough for this allocation; fail the same
      // way an exhausted device does so the caller runs the normal OOM path.
      return nullptr;
    }
    if (Block* block = map_expandable_range(candidate, size, ctx)) {
      return block;
    }
    if (!empty_cache_lite(*pool, stream, size, ctx)) {
      return nullptr;
    }
    candidate = find_expandable_block(device, stream, pool, size);
    return candidate ? map_expandable_range(candidate, size, ctx) : nullptr;
  }

  // A lighter emptyCache() for a mapping the device has no room for, tried
  // before the caller falls back to release_cached_blocks. That waits on every
  // stream and unmaps every free page, which the job then maps back. This
  // takes only the pages the mapping lacks from idle blocks in its pool,
  // aliasing busy ones instead of syncing, and keeps them in
  // recycled_pages_ for the mapping. Returns whether it took any.
  bool empty_cache_lite(
      BlockPool& pool,
      cudaStream_t stream,
      size_t size,
      const std::shared_ptr<GatheredContext>& ctx) {
    return recycle_free_mapped_pages(
               pool, stream, size, ctx, /*whole_mapping=*/true) > 0;
  }

  // Maps the unmapped blocks of the run starting at candidate until it holds
  // size bytes, and takes the result out of the pool. Returns nullptr if the
  // device runs out of memory.
  // NOLINTNEXTLINE(facebook-hte-NullableReturn)
  Block* map_expandable_range(
      Block* candidate,
      size_t size,
      const std::shared_ptr<GatheredContext>& ctx) {
    // Candidate is now a list free/unmapped blocks with at least size room:
    // unmapped -> null
    // unmapped -> free -> *
    // free -> unmapped -> *

    if (!candidate->mapped &&
        !map_block(candidate, std::min(candidate->size, size), ctx)) {
      return nullptr;
    }
    TORCH_INTERNAL_ASSERT(candidate->mapped);

    while (candidate->size < size) {
      // invariant: free -> unmapped -> *
      // map_block will map some of unmapped and merge with free
      auto remaining = size - candidate->size;
      auto new_candidate = candidate->next;
      if (!map_block(
              new_candidate, std::min(remaining, candidate->next->size), ctx)) {
        return nullptr;
      }
      candidate = new_candidate;
    }
    candidate->pool->erase_from_blocks(candidate);
    return candidate;
  }

  /** moves a block into a pool of cached free blocks */
  void free_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    TORCH_INTERNAL_ASSERT(
        !block->allocated && block->event_count == 0 &&
        block->stream_uses.empty());

    record_trace(
        TraceEntry::FREE_COMPLETED,
        int64_t(block->ptr),
        block->requested_size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_allocated);

    block->context_when_allocated = nullptr;
    size_t original_block_size = block->size;
    size_t requested_size = block->requested_size;

    auto& pool = *block->pool;
    int64_t net_change_inactive_split_blocks = 0;
    int64_t net_change_inactive_split_size = 0;

    const std::array<Block*, 2> merge_candidates = {block->prev, block->next};
    for (Block* merge_candidate : merge_candidates) {
      const auto subsumed_size = try_merge_blocks(block, merge_candidate, pool);
      if (subsumed_size > 0) {
        net_change_inactive_split_blocks -= 1;
        net_change_inactive_split_size -= static_cast<int64_t>(subsumed_size);
      }
    }

    active_blocks.erase(block);
    // Makes sure the Block* isn't already present in the pool we're freeing it
    // back into.
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
    bool inserted = pool.insert_into_blocks(block).second;
    TORCH_INTERNAL_ASSERT(inserted);

    if (block->is_split()) {
      net_change_inactive_split_blocks += 1;
      net_change_inactive_split_size += static_cast<int64_t>(block->size);
    }

    StatTypes stat_types = get_stat_types_for_pool(pool);

    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      // inactive_split tries to capture the idea that blocks
      // cannot be freed when requested, but fully free pages
      // of expandable blocks can always be freed.
      // The logic to track this as statistic is pretty involved,
      // so we simply just exclude expandable segments from
      // inactive_split
      if (!block->expandable_segment_) {
        if (net_change_inactive_split_blocks > 0) {
          stats.inactive_split[stat_type].increase(
              static_cast<size_t>(net_change_inactive_split_blocks));
        } else if (net_change_inactive_split_blocks < 0) {
          stats.inactive_split[stat_type].decrease(
              static_cast<size_t>(-net_change_inactive_split_blocks));
        }
        if (net_change_inactive_split_size > 0) {
          stats.inactive_split_bytes[stat_type].increase(
              static_cast<size_t>(net_change_inactive_split_size));
        } else if (net_change_inactive_split_size < 0) {
          stats.inactive_split_bytes[stat_type].decrease(
              static_cast<size_t>(-net_change_inactive_split_size));
        }
      }
      stats.active[stat_type].decrease(1);
      stats.active_bytes[stat_type].decrease(original_block_size);
      stats.requested_bytes[stat_type].decrease(requested_size);
    });
  }

  /** combine previously split blocks. returns the size of the subsumed block,
   * or 0 on failure. */
  size_t try_merge_blocks(Block* dst, Block* src, BlockPool& pool) {
    if (!src || src->allocated || src->event_count > 0 ||
        !src->stream_uses.empty() || dst->mapped != src->mapped) {
      return 0;
    }

    AT_ASSERT(dst->is_split() && src->is_split());

    if (dst->prev == src) { // [src dst]
      dst->ptr = src->ptr;
      dst->prev = src->prev;
      if (dst->prev) {
        dst->prev->next = dst;
      }
      dst->context_when_segment_allocated =
          std::move(src->context_when_segment_allocated);
    } else { // [dest src]
      dst->next = src->next;
      if (dst->next) {
        dst->next->prev = dst;
      }
    }
    const size_t subsumed_size = src->size;
    dst->size += subsumed_size;
    // NOLINTNEXTLINE(clang-analyzer-deadcode.DeadStores)
    auto erased =
        src->mapped ? pool.erase_from_blocks(src) : pool.unmapped.erase(src);
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(erased == 1);
    delete src;

    return subsumed_size;
  }

  // Returns true iff the calling thread's current stream is in an active
  // CUDA stream capture. Allocator paths that gate on capture safety
  // (event insertion, deferred-free, OOM-time release_cached_blocks, ...)
  // use this in place of a bare allocation_scopes_.empty() check, so that
  // a private mempool diversion (use_mem_pool, NCCL register, warmup) is
  // not mistaken for a real capture.
  //
  // Two layers, from cheapest to most expensive:
  //   1. Device-wide state: CUDAGraphMemory reports whether a capture is
  //      in progress anywhere on this device, so the answer is trivially
  //      false. This is the common case and the hot path.
  //   2. Per-stream syscall: cudaStreamGetCaptureInfo on the current stream.
  //      Costs one TLS lookup + one driver call, only paid when some capture
  //      is active on this device. Distinguishes a non-capturing stream on a
  //      device that has another stream capturing (eager-eligible) from the
  //      capturing stream itself (must follow capture rules).
  //
  // The device-wide state read is safe because all callers hold `mutex`
  // (see CUDAGraphMemory::CaptureTracker::hasActiveCaptures()).
  bool is_capture_context() {
    if (!capture_tracker_.hasActiveCaptures()) [[likely]] {
      return false;
    }
    cudaStream_t stream = cuda::getCurrentCUDAStream(device_id).stream();
    return stream_get_capture_info(stream).status !=
        cudaStreamCaptureStatusNone;
  }

  BlockPool& get_pool(size_t size, cudaStream_t stream) {
    // allocation_scopes_ tracks active mempool diversions (real captures or
    // user-managed pools via use_mem_pool / NCCL registration / inductor
    // warmup). When non-empty we route allocations into the matching private
    // pool. It is usually empty, so we can short-circuit on the common path.
    if (!allocation_scopes_.empty()) [[unlikely]] {
      // Search allocation_scopes_ in LIFO order.
      for (auto& [pool_id, scope] : std::views::reverse(allocation_scopes_)) {
        if (scope(stream)) {
          auto it1 = graph_pools.find(pool_id);
          TORCH_INTERNAL_ASSERT(it1 != graph_pools.end());
          if (size <= kSmallSize) {
            return it1->second->small_blocks;
          } else {
            return it1->second->large_blocks;
          }
        }
      }
    }
    if (size <= kSmallSize) {
      return small_blocks;
    } else {
      return large_blocks;
    }
  }

  StatTypes get_stat_types_for_pool(const BlockPool& pool) {
    StatTypes stat_types = {false};
    stat_types[static_cast<size_t>(StatType::AGGREGATE)] = true;
    stat_types[static_cast<size_t>(
        pool.is_small ? StatType::SMALL_POOL : StatType::LARGE_POOL)] = true;
    return stat_types;
  }

  bool should_split(
      const Block* block,
      size_t size,
      bool is_expandable_segments_active) {
    // If the pool is marked as not splitting a segment, do not split
    if (no_split_pools.find(block->pool->owner_MempoolId()) !=
        no_split_pools.end()) {
      return false;
    }
    // Otherwise, check if the remaining size is greater than the minimum block
    // size
    size_t remaining = block->size - size;
    if (block->pool->is_small || is_expandable_segments_active) {
      return remaining >= kMinBlockSize;
    } else {
      return (size < AcceleratorAllocatorConfig::max_split_size()) &&
          (remaining > kSmallSize);
    }
  }

  static size_t get_allocation_size(size_t size) {
    if (size <= kSmallSize) {
      return kSmallBuffer;
    } else if (size < kMinLargeAlloc) {
      return AcceleratorAllocatorConfig::large_segment_size();
    } else {
      return kRoundLarge * ((size + kRoundLarge - 1) / kRoundLarge);
    }
  }

  bool get_free_block(AllocParams& p) {
    BlockPool& pool = *p.pool;

    if (allowed_memory_maximum.has_value() &&
        AcceleratorAllocatorConfig::garbage_collection_threshold() > 0.0)
        [[unlikely]] {
      // Track block reuse interval only when garbage collection is enabled.
      ++pool.get_free_blocks_call_count;
    }
    auto it = pool.blocks.lower_bound(&p.search_key);
    if (it == pool.blocks.end() || (*it)->stream != p.stream())
      return false;

    if ((*it)->expandable_segment_) {
      if (p.is_expandable_segments_active) {
        // if we are allocated to the part of the block that is expandable
        // for the purposes of "best fit" we consider its size to be the size it
        // can expand to, not the size it currently is. This means that we
        // sometimes have to search for blocks with bigger 'size' before
        // choosing this segment.
        auto expandable_size = [](Block* b) {
          return b->size + (b->next && !b->next->mapped ? b->next->size : 0);
        };
        auto next = it;
        next++;
        while ((*it)->expandable_segment_ && next != pool.blocks.end() &&
               (*next)->stream == p.stream() &&
               expandable_size(*next) < expandable_size(*it)) {
          it = next++;
        }
      } else {
        // Rarely expandable segments has been turned off after we have
        // already allocated some blocks as expandable. For instance,
        // since we cannot share expandable memory via IPC, someone might
        // temporarily disable it. In this case we need to honor this request
        // by only finding non-expandable blocks
        do {
          it++;
        } while (it != pool.blocks.end() && (*it)->expandable_segment_ &&
                 (*it)->stream == p.stream());
        if (it == pool.blocks.end() || (*it)->stream != p.stream()) {
          return false;
        }
      }
    }

    // Do not return an oversized block for a large request
    if ((p.size() < AcceleratorAllocatorConfig::max_split_size()) &&
        ((*it)->size >= AcceleratorAllocatorConfig::max_split_size()))
      return false;
    // Allow oversized block size to be rounded up but within a limit
    if ((p.size() >= AcceleratorAllocatorConfig::max_split_size()) &&
        ((*it)->size >=
         p.size() + AcceleratorAllocatorConfig::max_non_split_rounding_size()))
      return false;
    p.block = *it;
    pool.erase_from_blocks(p.block);
    return true;
  }

  bool trigger_free_memory_callbacks(AllocParams& p) {
    bool freed_memory = false;
    for (const auto& name : FreeCudaMemoryCallbacksRegistry()->Keys()) {
      freed_memory |=
          FreeCudaMemoryCallbacksRegistry()->Create(name)->Execute();
    }
    return freed_memory;
  }

  void garbage_collect_cached_blocks(
      const std::shared_ptr<GatheredContext>& context) {
    // Free unused cached blocks to reclaim GPU memory.
    // Unlike release_cached_blocks(), this does not enforce synchronization and
    // therefore should be of less overheads.

    if (!allowed_memory_maximum.has_value()) {
      return;
    }
    size_t gc_threshold = static_cast<size_t>(
        AcceleratorAllocatorConfig::garbage_collection_threshold() *
        static_cast<double>(allowed_memory_maximum.value()));
    // No need to trigger GC yet
    if (total_allocated_memory <= gc_threshold) {
      return;
    }
    const auto target_size = total_allocated_memory - gc_threshold;
    size_t gc_reclaimed = 0;

    // Calculate the total age of the free-able blocks. We'll use it later to
    // get "avg age" threshold.
    size_t total_age = 0.0;
    int freeable_block_count = 0;
    for (auto& b : large_blocks.blocks) {
      if (!b->is_split()) {
        total_age += b->gc_count();
        ++freeable_block_count;
      }
    }
    // No free-able blocks?
    if (freeable_block_count == 0) {
      return;
    }

    // Repeat GC until we reach reclaim > target size.
    bool block_freed = true;
    while (gc_reclaimed < target_size && block_freed == true &&
           freeable_block_count > 0) {
      // Free blocks exceeding this age threshold first.
      double age_threshold =
          static_cast<double>(total_age) / freeable_block_count;
      // Stop iteration if we can no longer free a block.
      block_freed = false;

      // Free blocks of > avg age. Don't stop upon reaching the target_size,
      // we don't want this GC to be triggered frequently.
      auto it = large_blocks.blocks.begin();
      while (it != large_blocks.blocks.end()) {
        Block* block = *it;
        ++it;
        if (!block->is_split() && !block->expandable_segment_ &&
            static_cast<double>(block->gc_count()) >= age_threshold) {
          block_freed = true;
          gc_reclaimed += block->size;
          total_age -= block->gc_count(); // Decrement the age
          freeable_block_count--; // One less block that can be freed
          release_block(block, context);
        }
      }
    }
  }

  // This function assumes that global lock has been taken while calling into
  // this function. We do cudaMalloc sync call in this function which
  // can be expensive while holding the lock. Hence, we pass-in the lock to the
  // function to temporarily release the lock before cudaMalloc call and acquire
  // it back again after the call so that other threads dont get blocked.
  bool alloc_block(
      AllocParams& p,
      bool isRetry,
      const std::shared_ptr<GatheredContext>& ctx,
      std::unique_lock<std::recursive_mutex>& lock) {
    // Defensively checks for preexisting CUDA error state.
    C10_CUDA_CHECK(cudaGetLastError());

    size_t size = p.alloc_size;
    void* ptr = nullptr;

    if (isRetry) {
      stats.num_alloc_retries += 1;
    }

    if (allowed_memory_maximum.has_value() &&
        total_allocated_memory + size > allowed_memory_maximum.value()) {
      p.err = cudaErrorMemoryAllocation;
      return false;
    }

    // When throw_on_cudamalloc_oom is enabled, check
    // per_process_memory_fraction to reject allocations that would exceed the
    // configured limit. This prevents fatal HSA/driver aborts by throwing
    // OutOfMemoryError instead.
    if (CUDAAllocatorConfig::throw_on_cudamalloc_oom()) {
      size_t device_total = device_prop.totalGlobalMem;
      size_t max_allowed = static_cast<size_t>(
          CUDAAllocatorConfig::per_process_memory_fraction() *
          static_cast<double>(device_total));
      if (total_allocated_memory + size > max_allowed) {
        stats.num_oom_rejections++;
        p.oom_rejection_info = {
            .rejected = true,
            .alloc_size = size,
            .total_allocated = total_allocated_memory,
            .device_total = device_total};
        C10_LOG_EVERY_MS(WARNING, 60000)
            << "Preemptively rejecting allocation: requested "
            << format_size(size) << " but total_allocated_memory ("
            << format_size(total_allocated_memory)
            << ") + requested size would exceed memory limit ("
            << format_size(max_allowed) << " = "
            << CUDAAllocatorConfig::per_process_memory_fraction() * 100
            << "% of " << format_size(device_total)
            << "). Set throw_on_cudamalloc_oom:false to disable.";
        p.err = cudaErrorMemoryAllocation;
        return false;
      }
    }

    if (p.is_expandable_segments_active) {
      p.block = try_allocate_expandable_block(
          p.device(), p.stream(), p.pool, p.size(), ctx);
      if (p.block) {
        p.err = cudaSuccess;
        if (p.pool->owner_PrivatePool) {
          // The block is for a CUDA graph's PrivatePool.
          p.pool->owner_PrivatePool->cudaMalloc_count++;
        }
      } else {
        p.err = cudaErrorMemoryAllocation;
      }
      return bool(p.block);
    } else {
      const bool has_custom_allocator =
          p.pool->owner_PrivatePool && p.pool->owner_PrivatePool->allocator();
      const bool release_lock =
          CUDAAllocatorConfig::release_lock_on_cudamalloc() ||
          has_custom_allocator;
      if (release_lock) {
        // At scope exit, acquire the lock again. This provides safety against
        // any potential exceptions in the cudaMallocMaybeCapturing function.
        // Custom allocators are arbitrary external code and may acquire the
        // Python GIL or their own locks, so never invoke them while holding the
        // caching allocator mutex.
        auto sg = c10::make_scope_exit([&]() { lock.lock(); });
        lock.unlock();
        p.err = cudaMallocMaybeCapturing(&ptr, size, p);
      } else {
        p.err = cudaMallocMaybeCapturing(&ptr, size, p);
      }
      if (release_lock) {
        TORCH_CHECK(
            lock.owns_lock(),
            "Failed to acquire lock after external allocation");
      }

      if (p.err != cudaSuccess) {
        if (p.err == cudaErrorMemoryAllocation) {
          // Logged on every failed attempt, including ones recovered by the
          // release-and-retry path, since each retry is a costly perf signal.
          // INFO (opt-in via TORCH_CPP_LOG_LEVEL=INFO) so workloads that
          // intentionally run near-full are not spammed by default (#193195).
          {
            size_t device_free = 0;
            size_t device_total = 0;
            (void)cudaMemGetInfo(&device_free, &device_total);
            LOG(INFO) << "memory allocation failed with OOM on device "
                      << static_cast<int>(device_id)
                      << " while trying to allocate " << size
                      << " bytes (free: " << device_free
                      << ", total: " << device_total << ").";
          }
          // If this is the first attempt (!isRetry), we can forgive and clear
          // CUDA's internal error state.
          //
          // If this is the second attempt (isRetry), malloc's TORCH_CHECK_WITH
          // will take over to throw a helpful exception. The user can choose
          // to catch the exception, free some stuff in their script, and
          // attempt the allocation again. In this case, we can also forgive and
          // clear CUDA's internal error state.
          (void)cudaGetLastError();
        } else {
          // If the error's unrelated to memory allocation, we should throw
          // immediately.
          C10_CUDA_CHECK(p.err);
        }
        return false;
      }
    }

    if (p.pool->owner_PrivatePool) {
      // The block is for a CUDA graph's PrivatePool.
      p.pool->owner_PrivatePool->cudaMalloc_count++;
    }

    total_allocated_memory += size;
    p.block = new Block(
        p.device(), p.stream(), size, p.pool, static_cast<char*>(ptr));
    p.block->registration_counter =
        registration_counter_global.fetch_add(1, std::memory_order_relaxed) + 1;
    for_each_selected_stat_type(p.stat_types, [&](size_t stat_type) {
      stats.segment[stat_type].increase(1);
      stats.reserved_bytes[stat_type].increase(size);
      if (p.pool->owner_PrivatePool) {
        const auto _mempool_id = p.pool->owner_MempoolId();
        stats.reserved_bytes_by_private_pools[_mempool_id][stat_type].increase(
            size);
      }
    });
    if (size >= AcceleratorAllocatorConfig::max_split_size())
      stats.oversize_segments.increase(1);
    auto reserved_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.reserved_bytes);
    reserved_bytes_gauge.record(
        stats.reserved_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    // p.block came from new, not cudaMalloc. It should not be nullptr here.
    TORCH_INTERNAL_ASSERT(p.block != nullptr && p.block->ptr != nullptr);
    stats.num_device_alloc++;
    record_trace(
        TraceEntry::SEGMENT_ALLOC,
        int64_t(p.block->ptr),
        p.block->size,
        p.stream(),
        p.device(),
        p.pool->owner_MempoolId(),
        ctx);
    p.block->context_when_segment_allocated = ctx;
    return true;
  }

  /** Free one or more oversize blocks to the system allocator.  But only enough
   * **/
  /** to satisfy the target size **/
  bool release_available_cached_blocks(
      const AllocParams& p,
      const std::shared_ptr<GatheredContext>& context,
      std::unique_lock<std::recursive_mutex>& lock) {
    // Drain only after this function's traversal and all its iterators have
    // finished. This also drains partial reclamation when the return value is
    // false and drains safely on exceptional exits.
    auto drain_deferred_frees = c10::make_scope_exit(
        [&]() { drain_deferred_custom_frees_outside_lock(lock); });
    if (AcceleratorAllocatorConfig::max_split_size() ==
        std::numeric_limits<size_t>::max())
      return false;
    // Like release_cached_blocks, not during graph capture. The pool is then
    // the capture's private pool, whose memory captured work can use, and
    // cudaFree is not permitted during capture.
    if (C10_UNLIKELY(is_capture_context()))
      return false;
    BlockPool& pool = *p.pool;

    // because of std::unique_ptr, block cannot be trivially copied
    // Use constructor for search key.
    Block key(p.search_key.device, p.search_key.stream, p.search_key.size);
    key.size = (key.size < AcceleratorAllocatorConfig::max_split_size())
        ? AcceleratorAllocatorConfig::max_split_size()
        : key.size;
    auto it = pool.blocks.lower_bound(&key);
    if (it == pool.blocks.end() || (*it)->stream != p.stream() ||
        (*it)->expandable_segment_) {
      // No single block is large enough; free multiple oversize blocks,
      // starting with the largest
      if (it == pool.blocks.begin())
        return false;
      size_t totalReleased = 0;
      --it; // Back up one item.  Now on the largest block for the correct
            // stream
      while ((totalReleased < key.size) &&
             ((*it)->size >= AcceleratorAllocatorConfig::max_split_size()) &&
             ((*it)->stream == p.stream())) {
        auto cur = it;
        bool is_first = cur == pool.blocks.begin();
        if (!is_first) {
          --it;
        }
        if (!(*cur)->expandable_segment_) {
          totalReleased += (*cur)->size;
          release_block(*cur, context);
        }
        if (is_first) {
          break;
        }
      }
      if (totalReleased < key.size)
        return false;
    } else {
      release_block(*it, context);
    }
    return true;
  }

  /**
   * If mempool_id is {0,0} (the default pool) and there are no
   * currently capturing memory pools, free the default pool's blocks
   * and also free the blocks of the freeable private pools.
   *
   * If mempool_id corresponds to a private pool that is freeable,
   * call synchronize_and_free_events() on that private pool. Free the
   * blocks of all freeable private pools, including this one.
   */
  bool release_cached_blocks(
      const std::shared_ptr<GatheredContext>& context,
      MempoolId_t mempool_id) {
    if (mempool_id.first == 0 && mempool_id.second == 0 &&
        !is_capture_context()) {
      // If no graph capture is underway, we can release *all* default pool
      // blocks.

      // First ensure that all blocks that can't currently be allocated due to
      // outstanding events are returned to the pool.
      synchronize_and_free_events(context);
      release_aliased_blocks(/*wait=*/true);

      // Free all non-split cached blocks to system allocator
      release_blocks(large_blocks, context);
      release_blocks(small_blocks, context);
    }

    for (auto it = graph_pools_freeable.begin();
         it != graph_pools_freeable.end();) {
      if (mempool_id.first != 0 || mempool_id.second != 0) {
        if (it->first == mempool_id) {
          // If there is an active mempool, we sync only the events
          // associated with the pool
          synchronize_and_free_events(context, it->second);
        } else {
          // otherwise we move on
          ++it;
          continue;
        }
      }
      // See notifyCaptureDestroy for the strategy here.
      TORCH_INTERNAL_ASSERT(it->second->use_count == 0);
      release_blocks(it->second->small_blocks, context);
      release_blocks(it->second->large_blocks, context);
      if (it->second->cudaMalloc_count == 0) {
        auto erase_count = graph_pools.erase(it->first);
        TORCH_INTERNAL_ASSERT(erase_count == 1);
        it = graph_pools_freeable.erase(it);
      } else {
        ++it;
      }
    }

    return true;
  }

  void release_expandable_segment(Block* block) {
    TORCH_INTERNAL_ASSERT(
        block->size == block->expandable_segment_->size(),
        "block disagrees with segment");
    TORCH_INTERNAL_ASSERT(!block->mapped);
    auto it =
        std::ranges::find(expandable_segments_, block->expandable_segment_);
    TORCH_INTERNAL_ASSERT(it != expandable_segments_.end());
    expandable_segments_.erase(it);
    block->pool->unmapped.erase(block);
    delete block->expandable_segment_;
    delete block;
  }

  void release_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    TORCH_INTERNAL_ASSERT(!block->expandable_segment_);
    stats.num_device_free++;
    record_trace(
        TraceEntry::SEGMENT_FREE,
        int64_t(block->ptr),
        block->size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_segment_allocated);

    auto* pool = block->pool;
    if (pool->owner_PrivatePool && pool->owner_PrivatePool->allocator()) {
      // Calling an arbitrary custom allocator while holding the caching
      // allocator mutex can deadlock against the callback's own locks (in
      // particular, the Python GIL). Retain the allocator in the pending queue;
      // the reclamation owner detaches that queue before unlocking and
      // invoking the frees.
      deferred_custom_frees_.emplace_back(
          pool->owner_PrivatePool->allocator_, block->ptr);
    } else {
      C10_CUDA_CHECK(cudaFree((void*)block->ptr));
    }
    total_allocated_memory -= block->size;

    if (pool->owner_PrivatePool) {
      // The cudaFreed block belonged to a CUDA graph's PrivatePool.
      TORCH_INTERNAL_ASSERT(pool->owner_PrivatePool->cudaMalloc_count > 0);
      pool->owner_PrivatePool->cudaMalloc_count--;
    }

    StatTypes stat_types = get_stat_types_for_pool(*pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.segment[stat_type].decrease(1);
      stats.reserved_bytes[stat_type].decrease(block->size);
      if (pool->owner_PrivatePool) {
        auto _mempool_id = pool->owner_MempoolId();
        stats.reserved_bytes_by_private_pools[_mempool_id][stat_type].decrease(
            block->size);
      }
    });
    auto reserved_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.reserved_bytes);
    reserved_bytes_gauge.record(
        stats.reserved_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    if (block->size >= AcceleratorAllocatorConfig::max_split_size())
      stats.oversize_segments.decrease(1);
    pool->erase_from_blocks(block);
    delete block;
  }

  void unmap_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    auto unmapped = block->expandable_segment_->unmap(
        SegmentRange{block->ptr, block->size});
    if (unmapped.size == 0) {
      return;
    }
    block->pool->erase_from_blocks(block);
    split_off_range(block, unmapped);
    block->mapped = false;
    record_unmap(block, context);

    try_merge_blocks(block, block->prev, *block->pool);
    try_merge_blocks(block, block->next, *block->pool);
    block->pool->unmapped.insert(block);
  }

  // Shrinks a free block, already out of its pool, to range, returning the
  // pages on either side to the pool as free blocks.
  void split_off_range(Block* block, SegmentRange range) {
    ptrdiff_t before_size = range.ptr - static_cast<char*>(block->ptr);
    if (before_size > 0) {
      // prev? -> before_free -> block
      Block* before_free = new Block(
          block->device, block->stream, before_size, block->pool, block->ptr);
      before_free->expandable_segment_ = block->expandable_segment_;
      before_free->registration_counter = block->registration_counter;
      before_free->splice(block->prev, block);
      block->pool->insert_into_blocks(before_free);
    }

    auto after_size = block->size - (before_size + range.size);
    if (after_size > 0) {
      // block -> after_free -> next?
      Block* after_free = new Block(
          block->device,
          block->stream,
          after_size,
          block->pool,
          range.ptr + range.size);
      after_free->expandable_segment_ = block->expandable_segment_;
      after_free->registration_counter = block->registration_counter;
      after_free->splice(block, block->next);
      block->pool->insert_into_blocks(after_free);
    }

    block->ptr = range.ptr;
    block->size = range.size;
  }

  // Accounts for block's pages leaving reserved memory.
  void record_unmap(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    // update statistics
    total_allocated_memory -= block->size;
    StatTypes stat_types = get_stat_types_for_pool(*block->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.reserved_bytes[stat_type].decrease(block->size);
      if (block->pool->owner_PrivatePool) {
        auto _mempool_id = block->pool->owner_MempoolId();
        stats.reserved_bytes_by_private_pools[_mempool_id][stat_type].decrease(
            block->size);
      }
    });
    auto reserved_bytes_gauge =
        STATIC_GAUGE(pytorch.CUDACachingAllocator.reserved_bytes);
    reserved_bytes_gauge.record(
        stats.reserved_bytes[static_cast<int64_t>(StatType::AGGREGATE)]
            .current);

    if (block->pool->owner_PrivatePool) {
      // The cudaFreed block belonged to a CUDA graph's PrivatePool.
      TORCH_INTERNAL_ASSERT(
          block->pool->owner_PrivatePool->cudaMalloc_count > 0);
      block->pool->owner_PrivatePool->cudaMalloc_count--;
    }

    stats.num_device_free++;
    record_trace(
        TraceEntry::SEGMENT_UNMAP,
        int64_t(block->ptr),
        block->size,
        block->stream,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_segment_allocated);
  }
  void release_blocks(
      BlockPool& pool,
      const std::shared_ptr<GatheredContext>& context) {
    std::vector<Block*> to_unmap;
    // Frees all non-split blocks
    auto it = pool.blocks.begin();
    while (it != pool.blocks.end()) {
      Block* block = *it;
      ++it;
      if (block->expandable_segment_) {
        // unmapping will mutate the free pool
        // so just gather what needs to be freed
        // to avoid invalidating the iterator
        to_unmap.push_back(block);
      } else if (!block->prev && !block->next) {
        release_block(block, context);
      }
    }
    for (Block* block : to_unmap) {
      unmap_block(block, context);
      if (!block->prev && !block->next) {
        release_expandable_segment(block);
      }
    }
  }

  EventPool::Event create_event_internal(c10::DeviceIndex idx) {
    // Leak the event pool to avoid shutdown issues.
    static auto* event_pool = new EventPool();
    return event_pool->get(idx);
  }

  void synchronize_and_free_events(
      const std::shared_ptr<GatheredContext>& context,
      PrivatePool* pool = nullptr) {
    // Synchronize on outstanding events and then free associated blocks.
    stats.num_sync_all_streams++;

    // This function syncs, so graph capture should not be underway. Might as
    // well make sure capture-deferred end of life events get processed too.
    TORCH_INTERNAL_ASSERT(!is_capture_context());
    insert_events_deferred_until_no_capture(context);

    for (auto it = cuda_events.begin(); it != cuda_events.end();) {
      for (auto e = it->second.begin(); e != it->second.end();) {
        Block* block = e->second;

        // If a pool was passed, only synchronize the events
        // that are associated with the pool, otherwise move on
        if (pool && block->pool->owner_PrivatePool != pool) {
          ++e;
          continue;
        }

        EventPool::Event event = std::move(e->first);

        C10_CUDA_CHECK(cudaEventSynchronize(*event));

        block->event_count--;
        if (block->event_count == 0) {
          free_block(block, context);
        }
        // We are done with the event, so erase it from the deque
        e = it->second.erase(e);
      }

      // If the events deque is empty, only then erase the
      // cuda event from the events map
      if (it->second.empty()) {
        it = cuda_events.erase(it);
      } else {
        it++;
      }
    }
  }

  void remove_cudagraph_stream_uses(Block* block) {
    // remove stream uses added during cudagraph capture
    // (i.e., block->stream_uses - block->cudagraph_stream_uses)
    if (block_to_cudagraph_stream_uses.contains(block)) [[unlikely]] {
      stream_set streams(std::move(block->stream_uses));
      AT_ASSERT(block->stream_uses.empty());
      for (auto& stream : streams) {
        if (block_to_cudagraph_stream_uses[block].find(stream) ==
            block_to_cudagraph_stream_uses[block].end()) {
          block->stream_uses.insert(stream);
        }
      }
      block_to_cudagraph_stream_uses.erase(block);
    }
  }

  void insert_events(Block* block) {
    c10::DeviceIndex prev_device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&prev_device));

    stream_set streams(std::move(block->stream_uses));
    AT_ASSERT(block->stream_uses.empty());
    for (auto& stream : streams) {
      C10_CUDA_CHECK(c10::cuda::SetDevice(stream.device_index()));

      EventPool::Event event = create_event_internal(stream.device_index());
      C10_CUDA_CHECK(cudaEventRecord(*event, stream.stream()));

      block->event_count++;
      cuda_events[stream].emplace_back(std::move(event), block);
    }

    C10_CUDA_CHECK(c10::cuda::MaybeSetDevice(prev_device));
  }

  void insert_events_deferred_until_no_capture(
      const std::shared_ptr<GatheredContext>& context) {
    if (!deferred_blocks.empty()) [[unlikely]] {
      for (auto& [block, inserted_empty_nodes] : deferred_blocks) {
        TORCH_INTERNAL_ASSERT(!block->stream_uses.empty());
        // only streams recorded before cudagraph will be used to insert events
        // since we know all streams recorded during cudagraph must have
        // completed (refer to Section 3.2.8.7.3.1 Cross-stream Dependencies and
        // Events in CUDA Programming Guide).
        remove_cudagraph_stream_uses(block);
        insert_events(block);
        if (block->event_count == 0) {
          free_block(block, context);
        }
      }
      deferred_blocks.clear();
    }
  }

  void process_events(const std::shared_ptr<GatheredContext>& context) {
    insert_events_deferred_until_no_capture(context);

    // Process outstanding cudaEvents. Events that are completed are
    // removed from the queue, and the 'event_count' for the
    // corresponding allocation is decremented. We maintain a separate
    // list of events per stream to avoid head-of-line delays if one
    // or more streams has long-running operations.

    // Iterate over different streams.
    for (auto it = cuda_events.begin(); it != cuda_events.end();) {
      // Iterate over this stream's (event, block) pairs.
      while (!it->second.empty()) {
        auto& e = it->second.front();
        EventPool::Event event = std::move(e.first);
        Block* block = e.second;

        cudaError_t err = C10_CUDA_ERROR_HANDLED(cudaEventQuery(*event));
        if (err == cudaErrorNotReady) {
          // ignore and clear the error if not ready
          (void)cudaGetLastError();
          // Return the ownership of the Event (unique ptr)
          e.first = std::move(event);
          break;
        } else if (err != cudaSuccess) {
          C10_CUDA_CHECK(err);
        }

        block->event_count--;
        if (block->event_count == 0) {
          free_block(block, context);
        }
        it->second.pop_front();
      }

      if (it->second.empty()) {
        it = cuda_events.erase(it);
      } else {
        it++;
      }
    }
  }

  // Iterates over sizes of all memory blocks for given device in given pool
  void cache_info_aux(const BlockPool& pool, size_t* largest) {
    for (const auto& block : pool.blocks) {
      const auto blocksize = block->size;
      if (blocksize > *largest) {
        *largest = blocksize;
      }
    }
  }

  void record_trace(
      TraceEntry::Action action,
      size_t addr,
      size_t size,
      cudaStream_t stream,
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::shared_ptr<GatheredContext> context,
      std::optional<std::string> metadata_override = std::nullopt) {
    if (!record_history && trace_trackers_.empty())
      return;
    std::string compile_string = "N/A";
    if (!compile_context.empty()) {
      compile_string = compile_context.top();
    }
    TraceEntry te(
        action,
        device,
        addr,
        size,
        reinterpret_cast<void*>(stream),
        mempool_id,
        getApproximateTime(),
        record_context_ >= RecordContext::ALLOC ? std::move(context) : nullptr,
        compile_string,
        metadata_override ? std::move(*metadata_override) : user_metadata);
    te.internal_metadata_ = internal_metadata_tag;

    // Callbacks should not include any Pytorch call
    for (const auto& cb : trace_trackers_) {
      cb(te);
    }

    if (record_history) {
      // Skip if action is in the skip_actions set
      bool should_skip = skip_actions_list.contains(action);
      if (!should_skip) {
        alloc_buffer.insertEntries(te);
      }
    }
  }
};

// Returns whether to force all allocations to bypass the caching allocator and
// go straight to cudaMalloc.  This setting is useful when debugging GPU memory
// errors, since the caching allocator foils cuda-memcheck.
static bool forceUncachedAllocator() {
  // Allow either CUDA or HIP name for env var for maximum user comfort
  // the CUDA env var avoids being hipified in cuda_to_hip_mappings.py
  static auto has_cuda_env =
      c10::utils::check_env("PYTORCH_NO_CUDA_MEMORY_CACHING") == true;
  static auto has_rocm_env =
      c10::utils::check_env("PYTORCH_NO_HIP_MEMORY_CACHING") == true;
  static bool force_uncached = has_cuda_env || has_rocm_env;
  return force_uncached;
}

static void* uncached_allocate(size_t size) {
  void* devPtr = nullptr;
#if defined(USE_ROCM) && defined(USE_ASAN)
  // The narrowest atomicCAS for HIP is 4 bytes.
  // Under ASAN, to avoid legitimate buffer overruns by atomicCAS,
  // we pad all allocations to the nearest 4 bytes.
  size = (size + 3) & ~size_t(3);
#endif
  // Deliberately don't use cudaMallocMaybeCapturing here, to force an error
  // if someone tries to use forceUncachedAllocator while capturing.
  C10_CUDA_CHECK(cudaMalloc(&devPtr, size));
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_allocation(
        c10::kCUDA, reinterpret_cast<uintptr_t>(devPtr));
  }
  return devPtr;
}

static void uncached_delete(void* ptr) {
  if (TORCH_SDT_IS_ENABLED(free)) {
    TORCH_SDT_WITH_SEMAPHORE(free, ptr);
  }

  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_deallocation(
        c10::kCUDA, reinterpret_cast<uintptr_t>(ptr));
  }
  C10_CUDA_CHECK(cudaFree(ptr));
}

static void local_raw_delete(void* ptr);
// NOLINTBEGIN(misc-use-internal-linkage)
thread_local std::stack<std::string> DeviceCachingAllocator::compile_context;
thread_local std::string DeviceCachingAllocator::user_metadata;
// NOLINTEND(misc-use-internal-linkage)

class NativeCachingAllocator : public CUDAAllocator {
 private:
  // allows this allocator to be turned on and off programmatically
  bool enable_ = true;

  // Shard allocation region to have independent mutexes to reduce contention.
  static constexpr size_t kNumMutexShard = 67;

  struct alignas(hardware_destructive_interference_size) AlignedMutex {
    std::mutex m;
  };

  std::array<AlignedMutex, kNumMutexShard> mutex;

  // allocated blocks by device pointer
  std::array<ska::flat_hash_map<const void*, Block*>, kNumMutexShard>
      allocated_blocks;

  static size_t get_mutex_shard_id(const void* ptr) {
    return twang_mix64(reinterpret_cast<uintptr_t>(ptr)) % kNumMutexShard;
  }

  void add_allocated_block(Block* block) {
    // NOLINTNEXTLINE(clang-analyzer-core.CallAndMessage)
    const auto mutex_shard_id = get_mutex_shard_id(block->ptr);
    std::lock_guard<std::mutex> lock(mutex[mutex_shard_id].m);
    allocated_blocks[mutex_shard_id][block->ptr] = block;
  }

  // Variables by memory snapshot
  c10::ApproximateClockToUnixTimeConverter clock_converter;
  bool record_history = false;
  RingBuffer<AnnotationEntry> annotation_buffer;

 public:
  std::vector<std::unique_ptr<DeviceCachingAllocator>> device_allocator;

  Block* get_allocated_block(const void* ptr, bool remove = false) {
    const auto mutex_shard_id = get_mutex_shard_id(ptr);
    std::lock_guard<std::mutex> lock(mutex[mutex_shard_id].m);
    auto it = allocated_blocks[mutex_shard_id].find(ptr);
    if (it == allocated_blocks[mutex_shard_id].end()) {
      return nullptr;
    }
    Block* block = it->second;
    if (remove) {
      allocated_blocks[mutex_shard_id].erase(it);
    }
    return block;
  }

  void init(int device_count) override {
    const auto size = static_cast<int64_t>(device_allocator.size());
    if (size < device_count) {
      device_allocator.resize(device_count);
      for (const auto i : c10::irange(size, device_count)) {
        device_allocator[i] = std::make_unique<DeviceCachingAllocator>(
            static_cast<c10::DeviceIndex>(i));
      }
    }
  }

  bool initialized() override {
    return !device_allocator.empty();
  }

  /** allocates a block which is safe to use from the provided stream */
  void malloc(
      void** devPtr,
      c10::DeviceIndex device,
      size_t size,
      cudaStream_t stream) {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    Block* block = device_allocator[device]->malloc(size, stream);
    // block can be nullptr if allocation was rejected by
    // throw_on_cudamalloc_oom
    // + per_process_memory_fraction policy. Throw OutOfMemoryError so callers
    // with OOM error handlers can catch it gracefully.
    if (!block) [[unlikely]] {
      TORCH_CHECK_WITH(
          OutOfMemoryError,
          false,
          "CUDA out of memory. Allocation was preemptively rejected because "
          "it would exceed per_process_memory_fraction limit. Requested size: ",
          format_size(size));
    }
    add_allocated_block(block);
    *devPtr = block->ptr;
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_allocation(
          c10::kCUDA, reinterpret_cast<uintptr_t>(*devPtr));
    }
  }

  void restoreExpandableSegment(
      c10::DeviceIndex device,
      cudaStream_t stream,
      MempoolId_t mempool_id,
      bool is_small,
      size_t address,
      size_t reserve_size,
      size_t segment_size,
      Expandable_Segments_Handle_Type handle_type,
      const std::vector<std::pair<size_t, size_t>>& mapped_ranges) override {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    device_allocator[device]->restore_expandable_segment(
        stream,
        mempool_id,
        is_small,
        address,
        reserve_size,
        segment_size,
        handle_type,
        mapped_ranges);
  }

  void mallocWithAddress(
      void** devPtr,
      c10::DeviceIndex device,
      size_t size,
      cudaStream_t stream,
      void* addr) {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    Block* block =
        device_allocator[device]->mallocWithAddress(size, stream, addr);
    TORCH_CHECK(
        block != nullptr,
        "Could not allocate CUDA storage at exact address ",
        addr);
    add_allocated_block(block);
    *devPtr = block->ptr;
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_allocation(
          c10::kCUDA, reinterpret_cast<uintptr_t>(*devPtr));
    }
  }

  void free(void* ptr) {
    if (!ptr) {
      return;
    }
    Block* block = get_allocated_block(ptr, true /* remove */);
    if (!block) {
      TORCH_CHECK(false, "invalid device pointer: ", ptr);
    }
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_deallocation(
          c10::kCUDA, reinterpret_cast<uintptr_t>(block->ptr));
    }
    device_allocator[block->device]->free(block);
  }

  double getMemoryFraction(c10::DeviceIndex device) override {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    return device_allocator[device]->getMemoryFraction();
  }

  void setMemoryFraction(double fraction, c10::DeviceIndex device) override {
    TORCH_CHECK(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    device_allocator[device]->setMemoryFraction(fraction);
  }

  std::vector<StreamSegmentSize> getExpandableSegmentSizes(
      c10::DeviceIndex device) override {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocator.size(),
        "Allocator not initialized for device ",
        device,
        ": did you call init?");
    return device_allocator[device]->getExpandableSegmentSizes();
  }

  void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t alloc_buffer_max_entries,
      RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) override {
    record_history = enabled;
    annotation_buffer.setMaxEntries(alloc_buffer_max_entries);
    if (!enabled || clearHistory) {
      annotation_buffer.clear();
    }
    for (auto& allocator : device_allocator) {
      allocator->recordHistory(
          enabled,
          context_recorder,
          alloc_buffer_max_entries,
          when,
          clearHistory,
          skip_actions);
    }
  }

  void recordAnnotation(
      const std::vector<std::pair<std::string, std::string>>& md) override {
    if (!record_history) {
      return;
    }
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    auto ae = AnnotationEntry(
        /*device=*/device,
        /*time=*/getApproximateTime());
    for (const auto& md_pair : md) {
      ae.recordUserMetadata(md_pair.first, md_pair.second);
    }
    annotation_buffer.insertEntries(ae);
  }

  void pushCompileContext(std::string& md) override {
    if (!record_history) {
      return;
    }
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    device_allocator[device]->pushCompileContext(md);
  }

  void popCompileContext() override {
    if (!record_history) {
      return;
    }
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    device_allocator[device]->popCompileContext();
  }

  bool supportsUserMetadata() override {
    return true;
  }

  void setUserMetadata(const std::string& metadata) override {
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    device_allocator[device]->setUserMetadata(metadata);
  }

  std::string getUserMetadata() override {
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    return device_allocator[device]->getUserMetadata();
  }

  void annotateMemory(const void* ptr, const std::string& metadata) override {
    Block* block = get_allocated_block(ptr);
    TORCH_CHECK(
        block, "annotateMemory: no live allocation found at pointer ", ptr);
    device_allocator[block->device]->annotateMemory(block, metadata);
  }

  bool isHistoryEnabled() override {
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    return device_allocator[device]->isHistoryEnabled();
  }

  std::shared_ptr<GatheredContext> getContextForPointer(
      const void* ptr) override {
    Block* block = get_allocated_block(ptr);
    if (!block) {
      return nullptr;
    }
    return block->context_when_allocated;
  }

  bool checkPoolLiveAllocations(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      const std::unordered_set<void*>& expected_live_allocations) override {
    return device_allocator[device]->checkPoolLiveAllocations(
        mempool_id, expected_live_allocations);
  }

  void attachOutOfMemoryObserver(OutOfMemoryObserver observer) override {
    for (auto& allocator : device_allocator) {
      allocator->attachOutOfMemoryObserver(observer);
    }
  }

  void attachOomRejectionObserver(OomRejectionObserver observer) override {
    for (auto& allocator : device_allocator) {
      allocator->attachOomRejectionObserver(observer);
    }
  }

  void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) override {
    for (auto& allocator : device_allocator) {
      allocator->attachAllocatorTraceTracker(tracker);
    }
  }

  void emptyCache(MempoolId_t mempool_id) override {
    for (auto& da : device_allocator)
      da->emptyCache(mempool_id);
  }

  void enable(bool value) override {
    enable_ = value;
  }

  bool isEnabled() const override {
    // Reflects both the user toggle and the
    // PYTORCH_NO_(CUDA|HIP)_MEMORY_CACHING env-var bypass so external callers
    // (e.g. inductor's cudagraph guard) see a single combined predicate.
    return enable_ && !forceUncachedAllocator();
  }

  void* getBaseAllocation(void* ptr, size_t* outSize) override {
    Block* block = get_allocated_block(ptr);
    if (!block) {
      TORCH_CHECK(false, "invalid device pointer: ", ptr);
    }
    return device_allocator[block->device]->getBaseAllocation(block, outSize);
  }

  bool mappedBySelf(const void* ptr) {
    Block* block = get_allocated_block(ptr);
    return block != nullptr &&
        !(block->pool->owner_PrivatePool &&
          block->pool->owner_PrivatePool->allocator());
  }

  ShareableHandle shareIpcHandle(void* ptr) override {
    Block* block = get_allocated_block(ptr);
    if (!block) {
      TORCH_CHECK(false, "invalid device pointer: ", ptr);
    }
    return device_allocator[block->device]->shareIpcHandle(block);
  }

  void recordStream(const DataPtr& ptr, cuda::CUDAStream stream) override {
    // Empty tensor's storage().data() might be a null ptr. As there is no
    // blocks associated with those tensors, it is fine to do nothing here.
    if (!ptr.get()) {
      return;
    }

    // If a tensor is not allocated by this instance, simply skip
    // This usually happens when CUDA tensors are shared across processes,
    // we have implemented reference counting based sharing mechanism to
    // guarantee tensors won't be accidentally freed by one process while
    // they are still being used in another
    if (ptr.get_deleter() != &local_raw_delete)
      return;

    Block* block = get_allocated_block(ptr.get());
    // block must not be null reaching here
    TORCH_INTERNAL_ASSERT(block != nullptr, "No allocated block can be found");
    device_allocator[block->device]->recordStream(block, stream);
  }

  SnapshotInfo snapshot(MempoolId_t mempool_id, bool include_traces) override {
    SnapshotInfo result;

    if (include_traces) {
      // Set-up converter to convert timestamps from tsc to microseconds.
      auto tsc_to_ns = clock_converter.makeConverter();
      auto tsc_to_us = [=](approx_time_t t_approx) {
        return tsc_to_ns(t_approx) / 1000;
      };

      // Get AnnotationEntry list and convert the timestamps.
      annotation_buffer.getEntries(result.external_annotations);
      for (auto& ae : result.external_annotations) {
        ae.time_.t_ = tsc_to_us(ae.time_.approx_t_);
      }

      // Get the device_traces' TraceEntry lists.
      for (auto& da : device_allocator) {
        result.device_traces.emplace_back(da->trace(tsc_to_us));
        auto snap = da->snapshot(mempool_id);
        result.segments.insert(result.segments.end(), snap.begin(), snap.end());
      }
    } else {
      // Fast path: skip traces and annotations entirely
      for (auto& da : device_allocator) {
        auto snap = da->snapshot(mempool_id);
        result.segments.insert(result.segments.end(), snap.begin(), snap.end());
      }
    }

    auto& md = result.config_metadata;
    md.garbage_collection_threshold =
        AcceleratorAllocatorConfig::garbage_collection_threshold();
    md.max_split_size = AcceleratorAllocatorConfig::max_split_size();
    md.pinned_num_register_threads =
        CUDAAllocatorConfig::pinned_num_register_threads();
    md.expandable_segments = CUDAAllocatorConfig::expandable_segments();
    md.release_lock_on_malloc =
        CUDAAllocatorConfig::release_lock_on_cudamalloc();
    md.pinned_use_host_register =
        CUDAAllocatorConfig::pinned_use_cuda_host_register();
    md.last_allocator_settings =
        AcceleratorAllocatorConfig::last_allocator_settings();
    md.graph_capture_record_stream_reuse =
        CUDAAllocatorConfig::graph_capture_record_stream_reuse();
    md.roundup_power2_divisions =
        AcceleratorAllocatorConfig::roundup_power2_divisions();
    md.max_round_threshold =
        AcceleratorAllocatorConfig::pinned_max_round_threshold();
    md.max_cached_size = AcceleratorAllocatorConfig::pinned_max_cached_size();

    return result;
  }

  std::shared_ptr<AllocatorState> getCheckpointState(
      c10::DeviceIndex device,
      MempoolId_t id) override {
    return device_allocator[device]->getCheckpointState(id);
  }

  /**
   * @brief Checkpoint the private pool state identified in `as` to its prior
   * state
   *
   * @param device - device of the pool to manipulate
   * @param as - allocator state
   * @param stale_live_storages - storages of tensors which are currently
   * allocated but which will be not be allocated after the checkpoint is set.
   * For these storages we will remove their deleter function.
   * @return CheckpointDelta - Freed Pointers and DataPtrs that contain deleter
   * functions for all allocated blocks in the new checkpoint state.
   */
  CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex device,
      std::shared_ptr<AllocatorState> as) override {
    std::shared_ptr<PrivatePoolState> pps =
        std::dynamic_pointer_cast<PrivatePoolState>(as);

    TORCH_CHECK(pps, "Expected PrivatePoolState");

    auto rr = device_allocator[device]->setCheckpointPoolState(*pps);

    CheckpointDelta cpd;
    for (void* ptr : rr.allocations_freed) {
      get_allocated_block(ptr, /*remove*/ true);
      cpd.ptrs_freed.push_back(ptr);
    }
    for (Block* block : rr.allocations_created) {
      add_allocated_block(block);
      cpd.dataptrs_allocd.emplace_back(
          block->ptr,
          block->ptr,
          &local_raw_delete,
          Device(DeviceType::CUDA, device));
    }

    return cpd;
  }

  DataPtr allocate(size_t size) override {
    constexpr size_t one_exa_bytes = 1152921504606846976ULL;
    TORCH_CHECK_WITH(
        OutOfMemoryError,
        size < one_exa_bytes,
        "CUDA out of memory. Tried to allocate more than 1EB memory.");
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    void* devPtr = nullptr;
    void (*deleteFunc)(void*) = &local_raw_delete;
    CUDAStream stream = cuda::getCurrentCUDAStream(device);

    if (!isEnabled()) {
      deleteFunc = &uncached_delete;
      devPtr = uncached_allocate(size);
    } else {
      if (size != 0) {
        this->malloc(&devPtr, device, size, stream);
      }
    }

    if (size && TORCH_SDT_IS_ENABLED(malloc)) {
      TORCH_SDT_WITH_SEMAPHORE(malloc, devPtr, device, size, stream.id());
    }

    return {devPtr, devPtr, deleteFunc, Device(DeviceType::CUDA, device)};
  }

  DataPtr allocateWithAddress(size_t size, void* addr) override {
    c10::DeviceIndex device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
    TORCH_CHECK(
        !forceUncachedAllocator() && isEnabled(),
        "Exact-address allocation is only supported by the native CUDA caching allocator");
    void* devPtr = nullptr;
    CUDAStream stream = cuda::getCurrentCUDAStream(device);
    if (size != 0) {
      mallocWithAddress(&devPtr, device, size, stream, addr);
    }
    if (size && TORCH_SDT_IS_ENABLED(malloc)) {
      TORCH_SDT_WITH_SEMAPHORE(malloc, devPtr, device, size, stream.id());
    }
    return {
        devPtr, devPtr, &local_raw_delete, Device(DeviceType::CUDA, device)};
  }

  DeleterFnPtr raw_deleter() const override {
    if (!isEnabled()) {
      return &uncached_delete;
    } else {
      return &local_raw_delete;
    }
  }
  void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) override {
    device_allocator[device]->cacheInfo(largestBlock);
  }
  void assertValidDevice(c10::DeviceIndex device) {
    const auto device_num = device_allocator.size();
    TORCH_CHECK(
        0 <= device && device < static_cast<int64_t>(device_num),
        "Invalid device argument ",
        device,
        ": did you call init?");
  }

  DeviceStats getDeviceStats(c10::DeviceIndex device) override {
    assertValidDevice(device);
    return device_allocator[device]->getStats();
  }

  void resetAccumulatedStats(c10::DeviceIndex device) override {
    assertValidDevice(device);
    device_allocator[device]->resetAccumulatedStats();
  }

  void resetPeakStats(c10::DeviceIndex device) override {
    assertValidDevice(device);
    device_allocator[device]->resetPeakStats();
  }

  void createOrIncrefPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::shared_ptr<CUDAAllocator> allocator) override {
    assertValidDevice(device);
    device_allocator[device]->createOrIncrefPool(
        std::move(mempool_id), std::move(allocator));
  }

  void setUseOnOOM(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      bool use_on_oom) override {
    assertValidDevice(device);
    device_allocator[device]->setUseOnOOM(std::move(mempool_id), use_on_oom);
  }

  void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) override {
    assertValidDevice(device);
    device_allocator[device]->setNoSplit(std::move(mempool_id));
  }

  // CUDAGraph interactions
  void beginAllocateToPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) override {
    assertValidDevice(device);
    device_allocator[device]->beginAllocateToPool(
        std::move(mempool_id), std::move(filter));
  }

  void endAllocateToPool(c10::DeviceIndex device, MempoolId_t mempool_id)
      override {
    assertValidDevice(device);
    device_allocator[device]->endAllocateToPool(mempool_id);
  }

  void markCaptureBegin(c10::DeviceIndex device) override {
    assertValidDevice(device);
    device_allocator[device]->markCaptureBegin();
  }

  void markCaptureBegin(
      c10::DeviceIndex device,
      const CUDAGraphMemory::CaptureRegistration& registration) {
    assertValidDevice(device);
    device_allocator[device]->markCaptureBegin(registration);
  }

  void markCaptureEnd(c10::DeviceIndex device) override {
    assertValidDevice(device);
    device_allocator[device]->markCaptureEnd();
  }

  size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id) {
    assertValidDevice(device);
    return device_allocator[device]->markCaptureEnd(capture_id);
  }

  bool isCaptureContext(c10::DeviceIndex device) override {
    // Before init() no CUDAGraph can have begun a capture.
    if (device < 0 || static_cast<size_t>(device) >= device_allocator.size()) {
      return false;
    }
    return device_allocator[device]->isCaptureContext();
  }

  void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) override {
    assertValidDevice(device);
    device_allocator[device]->releasePool(std::move(mempool_id));
  }

  int getPoolUseCount(c10::DeviceIndex device, MempoolId_t mempool_id)
      override {
    assertValidDevice(device);
    return device_allocator[device]->getPoolUseCount(std::move(mempool_id));
  }

  void* raw_alloc(size_t nbytes) override {
    if (nbytes == 0) {
      return nullptr;
    }
    void* r = nullptr;
    if (!isEnabled()) {
      r = uncached_allocate(nbytes);
    } else {
      c10::DeviceIndex device = 0;
      C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
      malloc(&r, device, nbytes, cuda::getCurrentCUDAStream(device));
    }
    return r;
  }

  void* raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) override {
    if (nbytes == 0) {
      return nullptr;
    }
    void* r = nullptr;
    if (!isEnabled()) {
      r = uncached_allocate(nbytes);
    } else {
      c10::DeviceIndex device = 0;
      C10_CUDA_CHECK(c10::cuda::GetDevice(&device));
      malloc(&r, device, nbytes, stream);
    }
    return r;
  }

  void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access)
      override {
    c10::cuda::CUDAGuard device_guard(dev);
    cudaError_t err = cudaDeviceEnablePeerAccess(dev_to_access, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
      // ignore and clear the error if access was already enabled
      (void)cudaGetLastError();
    } else {
      C10_CUDA_CHECK(err);
    }
    device_allocator[dev_to_access]->addPeerAccess(dev);
    std::lock_guard<std::mutex> lock(IpcMutex);
    for (auto& entry : ipcMemHandle_to_devptr) {
      if (entry.second.device_ == dev_to_access &&
          entry.second.expandable_segment_) {
        entry.second.expandable_segment_->addPeer(dev);
      }
    }
  }

  cudaError_t memcpyAsync(
      void* dst,
      int dstDevice,
      const void* src,
      int srcDevice,
      size_t count,
      cudaStream_t stream,
      bool p2p_enabled) override {
    if (p2p_enabled || // memcpy ok because memory is mapped in both devices
        srcDevice == dstDevice || // memcpy ok on a single device
        // memcpy ok because both dst and src must have come from cudaMalloc
        (!device_allocator[dstDevice]->hasAllocatedExpandableSegments() &&
         !device_allocator[srcDevice]->hasAllocatedExpandableSegments())) {
      return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
    }
    // when p2p is not enabled, only cudaMemcpyPeerAsync correctly handles
    // memory not allocated via cudaMalloc
    return cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream);
  }

  void raw_delete(void* ptr) override {
    if (!isEnabled()) {
      uncached_delete(ptr);
    } else {
      this->free(ptr);
    }
  }

  // In CUDA IPC, sender sends a tensor to receiver via shareIPCHandle,
  // getIpcDevPtr is called by the receiving process to map the CUDA memory from
  // the sending process into its own address space.

  // When allocated with cudaMalloc we use the cudaIPCMemHandle_t APIs.
  // These APIs only allow sharing a big memory block associated with a
  // cudaIpcMemHandle_t and it can be opened only **once** per context per
  // process. There can be multiple types of storage in the same IPC mem block,
  // so we must cache the device ptr to construct typed storage as it comes.

  // When using cuMemCreate, via expandable segments, we use
  // cuMemExportToShareableHandle to create a file descriptor that can be sent
  // to the other process to sort the object. Then we recreate part of the
  // exandable segment necessary to load the allocation.

  // Cache each (device, handle) mapping until its last shared_ptr is freed.

  std::mutex IpcMutex;
  struct MemHandleCacheEntry {
    MemHandleCacheEntry(
        c10::DeviceIndex device,
        std::string& handle,
        const DeviceCachingAllocator& allocator)
        : device_(device) {
      int type = SHAREABLE_CUDA_MALLOC;
      std::istringstream ss(handle);
      if (handle.size() != CUDA_IPC_HANDLE_SIZE) {
        auto version = ss.get();
        TORCH_CHECK(
            version <= SHAREABLE_HANDLE_VERSION,
            "received sharable handle from a future version of torch that this version does not know how to handle")
        type = ss.get();
      } // otherwise this is coming from an old pytorch where it has to be a raw
        // SHARABLE_CUDA_MALLOC
      if (type == SHAREABLE_CUDA_MALLOC) {
        cudaIpcMemHandle_t cuda_handle;
        ss.read(reinterpret_cast<char*>(&cuda_handle), CUDA_IPC_HANDLE_SIZE);
        C10_CUDA_CHECK(cudaIpcOpenMemHandle(
            &cuda_ipc_ptr_, cuda_handle, cudaIpcMemLazyEnablePeerAccess));
      } else if (type == SHAREABLE_CUDA_EXPANDABLE_SEGMENT) {
        expandable_segment_ =
            ExpandableSegment::fromShared(device, allocator.peers(), ss)
                .release();
      } else {
        TORCH_INTERNAL_ASSERT(
            false, "unexpected or illformed shareable handle type");
      }
    }
    // this struct expects that clear is explicitly called to
    // free resources, because we only want this code running when
    // the shared pointer to this entry is destructed, not during
    // deinitialization when cuda may already have been shutdown.
    // This replicates the previous behavior of this map when it
    // stored raw cuda_ipc_ptr_ handles.
    void clear() {
      if (cuda_ipc_ptr_) {
        cuda::CUDAGuard device_guard(device_);
        C10_CUDA_CHECK(cudaIpcCloseMemHandle(cuda_ipc_ptr_));
        cuda_ipc_ptr_ = nullptr;
      }
      if (expandable_segment_) {
        delete expandable_segment_;
        expandable_segment_ = nullptr;
      }
    }
    void* ptr() {
      if (cuda_ipc_ptr_) {
        return cuda_ipc_ptr_;
      } else {
        return expandable_segment_->ptr();
      }
    }
    c10::DeviceIndex device_;
    ExpandableSegment* expandable_segment_{nullptr};
    void* cuda_ipc_ptr_{nullptr}; // nullptr if expandable_segment_ is not null
    std::weak_ptr<void> wp_;
  };

  using IpcCacheKey = std::pair<c10::DeviceIndex, std::string>;
  ska::flat_hash_map<IpcCacheKey, MemHandleCacheEntry, c10::hash<IpcCacheKey>>
      ipcMemHandle_to_devptr;
  std::shared_ptr<void> getIpcDevPtr(std::string handle) override {
    c10::DeviceIndex curr_device = 0;
    C10_CUDA_CHECK(c10::cuda::GetDevice(&curr_device));
    IpcCacheKey key{curr_device, handle};
    std::lock_guard<std::mutex> lock(IpcMutex);

    auto iter = ipcMemHandle_to_devptr.find(key);
    if (iter != ipcMemHandle_to_devptr.end()) {
      auto devptr = iter->second.wp_.lock();
      // the weak_ptr should always be valid because we delete the entry from
      // the cache when the shared_ptr is destructed, so we should never get
      // here.
      TORCH_INTERNAL_ASSERT(devptr, "entry in cache has missing shared_ptr");
      return devptr;
    }
    auto inserted = ipcMemHandle_to_devptr.insert(
        iter,
        {key,
         MemHandleCacheEntry(
             curr_device, handle, *device_allocator[curr_device])});
    auto sp =
        std::shared_ptr<void>(inserted->second.ptr(), [key, this](void* ptr) {
          std::unique_lock<std::mutex> deleter_lock(IpcMutex);

          auto it = ipcMemHandle_to_devptr.find(key);
          TORCH_INTERNAL_ASSERT(it != ipcMemHandle_to_devptr.end());
          auto entry = std::move(it->second);
          ipcMemHandle_to_devptr.erase(it);

          // ExpandableSegment synchronizes on destruction in unmapHandles, so
          // we need to release the lock first to minimize the performance hit.
          deleter_lock.unlock();
          entry.clear();
        });
    inserted->second.wp_ = sp;
    return sp;
  }

  std::string name() override {
    return "native";
  }
  void copy_data(void* dest, const void* src, std::size_t count) const final {
    C10_CUDA_CHECK(cudaMemcpyAsync(
        dest,
        src,
        count,
        cudaMemcpyDeviceToDevice,
        cuda::getCurrentCUDAStream()));
  }

  std::optional<AllocationStreamInfo> allocation_stream_info(
      const void* ptr) const override {
    auto* block = ptr
        ? const_cast<NativeCachingAllocator*>(this)->get_allocated_block(ptr)
        : nullptr;
    if (!block) {
      return std::nullopt;
    }
    return AllocationStreamInfo{
        cuda::getStreamFromExternal(block->stream, block->device),
        block->capture_id,
        block->pool->owner_PrivatePool != nullptr};
  }
};

static NativeCachingAllocator allocator;

void local_raw_delete(void* ptr) {
  if (TORCH_SDT_IS_ENABLED(free)) {
    TORCH_SDT_WITH_SEMAPHORE(free, ptr);
  }

  allocator.free(ptr);
}

} // namespace Native

bool isMappedByNativeAllocator(const void* ptr) {
  return Native::allocator.mappedBySelf(ptr);
}

} // namespace cuda::CUDACachingAllocator

namespace cuda::CUDAGraphMemory {

// TODO: Migrate out-of-tree allocators before replacing the legacy
// CUDAAllocator capture hooks with registration-aware hooks.
void markCaptureBegin(
    c10::DeviceIndex device,
    const CaptureRegistration& registration) {
  auto* current_allocator = CUDACachingAllocator::get();
  if (current_allocator == &CUDACachingAllocator::Native::allocator) {
    CUDACachingAllocator::Native::allocator.markCaptureBegin(
        device, registration);
  } else {
    current_allocator->markCaptureBegin(device);
  }
}

size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id) {
  auto* current_allocator = CUDACachingAllocator::get();
  if (current_allocator == &CUDACachingAllocator::Native::allocator) {
    return CUDACachingAllocator::Native::allocator.markCaptureEnd(
        device, capture_id);
  }
  current_allocator->markCaptureEnd(device);
  return 0;
}

} // namespace cuda::CUDAGraphMemory

namespace cuda::CUDACachingAllocator {

namespace CudaMallocAsync {
// If this is put in its own header file, it gets incorrectly renamed in HIPify.
// NOLINTNEXTLINE(misc-use-internal-linkage)
CUDAAllocator* allocator();

} // namespace CudaMallocAsync

struct BackendStaticInitializer {
  // Parses the environment configuration for CUDA/ROCm allocator backend at
  // load time. This duplicates some logic from CUDAAllocatorConfig to ensure
  // lazy initialization without triggering global static constructors. The
  // function looks for the key "backend" and returns the appropriate allocator
  // instance based on its value. If no valid configuration is found, it falls
  // back to the default Native allocator.
  CUDAAllocator* parseEnvForBackend() {
    auto val = c10::utils::get_env("PYTORCH_CUDA_ALLOC_CONF");
#ifdef USE_ROCM
    // convenience for ROCm users to allow either CUDA or HIP env var
    if (!val.has_value()) {
      val = c10::utils::get_env("PYTORCH_HIP_ALLOC_CONF");
    }
#endif
    if (!val.has_value()) {
      val = c10::utils::get_env("PYTORCH_ALLOC_CONF");
    }
    if (val.has_value()) {
      c10::CachingAllocator::ConfigTokenizer tokenizer(val.value());
      for (size_t i = 0; i < tokenizer.size(); i++) {
        const auto& key = tokenizer[i];
        if (key == "backend") {
          tokenizer.checkToken(++i, ":");
          i++; // Move to the value after the colon
          // break up token to trick hipify
          if (tokenizer[i] ==
                  "c"
                  "udaMallocAsync"
#ifdef USE_ROCM
              // convenience for ROCm users to allow either CUDA or HIP env var
              || tokenizer[i] == "hipMallocAsync"
#endif
          ) {
            return CudaMallocAsync::allocator();
          }
          break;
        } else {
          // Skip the key and its value
          i = tokenizer.skipKey(i);
        }
        if (i + 1 < tokenizer.size()) {
          tokenizer.checkToken(++i, ",");
        }
      }
    }
    // Default fallback allocator.
    return &Native::allocator;
  }

  BackendStaticInitializer() {
    auto r = parseEnvForBackend();
// Register this HIP allocator as the CUDA allocator to allow it to work
// with both c10::GetAllocator(kCUDA) and c10::getDeviceAllocator(kCUDA)
// APIs. We don't perform this masquerading inside
// HIPAllocatorMasqueradingAsCUDA because it needs to happen during static
// initialization, and doing so there may introduce static initialization
// order (SIOF) issues.
#define HIP_MASQUERADING_AS_CUDA "cuda"
    at::SetAllocator(c10::Device(HIP_MASQUERADING_AS_CUDA).type(), r, 1);
    allocator.store(r);
#undef HIP_MASQUERADING_AS_CUDA
  }
};

std::atomic<CUDAAllocator*> allocator;
static BackendStaticInitializer backend_static_initializer;

namespace {
std::mutex& expandableSegmentReserveClassMutex() {
  static std::mutex m;
  return m;
}
ska::flat_hash_map<cudaStream_t, std::string>&
expandableSegmentReserveClassMap() {
  static ska::flat_hash_map<cudaStream_t, std::string> m;
  return m;
}
} // namespace

void setExpandableSegmentReserveClassForStream(
    cudaStream_t stream,
    const std::string& reserve_class) {
  std::lock_guard<std::mutex> lock(expandableSegmentReserveClassMutex());
  if (reserve_class.empty()) {
    expandableSegmentReserveClassMap().erase(stream);
  } else {
    expandableSegmentReserveClassMap()[stream] = reserve_class;
  }
}

std::string getExpandableSegmentReserveClassForStream(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(expandableSegmentReserveClassMutex());
  auto& map = expandableSegmentReserveClassMap();
  auto it = map.find(stream);
  return it != map.end() ? it->second : std::string{};
}

void setDefaultExpandableSegmentReserveFractionForClass(
    const std::string& reserve_class,
    double fraction) {
  CUDAAllocatorConfig::set_default_reserve_for_class(
      reserve_class,
      ExpandableSegmentReserveSpec{/*is_fraction=*/true, fraction});
}

size_t getExpandableSegmentsReservedBytes() {
  return g_expandable_segments_reserved_bytes.load(std::memory_order_relaxed);
}

size_t getExpandableSegmentsCount() {
  return g_expandable_segments_count.load(std::memory_order_relaxed);
}
} // namespace cuda::CUDACachingAllocator
} // namespace c10
