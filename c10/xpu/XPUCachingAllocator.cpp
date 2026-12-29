#include <c10/util/env.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/hash.h>
#include <c10/util/irange.h>
#include <c10/xpu/XPUCachingAllocator.h>

#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <ranges>
#include <set>
#include <thread>
#include <vector>

namespace c10::xpu {
C10_DEFINE_REGISTRY(FreeXPUMemoryCallbacksRegistry, FreeMemoryCallback)
} // namespace c10::xpu

namespace c10::xpu::XPUCachingAllocator {

using namespace c10::CachingAllocator;
using namespace c10::CachingDeviceAllocator;

// newly allocated memory with 512-byte alignment.
constexpr size_t kDeviceAlignment = 512;

namespace {
using stream_set = ska::flat_hash_set<xpu::XPUStream>;

// The SYCL IPC memory extension was reorganized in compiler 2026.2.
#if SYCL_COMPILER_VERSION >= 20260200
namespace sycl_ipc = sycl::ext::oneapi::experimental::ipc;
namespace sycl_ipc_memory = sycl::ext::oneapi::experimental::ipc::memory;
#else
namespace sycl_ipc = sycl::ext::oneapi::experimental::ipc_memory;
namespace sycl_ipc_memory = sycl::ext::oneapi::experimental::ipc_memory;
#endif

struct Block;

struct BlockComparatorSize {
  bool operator()(const Block* a, const Block* b) const;
};

struct BlockComparatorAddress {
  bool operator()(const Block* a, const Block* b) const;
};

struct PrivatePool;

struct BlockPool {
  BlockPool(bool small, PrivatePool* private_pool = nullptr)
      : is_small(small), owner_PrivatePool(private_pool) {}

  std::set<Block*, BlockComparatorSize> blocks;
  std::set<Block*, BlockComparatorAddress> unmapped;
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const bool is_small;
  PrivatePool* owner_PrivatePool;

  MempoolId_t owner_MempoolId() const;
};

struct ExpandableSegment;

struct Block {
  DeviceIndex device;
  sycl::queue* queue{nullptr}; // underlying queue of the allocation stream
  stream_set stream_uses; // streams on which the block was used
  size_t size; // block size in bytes
  size_t requested_size; // memory originally requested
  BlockPool* pool{nullptr}; // owning memory pool
  void* ptr{nullptr}; // memory address
  bool allocated{false}; // in-use flag
  bool mapped{true}; // True if this Block is backed by physical pages
  Block* prev{nullptr}; // prev block if split from a larger allocation
  Block* next{nullptr}; // next block if split from a larger allocation
  int event_count{0}; // number of outstanding XPU events
  // The stack context at the time this block was most recently allocated from
  // the caching pool
  std::shared_ptr<GatheredContext> context_when_allocated;
  // Only set for the first block in a segment (when prev == nullptr). Record
  // the stack context at the time the underlying memory segment was first
  // allocated (e.g., via sycl::aligned_alloc_device and map).
  std::shared_ptr<GatheredContext> context_when_segment_allocated;
  ExpandableSegment* expandable_segment{nullptr}; // owning expandable segment

  Block(
      DeviceIndex device,
      sycl::queue* queue,
      size_t size,
      BlockPool* pool,
      void* ptr)
      : device(device),
        queue(queue),
        size(size),
        requested_size(0),
        pool(pool),
        ptr(ptr) {}

  // constructor for search key
  Block(DeviceIndex device, sycl::queue* queue, size_t size)
      : device(device), queue(queue), size(size), requested_size(0) {}

  bool is_split() const {
    return (prev != nullptr) || (next != nullptr);
  }

  // Inserts this block between two existing blocks with [before, this, after].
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

bool BlockComparatorSize::operator()(const Block* a, const Block* b) const {
  if (a->queue != b->queue) {
    return std::less<>{}(a->queue, b->queue);
  }
  if (a->size != b->size) {
    return a->size < b->size;
  }
  return std::less<>{}(a->ptr, b->ptr);
}

bool BlockComparatorAddress::operator()(const Block* a, const Block* b) const {
  if (a->queue != b->queue) {
    return std::less<>{}(a->queue, b->queue);
  }
  return std::less<>{}(a->ptr, b->ptr);
}

// Represents a contiguous virtual memory segment mapped for allocation.
struct SegmentRange {
  SegmentRange(void* addr, size_t bytes)
      : ptr(static_cast<char*>(addr)), size(bytes) {}
  char* ptr; // Starting address of the mapped range.
  size_t size; // Size in bytes of the mapped range.
};

struct ExpandableSegment {
  ExpandableSegment(
      c10::DeviceIndex device,
      std::optional<sycl::queue*> queue,
      size_t segment_size)
      : device_(device),
        queue_(queue),
        // 2MB for small pool, 20MB for large pool
        segment_size_(segment_size) {
    const auto device_total =
        c10::xpu::get_raw_device(device)
            .get_info<sycl::info::device::global_mem_size>();
    // The extra 1/8 allows flexibility for remapping or moving pages within the
    // segment when unmapping earlier regions.
    constexpr float kVirtualMemOversubscriptFactor = 1.125f; // 1 + 1/8
    auto min_granularity = sycl::ext::oneapi::experimental::get_mem_granularity(
        c10::xpu::get_raw_device(device),
        c10::xpu::get_device_context(),
        sycl::ext::oneapi::experimental::granularity_mode::minimum);
    TORCH_CHECK(
        segment_size_ % min_granularity == 0,
        "segment_size (",
        segment_size_,
        ") must be a multiple of the device memory granularity (",
        min_granularity,
        ")");
    max_handles_ = numSegments(static_cast<size_t>(
        static_cast<float>(device_total) * kVirtualMemOversubscriptFactor));
    ptr_ = sycl::ext::oneapi::experimental::reserve_virtual_mem(
        segment_size_ * max_handles_, xpu::get_device_context());
    TORCH_CHECK(
        ptr_ != 0,
        "Failed to reserve virtual memory of size ",
        format_size(segment_size_ * max_handles_));
    TORCH_CHECK(
        ptr_ % min_granularity == 0,
        "Reserved virtual address (0x",
        std::hex,
        ptr_,
        std::dec,
        ") is not aligned to device memory granularity (",
        min_granularity,
        ")");
  }

  C10_DISABLE_COPY_AND_ASSIGN(ExpandableSegment);
  ExpandableSegment(ExpandableSegment&&) = delete;
  ExpandableSegment& operator=(ExpandableSegment&&) = delete;

  // Maps a virtual memory range to physical memory.
  SegmentRange map(SegmentRange range) {
    namespace syclex = sycl::ext::oneapi::experimental;
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);
    TORCH_INTERNAL_ASSERT(ptr() + begin * segment_size_ == range.ptr);
    if (begin == end) {
      return rangeFromHandles(begin, end);
    }

    // Ensure handles_ vector is large enough to hold all segments.
    if (end > handles_.size()) {
      handles_.resize(end, std::nullopt);
    }

#if SYCL_COMPILER_VERSION >= 20260200
    const bool ipc_supported = xpu::get_raw_device(device_).has(
        sycl::aspect::ext_oneapi_ipc_physical_memory);
#endif

    // Allocate and map physical memory for each segment.
    for (const auto i : c10::irange(begin, end)) {
      TORCH_INTERNAL_ASSERT(!handles_.at(i));
      auto& handle = handles_.at(i);
      try {
        handle.emplace(Handle{
            .handle = syclex::physical_mem(
                xpu::get_raw_device(device_),
                xpu::get_device_context(),
                segment_size_
#if SYCL_COMPILER_VERSION >= 20260200
                ,
                syclex::properties{syclex::enable_ipc{ipc_supported}}
#endif
                )});
        auto& mem = handle->handle;
        mem.map(
            ptr_ + i * segment_size_,
            segment_size_,
            sycl::ext::oneapi::experimental::address_access_mode::read_write);
      } catch (const sycl::exception& e) {
        // Allocation failure: typically sycl::errc::memory_allocation.
        // Mapping failure: typically sycl::errc::runtime (e.g., OOM due to
        // over-subscription).
        // Note: constructing physical_mem may over-subscribe device memory but
        // not immediately trigger OOM. The actual OOM can occur during map().
        // Roll back all segments allocated or mapped in this operation.
        handle.reset();
        for (const auto j : c10::irange(begin, i)) {
          sycl::ext::oneapi::experimental::unmap(
              // NOLINTNEXTLINE(performance-no-int-to-ptr)
              reinterpret_cast<void*>(ptr_ + segment_size_ * j),
              segment_size_,
              xpu::get_device_context());
          handles_.at(j).reset();
        }
        trimHandles();
        return rangeFromHandles(begin, begin);
      }
    }
    return rangeFromHandles(begin, end);
  }

  // Unmap a virtual memory range from physical memory.
  SegmentRange unmap(SegmentRange range) {
    auto begin = segmentRight(range.ptr);
    auto end = segmentLeft(range.ptr + range.size);
    if (begin >= end) {
      return SegmentRange{range.ptr, 0};
    }
    unmapHandles(begin, end);
    return rangeFromHandles(begin, end);
  }

  // Returns the base pointer of the virtual memory segment.
  char* ptr() const {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return reinterpret_cast<char*>(ptr_);
  }

  // Returns the total size of the virtual memory segment.
  size_t size() const {
    return max_handles_ * segment_size_;
  }

  // Serializes the IPC handles covering `range` into `ss`.
  SegmentRange share(SegmentRange range, std::ostream& ss) {
#if SYCL_COMPILER_VERSION >= 20260200
    namespace syclex = sycl::ext::oneapi::experimental;
    TORCH_CHECK(
        xpu::get_raw_device(device_).has(
            sycl::aspect::ext_oneapi_ipc_physical_memory),
        "Expandable segment IPC sharing is not supported on this device.");
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);
    TORCH_INTERNAL_ASSERT(begin < end);

    auto get_handle_data = [&](size_t i) -> const syclex::ipc::handle_data_t& {
      auto& maybe_handle = handles_.at(i);
      TORCH_INTERNAL_ASSERT(maybe_handle.has_value());
      if (!maybe_handle->shareable_handle) {
        maybe_handle->shareable_handle =
            syclex::ipc::physical_memory::get(maybe_handle->handle).data();
      }
      return *maybe_handle->shareable_handle;
    };

    // All handles have the same size; reuse the first one for the header.
    const auto& first_handle_data = get_handle_data(begin);
    const auto handle_size = first_handle_data.size();

    ShareHeader header{};
    header.segment_size = segment_size_;
    header.num_handles = end - begin;
    header.handle_size = handle_size;
    ss.write(reinterpret_cast<const char*>(&header), sizeof(ShareHeader));
    ss.write(
        reinterpret_cast<const char*>(first_handle_data.data()), handle_size);
    for (const auto i : c10::irange(begin + 1, end)) {
      const auto& handle_data = get_handle_data(i);
      TORCH_INTERNAL_ASSERT(
          handle_data.size() == handle_size,
          "Expected all IPC handles have the same size.");
      ss.write(reinterpret_cast<const char*>(handle_data.data()), handle_size);
    }
    return rangeFromHandles(begin, end);
#else
    TORCH_CHECK(
        false,
        "Expandable segment IPC sharing requires SYCL compiler 2026.2 or later.");
#endif
  }

  // Creates an ExpandableSegment instance from a shared IPC handle.
  static std::unique_ptr<ExpandableSegment> fromShared(
      c10::DeviceIndex device,
      std::istream& ss) {
#if SYCL_COMPILER_VERSION >= 20260200
    namespace syclex = sycl::ext::oneapi::experimental;
    TORCH_CHECK(
        xpu::get_raw_device(device).has(
            sycl::aspect::ext_oneapi_ipc_physical_memory),
        "Expandable segment IPC sharing is not supported on this device.");
    ShareHeader header{};
    ss.read(reinterpret_cast<char*>(&header), sizeof(ShareHeader));
    TORCH_CHECK(
        header.num_handles > 0,
        "IPC share header describes an empty expandable segment");
    auto segment = std::make_unique<ExpandableSegment>(
        device, std::nullopt, header.segment_size);
    TORCH_CHECK(
        header.num_handles <= segment->max_handles_,
        "The shared expandable segment is larger than the virtual address range reserved by the importing process.");

    for (const auto i : c10::irange(header.num_handles)) {
      std::vector<std::byte> data(header.handle_size);
      ss.read(
          reinterpret_cast<char*>(data.data()),
          static_cast<std::streamsize>(header.handle_size));
      syclex::ipc::handle_data_t handle_data(data.begin(), data.end());
      syclex::physical_mem mem = syclex::ipc::physical_memory::open(
          handle_data, xpu::get_device_context(), xpu::get_raw_device(device));
      mem.map(
          segment->ptr_ + i * segment->segment_size_,
          segment->segment_size_,
          syclex::address_access_mode::read_write);
      segment->handles_.emplace_back(Handle{.handle = std::move(mem)});
    }
    return segment;
#else
    TORCH_CHECK(
        false,
        "Expandable segment IPC sharing requires SYCL compiler 2026.2 or later.");
#endif
  }

  ~ExpandableSegment() {
    forEachAllocatedRange(
        [&](size_t begin, size_t end) { unmapHandles(begin, end); });
    sycl::ext::oneapi::experimental::free_virtual_mem(
        ptr_, segment_size_ * max_handles_, xpu::get_device_context());
  }

 private:
  // Unmaps the physical memory handles in the range [begin, end) from the
  // segment.
  void unmapHandles(size_t begin, size_t end) {
    // As explained in Note [Safe to Free Blocks on BlockPool], additional
    // synchronization is unnecessary here because the memory is already safe to
    // release. This holds for IPC-imported segments as well (queue_ is
    // std::nullopt there), since they are only released after the consuming
    // process is done using them.
    for (const auto i : c10::irange(begin, end)) {
      // Note: physical_mem's destructor does NOT automatically unmap any mapped
      // ranges. Users must explicitly call unmap on all ranges before
      // destroying the physical_mem object.
      sycl::ext::oneapi::experimental::unmap(
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          reinterpret_cast<void*>(ptr_ + segment_size_ * i),
          segment_size_,
          xpu::get_device_context());
      // Here physical_mem object is being destructed.
      handles_.at(i) = std::nullopt;
    }
    trimHandles();
  }

  // Remove trailing unused handles from the end of handles_.
  void trimHandles() {
    while (!handles_.empty() && !handles_.back()) {
      handles_.pop_back();
    }
  }

  // Iterates over all contiguous ranges of allocated segments in `handles_`,
  // and invokes the provided function `fn(start, end)` for each range.
  // Each range is defined as a half-open interval [start, end).
  void forEachAllocatedRange(const std::function<void(size_t, size_t)>& fn) {
    size_t start = 0;
    for (const auto i : c10::irange(handles_.size())) {
      if (handles_.at(i) && (i == 0 || !handles_.at(i - 1))) {
        start = i;
      }
      if (handles_.at(i) && (i + 1 == handles_.size() || !handles_.at(i + 1))) {
        fn(start, i + 1);
      }
    }
  }

  // Returns the number of full segments required to cover `size` bytes.
  // Rounds up to ensure partial segments are counted.
  size_t numSegments(size_t size) const {
    return (size + segment_size_ - 1) / segment_size_;
  }

  // Returns the index of the segment that contains the pointer `p`,
  // relative to the base pointer `ptr_`. This is the *inclusive* lower bound
  // of the segment that includes `p`.
  size_t segmentLeft(char* p) const {
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(p >= ptr() && p < ptr() + size());
    size_t offset = p - ptr();
    return offset / segment_size_;
  }

  // Returns the index of the segment just *past* the one containing pointer
  // `p`, relative to the base pointer `ptr_`. This is the *exclusive* upper
  // bound, useful for [begin, end) style ranges.
  // If `p` lies exactly on a segment boundary, this is equal to segmentLeft(p).
  // Otherwise, it rounds up and returns segmentLeft(p) + 1.
  size_t segmentRight(char* p) const {
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(p >= ptr() && p < ptr() + size());
    size_t offset = p - ptr();
    return numSegments(offset);
  }

  // Constructs a SegmentRange spanning indices [start, end).
  SegmentRange rangeFromHandles(size_t begin, size_t end) {
    return SegmentRange(
        ptr() + segment_size_ * begin, segment_size_ * (end - begin));
  }

  c10::DeviceIndex device_{-1};
  std::optional<sycl::queue*> queue_;
  // Virtual memory address used for reservation.
  uintptr_t ptr_{0};
  // Size of each segment in bytes.
  size_t segment_size_{0};
  // Maximum number of segments that can be allocated in this segment.
  size_t max_handles_{0};
  struct Handle {
    sycl::ext::oneapi::experimental::physical_mem handle;
#if SYCL_COMPILER_VERSION >= 20260200
    std::optional<sycl::ext::oneapi::experimental::ipc::handle_data_t>
        shareable_handle;
#endif
  };
  struct ShareHeader {
    size_t segment_size = 0;
    size_t num_handles = 0;
    size_t handle_size = 0;
  };
  static_assert(std::has_unique_object_representations_v<ShareHeader>);
  // Physical memory handles for the segments.
  std::vector<std::optional<Handle>> handles_;
};

struct AllocParams {
  AllocParams(
      DeviceIndex device,
      size_t size,
      sycl::queue* queue,
      BlockPool* pool,
      size_t alloc_size)
      : search_key(device, queue, size), pool(pool), alloc_size(alloc_size) {}

  DeviceIndex device() const {
    return search_key.device;
  }

  sycl::queue* queue() const {
    return search_key.queue;
  }

  size_t size() const {
    return search_key.size;
  }

  Block search_key;
  BlockPool* pool;
  size_t alloc_size;
  Block* block{nullptr};
  StatTypes stat_types = {};
};

// Internal implementation that manages actual memory blocks.
// high level MemPool interface wraps PrivatePool via MempoolId.
struct PrivatePool {
  PrivatePool(MempoolId_t id, std::shared_ptr<XPUAllocator> allocator = nullptr)
      : id(std::move(id)),
        allocator_(std::move(allocator)),
        large_blocks(/*small=*/false, this),
        small_blocks(/*small=*/true, this) {}
  PrivatePool(const PrivatePool&) = delete;
  PrivatePool(PrivatePool&&) = delete;
  PrivatePool& operator=(const PrivatePool&) = delete;
  PrivatePool& operator=(PrivatePool&&) = delete;
  ~PrivatePool() = default;

  // default Mempool when no Mempool is specified
  MempoolId_t id{0, 0};
  // Number of live graphs using this pool
  int use_count{1};
  // Number of unfreed allocations made for this pool. When use_count and
  // allocation_count drop to zero, we can delete this PrivatePool from
  // graph_pools.
  int allocation_count{0};
  std::shared_ptr<XPUAllocator> allocator_;
  BlockPool large_blocks;
  BlockPool small_blocks;

 public:
  XPUAllocator* allocator() {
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

struct MempoolIdHash {
  std::size_t operator()(const MempoolId_t& mempool_id) const noexcept {
    return mempool_id.first != 0 ? mempool_id.first : mempool_id.second;
  }
};

void allocPrimitive(void** ptr, size_t size, AllocParams& p) {
  if (p.pool->owner_PrivatePool && p.pool->owner_PrivatePool->allocator()) {
    *ptr = p.pool->owner_PrivatePool->allocator()->raw_alloc(size);
  } else {
    *ptr = sycl::aligned_alloc_device(
        kDeviceAlignment,
        size,
        xpu::get_raw_device(p.device()),
        xpu::get_device_context());
  }
}

void deletePrimitive(void* ptr, BlockPool* pool) {
  if (pool->owner_PrivatePool && pool->owner_PrivatePool->allocator()) {
    pool->owner_PrivatePool->allocator()->raw_delete(ptr);
  } else {
    sycl::free(ptr, xpu::get_device_context());
  }
}

template <class T>
class RingBuffer {
 public:
  RingBuffer() {
    // alloc_trace is a pointer because we need to intentionally
    // leak this on deallocation it can hold references to Python
    // state which will already be destroyed when we are in exit handlers
    // NOLINTNEXTLINE(cppcoreguidelines-prefer-member-initializer)
    alloc_trace = new std::vector<T>();
  }

  void setMaxEntries(size_t size) {
    std::lock_guard<std::mutex> lk(alloc_trace_lock);
    alloc_trace_max_entries_ = std::max(static_cast<size_t>(1), size);
  }

  void insertEntries(const T& entry) {
    std::lock_guard<std::mutex> lk(alloc_trace_lock);
    if (alloc_trace->size() < alloc_trace_max_entries_) {
      alloc_trace->emplace_back(entry);
    } else {
      (*alloc_trace)[alloc_trace_next++] = entry;
      if (alloc_trace_next == alloc_trace_max_entries_) {
        alloc_trace_next = 0;
      }
    }
  }

  void getEntries(std::vector<T>& result) const {
    std::lock_guard<std::mutex> lk(alloc_trace_lock);
    result.reserve(result.size() + alloc_trace->size());
    std::rotate_copy(
        alloc_trace->begin(),
        std::next(alloc_trace->begin(), alloc_trace_next),
        alloc_trace->end(),
        std::back_inserter(result));
  }

  void clear() {
    std::lock_guard<std::mutex> lk(alloc_trace_lock);
    alloc_trace_next = 0;
    alloc_trace->clear();
  }

 private:
  size_t alloc_trace_max_entries_ = 1;

  // Both alloc_trace and alloc_trace_next needs to be used
  // under alloc_trace_lock.
  mutable std::mutex alloc_trace_lock;
  size_t alloc_trace_next = 0;
  // Leaked on deallocation to avoid issues with Python shutdown
  std::vector<T>* alloc_trace;
};

static char SHAREABLE_HANDLE_VERSION = 1;
enum ShareableHandleType : char {
  SHAREABLE_XPU_MALLOC = 'c',
  SHAREABLE_XPU_EXPANDABLE_SEGMENT = 'e'
};

struct BlockState {
  c10::DeviceIndex device = 0;
  sycl::queue* queue = nullptr;
  stream_set stream_uses;
  size_t size = 0;
  void* ptr = nullptr;
  bool allocated = false;

  explicit BlockState(Block* block);
};

struct SegmentState {
  std::vector<BlockState> blocks;
  bool is_small = false;

  explicit SegmentState(Block* head);
};

struct PrivatePoolState : AllocatorState {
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

BlockState::BlockState(Block* block)
    : device(block->device),
      queue(block->queue),
      stream_uses(block->stream_uses),
      size(block->size),
      ptr(block->ptr),
      allocated(block->allocated) {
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

} // anonymous namespace

class DeviceCachingAllocator {
 private:
  mutable std::recursive_mutex mutex;
  DeviceStats stats;
  BlockPool large_blocks; // unallocated cached blocks larger than 1 MB
  BlockPool small_blocks; // unallocated cached blocks 1 MB or smaller
  ska::flat_hash_set<Block*> active_blocks; // allocated or in use by a stream
  ska::flat_hash_map<xpu::XPUStream, std::deque<std::pair<sycl::event, Block*>>>
      xpu_events;
  DeviceIndex device_index;
  size_t allowed_memory_maximum = 0;
  bool set_fraction = false;
  std::vector<ExpandableSegment*> expandable_segments;
  bool record_history = false;
  std::atomic<CreateContextFn> context_recorder_;
  RecordContext record_context_ = RecordContext::NEVER;
  RingBuffer<TraceEntry> alloc_buffer;
  std::unordered_set<TraceEntry::Action> skip_actions_list;

  // Active pool-diversion scopes.
  std::vector<std::pair<MempoolId_t, std::function<bool(sycl::queue*)>>>
      allocation_scopes_;

  // Count of in-progress XPU graph captures on this device.
  int num_active_captures_ = 0;

  ska::flat_hash_map<MempoolId_t, std::unique_ptr<PrivatePool>, MempoolIdHash>
      graph_pools;
  // Pools no longer referenced by any graph.
  ska::flat_hash_map<MempoolId_t, PrivatePool*, MempoolIdHash>
      graph_pools_freeable;

  // tracks which pools should not split a segment.
  ska::flat_hash_set<MempoolId_t, MempoolIdHash> no_split_pools;

  // tracks which pools we can use as a last resort before ooming
  ska::flat_hash_set<MempoolId_t, MempoolIdHash> use_on_oom_pools;

  // Blocks freed during XPU graph capture whose stream_uses are non-empty.
  // Deferred because querying event status are illegal during graph recording.
  // The owning graph pool is handled in endAllocateToPool; any remaining
  // deferred blocks are drained once allocator maintenance runs outside
  // capture.
  ska::flat_hash_set<Block*> deferred_blocks;

  // Tracks which stream uses on a block were recorded during capture.
  std::unordered_map<Block*, stream_set> block_to_xpugraph_stream_uses;

  std::vector<AllocatorTraceTracker> trace_trackers_;

  size_t try_merge_blocks(Block* dst, Block* src, BlockPool& pool) {
    if (!src || src->allocated || src->event_count > 0 ||
        !src->stream_uses.empty() || dst->mapped != src->mapped) {
      return 0;
    }

    TORCH_INTERNAL_ASSERT(dst->is_split() && src->is_split());
    if (dst->prev == src) { // [src dst]
      dst->ptr = src->ptr;
      dst->prev = src->prev;
      if (dst->prev) {
        dst->prev->next = dst;
      }
      dst->context_when_segment_allocated =
          std::move(src->context_when_segment_allocated);
    } else { // [dst src]
      dst->next = src->next;
      if (dst->next) {
        dst->next->prev = dst;
      }
    }
    const size_t subsumed_size = src->size;
    dst->size += subsumed_size;
    auto erased =
        src->mapped ? pool.blocks.erase(src) : pool.unmapped.erase(src);
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(erased == 1);
    delete src;

    return subsumed_size;
  }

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

  void free_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    TORCH_INTERNAL_ASSERT(
        !block->allocated && block->event_count == 0 &&
        block->stream_uses.empty());

    record_trace(
        TraceEntry::FREE_COMPLETED,
        reinterpret_cast<size_t>(block->ptr),
        block->requested_size,
        block->queue,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_allocated);
    block->context_when_allocated = nullptr;

    size_t original_block_size = block->size;
    size_t requested_size = block->requested_size;
    int64_t net_change_inactive_split_blocks = 0;
    int64_t net_change_inactive_split_size = 0;

    auto& pool = *block->pool;
    const std::array<Block*, 2> merge_candidates = {block->prev, block->next};
    for (Block* merge_candidate : merge_candidates) {
      const auto subsumed_size = try_merge_blocks(block, merge_candidate, pool);
      if (subsumed_size > 0) {
        net_change_inactive_split_blocks -= 1;
        net_change_inactive_split_size -= static_cast<int64_t>(subsumed_size);
      }
    }

    active_blocks.erase(block);
    bool inserted = pool.blocks.insert(block).second;
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(inserted);

    if (block->is_split()) {
      net_change_inactive_split_blocks += 1;
      net_change_inactive_split_size += static_cast<int64_t>(block->size);
    }

    StatTypes stat_types = get_stat_types_for_pool(pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      // `inactive_split` is intended to reflect blocks that cannot be
      // immediately released even when a free is requested. However, expandable
      // segments behave differently: any fully free page within an expandable
      // segment can always be safely released. Accurately tracking expandable
      // segments in this statistic would significantly complicate the
      // bookkeeping logic, so we intentionally exclude expandable segments from
      // the `inactive_split` metric.
      if (!block->expandable_segment) {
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

  void process_events(const std::shared_ptr<GatheredContext>& context) {
    insert_events_deferred_until_no_capture(context);
    using namespace sycl::info;
    for (auto it = xpu_events.begin(); it != xpu_events.end();) {
      while (!it->second.empty()) {
        auto& e = it->second.front();
        auto event = e.first;
        auto* block = e.second;
        if (event.get_info<event::command_execution_status>() !=
            event_command_status::complete) {
          break;
        }
        block->event_count--;
        if (block->event_count == 0) {
          free_block(block, context);
        }
        it->second.pop_front();
      }

      if (it->second.empty()) {
        it = xpu_events.erase(it);
      } else {
        it++;
      }
    }
  }

  static size_t round_size(size_t size) {
    if (size < kMinBlockSize) {
      return kMinBlockSize;
    } else {
      return kMinBlockSize * ((size + kMinBlockSize - 1) / kMinBlockSize);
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

  BlockPool& get_pool(size_t size, sycl::queue* queue) {
    if (!allocation_scopes_.empty()) [[unlikely]] {
      // Search allocation_scopes_ in LIFO order so the innermost scope wins.
      for (auto& entry : std::views::reverse(allocation_scopes_)) {
        // lookup for mempool id matching current capture graph
        if (entry.second(queue)) {
          auto it1 = graph_pools.find(entry.first);
          // lookup mempool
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

  // Finds the first (lowest-address) block in any segment that has sufficient
  // contiguous free virtual address space to satisfy `size`. The available
  // space may span multiple adjacent blocks, which can include both free and
  // unmapped segments.
  Block* find_expandable_block(
      c10::DeviceIndex device,
      sycl::queue* queue,
      BlockPool* pool,
      size_t size) {
    Block key(device, queue, 0);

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
         it != pool->unmapped.end() && (*it)->queue == queue;
         ++it) {
      Block* c = *it;
      // The unmapped block might have a free mapped block right before it.
      // By starting from the previous block, we can use both:
      // [Free Mapped Block] + [Unmapped Block] = More contiguous space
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
    expandable_segments.emplace_back(
        new ExpandableSegment(device, queue, segment_size));

    ExpandableSegment* es = expandable_segments.back();
    Block* candidate = new Block(device, queue, es->size(), pool, es->ptr());
    candidate->mapped = false;
    candidate->expandable_segment = es;
    pool->unmapped.insert(candidate);
    return candidate;
  }

  bool map_block(
      Block* to_map,
      size_t size,
      const std::shared_ptr<GatheredContext>& context) {
    TORCH_INTERNAL_ASSERT(!to_map->mapped && size <= to_map->size);
    TORCH_INTERNAL_ASSERT(
        !to_map->context_when_allocated,
        "Unapped blocks must no hold allocation context.");
    auto mapped_range =
        to_map->expandable_segment->map(SegmentRange{to_map->ptr, size});
    // Failed to map the memory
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
          to_map->queue,
          to_map->size - mapped_range.size,
          &pool,
          static_cast<char*>(to_map->ptr) + mapped_range.size);
      remaining->mapped = false;
      remaining->expandable_segment = to_map->expandable_segment;
      remaining->splice(to_map, to_map->next);
      pool.unmapped.insert(remaining);
      to_map->size = mapped_range.size;
    }

    try_merge_blocks(to_map, to_map->prev, pool);
    try_merge_blocks(to_map, to_map->next, pool);

    pool.blocks.insert(to_map);

    StatTypes stat_types = get_stat_types_for_pool(*to_map->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.reserved_bytes[stat_type].increase(mapped_range.size);
    });

    record_trace(
        TraceEntry::SEGMENT_MAP,
        reinterpret_cast<size_t>(mapped_range.ptr),
        mapped_range.size,
        to_map->queue,
        to_map->device,
        to_map->pool->owner_MempoolId(),
        context);
    if (!to_map->prev && !to_map->context_when_segment_allocated) {
      to_map->context_when_segment_allocated = context;
    }

    return true;
  }

  Block* try_allocate_expandable_block(
      c10::DeviceIndex device,
      sycl::queue* queue,
      BlockPool* pool,
      size_t size,
      const std::shared_ptr<GatheredContext>& context) {
    // Candidate points to the start of a chain of contiguous blocks with
    // sufficient virtual address space (>= size). The chain may consist of:
    // Case 1: [Unmapped Block] -> null
    // Case 2: [Unmapped Block] -> [Free Mapped Block]
    // Case 3: [Free Mapped Block] -> [Unmapped Block]
    Block* candidate = find_expandable_block(device, queue, pool, size);

    // Map first block if unmapped (Case 1 & 2), use std::min to avoid
    // over-mapping.
    if (!candidate->mapped &&
        !map_block(candidate, std::min(candidate->size, size), context)) {
      return nullptr;
    }
    TORCH_INTERNAL_ASSERT(candidate->mapped);

    // Map additional blocks until we have enough continuous space (Case 3).
    // Each map_block() call merges newly mapped blocks with adjacent free
    // blocks
    while (candidate->size < size) {
      auto remaining = size - candidate->size;
      auto new_candidate = candidate->next;
      // Map only what we need from the `new_candidate` block.
      if (!map_block(
              new_candidate,
              std::min(remaining, new_candidate->size),
              context)) {
        return nullptr;
      }
      candidate = new_candidate;
    }

    // Remove from the free pool; block will be marked as `allocated` in
    // alloc_found_block()
    pool->blocks.erase(candidate);
    return candidate;
  }

  bool get_free_block(AllocParams& p) {
    BlockPool& pool = *p.pool;
    auto it = pool.blocks.lower_bound(&p.search_key);
    if (it == pool.blocks.end() || (*it)->queue != p.queue()) {
      return false;
    }
    if ((*it)->expandable_segment) {
      if (AcceleratorAllocatorConfig::use_expandable_segments()) {
        // When expandable segments are enabled, consider both the current block
        // and any immediately adjacent unmapped region as a single expandable
        // area. For "best fit" allocation, we use the total expandable size
        // instead of just the block's current size, so that blocks which can
        // grow into a larger contiguous range are preferred.
        auto expandable_size = [](Block* b) {
          // b->next may belong to pool.unmapped (reserved but not mapped)
          return b->size + (b->next && !b->next->mapped ? b->next->size : 0);
        };
        auto next = it;
        next++;
        // Looks for the best fit block with expandable size.
        while ((*it)->expandable_segment && next != pool.blocks.end() &&
               (*next)->queue == p.queue() &&
               expandable_size(*next) < expandable_size(*it)) {
          it = next++;
        }
      } else {
        // Expandable segments were previously enabled, but are now disabled
        // (e.g. to avoid IPC issues). Skip any expandable blocks and only
        // find from regular non-expandable segments.
        do {
          it++;
        } while (it != pool.blocks.end() && (*it)->expandable_segment &&
                 (*it)->queue == p.queue());
        if (it == pool.blocks.end() || (*it)->queue != p.queue()) {
          return false;
        }
      }
    }
    p.block = *it;
    pool.blocks.erase(it);
    return true;
  }

  void trigger_free_memory_callbacks() {
    for (const auto& name : FreeXPUMemoryCallbacksRegistry()->Keys()) {
      FreeXPUMemoryCallbacksRegistry()->Create(name)->Execute();
    }
  }

  bool alloc_block(
      AllocParams& p,
      bool isRetry,
      const std::shared_ptr<GatheredContext>& context) {
    auto size = p.alloc_size;
    void* ptr = nullptr;

    if (isRetry) {
      stats.num_alloc_retries += 1;
    }
    bool active_pool =
        p.pool->owner_PrivatePool && p.pool->owner_PrivatePool->allocator();
    if (set_fraction &&
        stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)].current +
                size >
            allowed_memory_maximum) {
      return false;
    } else if (AcceleratorAllocatorConfig::use_expandable_segments()) {
      TORCH_CHECK(
          !active_pool,
          "torch.xpu.MemPool doesn't currently support expandable_segments.");
      p.block = try_allocate_expandable_block(
          p.device(), p.queue(), p.pool, p.size(), context);
      if (p.block && p.pool->owner_PrivatePool) {
        // The block is used only for XPU graph's PrivatePool.
        p.pool->owner_PrivatePool->allocation_count++;
      }
      return bool(p.block);
    } else {
      allocPrimitive(&ptr, size, p);
      if (!ptr) {
        return false;
      }
    }

    if (p.pool->owner_PrivatePool) {
      p.pool->owner_PrivatePool->allocation_count++;
    }
    p.block = new Block(p.device(), p.queue(), size, p.pool, ptr);
    for_each_selected_stat_type(p.stat_types, [&](size_t stat_type) {
      stats.segment[stat_type].increase(1);
      stats.reserved_bytes[stat_type].increase(size);
    });
    TORCH_INTERNAL_ASSERT(p.block != nullptr && p.block->ptr != nullptr);

    record_trace(
        TraceEntry::SEGMENT_ALLOC,
        reinterpret_cast<size_t>(p.block->ptr),
        p.block->size,
        p.queue(),
        p.device(),
        p.pool->owner_MempoolId(),
        context);
    p.block->context_when_segment_allocated = context;

    return true;
  }

  void synchronize_and_free_events(
      const std::shared_ptr<GatheredContext>& context,
      PrivatePool* pool = nullptr) {
    // This function syncs (event.wait()), so graph capture must not be
    // underway.
    TORCH_INTERNAL_ASSERT(!is_capture_context());
    insert_events_deferred_until_no_capture(context);
    for (auto& xe : xpu_events) {
      for (auto& e : xe.second) {
        auto event = e.first;
        auto* block = e.second;
        if (pool && block->pool->owner_PrivatePool != pool) {
          continue;
        }
        event.wait();
        block->event_count--;
        if (block->event_count == 0) {
          free_block(block, context);
        }
      }
    }
    xpu_events.clear();
  }

  void release_expandable_segment(Block* block) {
    // See Note [Safe to Free Blocks on BlockPool], additional synchronization
    // is unnecessary here because this function is only called by
    // release_cached_blocks().
    TORCH_INTERNAL_ASSERT(
        block->size == block->expandable_segment->size(),
        "block disagrees with segment");
    TORCH_INTERNAL_ASSERT(!block->mapped);

    auto it = std::find(
        expandable_segments.begin(),
        expandable_segments.end(),
        block->expandable_segment);
    TORCH_INTERNAL_ASSERT(it != expandable_segments.end());

    expandable_segments.erase(it);
    block->pool->unmapped.erase(block);
    delete block->expandable_segment;
    delete block;
  }

  void release_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    /*
     * Note [Safe to Free Blocks on BlockPool]
     *
     * Callers must ensure that all accesses to the block, whose raw pointer is
     * allocated by SYCL APIs, have been completed before invoking sycl::free.
     *
     * We have to do a device-level synchronization before free these blocks to
     * guarantee that all kernels can access to the blocks have finished.
     */
    TORCH_INTERNAL_ASSERT(!block->expandable_segment);

    record_trace(
        TraceEntry::SEGMENT_FREE,
        reinterpret_cast<size_t>(block->ptr),
        block->size,
        block->queue,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_segment_allocated);

    auto* pool = block->pool;
    deletePrimitive(block->ptr, pool);

    if (pool->owner_PrivatePool) {
      TORCH_INTERNAL_ASSERT(pool->owner_PrivatePool->allocation_count > 0);
      pool->owner_PrivatePool->allocation_count--;
    }
    pool->blocks.erase(block);

    StatTypes stat_types = get_stat_types_for_pool(*pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.segment[stat_type].decrease(1);
      stats.reserved_bytes[stat_type].decrease(block->size);
    });

    delete block;
  }

  void unmap_block(
      Block* block,
      const std::shared_ptr<GatheredContext>& context) {
    auto unmapped =
        block->expandable_segment->unmap(SegmentRange{block->ptr, block->size});
    if (unmapped.size == 0) {
      return;
    }
    block->pool->blocks.erase(block);

    ptrdiff_t before_size = unmapped.ptr - static_cast<char*>(block->ptr);
    if (before_size > 0) {
      // If the actual unmapped region starts after block->ptr due to alignment,
      // the region before unmapped.ptr is still mapped.
      // [Prev Block?] -> [Before Block] -> [Unmapped Block]
      Block* before_free = new Block(
          block->device, block->queue, before_size, block->pool, block->ptr);
      before_free->expandable_segment = block->expandable_segment;
      before_free->splice(block->prev, block);
      block->pool->blocks.insert(before_free);
    }

    auto after_size = block->size - (before_size + unmapped.size);
    if (after_size > 0) {
      // If the actual unmapped region ends before block->ptr + block->size,
      // the region after (unmapped.ptr + unmapped.size) is still mapped.
      // [Unmapped Block] -> [After Block] -> [Next Block?]
      Block* after_free = new Block(
          block->device,
          block->queue,
          after_size,
          block->pool,
          unmapped.ptr + unmapped.size);
      after_free->expandable_segment = block->expandable_segment;
      after_free->splice(block, block->next);
      block->pool->blocks.insert(after_free);
    }

    // [Before Mapped Block?] -> [Unmapped Block] -> [After Mapped Block?]
    block->ptr = unmapped.ptr;
    block->size = unmapped.size;
    block->mapped = false;

    try_merge_blocks(block, block->prev, *block->pool);
    try_merge_blocks(block, block->next, *block->pool);
    block->pool->unmapped.insert(block);

    StatTypes stat_types = get_stat_types_for_pool(*block->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.reserved_bytes[stat_type].decrease(unmapped.size);
    });

    if (block->pool->owner_PrivatePool) {
      // The Freed block belonged to a XPU graph's PrivatePool.
      TORCH_INTERNAL_ASSERT(
          block->pool->owner_PrivatePool->allocation_count > 0);
      block->pool->owner_PrivatePool->allocation_count--;
    }

    record_trace(
        TraceEntry::SEGMENT_UNMAP,
        reinterpret_cast<size_t>(unmapped.ptr),
        unmapped.size,
        block->queue,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_segment_allocated);
  }

  void release_blocks(
      BlockPool& pool,
      const std::shared_ptr<GatheredContext>& context) {
    std::vector<Block*> to_unmap;
    // Frees all non-split blocks in the given pool.
    auto it = pool.blocks.begin();
    while (it != pool.blocks.end()) {
      Block* block = *it;
      ++it;
      if (block->expandable_segment) {
        // unmap_block() modifies the free pool, so collect items to free first
        // to avoid iterator invalidation.
        to_unmap.push_back(block);
      } else if (!block->prev && !block->next) {
        release_block(block, context);
      }
    }
    for (Block* block : to_unmap) {
      unmap_block(block, context);
      // After unmap_block(), expandable segment blocks with no neighbors are
      // also released.
      if (!block->prev && !block->next) {
        release_expandable_segment(block);
      }
    }
  }

  bool release_cached_blocks(
      const std::shared_ptr<GatheredContext>& context,
      MempoolId_t mempool_id) {
    bool streams_synced = false;
    if (mempool_id.first == 0 && mempool_id.second == 0 &&
        !is_capture_context()) {
      synchronize_and_free_events(context);
      // See Note [Safe to Free Blocks on BlockPool]
      c10::xpu::syncStreamsOnDevice(device_index);
      streams_synced = true;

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

      if (!streams_synced) {
        // See Note [Safe to Free Blocks on BlockPool]
        c10::xpu::syncStreamsOnDevice(device_index);
        streams_synced = true;
      }
      TORCH_INTERNAL_ASSERT(it->second->use_count == 0);
      release_blocks(it->second->small_blocks, context);
      release_blocks(it->second->large_blocks, context);
      if (it->second->allocation_count == 0) {
        auto erase_count = graph_pools.erase(it->first);
        TORCH_INTERNAL_ASSERT(erase_count == 1);
        it = graph_pools_freeable.erase(it);
      } else {
        ++it;
      }
    }
    return true;
  }

  bool should_split(const Block* block, size_t size) {
    if (no_split_pools.count(block->pool->owner_MempoolId())) {
      return false;
    }
    size_t remaining = block->size - size;
    if (block->pool->is_small ||
        AcceleratorAllocatorConfig::use_expandable_segments()) {
      return remaining >= kMinBlockSize;
    } else {
      return remaining > kSmallSize;
    }
  }

  StatTypes get_stat_types_for_pool(const BlockPool& pool) {
    StatTypes stat_types = {};
    stat_types[static_cast<size_t>(StatType::AGGREGATE)] = true;
    stat_types[static_cast<size_t>(
        pool.is_small ? StatType::SMALL_POOL : StatType::LARGE_POOL)] = true;
    return stat_types;
  }

  bool try_mempool_fallback(
      AllocParams& params,
      size_t size,
      sycl::queue* queue,
      c10::DeviceIndex device_idx,
      size_t alloc_size) {
    bool block_found = false;
    // if already trying to use a mempool, then just oom
    bool active_pool = params.pool->owner_PrivatePool;
    if (!active_pool) {
      for (MempoolId_t mempool_id : use_on_oom_pools) {
        auto tid = std::this_thread::get_id();
        auto filter = [tid](sycl::queue*) {
          return std::this_thread::get_id() == tid;
        };
        beginAllocateToPool(mempool_id, filter);
        auto& mempool = get_pool(size, queue);
        AllocParams mempool_params(
            device_idx, size, queue, &mempool, alloc_size);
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
    BlockPool* pool = params.pool;
    sycl::queue* queue = params.queue();

    TORCH_INTERNAL_ASSERT(
        params.block != nullptr && params.block->ptr != nullptr);
    Block* block = params.block;
    Block* remaining = nullptr;

    const bool already_split = block->is_split();
    if (split_remainder) {
      remaining = block;

      block = new Block(device, queue, size, pool, block->ptr);
      block->expandable_segment = remaining->expandable_segment;
      block->prev = remaining->prev;
      if (block->prev) {
        block->prev->next = block;
      }
      block->next = remaining;

      remaining->prev = block;
      remaining->ptr = static_cast<char*>(remaining->ptr) + size;
      remaining->size -= size;
      bool inserted = pool->blocks.insert(remaining).second;
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(inserted);

      if (already_split && !block->expandable_segment) {
        // Allocate from an existing inactive split block: decrease inactive
        // split bytes.
        for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
          stats.inactive_split_bytes[stat_type].decrease(block->size);
        });
      } else if (!block->expandable_segment) {
        // First time split a non-expandable block: create a new inactive
        // split block (the remaining part), so increase the inactive split
        // count and bytes.
        for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
          stats.inactive_split[stat_type].increase(1);
          stats.inactive_split_bytes[stat_type].increase(remaining->size);
        });
      }
    } else if (already_split && !block->expandable_segment) {
      // Allocate the whole inactive split block: decrease both count and bytes.
      for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
        stats.inactive_split[stat_type].decrease(1);
        stats.inactive_split_bytes[stat_type].decrease(block->size);
      });
    }

    block->allocated = true;
    block->requested_size = orig_size;

    block->context_when_allocated = std::move(context);
    record_trace(
        TraceEntry::ALLOC,
        reinterpret_cast<size_t>(block->ptr),
        orig_size,
        block->queue,
        block->device,
        block->pool->owner_MempoolId(),
        block->context_when_allocated);

    bool inserted = active_blocks.insert(block).second;
    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(inserted)

    for_each_selected_stat_type(params.stat_types, [&](size_t stat_type) {
      stats.allocation[stat_type].increase(1);
      stats.active[stat_type].increase(1);
      stats.allocated_bytes[stat_type].increase(block->size);
      stats.active_bytes[stat_type].increase(block->size);
      stats.requested_bytes[stat_type].increase(block->requested_size);
    });

    c10::reportMemoryUsageToProfiler(
        block->ptr,
        static_cast<int64_t>(block->size),
        stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)].current,
        c10::Device(c10::DeviceType::XPU, device));

    return block;
  }

  void insert_events(Block* block) {
    stream_set streams(std::move(block->stream_uses));
    TORCH_INTERNAL_ASSERT(block->stream_uses.empty());
    for (auto& stream : streams) {
      block->event_count++;
      xpu_events[stream].emplace_back(
          stream.queue().ext_oneapi_submit_barrier(), block);
    }
  }

  // Returns true iff the calling thread's current stream is actively recording
  // into a XPU graph.
  bool is_capture_context() const {
    if (num_active_captures_ == 0) [[likely]] {
      return false;
    }
    return xpu::getCurrentXPUStream(device_index).is_capturing();
  }

  // Removes stream uses that were recorded onto `block` during capture.
  void remove_xpugraph_stream_uses(Block* block) {
    auto it = block_to_xpugraph_stream_uses.find(block);
    if (it == block_to_xpugraph_stream_uses.end()) {
      return;
    }
    for (const auto& s : it->second) {
      block->stream_uses.erase(s);
    }
    block_to_xpugraph_stream_uses.erase(it);
  }

  // handle deferred event which is not used by xpugraph
  void insert_events_deferred_until_no_capture(
      const std::shared_ptr<GatheredContext>& context) {
    if (!deferred_blocks.empty()) [[unlikely]] {
      for (auto* block : deferred_blocks) {
        TORCH_INTERNAL_ASSERT(!block->stream_uses.empty());
        // Strip stream uses added during capture;
        remove_xpugraph_stream_uses(block);
        if (block->stream_uses.empty()) {
          free_block(block, context);
        } else {
          insert_events(block);
          if (block->event_count == 0) {
            free_block(block, context);
          }
        }
      }
      deferred_blocks.clear();
    }
  }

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

    // Allocate all blocks in the segment.
    for (size_t i = 0; i < segment_len; ++i) {
      if (i == segment_len - 1 && curr_block->expandable_segment) {
        bool valid_structure = is_unmapped_tail(curr_block) ||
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
          block_state.queue,
          &pool,
          block_state.size);
      pool.blocks.erase(curr_block);
      params.block = curr_block;
      params.stat_types = get_stat_types_for_pool(pool);

      bool split = curr_block->size > block_state.size;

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

    // Free blocks that are not allocated in the checkpoint.
    curr_block = last_block;

    for (size_t i = 0; i < segment_len; ++i, curr_block = curr_block->next) {
      if (i == segment_len - 1 && curr_block->expandable_segment) {
        bool valid_structure = is_unmapped_tail(curr_block) ||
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

      bool is_last_mapped =
          (i == segment_len - 2) && curr_block->expandable_segment;
      TORCH_CHECK(
          curr_block->size == block_state.size ||
          (is_last_mapped && curr_block->size >= block_state.size));
    }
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
      std::shared_ptr<XPUAllocator> allocator = nullptr) {
    auto it = graph_pools.find(mempool_id);
    if (it == graph_pools.end()) {
      // mempool_id does not reference an existing pool.
      // Make a new pool for XPU graph capture or memory pool usage.
      graph_pools.emplace(
          mempool_id,
          std::make_unique<PrivatePool>(mempool_id, std::move(allocator)));
    } else {
      // mempool_id references an existing pool, which the current XPU graph
      // capture will share.
      TORCH_INTERNAL_ASSERT(it->second->use_count > 0);
      TORCH_INTERNAL_ASSERT(!allocator);
      it->second->use_count++;
    }
  }

  PrivatePool* get_private_pool(MempoolId_t mempool_id) {
    auto it = graph_pools.find(mempool_id);
    TORCH_INTERNAL_ASSERT(it != graph_pools.end());
    return it->second.get();
  }

  // This function must be called with the mutex unlocked. Holding the mutex
  // here can cause deadlocks, especially when interacting with Python code that
  // may acquire the GIL or invoke callbacks.
  std::shared_ptr<GatheredContext> maybeGatherContext(RecordContext level) {
    if (record_context_ < level) {
      return nullptr;
    }
    return context_recorder_.load()();
  }

 public:
  DeviceCachingAllocator(DeviceIndex device_index)
      : large_blocks(/* small */ false),
        small_blocks(/* small */ true),
        device_index(device_index) {}

  Block* malloc(DeviceIndex device, size_t orig_size, sycl::queue& queue) {
    // Outside mutex to avoid deadlocks.
    auto context = maybeGatherContext(RecordContext::STATE);

    std::unique_lock<std::recursive_mutex> lock(mutex);
    if (!is_capture_context()) [[likely]] {
      process_events(context);
    }
    size_t size = round_size(orig_size);
    auto& pool = get_pool(size, &queue);
    const size_t alloc_size = get_allocation_size(size);
    AllocParams params(device, size, &queue, &pool, alloc_size);
    params.stat_types = get_stat_types_for_pool(pool);

    // First, try to get a block from the existing pool.
    bool block_found = get_free_block(params);
    if (!block_found) {
      // Callbacks may free blocks, which acquires the GIL and other devices'
      // mutexes, so they must run unlocked.
      lock.unlock();
      trigger_free_memory_callbacks();
      lock.lock();
      // The pool may have changed while unlocked.
      params.pool = &get_pool(size, &queue);
      params.stat_types = get_stat_types_for_pool(*params.pool);
      block_found = get_free_block(params);
    }
    // Can't reuse an existing block, try to get a new one.
    if (!block_found) {
      block_found = alloc_block(params, false, context) ||
          // Skip mempool fallback and cache release during graph capture:
          // these operations may free memory whose address is baked into the
          // graph, causing replay to access invalid memory.
          (C10_LIKELY(!is_capture_context()) &&
           (try_mempool_fallback(params, size, &queue, device, alloc_size) ||
            (release_cached_blocks(context, {0, 0}) &&
             alloc_block(params, true, context))));
    }
    if (!block_found) {
      const auto [device_free, device_total] =
          allocator.load()->getMemoryInfo(device_index);

      std::string allowed_info;
      if (set_fraction) {
        allowed_info = format_size(allowed_memory_maximum) + " allowed; ";
      }

      auto allocated_bytes =
          stats.allocated_bytes[static_cast<size_t>(StatType::AGGREGATE)]
              .current;
      auto reserved_bytes =
          stats.reserved_bytes[static_cast<size_t>(StatType::AGGREGATE)]
              .current;

      record_trace(
          TraceEntry::OOM,
          device_free,
          params.size(),
          params.queue(),
          params.device(),
          params.pool->owner_MempoolId(),
          std::move(context));
      stats.num_ooms += 1;

      c10::reportOutOfMemoryToProfiler(
          static_cast<int64_t>(size),
          allocated_bytes,
          reserved_bytes,
          c10::Device(c10::DeviceType::XPU, device));

      TORCH_CHECK_WITH(
          OutOfMemoryError,
          false,
          "XPU out of memory. Tried to allocate ",
          format_size(alloc_size),
          ". GPU ",
          static_cast<int>(device),
          " has a total capacity of ",
          format_size(device_total),
          " of which ",
          format_size(device_free),
          " is free. ",
          allowed_info,
          "Of the allocated memory ",
          format_size(allocated_bytes),
          " is allocated by PyTorch, and ",
          format_size(reserved_bytes - allocated_bytes),
          " is reserved by PyTorch but unallocated.",
          " Please use `empty_cache` to release all unoccupied cached memory.");
    }
    bool split_remainder = should_split(params.block, params.size());
    return alloc_found_block(
        params, orig_size, std::move(context), split_remainder);
  }

  void free(Block* block) {
    // Outside mutex to avoid deadlocks.
    auto context = maybeGatherContext(RecordContext::ALL);

    std::scoped_lock<std::recursive_mutex> lock(mutex);
    block->allocated = false;

    auto orig_block_ptr = block->ptr;
    auto orig_block_size = block->size;

    StatTypes stat_types = get_stat_types_for_pool(*block->pool);
    for_each_selected_stat_type(stat_types, [&](size_t stat_type) {
      stats.allocation[stat_type].decrease(1);
      stats.allocated_bytes[stat_type].decrease(block->size);
    });

    record_trace(
        TraceEntry::FREE_REQUESTED,
        reinterpret_cast<size_t>(block->ptr),
        block->requested_size,
        block->queue,
        block->device,
        block->pool->owner_MempoolId(),
        context ? context : block->context_when_allocated);

    if (!block->stream_uses.empty()) {
      if (is_capture_context()) [[unlikely]] {
        deferred_blocks.insert(block);
      } else {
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
        c10::Device(c10::DeviceType::XPU, block->device));
  }

  void recordStream(Block* block, xpu::XPUStream stream) {
    std::scoped_lock<std::recursive_mutex> lock(mutex);
    if (stream.queue() == *block->queue) {
      return;
    }
    const bool inserted = block->stream_uses.insert(stream).second;
    if (is_capture_context()) [[unlikely]] {
      if (inserted) {
        block_to_xpugraph_stream_uses[block].insert(stream);
      }
    }
  }

  void emptyCache(MempoolId_t mempool_id) {
    // Outside mutex to avoid deadlocks.
    auto context = maybeGatherContext(RecordContext::ALL);

    std::scoped_lock<std::recursive_mutex> lock(mutex);
    release_cached_blocks(context, mempool_id);
  }

  DeviceStats getStats() {
    std::scoped_lock<std::recursive_mutex> lock(mutex);
    return stats;
  }

  void resetAccumulatedStats() {
    std::scoped_lock<std::recursive_mutex> lock(mutex);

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
    stats.num_alloc_retries = 0;
    stats.num_ooms = 0;
  }

  void resetPeakStats() {
    std::scoped_lock<std::recursive_mutex> lock(mutex);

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
  }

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

  RestoreResult setCheckpointPoolState(PrivatePoolState& pps) {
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

    for (Block* block : private_pool->small_blocks.blocks) {
      ptrs_to_blocks[block->ptr] = block;
    }
    for (Block* block : private_pool->large_blocks.blocks) {
      ptrs_to_blocks[block->ptr] = block;
    }

    for (auto& segment : pps.segments) {
      auto ptr = segment.blocks.at(0).ptr;
      TORCH_CHECK(ptrs_to_blocks.count(ptr), " could not find ", ptr)
      auto block = ptrs_to_blocks[ptr];

      setSegmentStateToCheckpoint(block, segment, context, rr);
    }
    return rr;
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
        if (!expected_live_allocations.count(b->ptr)) {
          return false;
        }

        allocated_pool_blocks += 1;
      }
    }

    return allocated_pool_blocks == expected_live_allocations.size();
  }

  bool isHistoryEnabled() const {
    return record_history;
  }

  void record_trace(
      TraceEntry::Action action,
      size_t addr,
      size_t size,
      sycl::queue* queue,
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::shared_ptr<GatheredContext> context) {
    if (!record_history && trace_trackers_.empty())
      return;
    TraceEntry te(
        action,
        device,
        addr,
        size,
        reinterpret_cast<void*>(queue),
        mempool_id,
        getApproximateTime(),
        record_context_ >= RecordContext::ALLOC ? std::move(context) : nullptr);

    for (const auto& cb : trace_trackers_) {
      cb(te);
    }

    bool should_skip = skip_actions_list.count(action) > 0;
    if (record_history && !should_skip) {
      alloc_buffer.insertEntries(te);
    }
  }

  std::vector<SegmentInfo> snapshot(MempoolId_t mempool_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);

    std::vector<Block*> all_blocks;

    if (mempool_id.first != 0 || mempool_id.second != 0) {
      // If there is an active mempool, we find the corresponding PrivatePool
      // in graph_pools and only return the blocks from it.
      auto pool = graph_pools.find(mempool_id);
      if (pool != graph_pools.end()) {
        all_blocks = get_private_pool_head_blocks(pool->second.get());
      }
    } else {
      // When snapshot is called with non-default mempool_id, we return
      // all the blocks from all pools.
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
      segment_info.stream = reinterpret_cast<void*>(head_block->queue);
      segment_info.is_large = (!head_block->pool->is_small);
      segment_info.is_expandable = head_block->expandable_segment;
      segment_info.context_when_allocated =
          head_block->context_when_segment_allocated;
      MempoolId_t id = head_block->pool->owner_MempoolId();
      if ((mempool_id.first == 0 && mempool_id.second == 0) ||
          id == mempool_id) {
        segment_info.owner_private_pool_id = id;
      }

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

    std::sort(
        result.begin(),
        result.end(),
        [](const SegmentInfo& a, const SegmentInfo& b) {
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

  void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) {
    std::unique_lock<std::recursive_mutex> lock(mutex);
    trace_trackers_.emplace_back(std::move(tracker));
  }

  double getMemoryFraction() {
    if (!set_fraction) {
      return 1.0;
    }

    const auto device_total =
        xpu::get_raw_device(device_index)
            .get_info<sycl::info::device::global_mem_size>();
    return static_cast<double>(allowed_memory_maximum) /
        static_cast<double>(device_total);
  }

  void setMemoryFraction(double fraction) {
    const auto device_total =
        xpu::get_raw_device(device_index)
            .get_info<sycl::info::device::global_mem_size>();
    allowed_memory_maximum =
        static_cast<size_t>(fraction * static_cast<double>(device_total));
    set_fraction = true;
  }

  void createOrIncrefPool(
      MempoolId_t mempool_id,
      std::shared_ptr<XPUAllocator> allocator = nullptr) {
    std::scoped_lock<std::recursive_mutex> lock(mutex);
    create_or_incref_pool(mempool_id, std::move(allocator));
  }

  void setNoSplit(MempoolId_t mempool_id) {
    // Choose if this pool should not split a segment. Also cleared by
    // releasePool.
    std::lock_guard<std::recursive_mutex> lock(mutex);
    no_split_pools.insert(mempool_id);
  }

  void setUseOnOOM(MempoolId_t mempool_id, bool use_on_oom) {
    // Enable or disable used on OOM for this pool.
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (use_on_oom) {
      use_on_oom_pools.insert(mempool_id);
    } else {
      use_on_oom_pools.erase(mempool_id);
    }
  }

  int getPoolUseCount(MempoolId_t mempool_id) {
    std::scoped_lock<std::recursive_mutex> lock(mutex);
    auto it = graph_pools.find(mempool_id);
    if (it == graph_pools.end()) {
      return 0;
    }
    return it->second->use_count;
  }

  ShareableHandle getShareIpcHandle(Block* block) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
#ifdef _WIN32
    TORCH_CHECK(false, "IPC sharing is not supported on Windows.");
#endif
    std::ostringstream ss;
    ss.put(SHAREABLE_HANDLE_VERSION);
    ptrdiff_t offset = 0;
    if (!block->expandable_segment) {
      ss.put(SHAREABLE_XPU_MALLOC);
      Block* base_block = block;
      while (base_block->prev) {
        base_block = base_block->prev;
      }
      offset = static_cast<const char*>(block->ptr) -
          static_cast<const char*>(base_block->ptr);
      sycl_ipc::handle_data_t handle_data =
          sycl_ipc_memory::get(base_block->ptr, c10::xpu::get_device_context())
              .data();
      TORCH_INTERNAL_ASSERT(
          handle_data.size() <= std::numeric_limits<char>::max(),
          "IPC handle size exceeds maximum allowed size.");
      ss.put(static_cast<char>(handle_data.size()));
      ss.write(
          reinterpret_cast<const char*>(handle_data.data()),
          handle_data.size());
    } else {
      ss.put(SHAREABLE_XPU_EXPANDABLE_SEGMENT);
      auto full_range = block->expandable_segment->share(
          SegmentRange(block->ptr, block->size), ss);
      offset = static_cast<const char*>(block->ptr) - full_range.ptr;
    }
    return ShareableHandle{.offset = offset, .handle = ss.str()};
  }

  // Called by XPUGraph::capture_begin
  void beginAllocateToPool(
      MempoolId_t mempool_id,
      std::function<bool(sycl::queue*)> filter) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    create_or_incref_pool(mempool_id);
    auto not_found = std::all_of(
        allocation_scopes_.begin(),
        allocation_scopes_.end(),
        [&](const auto& entry) { return entry.first != mempool_id; });
    TORCH_CHECK(
        not_found, "beginAllocateToPool: already recording to mempool_id");
    allocation_scopes_.emplace_back(mempool_id, std::move(filter));
  }

  // Called by XPUGraph::capture_end
  void endAllocateToPool(MempoolId_t mempool_id) {
    // Outside mutex to avoid deadlocks.
    auto context = maybeGatherContext(RecordContext::ALL);
    std::lock_guard<std::recursive_mutex> lock(mutex);
    if (!deferred_blocks.empty()) {
      auto pool_it = graph_pools.find(mempool_id);
      if (pool_it != graph_pools.end()) {
        auto* private_pool = pool_it->second.get();
        std::vector<Block*> blocks_to_erase;
        for (auto* block : deferred_blocks) {
          if (block->pool->owner_PrivatePool == private_pool) {
            // handle deferred blocks belonging to the pool when capture ends
            remove_xpugraph_stream_uses(block);
            if (block->stream_uses.empty()) {
              // free if only stream uses are from capture; otherwise insert
              // events to track pre-capture stream uses and free when events
              // complete.
              free_block(block, context);
            } else {
              insert_events(block);
              if (block->event_count == 0) {
                free_block(block, context);
              }
            }
            blocks_to_erase.push_back(block);
          }
        }
        for (auto* b : blocks_to_erase) {
          deferred_blocks.erase(b);
        }
      }
    }

    auto it = std::find_if(
        allocation_scopes_.begin(),
        allocation_scopes_.end(),
        [&](const auto& entry) { return entry.first == mempool_id; });
    TORCH_INTERNAL_ASSERT(
        it != allocation_scopes_.end(),
        "endAllocatePool: not currently recording to mempool_id");
    allocation_scopes_.erase(it);
  }

  // Called by XPUGraph::capture_begin after begin_recording succeeds. Tracks
  // real captures separately from the pool-routing list allocation_scopes_, so
  // that allocator paths gated on "is a capture in progress" can distinguish a
  // real capture (where event queries are illegal) from a private mempool
  // diversion (where they are fine). Assumes begin/end for one capture are not
  // racing each other.
  void markCaptureBegin() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    num_active_captures_++;
  }

  // Called by XPUGraph::capture_end after end_recording.
  void markCaptureEnd() {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    TORCH_INTERNAL_ASSERT(
        num_active_captures_ > 0,
        "markCaptureEnd called with no captures in progress");
    num_active_captures_--;
  }

  // Called by XPUGraph::reset and MemPool::~MemPool()
  void releasePool(MempoolId_t mempool_id) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto pp = get_private_pool(mempool_id);
    auto uc = --(pp->use_count);
    TORCH_INTERNAL_ASSERT(uc >= 0);
    if (uc == 0) {
      bool inserted = graph_pools_freeable.insert({mempool_id, pp}).second;
      TORCH_INTERNAL_ASSERT(inserted);
      no_split_pools.erase(mempool_id);
    }
  }
};

static void local_raw_delete(void* ptr);

// One USM allocation per tensor lets memory checkers see overruns and
// use-after-free that cached segments hide.
static bool forceUncachedAllocator() {
  static bool force_uncached =
      c10::utils::check_env("PYTORCH_NO_XPU_MEMORY_CACHING") == true;
  return force_uncached;
}

static void* uncached_allocate(
    size_t size,
    DeviceIndex device,
    const sycl::queue& queue) {
  // Graphs keep their memory alive through the caching allocator's pools.
  TORCH_CHECK(
      queue.ext_oneapi_get_state() !=
          sycl::ext::oneapi::experimental::queue_state::recording,
      "XPU graph capture requires the XPU caching allocator, but it is disabled.");
  void* ptr = sycl::aligned_alloc_device(
      kDeviceAlignment,
      size,
      xpu::get_raw_device(device),
      xpu::get_device_context());
  TORCH_CHECK_WITH(
      OutOfMemoryError,
      ptr,
      "XPU out of memory. Tried to allocate ",
      format_size(size),
      " with the caching allocator disabled.");
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_allocation(
        c10::kXPU, reinterpret_cast<uintptr_t>(ptr));
  }
  return ptr;
}

static void uncached_delete(void* ptr) {
  if (!ptr) {
    return;
  }
  const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
  if (interp) [[unlikely]] {
    (*interp)->trace_gpu_memory_deallocation(
        c10::kXPU, reinterpret_cast<uintptr_t>(ptr));
  }
  // Queue usage isn't tracked, so wait for the whole device.
  c10::xpu::syncStreamsOnDevice(c10::xpu::get_device_idx_from_pointer(ptr));
  sycl::free(ptr, xpu::get_device_context());
}

class NativeCachingAllocator : public XPUAllocator {
 private:
  std::atomic<bool> enable_{true};

  alignas(hardware_destructive_interference_size) std::mutex mutex;
  ska::flat_hash_map<void*, Block*> allocated_blocks;
  c10::ApproximateClockToUnixTimeConverter clock_converter;

  // IPC handle cache: maps a shareable handle string to its opened device
  // pointer, ensuring each handle is opened at most once per process.
  struct MemHandleCacheEntry {
    MemHandleCacheEntry(c10::DeviceIndex device, std::string& handle) {
#ifdef _WIN32
      TORCH_CHECK(false, "IPC sharing is not supported on Windows.");
#endif
      std::istringstream ss(handle);
      auto version = ss.get();
      TORCH_CHECK(
          version <= SHAREABLE_HANDLE_VERSION,
          "received sharable handle from a future version of torch that this version does not know how to handle.");
      int type = ss.get();

      if (type == SHAREABLE_XPU_MALLOC) {
        auto handle_size = static_cast<size_t>(ss.get());
        sycl_ipc::handle_data_t handle_data(handle_size);
        ss.read(
            reinterpret_cast<char*>(handle_data.data()),
            static_cast<std::streamsize>(handle_size));
        xpu_ipc_ptr = sycl_ipc_memory::open(
            handle_data,
            c10::xpu::get_device_context(),
            c10::xpu::get_raw_device(device));
      } else if (type == SHAREABLE_XPU_EXPANDABLE_SEGMENT) {
        expandable_segment =
            ExpandableSegment::fromShared(device, ss).release();
      } else {
        TORCH_INTERNAL_ASSERT(
            false, "unexpected or illformed shareable handle type.");
      }
    }

    // clear() must be called explicitly to release IPC resources. Using a
    // destructor would risk calling ipc::memory::close after the SYCL runtime
    // has already shut down during process exit.
    void clear() {
      if (xpu_ipc_ptr) {
        sycl_ipc_memory::close(xpu_ipc_ptr, c10::xpu::get_device_context());
        xpu_ipc_ptr = nullptr;
      }
      if (expandable_segment) {
        delete expandable_segment;
        expandable_segment = nullptr;
      }
    }

    void* ptr() {
      if (xpu_ipc_ptr) {
        return xpu_ipc_ptr;
      } else {
        return expandable_segment->ptr();
      }
    }

    std::weak_ptr<void> wp;

   private:
    void* xpu_ipc_ptr{nullptr};
    ExpandableSegment* expandable_segment{nullptr};
  };
  alignas(hardware_destructive_interference_size) std::mutex ipc_mutex;
  using IpcCacheKey = std::pair<c10::DeviceIndex, std::string>;
  ska::flat_hash_map<IpcCacheKey, MemHandleCacheEntry, c10::hash<IpcCacheKey>>
      ipc_handle_cache;

  void add_allocated_block(Block* block) {
    std::lock_guard<std::mutex> lock(mutex);
    allocated_blocks[block->ptr] = block;
  }

  Block* get_allocated_block(void* ptr, bool remove = false) {
    std::scoped_lock<std::mutex> lock(mutex);
    auto it = allocated_blocks.find(ptr);
    if (it == allocated_blocks.end()) {
      return nullptr;
    }
    Block* block = it->second;
    if (remove) {
      allocated_blocks.erase(it);
    }
    return block;
  }

  void free_allocated_block(Block* block) {
    void* ptr = block->ptr;
    device_allocators[block->device]->free(block);
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_deallocation(
          c10::kXPU, reinterpret_cast<uintptr_t>(ptr));
    }
  }

  void assertValidDevice(DeviceIndex device) {
    const auto device_num = device_allocators.size();
    TORCH_CHECK(
        0 <= device && device < static_cast<int64_t>(device_num),
        "Invalid device argument ",
        device,
        ": did you call init?");
  }

 public:
  std::vector<std::unique_ptr<DeviceCachingAllocator>> device_allocators;

  void init(DeviceIndex device_count) override {
    const auto size = static_cast<DeviceIndex>(device_allocators.size());
    if (size < device_count) {
      device_allocators.resize(device_count);
      for (const auto i : c10::irange(size, device_count)) {
        device_allocators[i] = std::make_unique<DeviceCachingAllocator>(i);
      }
    }
  }

  bool initialized() override {
    return !device_allocators.empty();
  }

  void enable(bool value) override {
    enable_.store(value, std::memory_order_relaxed);
  }

  bool isEnabled() const override {
    return enable_.load(std::memory_order_relaxed) && !forceUncachedAllocator();
  }

  void malloc(
      void** devPtr,
      DeviceIndex device,
      size_t size,
      sycl::queue& queue) {
    TORCH_INTERNAL_ASSERT(
        0 <= device && static_cast<size_t>(device) < device_allocators.size(),
        "Allocator not initialized for device ",
        static_cast<int16_t>(device),
        ": did you call init?");
    Block* block = device_allocators[device]->malloc(device, size, queue);
    add_allocated_block(block);
    *devPtr = block->ptr;
    const c10::impl::PyInterpreter* interp = c10::impl::GPUTrace::get_trace();
    if (interp) [[unlikely]] {
      (*interp)->trace_gpu_memory_allocation(
          c10::kXPU, reinterpret_cast<uintptr_t>(*devPtr));
    }
  }

  void free(void* ptr) {
    if (!ptr) {
      return;
    }
    Block* block = get_allocated_block(ptr, /* remove */ true);
    TORCH_CHECK(block, "invalid device pointer: ", ptr);
    free_allocated_block(block);
  }

  void emptyCache(MempoolId_t mempool_id) override {
    for (auto& da : device_allocators) {
      da->emptyCache(mempool_id);
    }
  }

  void recordStream(const DataPtr& ptr, c10::Stream stream) override {
    if (!ptr.get()) {
      return;
    }
    if (ptr.get_deleter() != &local_raw_delete) {
      return;
    }

    Block* block = get_allocated_block(ptr.get());
    TORCH_CHECK(block, "No allocated block can be found.");
    c10::xpu::XPUStream xpu_stream{stream};
    device_allocators[block->device]->recordStream(block, xpu_stream);
  }

  DataPtr allocate(size_t size) override {
    auto device = c10::xpu::current_device();
    void* r = nullptr;
    if (!isEnabled()) {
      if (size != 0) {
        r = uncached_allocate(
            size, device, xpu::getCurrentXPUStream(device).queue());
      }
      return {r, r, &uncached_delete, Device(DeviceType::XPU, device)};
    }
    if (size != 0) {
      this->malloc(&r, device, size, xpu::getCurrentXPUStream(device));
    }
    return {r, r, &local_raw_delete, Device(DeviceType::XPU, device)};
  }

  DeleterFnPtr raw_deleter() const override {
    return isEnabled() ? &local_raw_delete : &uncached_delete;
  }

  void* raw_alloc(size_t size) override {
    if (size == 0) {
      return nullptr;
    }
    auto device = c10::xpu::current_device();
    if (!isEnabled()) {
      return uncached_allocate(
          size, device, xpu::getCurrentXPUStream(device).queue());
    }
    void* r = nullptr;
    malloc(&r, device, size, xpu::getCurrentXPUStream(device));
    return r;
  }

  void* raw_alloc_with_stream(size_t size, sycl::queue* queue) override {
    if (size == 0) {
      return nullptr;
    }
    TORCH_CHECK(queue, "Expected a non-null sycl::queue pointer.");
    auto device = c10::xpu::current_device();
    TORCH_CHECK(
        c10::xpu::get_raw_device(device) == queue->get_device(),
        "The SYCL queue doesn't belong to the current device ",
        static_cast<int16_t>(device),
        ".");
    if (!isEnabled()) {
      return uncached_allocate(size, device, *queue);
    }
    void* r = nullptr;
    malloc(&r, device, size, *queue);
    return r;
  }

  void raw_delete(void* ptr) override {
    if (!ptr) {
      return;
    }
    if (!isEnabled()) {
      if (Block* block = get_allocated_block(ptr, /* remove */ true)) {
        free_allocated_block(block);
        return;
      }
      uncached_delete(ptr);
      return;
    }
    this->free(ptr);
  }

  void copy_data(void* dest, const void* src, std::size_t count) const final {
    xpu::getCurrentXPUStream().queue().memcpy(dest, src, count);
  }

  DeviceStats getDeviceStats(DeviceIndex device) override {
    assertValidDevice(device);
    return device_allocators[device]->getStats();
  }

  void resetPeakStats(DeviceIndex device) override {
    assertValidDevice(device);
    device_allocators[device]->resetPeakStats();
  }

  void resetAccumulatedStats(DeviceIndex device) override {
    assertValidDevice(device);
    device_allocators[device]->resetAccumulatedStats();
  }

  SnapshotInfo snapshot(MempoolId_t mempool_id) {
    // Set-up converter to convert timestamps from tsc to microseconds.
    auto tsc_to_ns = clock_converter.makeConverter();
    auto tsc_to_us = [=](approx_time_t t_approx) {
      return tsc_to_ns(t_approx) / 1000;
    };

    SnapshotInfo result;

    // Get the device_traces' TraceEntry lists.
    for (auto& da : device_allocators) {
      result.device_traces.emplace_back(da->trace(tsc_to_us));
      auto snap = da->snapshot(mempool_id);
      result.segments.insert(result.segments.end(), snap.begin(), snap.end());
    }

    auto& md = result.config_metadata;
    md.expandable_segments =
        AcceleratorAllocatorConfig::use_expandable_segments();
    md.last_allocator_settings =
        AcceleratorAllocatorConfig::last_allocator_settings();
    return result;
  }

  std::shared_ptr<AllocatorState> getCheckpointState(
      c10::DeviceIndex device,
      MempoolId_t id) {
    return device_allocators[device]->getCheckpointState(id);
  }

  CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex device,
      std::shared_ptr<AllocatorState> as) {
    std::shared_ptr<PrivatePoolState> pps =
        std::dynamic_pointer_cast<PrivatePoolState>(as);

    TORCH_CHECK(pps, "Expected PrivatePoolState");

    auto rr = device_allocators[device]->setCheckpointPoolState(*pps);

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
          Device(DeviceType::XPU, device));
    }

    return cpd;
  }

  bool isHistoryEnabled() {
    c10::DeviceIndex device = c10::xpu::current_device();
    return device_allocators[device]->isHistoryEnabled();
  }

  bool checkPoolLiveAllocations(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      const std::unordered_set<void*>& expected_live_allocations) {
    return device_allocators[device]->checkPoolLiveAllocations(
        mempool_id, expected_live_allocations);
  }

  void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access) {
    assertValidDevice(dev);
    assertValidDevice(dev_to_access);
    c10::xpu::get_raw_device(dev).ext_oneapi_enable_peer_access(
        c10::xpu::get_raw_device(dev_to_access));
  }

  double getMemoryFraction(DeviceIndex device) {
    assertValidDevice(device);
    return device_allocators[device]->getMemoryFraction();
  }

  void setMemoryFraction(double fraction, DeviceIndex device) {
    assertValidDevice(device);
    TORCH_CHECK_VALUE(
        0 < fraction && fraction <= 1,
        "invalid fraction:",
        fraction,
        ". Please set within (0, 1].");
    device_allocators[device]->setMemoryFraction(fraction);
  }

  void recordHistory(
      bool enabled,
      CreateContextFn context_recorder,
      size_t alloc_buffer_max_entries,
      RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) {
    for (auto& allocator : device_allocators) {
      allocator->recordHistory(
          enabled,
          context_recorder,
          alloc_buffer_max_entries,
          when,
          clearHistory,
          skip_actions);
    }
  }

  void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) {
    for (auto& allocator : device_allocators) {
      allocator->attachAllocatorTraceTracker(tracker);
    }
  }

  ShareableHandle getShareIpcHandle(void* ptr) override {
    Block* block = get_allocated_block(ptr);
    TORCH_CHECK(block, "invalid device pointer: ", ptr);
    return device_allocators[block->device]->getShareIpcHandle(block);
  }

  std::shared_ptr<void> getIpcDevPtr(std::string handle) override {
    c10::DeviceIndex curr_device = c10::xpu::current_device();
    IpcCacheKey key{curr_device, handle};
    std::lock_guard<std::mutex> lock(ipc_mutex);

    auto iter = ipc_handle_cache.find(key);
    if (iter != ipc_handle_cache.end()) {
      auto devptr = iter->second.wp.lock();
      TORCH_INTERNAL_ASSERT(
          devptr,
          "ipc_handle_cache entry found but shared_ptr already expired.");
      return devptr;
    }
    auto inserted = ipc_handle_cache.insert(
        iter, {key, MemHandleCacheEntry(curr_device, handle)});
    auto sp =
        std::shared_ptr<void>(inserted->second.ptr(), [key, this](void* ptr) {
          std::unique_lock<std::mutex> deleter_lock(ipc_mutex);

          auto it = ipc_handle_cache.find(key);
          TORCH_INTERNAL_ASSERT(
              it != ipc_handle_cache.end(),
              "ipc_handle_cache entry not found in deleter.");
          auto entry = std::move(it->second);
          ipc_handle_cache.erase(it);

          deleter_lock.unlock();
          entry.clear();
        });
    inserted->second.wp = sp;
    return sp;
  }

  void createOrIncrefPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::shared_ptr<XPUAllocator> allocator) {
    assertValidDevice(device);
    device_allocators[device]->createOrIncrefPool(
        mempool_id, std::move(allocator));
  }

  void beginAllocateToPool(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      std::function<bool(sycl::queue*)> filter) {
    assertValidDevice(device);
    device_allocators[device]->beginAllocateToPool(
        mempool_id, std::move(filter));
  }

  void endAllocateToPool(c10::DeviceIndex device, MempoolId_t mempool_id) {
    assertValidDevice(device);
    device_allocators[device]->endAllocateToPool(mempool_id);
  }

  void markCaptureBegin(c10::DeviceIndex device) {
    assertValidDevice(device);
    device_allocators[device]->markCaptureBegin();
  }

  void markCaptureEnd(c10::DeviceIndex device) {
    assertValidDevice(device);
    device_allocators[device]->markCaptureEnd();
  }

  void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) {
    assertValidDevice(device);
    device_allocators[device]->releasePool(mempool_id);
  }

  void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) {
    assertValidDevice(device);
    device_allocators[device]->setNoSplit(mempool_id);
  }

  void setUseOnOOM(
      c10::DeviceIndex device,
      MempoolId_t mempool_id,
      bool use_on_oom) {
    assertValidDevice(device);
    device_allocators[device]->setUseOnOOM(mempool_id, use_on_oom);
  }

  int getPoolUseCount(c10::DeviceIndex device, MempoolId_t mempool_id) {
    assertValidDevice(device);
    return device_allocators[device]->getPoolUseCount(mempool_id);
  }
};

static NativeCachingAllocator native_allocator;

void local_raw_delete(void* ptr) {
  native_allocator.free(ptr);
}

std::atomic<XPUAllocator*> allocator;

struct NativeAllocatorStaticInitializer {
  NativeAllocatorStaticInitializer() {
    allocator.store(&native_allocator);
    c10::SetAllocator(c10::kXPU, &native_allocator, 0);
  }
};

static NativeAllocatorStaticInitializer native_allocator_static_initializer;

void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access) {
  return native_allocator.enablePeerAccess(dev, dev_to_access);
}

double getMemoryFraction(DeviceIndex device) {
  return native_allocator.getMemoryFraction(device);
}

void setMemoryFraction(double fraction, DeviceIndex device) {
  return native_allocator.setMemoryFraction(fraction, device);
}

void recordHistory(
    bool enabled,
    CreateContextFn context_recorder,
    size_t alloc_trace_max_entries,
    RecordContext when,
    bool clearHistory,
    const std::vector<std::string>& skip_actions) {
  native_allocator.recordHistory(
      enabled,
      context_recorder,
      alloc_trace_max_entries,
      when,
      clearHistory,
      skip_actions);
}

void attachAllocatorTraceTracker(AllocatorTraceTracker tracker) {
  native_allocator.attachAllocatorTraceTracker(tracker);
}

SnapshotInfo snapshot(MempoolId_t mempool_id) {
  return native_allocator.snapshot(mempool_id);
}

void createOrIncrefPool(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    std::shared_ptr<XPUAllocator> allocator_ptr) {
  return native_allocator.createOrIncrefPool(device, mempool_id, allocator_ptr);
}

void beginAllocateToPool(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    std::function<bool(sycl::queue*)> filter) {
  return native_allocator.beginAllocateToPool(
      device, mempool_id, std::move(filter));
}

void endAllocateToPool(c10::DeviceIndex device, MempoolId_t mempool_id) {
  return native_allocator.endAllocateToPool(device, mempool_id);
}

void markCaptureBegin(c10::DeviceIndex device) {
  return native_allocator.markCaptureBegin(device);
}

void markCaptureEnd(c10::DeviceIndex device) {
  return native_allocator.markCaptureEnd(device);
}

void releasePool(c10::DeviceIndex device, MempoolId_t mempool_id) {
  return native_allocator.releasePool(device, mempool_id);
}

void setNoSplit(c10::DeviceIndex device, MempoolId_t mempool_id) {
  return native_allocator.setNoSplit(device, mempool_id);
}

void setUseOnOOM(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    bool use_on_oom) {
  return native_allocator.setUseOnOOM(device, mempool_id, use_on_oom);
}

int getPoolUseCount(c10::DeviceIndex device, MempoolId_t mempool_id) {
  return native_allocator.getPoolUseCount(device, mempool_id);
}

std::shared_ptr<AllocatorState> getCheckpointState(
    c10::DeviceIndex device,
    MempoolId_t id) {
  return native_allocator.getCheckpointState(device, id);
}

CheckpointDelta setCheckpointPoolState(
    c10::DeviceIndex device,
    std::shared_ptr<AllocatorState> as) {
  return native_allocator.setCheckpointPoolState(device, std::move(as));
}

bool isHistoryEnabled() {
  return native_allocator.isHistoryEnabled();
}

bool checkPoolLiveAllocations(
    c10::DeviceIndex device,
    MempoolId_t mempool_id,
    const std::unordered_set<void*>& expected_live_allocations) {
  return native_allocator.checkPoolLiveAllocations(
      device, mempool_id, expected_live_allocations);
}

} // namespace c10::xpu::XPUCachingAllocator
