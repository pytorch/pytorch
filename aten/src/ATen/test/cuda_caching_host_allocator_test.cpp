#include <gtest/gtest.h>

#include <ATen/ATen.h>
#include <ATen/TensorIndexing.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ScopeExit.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <random>
#include <thread>

constexpr int64_t N = 100;

// NOTE: please leave this as the first test to ensure that
// the allocator is not used and stats are zero.
TEST(CachingHostAllocatorTest, check_stats) {
  if (!at::cuda::is_available()) {
    return;
  }

  // Clear the stats and ensure they are zero.
  size_t round_size = std::bit_ceil(static_cast<size_t>(N));
  auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
  ASSERT_EQ(stats.allocations.current, 0);
  ASSERT_EQ(stats.allocations.peak, 0);
  ASSERT_EQ(stats.allocations.allocated, 0);
  ASSERT_EQ(stats.allocations.freed, 0);

  void* ptr{nullptr};
  void* ctx{nullptr};
  {
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    ptr = pinned_tensor.data_ptr();
    ctx = pinned_tensor.storage().data_ptr().get_context();
    auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
    ASSERT_EQ(stats.allocations.current, 1);
    ASSERT_EQ(stats.allocations.peak, 1);
    ASSERT_EQ(stats.allocations.allocated, 1);
    // We dont track active bytes as free blocks are added in process_events
    ASSERT_EQ(stats.host_alloc_time.max, stats.host_alloc_time.min);
    ASSERT_EQ(stats.host_free_time.total, 0);
  }
  // Ensure we reuse the allocation.
  {
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
    ASSERT_EQ(ptr, pinned_tensor.data_ptr());
    ASSERT_EQ(ctx, pinned_tensor.storage().data_ptr().get_context());
    ASSERT_EQ(stats.allocations.current, 1);
    ASSERT_EQ(stats.allocations.peak, 1);
    ASSERT_EQ(stats.allocations.allocated, 1);
    ASSERT_EQ(stats.allocated_bytes.current, round_size);
  }
  // Ensure we don't reuse the allocation, due to size mismatch.
  {
    int64_t new_size = N*2;
    size_t new_round_size = std::bit_ceil(static_cast<size_t>(new_size));
    auto pinned_tensor = at::empty(
        {new_size}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
    ASSERT_NE(ptr, pinned_tensor.data_ptr());
    ASSERT_NE(ctx, pinned_tensor.storage().data_ptr().get_context());
    ASSERT_EQ(stats.allocations.current, 2);
    ASSERT_EQ(stats.allocations.peak, 2);
    ASSERT_EQ(stats.allocations.allocated, 2);
    ASSERT_EQ(stats.allocated_bytes.current, new_round_size + round_size);
    ASSERT_NE(stats.host_alloc_time.total, stats.host_alloc_time.min);
  }

  // Test the empty cache.
  {
    at::getHostAllocator(at::kCUDA)->empty_cache();
    auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
    ASSERT_EQ(stats.allocations.current, 0);
    ASSERT_EQ(stats.allocated_bytes.current, 0);
    ASSERT_EQ(stats.allocations.peak, 2);
    ASSERT_EQ(stats.allocations.allocated, 2);
    ASSERT_EQ(stats.num_host_alloc, 2);
    ASSERT_EQ(stats.num_host_free, 2);
    ASSERT_NE(stats.host_free_time.total, stats.host_free_time.min);
  }

  // Test the reset stats.
  {
    at::getHostAllocator(at::kCUDA)->reset_accumulated_stats();
    at::getHostAllocator(at::kCUDA)->reset_peak_stats();
    auto stats = at::getHostAllocator(at::kCUDA)->get_stats();
    ASSERT_EQ(stats.allocations.peak, 0);
    ASSERT_EQ(stats.allocations.allocated, 0);
    ASSERT_EQ(stats.allocations.freed, 0);
    ASSERT_EQ(stats.allocated_bytes.peak, 0);
    ASSERT_EQ(stats.num_host_alloc, 0);
    ASSERT_EQ(stats.num_host_free, 0);
  }

  // At this point, the allocator should be empty, and stats should be zero,
  // leaving the test harness in a clean state for the next test.
}

TEST(CachingHostAllocatorTest, pinned_alias_slice) {
  if (!at::cuda::is_available()) {
    return;
  }

  // Check a standard pinned tensor can be correctly recorded.
  auto pinned_tensor =
      at::empty({N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  ASSERT_TRUE(pinned_tensor.is_pinned());
  ASSERT_TRUE(at::getHostAllocator(at::kCUDA)->record_event(
      pinned_tensor.data_ptr(),
      pinned_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));

  // Check an tensor constructed with from_blob can be correctly recorded (via
  // the shared data_ptr)
  auto alias_tensor = at::from_blob(
      pinned_tensor.data_ptr(), pinned_tensor.sizes(), pinned_tensor.options());
  ASSERT_TRUE(alias_tensor.is_pinned());

  ASSERT_FALSE(
      alias_tensor.storage().data_ptr().get_context() ==
      pinned_tensor.storage().data_ptr().get_context());
  ASSERT_EQ(alias_tensor.data_ptr(), pinned_tensor.data_ptr());
  ASSERT_TRUE(at::getHostAllocator(at::kCUDA)->record_event(
      alias_tensor.data_ptr(),
      alias_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));

  // Check an tensor constructed with slicing can be correctly recorded (via
  // the shared context)
  auto slice_tensor =
      pinned_tensor.index({at::indexing::Slice(1, at::indexing::None, 2)});
  ASSERT_EQ(
      slice_tensor.storage().data_ptr().get_context(),
      pinned_tensor.storage().data_ptr().get_context());
  ASSERT_NE(slice_tensor.data_ptr(), pinned_tensor.data_ptr());
  ASSERT_TRUE(at::getHostAllocator(at::kCUDA)->record_event(
      slice_tensor.data_ptr(),
      slice_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));

  // Check a tensor that has neither a matching context nor data_ptr cannot be
  // recorded.
  auto alias_slice_tensor = at::from_blob(
      slice_tensor.data_ptr(), slice_tensor.sizes(), slice_tensor.options());
  ASSERT_TRUE(alias_slice_tensor.is_pinned());
  ASSERT_FALSE(at::getHostAllocator(at::kCUDA)->record_event(
      alias_slice_tensor.data_ptr(),
      alias_slice_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));
  ASSERT_NE(
      alias_slice_tensor.storage().data_ptr().get(),
      slice_tensor.storage().data_ptr().get());
}

TEST(CachingHostAllocatorTest, check_raw_allocation) {
  if (!at::cuda::is_available()) {
    return;
  }

  auto data_ptr = at::getHostAllocator(at::kCUDA)->allocate(N);
  class UserDataDeleter {
   public:
    explicit UserDataDeleter(std::unique_ptr<void, c10::DeleterFnPtr> ptr)
        : ptr_(std::move(ptr)) {}

   private:
    std::unique_ptr<void, c10::DeleterFnPtr> ptr_;
  };
  auto* user_data_deleter = new UserDataDeleter(data_ptr.move_context());

  struct IOBuf {
    explicit IOBuf(void* buf, void* ctx, std::function<void(void*)> deleter)
        : buf_(buf), ctx_(ctx), deleter_(std::move(deleter)) {}
    void* buf_;
    void* ctx_;
    std::function<void(void*)> deleter_;
    ~IOBuf() {
      deleter_(ctx_);
    }
  };
  auto iobuf =
      std::make_unique<IOBuf>(data_ptr.get(), user_data_deleter, [](void* ctx) {
        delete static_cast<UserDataDeleter*>(ctx);
      });
  auto pinned_tensor =
      at::for_blob(iobuf->buf_, {N})
          .context(
              iobuf.release(),
              [](void* ctx) { delete static_cast<IOBuf*>(ctx); })
          .make_tensor();

  ASSERT_TRUE(pinned_tensor.is_pinned());
  ASSERT_TRUE(at::getHostAllocator(at::kCUDA)->record_event(
      pinned_tensor.data_ptr(),
      pinned_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));
}

TEST(CachingHostAllocatorTest, check_unknown_tensor) {
  if (!at::cuda::is_available()) {
    return;
  }

  auto unpinned_tensor =
      at::empty({N}, at::TensorOptions().dtype(at::kByte).pinned_memory(false));

  ASSERT_FALSE(at::getHostAllocator(at::kCUDA)->record_event(
      unpinned_tensor.data_ptr(),
      unpinned_tensor.storage().data_ptr().get_context(),
      at::cuda::getCurrentCUDAStream().unwrap()));
}

TEST(CachingHostAllocatorTest, check_empty_cache) {
  if (!at::cuda::is_available()) {
    return;
  }

  void* ptr{nullptr};
  void* ctx{nullptr};
  {
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    ptr = pinned_tensor.data_ptr();
    ctx = pinned_tensor.storage().data_ptr().get_context();
    ASSERT_TRUE(at::getHostAllocator(at::kCUDA)->record_event(
        ptr, ctx, at::cuda::getCurrentCUDAStream().unwrap()));
  }

  at::getHostAllocator(at::kCUDA)->empty_cache();
  ASSERT_FALSE(at::getHostAllocator(at::kCUDA)->record_event(
      ptr, ctx, at::cuda::getCurrentCUDAStream().unwrap()));
}

TEST(CachingHostAllocatorTest, check_reuse) {
  if (!at::cuda::is_available()) {
    return;
  }

  void* ptr{nullptr};
  void* ctx{nullptr};
  {
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    ptr = pinned_tensor.data_ptr();
    ctx = pinned_tensor.storage().data_ptr().get_context();
  }
  // Ensure we reuse the allocation.
  {
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    ASSERT_EQ(ptr, pinned_tensor.data_ptr());
    ASSERT_EQ(ctx, pinned_tensor.storage().data_ptr().get_context());
  }
}

namespace {

// Stand-ins so the allocator can be instantiated with no device present.
struct TestStream {
  TestStream() = default;
  /* implicit */ TestStream(c10::Stream) {}
  /* implicit */ operator c10::Stream() const {
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::kCPU));
  }
  bool operator==(const TestStream&) const {
    return true;
  }
};

struct TestEvent {};

} // namespace

template <>
struct std::hash<TestStream> {
  std::size_t operator()(const TestStream&) const noexcept {
    return 0;
  }
};

namespace {

struct ThrowingRecordAllocator
    : at::CachingHostAllocatorImpl<TestStream, TestEvent> {
  void allocate_host_memory(size_t size, void** ptr) override {
    *ptr = std::malloc(size);
  }

  void free_block(at::HostBlock<TestStream>* block) override {
    std::free(block->ptr_);
  }

  void record_stream(std::optional<std::vector<TestEvent>>&, TestStream)
      override {
    // @allow-raw-throw: tests catch(...) path in free() for non-std exceptions
    throw 1;
  }
};

} // namespace

// On a real device every event record fails once the context is poisoned, and
// free() is reached from ~StorageImpl, so an escaping throw would cross a
// noexcept destructor and terminate the process.
TEST(CachingHostAllocatorTest, free_does_not_propagate_record_failure) {
  ThrowingRecordAllocator allocator;

  auto [ptr, ctx] = allocator.allocate(N);
  ASSERT_NE(ptr, nullptr);
  ASSERT_TRUE(allocator.record_event(
      ptr, ctx, c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::kCPU))));

  EXPECT_NO_THROW(allocator.free(ctx));
}

namespace {

// Host memory comes from malloc, and events complete at once.
struct MockAllocator : at::CachingHostAllocatorImpl<TestStream, TestEvent> {
  size_t max_cached_size{SIZE_MAX};
  // Whether the current stream is capturing. free() records no event for a
  // block allocated during capture.
  bool capturing{true};

  bool pinned_use_background_threads() override {
    return false;
  }

  size_t pinned_max_cached_size() const override {
    return max_cached_size;
  }

  void allocate_host_memory(size_t size, void** ptr) override {
    *ptr = std::malloc(size);
  }

  void free_block(at::HostBlock<TestStream>* block) override {
    std::free(block->ptr_);
  }

  void record_stream(std::optional<std::vector<TestEvent>>& events, TestStream)
      override {
    events->emplace_back();
  }

  bool query_event(TestEvent&) override {
    return true;
  }

  TestStream get_current_stream() const override {
    return {};
  }

  bool stream_is_capturing(TestStream) const override {
    return capturing;
  }
};

const auto kStream = c10::Stream(c10::Stream::DEFAULT, c10::Device(c10::kCPU));

// free_block() waits for unblock(), like cudaFreeHost waits for the work
// already queued on the current device.
struct BlockingFreeAllocator : MockAllocator {
  bool wait_until_freeing(std::chrono::seconds timeout) {
    std::unique_lock<std::mutex> g(free_mutex_);
    return free_cv_.wait_for(g, timeout, [&] { return freeing_; });
  }

  void unblock() {
    std::lock_guard<std::mutex> g(free_mutex_);
    unblocked_ = true;
    free_cv_.notify_all();
  }

  void free_block(at::HostBlock<TestStream>* block) override {
    {
      std::unique_lock<std::mutex> g(free_mutex_);
      freeing_ = true;
      free_cv_.notify_all();
      free_cv_.wait(g, [&] { return unblocked_; });
    }
    MockAllocator::free_block(block);
  }

 private:
  std::mutex free_mutex_;
  std::condition_variable free_cv_;
  bool freeing_{false};
  bool unblocked_{false};
};

// Runs stuck() on another thread until it blocks in free_block(), then checks
// that record_event() on the live block ctx, allocate() and free() finish
// meanwhile.
template <typename F>
void expect_progress_while_freeing(
    BlockingFreeAllocator& allocator,
    void* ptr,
    void* ctx,
    F stuck) {
  constexpr auto kTimeout = std::chrono::seconds(10);
  auto freeing_thread = std::async(std::launch::async, stuck);
  bool freeing = allocator.wait_until_freeing(kTimeout);
  auto other = std::async(std::launch::async, [&] {
    bool recorded = allocator.record_event(ptr, ctx, kStream);
    allocator.free(allocator.allocate(N).second);
    return recorded;
  });
  bool done = other.wait_for(kTimeout) == std::future_status::ready;
  // Unblock before checking anything, so that both threads finish.
  allocator.unblock();
  freeing_thread.get();
  EXPECT_TRUE(other.get());
  EXPECT_TRUE(freeing);
  EXPECT_TRUE(done) << "another thread waited for the blocked free_block()";
}

// free_block() and query_event() fail when asked to, as they do on a device
// after a sticky error. live counts the host allocations not yet freed.
struct FailingAllocator : MockAllocator {
  int live{0};
  // The next frees_to_fail free_block() calls fail, with numbered messages.
  int frees_to_fail{0};
  int failed_frees{0};
  // If positive, the query_to_fail-th query_event() call from now fails.
  int query_to_fail{0};

  void allocate_host_memory(size_t size, void** ptr) override {
    MockAllocator::allocate_host_memory(size, ptr);
    ++live;
  }

  // Frees the memory, then fails if asked to.
  void free_block(at::HostBlock<TestStream>* block) override {
    MockAllocator::free_block(block);
    --live;
    if (frees_to_fail > 0) {
      --frees_to_fail;
      TORCH_CHECK(false, "free_block failure ", ++failed_frees);
    }
  }

  bool query_event(TestEvent&) override {
    if (query_to_fail > 0) {
      TORCH_CHECK(--query_to_fail > 0, "query_event failed");
    }
    return true;
  }
};

// The next allocate_host_memory() fails when asked to, as cudaHostAlloc does
// while the memory it needs is still being freed.
struct FailOnceAllocator : BlockingFreeAllocator {
  std::atomic<bool> fail_next{false};
  std::promise<void> failed;
  std::atomic<bool> freed{false};
  // Whether the last successful allocate_host_memory() came after a
  // free_block() returned.
  std::atomic<bool> allocated_after_free{false};

  void allocate_host_memory(size_t size, void** ptr) override {
    if (fail_next.exchange(false)) {
      failed.set_value();
      TORCH_CHECK(false, "out of host memory");
    }
    allocated_after_free = freed.load();
    BlockingFreeAllocator::allocate_host_memory(size, ptr);
  }

  void free_block(at::HostBlock<TestStream>* block) override {
    BlockingFreeAllocator::free_block(block);
    freed = true;
  }
};

// Expects fn() to throw a c10::Error whose message contains msg.
template <typename F>
void expect_error(F fn, const std::string& msg) {
  try {
    fn();
    ADD_FAILURE() << "did not throw";
  } catch (const c10::Error& e) {
    EXPECT_NE(std::string(e.what()).find(msg), std::string::npos) << e.what();
  }
}

} // namespace

// empty_cache() used to free blocks while holding locks that record_event()
// takes, so a non_blocking copy on any device waited for cudaFreeHost.
TEST(CachingHostAllocatorTest, empty_cache_frees_default_pool_outside_locks) {
  BlockingFreeAllocator allocator;
  auto [ptr, ctx] = allocator.allocate(N);
  allocator.free(allocator.allocate(N).second);

  expect_progress_while_freeing(
      allocator, ptr, ctx, [&] { allocator.empty_cache(); });
  allocator.free(ctx);
  allocator.empty_cache();
}

TEST(CachingHostAllocatorTest, empty_cache_frees_released_pool_outside_locks) {
  BlockingFreeAllocator allocator;
  auto [ptr, ctx] = allocator.allocate(N);
  c10::MempoolId_t pool_id{1, 0};
  allocator.begin_allocate_to_pool(pool_id, [](c10::Stream) { return true; });
  void* pool_block = allocator.allocate(N).second;
  allocator.end_allocate_to_pool(pool_id);
  allocator.free(pool_block);
  allocator.release_pool(pool_id);

  expect_progress_while_freeing(
      allocator, ptr, ctx, [&] { allocator.empty_cache(); });
  allocator.free(ctx);
  allocator.empty_cache();
}

// A block larger than pinned_max_cached_size is freed once its event
// completes, here in empty_cache() while it holds instance_mutex_.
TEST(CachingHostAllocatorTest, empty_cache_frees_large_pool_block_outside_locks) {
  BlockingFreeAllocator allocator;
  allocator.max_cached_size = 1024;
  allocator.capturing = false;
  auto [ptr, ctx] = allocator.allocate(N);
  c10::MempoolId_t pool_id{1, 0};
  allocator.begin_allocate_to_pool(pool_id, [](c10::Stream) { return true; });
  auto [pool_ptr, pool_block] = allocator.allocate(4096);
  allocator.end_allocate_to_pool(pool_id);
  ASSERT_TRUE(allocator.record_event(pool_ptr, pool_block, kStream));
  allocator.free(pool_block);
  allocator.release_pool(pool_id);

  expect_progress_while_freeing(
      allocator, ptr, ctx, [&] { allocator.empty_cache(); });
  allocator.free(ctx);
  allocator.empty_cache();
}

TEST(CachingHostAllocatorTest, free_frees_large_block_outside_locks) {
  BlockingFreeAllocator allocator;
  allocator.max_cached_size = 1024;
  auto [ptr, ctx] = allocator.allocate(N);
  void* large = allocator.allocate(4096).second;

  expect_progress_while_freeing(
      allocator, ptr, ctx, [&] { allocator.free(large); });
  allocator.free(ctx);
  allocator.empty_cache();
}

// empty_cache() takes blocks out of their pools before freeing them, so after
// a failure it must still free every block it took out, and rethrow the first
// error.
TEST(CachingHostAllocatorTest, empty_cache_frees_detached_blocks_on_error) {
  FailingAllocator allocator;
  // Cached blocks in two size buckets.
  allocator.free(allocator.allocate(N).second);
  allocator.free(allocator.allocate(4 * N).second);
  allocator.frees_to_fail = 2;
  expect_error([&] { allocator.empty_cache(); }, "free_block failure 1");
  EXPECT_EQ(allocator.live, 0);
}

// After an event query fails, empty_cache() must still free the blocks it
// already took out of their pools, and rethrow the query error rather than an
// error from freeing them.
TEST(CachingHostAllocatorTest, empty_cache_frees_detached_blocks_on_query_error) {
  FailingAllocator allocator;
  allocator.max_cached_size = 1024;
  auto [large_ptr, large] = allocator.allocate(4096);
  auto [ptr, ctx] = allocator.allocate(N);
  ASSERT_TRUE(allocator.record_event(large_ptr, large, kStream));
  ASSERT_TRUE(allocator.record_event(ptr, ctx, kStream));
  // Events are queried in the order of free(): the first query detaches the
  // large block, and the second fails.
  allocator.free(large);
  allocator.free(ctx);
  allocator.query_to_fail = 2;
  allocator.frees_to_fail = 1;
  expect_error([&] { allocator.empty_cache(); }, "query_event failed");
  // The failed query dropped the other block's event, so that block stays.
  EXPECT_EQ(allocator.live, 1);
}

// Frees run with no allocator lock held, so an allocation that fails while
// another thread frees a block waits for that free, then retries once.
TEST(CachingHostAllocatorTest, allocate_retries_after_frees_in_flight) {
  constexpr auto kTimeout = std::chrono::seconds(10);
  FailOnceAllocator allocator;
  allocator.max_cached_size = 1024;
  void* large = allocator.allocate(4096).second;
  auto freeing_thread =
      std::async(std::launch::async, [&] { allocator.free(large); });
  bool freeing = allocator.wait_until_freeing(kTimeout);
  auto failed = allocator.failed.get_future();
  allocator.fail_next = true;
  auto allocating_thread =
      std::async(std::launch::async, [&] { return allocator.allocate(4096); });
  // Unblock only after the allocation failed, so that the free was in flight.
  bool failed_once = failed.wait_for(kTimeout) == std::future_status::ready;
  allocator.unblock();
  freeing_thread.get();
  auto [ptr, ctx] = allocating_thread.get();
  EXPECT_TRUE(freeing);
  EXPECT_TRUE(failed_once);
  EXPECT_TRUE(allocator.allocated_after_free)
      << "retried before the free in flight finished";
  EXPECT_NE(ptr, nullptr);
  allocator.free(ctx);
}

// With no free in flight, the error is rethrown without a retry, which would
// succeed here.
TEST(CachingHostAllocatorTest, allocate_throws_with_no_frees_in_flight) {
  FailOnceAllocator allocator;
  allocator.unblock();
  // A free that already finished does not count.
  allocator.free(allocator.allocate(N).second);
  allocator.empty_cache();
  allocator.fail_next = true;
  expect_error([&] { allocator.allocate(N); }, "out of host memory");
}

// empty_cache() holds instance_mutex_ exclusively while it processes the
// events of released private pools. Returning a block whose event completed
// used to take instance_mutex_ again to find its pool, which fails with
// "Resource deadlock avoided".
TEST(CachingHostAllocatorTest, empty_cache_released_pool_with_completed_event) {
  if (!at::cuda::is_available()) {
    return;
  }

  auto* allocator = at::getHostAllocator(at::kCUDA);
  auto pool_id = at::cuda::graph_pool_handle();
  auto stream = at::cuda::getStreamFromPool();

  void* ptr{nullptr};
  void* ctx{nullptr};
  {
    allocator->begin_allocate_to_pool(
        pool_id, [](c10::Stream) { return true; });
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    allocator->end_allocate_to_pool(pool_id);
    ptr = pinned_tensor.data_ptr();
    ctx = pinned_tensor.storage().data_ptr().get_context();
    auto segments = allocator->get_segments();
    auto seg = std::find_if(segments.begin(), segments.end(), [&](const auto& s) {
      return s.address == reinterpret_cast<size_t>(ptr);
    });
    ASSERT_NE(seg, segments.end());
    ASSERT_EQ(seg->owner_private_pool_id, pool_id);
    ASSERT_TRUE(allocator->record_event(ptr, ctx, stream.unwrap()));
    allocator->release_pool(pool_id);
  }
  stream.synchronize();

  ASSERT_NO_THROW(allocator->empty_cache());
  ASSERT_FALSE(allocator->record_event(ptr, ctx, stream.unwrap()));
}

// Each pool keeps its own bucket stats. getStats() adds them up, and erasing a
// private pool leaves the totals unchanged.
TEST(CachingHostAllocatorTest, stats_include_private_pools) {
  if (!at::cuda::is_available()) {
    return;
  }

  auto* allocator = at::getHostAllocator(at::kCUDA);
  // Let earlier tests' pending events complete, so that their blocks do not
  // come back during this test.
  at::cuda::device_synchronize();
  allocator->empty_cache();
  auto before = allocator->get_stats();
  auto pool_id = at::cuda::graph_pool_handle();
  {
    allocator->begin_allocate_to_pool(
        pool_id, [](c10::Stream) { return true; });
    auto pinned_tensor = at::empty(
        {N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    allocator->end_allocate_to_pool(pool_id);
    auto stats = allocator->get_stats();
    ASSERT_EQ(stats.active_requests.current, before.active_requests.current + 1);
    ASSERT_EQ(stats.allocations.current, before.allocations.current + 1);
    allocator->release_pool(pool_id);
  }
  auto released = allocator->get_stats();

  allocator->empty_cache();
  auto after = allocator->get_stats();
  ASSERT_EQ(after.allocations.current, before.allocations.current);
  ASSERT_EQ(after.active_requests.allocated, released.active_requests.allocated);
  ASSERT_EQ(after.active_requests.freed, released.active_requests.freed);
  ASSERT_EQ(after.active_requests.peak, released.active_requests.peak);
  ASSERT_EQ(after.active_bytes.allocated, released.active_bytes.allocated);
  ASSERT_EQ(after.active_bytes.freed, released.active_bytes.freed);
  ASSERT_EQ(after.active_bytes.peak, released.active_bytes.peak);
  ASSERT_EQ(after.bucket_allocation, released.bucket_allocation);
}

// The default pool and a private pool used to update shared bucket stats, each
// under its own free list mutex, so using both at once lost updates.
TEST(CachingHostAllocatorTest, stats_concurrent_pools) {
  if (!at::cuda::is_available()) {
    return;
  }

  auto* allocator = at::getHostAllocator(at::kCUDA);
  at::cuda::device_synchronize();
  allocator->empty_cache();
  auto before = allocator->get_stats();
  auto pool_id = at::cuda::graph_pool_handle();
  auto pool_stream = at::cuda::getStreamFromPool();
  allocator->begin_allocate_to_pool(
      pool_id, [s = pool_stream.unwrap()](c10::Stream stream) { return stream == s; });

  constexpr int kIters = 100000;
  auto churn = [](std::optional<c10::cuda::CUDAStream> stream) {
    std::optional<c10::cuda::CUDAStreamGuard> guard;
    if (stream) {
      guard.emplace(*stream);
    }
    for (int i = 0; i < kIters; ++i) {
      at::empty({N}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
    }
  };
  std::thread in_pool(churn, pool_stream);
  std::thread in_default(churn, std::nullopt);
  in_pool.join();
  in_default.join();
  allocator->end_allocate_to_pool(pool_id);
  allocator->release_pool(pool_id);

  auto after = allocator->get_stats();
  ASSERT_EQ(after.active_requests.allocated - before.active_requests.allocated, 2 * kIters);
  ASSERT_EQ(after.active_requests.freed - before.active_requests.freed, 2 * kIters);
  ASSERT_EQ(after.active_requests.current, before.active_requests.current);
  int64_t bytes = 2 * kIters * std::bit_ceil(static_cast<size_t>(N));
  ASSERT_EQ(after.active_bytes.allocated - before.active_bytes.allocated, bytes);
  ASSERT_EQ(after.active_bytes.freed - before.active_bytes.freed, bytes);
  ASSERT_EQ(after.active_bytes.current, before.active_bytes.current);
}

namespace {

thread_local bool tl_capturing = false;
thread_local int tl_stream_queries = 0;

// The allocator of a host mem pool, which counts its allocations and frees.
struct CountingAllocator : at::HostMemPoolAllocator {
  int allocs{0};
  int frees{0};

  void* allocate(size_t size) override {
    ++allocs;
    return std::malloc(size);
  }

  void free(void* ptr, size_t) override {
    ++frees;
    std::free(ptr);
  }
};

// Counts host allocations and frees and, per thread, stream queries.
// tl_capturing is both the stream's capture state and the capture filter.
struct PoolMockAllocator : MockAllocator {
  std::atomic<int> host_allocs{0};
  std::atomic<int> host_frees{0};

  void allocate_host_memory(size_t size, void** ptr) override {
    ++host_allocs;
    MockAllocator::allocate_host_memory(size, ptr);
  }

  void allocate_host_memory_with_allocator(
      at::HostMemPoolAllocator& allocator,
      size_t size,
      void** ptr) override {
    *ptr = allocator.allocate(size);
  }

  void free_block(at::HostBlock<TestStream>* block) override {
    if (block->allocator_) {
      block->allocator_->free(block->ptr_, block->size_);
    } else {
      ++host_frees;
      MockAllocator::free_block(block);
    }
  }

  TestStream get_current_stream() const override {
    ++tl_stream_queries;
    return {};
  }

  bool stream_is_capturing(TestStream) const override {
    return tl_capturing;
  }

  void begin_capture(c10::MempoolId_t id) {
    begin_allocate_to_pool(id, [](c10::Stream) { return tl_capturing; });
  }
};

c10::MempoolId_t owner(const std::pair<void*, void*>& alloc) {
  return reinterpret_cast<at::HostBlock<TestStream>*>(alloc.second)
      ->owning_pool_;
}

constexpr c10::MempoolId_t kDefaultPool{0, 0};

} // namespace

TEST(HostMemPoolTest, not_a_capture_pool) {
  PoolMockAllocator a;
  const c10::MempoolId_t P{0, 1};
  a.create_pool(P);
  EXPECT_THROW(a.begin_capture(P), c10::Error);
  // The rejection took no reference and left no capture route.
  EXPECT_EQ(a.get_pool_use_count(P), 1);
  tl_capturing = true;
  auto alloc = a.allocate(N);
  tl_capturing = false;
  EXPECT_EQ(owner(alloc), kDefaultPool);
  a.free(alloc.second);
  a.release_pool(P);
  EXPECT_FALSE(a.is_host_mem_pool(P));
  a.empty_cache();
  EXPECT_EQ(a.host_allocs, a.host_frees);
}

// A pool's own allocator provides the memory of its blocks, and frees them. A
// block still in use when the pool loses its owner is freed through the
// allocator after the pool is erased.
TEST(HostMemPoolTest, pool_allocator) {
  PoolMockAllocator a;
  auto allocator = std::make_shared<CountingAllocator>();
  const c10::MempoolId_t P{0, 1};
  a.create_pool(P, allocator);
  a.begin_allocate_current_thread_to_pool(P);
  auto cached = a.allocate(N);
  auto in_use = a.allocate(2 * N);
  a.end_allocate_current_thread_to_pool(P);
  auto outside = a.allocate(N);
  EXPECT_EQ(owner(cached), P);
  EXPECT_EQ(owner(in_use), P);
  EXPECT_EQ(owner(outside), kDefaultPool);
  EXPECT_EQ(allocator->allocs, 2);
  EXPECT_EQ(a.host_allocs, 1);

  a.free(cached.second);
  a.release_pool(P);
  EXPECT_EQ(allocator->frees, 1);
  EXPECT_TRUE(a.is_host_mem_pool(P));
  a.free(in_use.second);
  a.free(outside.second);
  a.empty_cache();
  EXPECT_EQ(allocator->frees, 2);
  EXPECT_EQ(a.host_frees, 1);
  EXPECT_FALSE(a.is_host_mem_pool(P));
  EXPECT_EQ(allocator.use_count(), 1);
}

// Erasing a pool with no blocks drops the last reference to its allocator.
// That must happen with no allocator lock held: destroying a Python allocator
// takes the GIL, which a thread waiting for that lock can hold.
TEST(HostMemPoolTest, pool_allocator_released_without_allocator_lock) {
  struct NotifyingAllocator : CountingAllocator {
    std::function<void()> on_destroy;
    ~NotifyingAllocator() override {
      on_destroy();
    }
  };
  constexpr auto kTimeout = std::chrono::seconds(10);
  // Before a: if the pool kept its allocator, on_destroy runs in ~a.
  std::future<void> stats;
  bool stats_returned = false;
  PoolMockAllocator a;
  const c10::MempoolId_t P{0, 1};
  {
    auto allocator = std::make_shared<NotifyingAllocator>();
    allocator->on_destroy = [&] {
      // Stands for a thread that holds the GIL and reads the stats.
      stats = std::async(std::launch::async, [&] { a.getStats(); });
      stats_returned = stats.wait_for(kTimeout) == std::future_status::ready;
    };
    a.create_pool(P, std::move(allocator));
  }
  // Never allocated from, so releasing the pool erases it at once.
  a.release_pool(P);
  ASSERT_TRUE(stats.valid());
  stats.wait();
  EXPECT_TRUE(stats_returned);
  EXPECT_FALSE(a.is_host_mem_pool(P));
}

// A free through a pool's own allocator can block on a lock that an allocating
// thread holds (the GIL, for Python callbacks). A failed allocation does not
// wait for it, and other frees of the same batch run before it.
TEST(HostMemPoolTest, failed_allocation_does_not_wait_for_pool_allocator_frees) {
  struct BlockingPoolAllocator : PoolMockAllocator {
    std::atomic<bool> fail_next{false};
    std::mutex m;
    std::condition_variable cv;
    bool freeing{false};
    bool unblocked{false};

    void allocate_host_memory(size_t size, void** ptr) override {
      TORCH_CHECK(!fail_next.exchange(false), "out of pinned memory");
      PoolMockAllocator::allocate_host_memory(size, ptr);
    }

    void free_block(at::HostBlock<TestStream>* block) override {
      if (block->allocator_) {
        std::unique_lock<std::mutex> g(m);
        freeing = true;
        cv.notify_all();
        cv.wait(g, [&] { return unblocked; });
      }
      PoolMockAllocator::free_block(block);
    }
  } a;
  constexpr auto kTimeout = std::chrono::seconds(10);
  auto allocator = std::make_shared<CountingAllocator>();
  // empty_cache() batches the blocks in the iteration order of
  // graph_pools_freeable_, which puts P's block first. Without the partition
  // in PendingHostFrees::free_blocks, it would be freed first.
  const c10::MempoolId_t P{0, 2}, Q{0, 1};
  a.create_pool(P, allocator);
  a.create_pool(Q);
  std::vector<std::pair<void*, void*>> allocs;
  for (auto id : {P, Q}) {
    a.begin_allocate_current_thread_to_pool(id);
    allocs.push_back(a.allocate(N));
    a.end_allocate_current_thread_to_pool(id);
    a.release_pool(id);
  }
  // Both blocks are cached in released pools, so one empty_cache() frees both.
  for (auto& alloc : allocs) {
    a.free(alloc.second);
  }
  auto emptying = std::async(std::launch::async, [&] { a.empty_cache(); });
  auto unblock = [&] {
    std::lock_guard<std::mutex> g(a.m);
    a.unblocked = true;
    a.cv.notify_all();
  };
  // Before emptying is destroyed, if an assertion returns early.
  auto unblock_on_exit = c10::make_scope_exit(unblock);
  {
    std::unique_lock<std::mutex> g(a.m);
    ASSERT_TRUE(a.cv.wait_for(g, kTimeout, [&] { return a.freeing; }));
  }
  EXPECT_EQ(a.host_frees, 1);
  a.fail_next = true;
  auto failing = std::async(std::launch::async, [&] {
    EXPECT_THROW(a.allocate(N), c10::Error);
  });
  EXPECT_EQ(failing.wait_for(kTimeout), std::future_status::ready);
  unblock();
  emptying.get();
  failing.get();
  EXPECT_EQ(allocator->frees, 1);
  EXPECT_FALSE(a.is_host_mem_pool(P));
  EXPECT_FALSE(a.is_host_mem_pool(Q));
}

// Threads with no route never query the current stream, while other threads
// are routed.
TEST(HostMemPoolTest, unrouted_threads_do_not_query_the_stream) {
  PoolMockAllocator a;
  const c10::MempoolId_t P{0, 1};
  a.create_pool(P);
  a.begin_allocate_current_thread_to_pool(P);
  std::thread([&] {
    for (int i = 0; i < 100; ++i) {
      auto alloc = a.allocate(N);
      EXPECT_EQ(owner(alloc), kDefaultPool);
      a.free(alloc.second);
    }
    EXPECT_EQ(tl_stream_queries, 0);
  }).join();
  tl_stream_queries = 0;
  a.free(a.allocate(N).second);
  EXPECT_EQ(tl_stream_queries, 0);
  a.end_allocate_current_thread_to_pool(P);
  a.release_pool(P);
  a.empty_cache();
  EXPECT_EQ(a.host_allocs, a.host_frees);
}

// A thread that exits inside routes ends them, so their pools can be freed.
TEST(HostMemPoolTest, thread_exit_ends_routes) {
  PoolMockAllocator a;
  const c10::MempoolId_t P{0, 1}, Q{0, 2};
  a.create_pool(P);
  a.create_pool(Q);
  std::thread([&] {
    a.begin_allocate_current_thread_to_pool(P);
    a.begin_allocate_current_thread_to_pool(Q);
    a.begin_allocate_current_thread_to_pool(P);
    a.free(a.allocate(N).second);
    a.release_pool(P);
  }).join();
  EXPECT_EQ(a.get_pool_use_count(Q), 1);
  // P lost its owner while routed, so ending its routes made it freeable.
  // Nothing is freed at thread exit.
  EXPECT_EQ(a.get_pool_use_count(P), 0);
  EXPECT_EQ(a.host_frees, 0);
  a.empty_cache();
  EXPECT_EQ(a.host_frees, 1);
  EXPECT_FALSE(a.is_host_mem_pool(P));
  a.release_pool(Q);
  EXPECT_FALSE(a.is_host_mem_pool(Q));
}

// Pools are created, entered, used and destroyed (sometimes while routed)
// while other threads free their blocks, some with events, and a maintenance
// thread walks the pools.
TEST(HostMemPoolTest, concurrent_lifetime_stress) {
  PoolMockAllocator a;
  // Blocks above 64 KiB are freed instead of cached.
  a.max_cached_size = 64 << 10;
  constexpr int kLoaders = 4;
  constexpr int kRounds = 300;
  const c10::MempoolId_t shared{0, 1};
  a.create_pool(shared);
  std::atomic<uint64_t> next_id{2};
  std::atomic<int> misrouted{0};
  std::atomic<bool> stop{false};
  std::mutex handoff_mutex;
  std::vector<std::pair<void*, void*>> handoff;

  auto free_or_hand_off = [&](std::mt19937& rng, std::pair<void*, void*> alloc) {
    if (rng() % 3 == 0) {
      a.record_event(alloc.first, alloc.second, kStream);
    }
    if (rng() % 2 == 0) {
      std::lock_guard<std::mutex> g(handoff_mutex);
      handoff.push_back(alloc);
    } else {
      a.free(alloc.second);
    }
  };
  auto alloc_in = [&](std::mt19937& rng, c10::MempoolId_t expected) {
    auto alloc = a.allocate(size_t(256) << (rng() % 12));
    misrouted += owner(alloc) != expected;
    free_or_hand_off(rng, alloc);
  };

  std::vector<std::thread> loaders;
  for (int t = 0; t < kLoaders; ++t) {
    loaders.emplace_back([&, t] {
      std::mt19937 rng(t);
      for (int r = 0; r < kRounds; ++r) {
        const c10::MempoolId_t id{0, next_id++};
        a.create_pool(id);
        bool nested = rng() % 2;
        if (nested) {
          a.begin_allocate_current_thread_to_pool(shared);
        }
        a.begin_allocate_current_thread_to_pool(id);
        bool release_while_routed = rng() % 2;
        if (release_while_routed) {
          a.release_pool(id);
        }
        for (int i = 0, n = 1 + rng() % 6; i < n; ++i) {
          alloc_in(rng, id);
        }
        a.end_allocate_current_thread_to_pool(id);
        if (!release_while_routed) {
          a.release_pool(id);
        }
        if (nested) {
          alloc_in(rng, shared);
          a.end_allocate_current_thread_to_pool(shared);
        }
        alloc_in(rng, kDefaultPool);
      }
    });
  }
  std::thread freer([&] {
    while (true) {
      // Once stop is set, the loaders have handed off everything.
      bool done = stop;
      std::vector<std::pair<void*, void*>> batch;
      {
        std::lock_guard<std::mutex> g(handoff_mutex);
        batch.swap(handoff);
      }
      for (auto& alloc : batch) {
        a.free(alloc.second);
      }
      if (done && batch.empty()) {
        return;
      }
    }
  });
  std::thread maintenance([&] {
    while (!stop) {
      a.empty_cache();
      a.getStats();
      a.getSegments();
      a.get_pool_use_count(shared);
    }
  });

  for (auto& thread : loaders) {
    thread.join();
  }
  stop = true;
  freer.join();
  maintenance.join();
  EXPECT_EQ(misrouted, 0);
  a.release_pool(shared);
  a.empty_cache();
  EXPECT_EQ(a.host_allocs, a.host_frees);
  EXPECT_TRUE(a.getSegments().empty());
  auto stats = a.getStats();
  EXPECT_EQ(stats.allocations.current, 0);
  EXPECT_EQ(stats.active_requests.current, 0);
}

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  at::manual_seed(42);
  return RUN_ALL_TESTS();
}
