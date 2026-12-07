#include <c10/core/AllocatorConfig.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace alloc = c10::cuda::CUDACachingAllocator;
using alloc::ReclaimCandidate;
using alloc::ReclaimContext;

constexpr size_t kAggregate =
    static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);

struct Usage {
  size_t reserved;
  size_t allocated;

  bool operator==(const Usage& other) const {
    return reserved == other.reserved && allocated == other.allocated;
  }
};

std::ostream& operator<<(std::ostream& os, const Usage& u) {
  return os << "{reserved=" << u.reserved << ", allocated=" << u.allocated
            << "}";
}

struct HookCall {
  ReclaimContext context;
  std::vector<ReclaimCandidate> candidates;
};

size_t bytesNeeded(const ReclaimContext& ctx) {
  const size_t total = ctx.total_reserved + ctx.alloc_size;
  if (ctx.allowed_memory_maximum.has_value() &&
      total > ctx.allowed_memory_maximum.value()) {
    return total - ctx.allowed_memory_maximum.value();
  }
  return ctx.alloc_size;
}

std::vector<size_t> largestFirst(
    const ReclaimContext& ctx,
    c10::ArrayRef<ReclaimCandidate> candidates) {
  std::vector<ReclaimCandidate> sorted(candidates.begin(), candidates.end());
  std::sort(
      sorted.begin(),
      sorted.end(),
      [](const ReclaimCandidate& a, const ReclaimCandidate& b) {
        return a.reclaimable_bytes > b.reclaimable_bytes;
      });
  const size_t needed = bytesNeeded(ctx);
  std::vector<size_t> chosen;
  size_t freed = 0;
  for (const auto& c : sorted) {
    if (freed >= needed) {
      break;
    }
    chosen.push_back(c.id);
    freed += c.reclaimable_bytes;
  }
  return chosen;
}

std::optional<size_t> idOfReclaimable(
    c10::ArrayRef<ReclaimCandidate> candidates,
    size_t reclaimable_bytes) {
  for (const auto& c : candidates) {
    if (c.reclaimable_bytes == reclaimable_bytes) {
      return c.id;
    }
  }
  return std::nullopt;
}

class AllocFailReclaimHookTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (c10::cuda::device_count() == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    c10::cuda::set_device(0);
    alloc::init(c10::cuda::device_count());
    c10::CachingAllocator::setAllocatorSettings("expandable_segments:True");
    if (!alloc::CUDAAllocatorConfig::expandable_segments()) {
      GTEST_SKIP() << "expandable segments are not supported on this device";
    }
    page_ = c10::CachingAllocator::AcceleratorAllocatorConfig::
        large_segment_size();
    alloc::emptyCache();
    ASSERT_EQ(usage(), (Usage{0, 0}));
  }

  void TearDown() override {
    alloc::setAllocFailReclaimHook(nullptr);
    for (void* p : live_) {
      alloc::raw_delete(p);
    }
    live_.clear();
    alloc::setMemoryFraction(1.0, 0);
    alloc::emptyCache();
    c10::CachingAllocator::setAllocatorSettings("expandable_segments:False");
  }

  void* allocate(size_t pages) {
    void* p = alloc::raw_alloc(pages * page_);
    live_.push_back(p);
    return p;
  }

  void* allocateOn(size_t pages, cudaStream_t stream) {
    void* p = alloc::raw_alloc_with_stream(pages * page_, stream);
    live_.push_back(p);
    return p;
  }

  void release(void* p) {
    live_.erase(std::find(live_.begin(), live_.end(), p));
    alloc::raw_delete(p);
  }

  static Usage usage() {
    const auto stats = alloc::getDeviceStats(0);
    return Usage{
        static_cast<size_t>(stats.reserved_bytes[kAggregate].current),
        static_cast<size_t>(stats.allocated_bytes[kAggregate].current)};
  }

  static int64_t retries() {
    return alloc::getDeviceStats(0).num_alloc_retries;
  }

  void capAtPages(size_t pages) {
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    alloc::setMemoryFraction(
        static_cast<double>(pages * page_) /
            static_cast<double>(prop.totalGlobalMem),
        0);
  }

  void installRecordingHook(
      std::function<std::vector<size_t>(
          const ReclaimContext&,
          c10::ArrayRef<ReclaimCandidate>)> policy) {
    alloc::setAllocFailReclaimHook(
        [this, policy = std::move(policy)](
            const ReclaimContext& ctx,
            c10::ArrayRef<ReclaimCandidate> candidates) {
          calls_.push_back(HookCall{
              ctx,
              std::vector<ReclaimCandidate>(
                  candidates.begin(), candidates.end())});
          return policy(ctx, candidates);
        });
  }

  void buildTwoFreeBlocks() {
    void* large_free = allocate(6);
    allocate(1);
    void* small_free = allocate(1);
    allocate(1);
    release(large_free);
    release(small_free);
    ASSERT_EQ(usage(), (Usage{9 * page_, 2 * page_}));
    capAtPages(12);
  }

  struct MissResult {
    int64_t retries;
    Usage usage;
  };

  MissResult requestPages(size_t pages) {
    const int64_t before = retries();
    allocate(pages);
    return MissResult{retries() - before, usage()};
  }

  size_t page_{0};
  std::vector<void*> live_;
  std::vector<HookCall> calls_;
};

TEST_F(AllocFailReclaimHookTest, NoHookUsesFullRelease) {
  buildTwoFreeBlocks();

  const auto result = requestPages(7);

  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{9 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, HookSeesContextAndCandidates) {
  buildTwoFreeBlocks();
  installRecordingHook(largestFirst);

  requestPages(7);

  ASSERT_EQ(calls_.size(), 1);
  const auto& call = calls_.front();
  EXPECT_EQ(call.context.device, 0);
  EXPECT_EQ(call.context.alloc_size, 7 * page_);
  EXPECT_EQ(call.context.total_reserved, 9 * page_);
  ASSERT_TRUE(call.context.allowed_memory_maximum.has_value());
  EXPECT_NEAR(
      static_cast<double>(call.context.allowed_memory_maximum.value()),
      static_cast<double>(12 * page_),
      1.0);
  ASSERT_EQ(call.candidates.size(), 2);
  std::vector<size_t> reclaimable;
  for (const auto& c : call.candidates) {
    EXPECT_TRUE(c.is_expandable);
    EXPECT_FALSE(c.is_small_pool);
    EXPECT_FALSE(c.is_whole_segment);
    EXPECT_EQ(c.size, c.reclaimable_bytes);
    reclaimable.push_back(c.reclaimable_bytes);
  }
  std::sort(reclaimable.begin(), reclaimable.end());
  EXPECT_EQ(reclaimable, (std::vector<size_t>{page_, 6 * page_}));
}

TEST_F(AllocFailReclaimHookTest, LargestFirstReleasesOnlyChosenBlock) {
  buildTwoFreeBlocks();
  installRecordingHook(largestFirst);

  const auto result = requestPages(7);

  EXPECT_EQ(calls_.size(), 1);
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{10 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, EmptyChoiceFallsBackToFullRelease) {
  buildTwoFreeBlocks();
  installRecordingHook(
      [](const ReclaimContext&, c10::ArrayRef<ReclaimCandidate>) {
        return std::vector<size_t>{};
      });

  const auto result = requestPages(7);

  EXPECT_EQ(calls_.size(), 1);
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{9 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, TooLittleFallsBackAndCountsOneRetry) {
  buildTwoFreeBlocks();
  const size_t small_free = page_;
  installRecordingHook(
      [small_free](
          const ReclaimContext&, c10::ArrayRef<ReclaimCandidate> candidates) {
        return std::vector<size_t>{
            idOfReclaimable(candidates, small_free).value()};
      });

  const auto result = requestPages(7);

  EXPECT_EQ(calls_.size(), 1);
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{9 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, InvalidAndDuplicateIdsAreIgnored) {
  buildTwoFreeBlocks();
  const size_t large_free = 6 * page_;
  installRecordingHook(
      [large_free](
          const ReclaimContext&, c10::ArrayRef<ReclaimCandidate> candidates) {
        const size_t id = idOfReclaimable(candidates, large_free).value();
        return std::vector<size_t>{candidates.size() + 7, id, id};
      });

  const auto result = requestPages(7);

  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{10 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, ThrowingHookFallsBackToFullRelease) {
  buildTwoFreeBlocks();
  installRecordingHook(
      [](const ReclaimContext&,
         c10::ArrayRef<ReclaimCandidate>) -> std::vector<size_t> {
        throw std::runtime_error("policy failure");
      });

  const auto result = requestPages(7);

  EXPECT_EQ(calls_.size(), 1);
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{9 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, ReleasesWholeSegmentOfOtherStream) {
  const auto side = c10::cuda::getStreamFromPool(false, 0);
  void* side_free = allocateOn(2, side.stream());
  release(side_free);
  allocate(1);
  capAtPages(4);
  auto side_segments = [&]() {
    const auto sizes = alloc::getExpandableSegmentSizes(0);
    return std::count_if(
        sizes.begin(), sizes.end(), [&](const alloc::StreamSegmentSize& s) {
          return s.stream == side.stream();
        });
  };
  ASSERT_EQ(side_segments(), 1);
  installRecordingHook(
      [side = side.stream()](
          const ReclaimContext&, c10::ArrayRef<ReclaimCandidate> candidates) {
        std::vector<size_t> chosen;
        for (const auto& c : candidates) {
          if (c.stream == side) {
            chosen.push_back(c.id);
          }
        }
        return chosen;
      });

  const auto result = requestPages(2);

  ASSERT_EQ(calls_.size(), 1);
  ASSERT_EQ(calls_.front().candidates.size(), 1);
  EXPECT_TRUE(calls_.front().candidates.front().is_whole_segment);
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{3 * page_, 3 * page_}));
  EXPECT_EQ(side_segments(), 0);
}

TEST_F(AllocFailReclaimHookTest, ReleasesNonExpandableBlocks) {
  c10::CachingAllocator::setAllocatorSettings("expandable_segments:False");
  buildTwoFreeBlocks();
  installRecordingHook(largestFirst);

  const auto result = requestPages(7);

  ASSERT_EQ(calls_.size(), 1);
  ASSERT_EQ(calls_.front().candidates.size(), 2);
  for (const auto& c : calls_.front().candidates) {
    EXPECT_FALSE(c.is_expandable);
    EXPECT_TRUE(c.is_whole_segment);
  }
  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.usage, (Usage{10 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, GraphCaptureSkipsHook) {
  void* large_free = allocate(6);
  allocate(1);
  release(large_free);
  const Usage before = usage();
  ASSERT_EQ(before, (Usage{7 * page_, page_}));
  capAtPages(12);
  installRecordingHook(largestFirst);

  const c10::MempoolId_t pool{0, 424242};
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  bool oom = false;
  bool other_error = false;
  void* unexpected = nullptr;
  cudaError_t end_status = cudaSuccess;
  {
    c10::cuda::CUDAStreamGuard guard(stream);
    alloc::beginAllocateToPool(
        0, pool, [s = stream.stream()](cudaStream_t x) { return x == s; });
    C10_CUDA_CHECK(
        cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeRelaxed));
    alloc::markCaptureBegin(0);
    try {
      unexpected = alloc::raw_alloc(7 * page_);
    } catch (const c10::OutOfMemoryError&) {
      oom = true;
    } catch (...) {
      other_error = true;
    }
    cudaGraph_t graph = nullptr;
    end_status = cudaStreamEndCapture(stream.stream(), &graph);
    alloc::markCaptureEnd(0);
    if (graph != nullptr) {
      C10_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    if (unexpected != nullptr) {
      alloc::raw_delete(unexpected);
    }
    alloc::endAllocateToPool(0, pool);
    alloc::releasePool(0, pool);
  }

  EXPECT_EQ(end_status, cudaSuccess);
  EXPECT_TRUE(oom);
  EXPECT_FALSE(other_error);
  EXPECT_TRUE(calls_.empty());
  EXPECT_EQ(usage(), before);
}

} // namespace
