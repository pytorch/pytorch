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
#include <atomic>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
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
    alloc::setPreAllocReclaimHook(nullptr);
    for (void* p : live_) {
      alloc::raw_delete(p);
    }
    live_.clear();
    alloc::setMemoryFraction(1.0, 0);
    alloc::emptyCache();
    c10::CachingAllocator::setAllocatorSettings("");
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

TEST_F(AllocFailReclaimHookTest, PreAllocHookLazyBailoutSkipsCandidateScan) {
  void* b1 = allocate(3);
  allocate(1);
  release(b1);

  int calls = 0;
  size_t seen_total_alloc = 0;
  size_t seen_peak_alloc = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext& ctx,
          const alloc::ReclaimCandidateGetter& /*get_candidates*/)
          -> std::vector<size_t> {
        ++calls;
        EXPECT_NE(ctx.stats, nullptr);
        if (ctx.stats != nullptr) {
          seen_total_alloc = static_cast<size_t>(
              ctx.stats->allocated_bytes[kAggregate].current);
          seen_peak_alloc =
              static_cast<size_t>(ctx.stats->allocated_bytes[kAggregate].peak);
        }
        return {};
      });

  const int64_t retries_before = retries();
  allocate(4);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(seen_total_alloc, page_);
  EXPECT_GE(seen_peak_alloc, 4 * page_);
  EXPECT_EQ(retries() - retries_before, 0);
  EXPECT_EQ(usage(), (Usage{8 * page_, 5 * page_}));
}

TEST_F(AllocFailReclaimHookTest, PreAllocHookCapsReservedWithoutRetries) {
  void* b1 = allocate(6);
  allocate(1);
  void* b2 = allocate(1);
  allocate(1);
  release(b1);
  release(b2);
  ASSERT_EQ(usage(), (Usage{9 * page_, 2 * page_}));

  int hook_calls = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext& ctx,
          const alloc::ReclaimCandidateGetter& get_candidates)
          -> std::vector<size_t> {
        ++hook_calls;
        EXPECT_NE(ctx.stats, nullptr);
        if (ctx.stats == nullptr) {
          return {};
        }
        const size_t total_alloc =
            static_cast<size_t>(ctx.stats->allocated_bytes[kAggregate].current);
        const size_t peak_alloc =
            static_cast<size_t>(ctx.stats->allocated_bytes[kAggregate].peak);
        const size_t hwm_limit =
            std::max(peak_alloc, total_alloc + ctx.alloc_size) + page_;
        if (ctx.total_reserved + ctx.alloc_size <= hwm_limit) {
          return std::vector<size_t>{};
        }
        const size_t deficit = ctx.total_reserved + ctx.alloc_size - hwm_limit;
        auto cands = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/true});
        std::vector<ReclaimCandidate> sorted(cands.begin(), cands.end());
        std::sort(
            sorted.begin(),
            sorted.end(),
            [](const ReclaimCandidate& a, const ReclaimCandidate& b) {
              return a.reclaimable_bytes > b.reclaimable_bytes;
            });
        std::vector<size_t> chosen;
        size_t freed = 0;
        for (const auto& c : sorted) {
          if (freed >= deficit) {
            break;
          }
          chosen.push_back(c.id);
          freed += c.reclaimable_bytes;
        }
        return chosen;
      });

  const int64_t retries_before = retries();
  allocate(7);
  EXPECT_EQ(hook_calls, 1);
  EXPECT_EQ(retries() - retries_before, 0);
  EXPECT_EQ(usage(), (Usage{10 * page_, 9 * page_}));
}

TEST_F(AllocFailReclaimHookTest, PreAllocHookGetterViewsStableAndFiltered) {
  void* large_free = allocate(3);
  allocate(1);
  void* small_free = alloc::raw_alloc(512ULL * 1024);
  release(large_free);
  alloc::raw_delete(small_free);

  size_t count_non_exp = 99;
  size_t count_large_only = 0;
  size_t count_with_small = 0;
  bool pointer_stable = false;
  bool any_small_in_large_only = false;
  bool any_small_in_all = false;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext&,
          const alloc::ReclaimCandidateGetter& get_candidates) {
        auto non_exp = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/false});
        count_non_exp = non_exp.size();
        auto large_only = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/true});
        count_large_only = large_only.size();
        const ReclaimCandidate* large_data = large_only.data();
        const size_t first_id = large_only.empty() ? 0 : large_only[0].id;
        for (const auto& c : large_only) {
          if (c.is_small_pool) {
            any_small_in_large_only = true;
          }
        }
        auto all = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/true, /*include_expandable=*/true});
        count_with_small = all.size();
        // Earlier ArrayRef must not dangle after widening to include small pool.
        pointer_stable = (all.data() == large_data) &&
            (large_only.empty() || large_only[0].id == first_id);
        for (const auto& c : all) {
          if (c.is_small_pool) {
            any_small_in_all = true;
          }
        }
        auto large_again = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/true});
        EXPECT_EQ(large_again.size(), count_large_only);
        return std::vector<size_t>{};
      });

  allocate(4);
  EXPECT_EQ(count_non_exp, 0u);
  EXPECT_GT(count_large_only, 0u);
  EXPECT_FALSE(any_small_in_large_only);
  EXPECT_GT(count_with_small, count_large_only);
  EXPECT_TRUE(any_small_in_all);
  EXPECT_TRUE(pointer_stable);
}

TEST_F(
    AllocFailReclaimHookTest,
    ReentrancyRejectedForAllEntryPointsAndFlagResetsAfterThrow) {
  auto assert_reentrancy_rejected = [&](void* live_ptr) {
    auto expect_reject = [](auto&& fn) {
      bool threw = false;
      try {
        fn();
      } catch (const c10::Error& e) {
        threw = std::string(e.what()).find(
                    "Reclaim hook must not re-enter the caching allocator") !=
            std::string::npos;
      }
      EXPECT_TRUE(threw);
    };
    expect_reject([&]() { (void)alloc::raw_alloc(page_); });
    expect_reject([&]() { alloc::raw_delete(live_ptr); });
    expect_reject([&]() { alloc::emptyCache(); });
    expect_reject([&]() { alloc::setPreAllocReclaimHook(nullptr); });
    expect_reject([&]() { alloc::setAllocFailReclaimHook(nullptr); });
  };

  // 1. Pre-alloc hook: all entry points rejected, then throw resets depth flag.
  void* b1 = allocate(3);
  void* live_ptr = allocate(1);
  release(b1);

  int pre_calls = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext&, const alloc::ReclaimCandidateGetter&)
          -> std::vector<size_t> {
        ++pre_calls;
        assert_reentrancy_rejected(live_ptr);
        throw std::runtime_error("pre-alloc boom");
      });
  void* p_pre = allocate(4);
  EXPECT_EQ(pre_calls, 1);

  // After throwing pre-alloc hook, normal alloc, free, and setters all succeed.
  alloc::setPreAllocReclaimHook(nullptr);
  alloc::setAllocFailReclaimHook(nullptr);
  void* after_pre = alloc::raw_alloc(page_);
  ASSERT_NE(after_pre, nullptr);
  alloc::raw_delete(after_pre);
  release(p_pre);
  release(live_ptr);

  // 2. Alloc-fail hook: all entry points rejected, then throw resets depth flag.
  alloc::emptyCache();
  void* f1 = allocate(6);
  void* live2 = allocate(1);
  release(f1);
  capAtPages(12);

  int fail_calls = 0;
  alloc::setAllocFailReclaimHook(
      [&](const ReclaimContext&, c10::ArrayRef<ReclaimCandidate>)
          -> std::vector<size_t> {
        ++fail_calls;
        assert_reentrancy_rejected(live2);
        throw std::runtime_error("alloc-fail boom");
      });
  allocate(7);
  EXPECT_EQ(fail_calls, 1);

  // After throwing alloc-fail hook, normal alloc, free, and setters all succeed.
  alloc::setAllocFailReclaimHook(nullptr);
  alloc::setPreAllocReclaimHook(nullptr);
  alloc::setMemoryFraction(1.0, 0);
  void* after_fail = alloc::raw_alloc(page_);
  ASSERT_NE(after_fail, nullptr);
  alloc::raw_delete(after_fail);
}

TEST_F(AllocFailReclaimHookTest, PreAllocHookInvalidDuplicateAndThrowingSafe) {
  void* first = allocate(4);
  allocate(1);
  release(first);

  alloc::setPreAllocReclaimHook(
      [](const ReclaimContext&, const alloc::ReclaimCandidateGetter&)
          -> std::vector<size_t> { throw std::runtime_error("boom"); });
  allocate(5);
  EXPECT_EQ(usage(), (Usage{10 * page_, 6 * page_}));

  void* second = allocate(4);
  allocate(1);
  release(second);
  alloc::setPreAllocReclaimHook(
      [](const ReclaimContext&,
         const alloc::ReclaimCandidateGetter& get_candidates) {
        auto cands = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/true});
        if (cands.empty()) {
          return std::vector<size_t>{};
        }
        return std::vector<size_t>{cands[0].id, cands[0].id, 999999};
      });
  const size_t before_res = usage().reserved;
  allocate(6);
  EXPECT_LT(usage().reserved, before_res + 6 * page_);
}

TEST_F(AllocFailReclaimHookTest, PreAllocHookSkippedDuringOtherStreamCapture) {
  void* free_blk = allocate(4);
  allocate(1);
  release(free_blk);

  int hook_calls = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext&,
          const alloc::ReclaimCandidateGetter& get_candidates) {
        ++hook_calls;
        auto cands = get_candidates(alloc::ReclaimCandidateOptions{
            /*include_small_pool=*/false, /*include_expandable=*/true});
        return cands.empty() ? std::vector<size_t>{}
                             : std::vector<size_t>{cands[0].id};
      });

  const c10::MempoolId_t pool{0, 424243};
  const auto cap_stream = c10::cuda::getStreamFromPool(false, 0);
  const auto other_stream = c10::cuda::getStreamFromPool(false, 0);
  alloc::beginAllocateToPool(
      0, pool, [s = cap_stream.stream()](cudaStream_t x) { return x == s; });
  C10_CUDA_CHECK(
      cudaStreamBeginCapture(cap_stream.stream(), cudaStreamCaptureModeRelaxed));
  alloc::markCaptureBegin(0);

  void* p = allocateOn(5, other_stream.stream());
  EXPECT_NE(p, nullptr);

  cudaGraph_t graph = nullptr;
  C10_CUDA_CHECK(cudaStreamEndCapture(cap_stream.stream(), &graph));
  alloc::markCaptureEnd(0);
  if (graph != nullptr) {
    C10_CUDA_CHECK(cudaGraphDestroy(graph));
  }
  alloc::endAllocateToPool(0, pool);
  alloc::releasePool(0, pool);

  EXPECT_EQ(hook_calls, 0);
}

TEST_F(AllocFailReclaimHookTest, BuiltInGcThresholdSelectsOldestSubset) {
  // Keep threshold high during setup so get_free_block ages blocks without
  // reclaiming them prematurely, then lower threshold to test subset eviction.
  c10::CachingAllocator::setAllocatorSettings(
      "expandable_segments:False,garbage_collection_threshold:0.99");
  alloc::emptyCache();
  capAtPages(20);

  void* old_blk = alloc::raw_alloc(2 * page_);
  live_.push_back(old_blk);
  void* mid_blk = alloc::raw_alloc(2 * page_);
  live_.push_back(mid_blk);
  void* new_blk = alloc::raw_alloc(2 * page_);
  live_.push_back(new_blk);
  void* anchor = alloc::raw_alloc(4 * page_);
  live_.push_back(anchor);
  ASSERT_EQ(usage(), (Usage{10 * page_, 10 * page_}));

  release(old_blk);
  // 3-page miss cannot reuse or split 2-page old_blk, advancing gc_count.
  void* p1 = alloc::raw_alloc(3 * page_);
  live_.push_back(p1);
  release(mid_blk);
  // Side-stream miss advances gc_count for both old_blk and mid_blk.
  const auto side = c10::cuda::getStreamFromPool(false, 0);
  void* p2 = allocateOn(1, side.stream());
  (void)p2;
  release(new_blk);
  ASSERT_EQ(usage(), (Usage{14 * page_, 8 * page_}));

  // Lower cap to 15p with threshold 0.8 (12p) -> target = 14p - 12p = 2p.
  // Ages at trigger are old=3, mid=2, new=1 (avg=2), so pass 1 frees old + mid
  // (4p >= 2p) while keeping new_blk (2p) cached.
  capAtPages(15);
  c10::CachingAllocator::setAllocatorSettings(
      "expandable_segments:False,garbage_collection_threshold:0.8");
  const int64_t retries_before = retries();
  void* trig = alloc::raw_alloc(3 * page_);
  live_.push_back(trig);
  EXPECT_EQ(retries() - retries_before, 0);
  // 14p - 4p (old + mid freed) + 3p (trig) = 13p reserved, 11p allocated.
  EXPECT_EQ(usage(), (Usage{13 * page_, 11 * page_}));
}

TEST_F(AllocFailReclaimHookTest, PreAllocHookOverridesAndRestoresBuiltInGc) {
  c10::CachingAllocator::setAllocatorSettings(
      "expandable_segments:False,garbage_collection_threshold:0.5");
  alloc::emptyCache();
  capAtPages(12);

  void* old_blk = alloc::raw_alloc(4 * page_);
  live_.push_back(old_blk);
  void* keep_blk = alloc::raw_alloc(3 * page_);
  live_.push_back(keep_blk);
  release(old_blk);
  ASSERT_EQ(usage().reserved, 7 * page_);

  // A no-op user hook overrides built-in GC, so old_blk is NOT reclaimed.
  int hook_calls = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext&, const alloc::ReclaimCandidateGetter&) {
        ++hook_calls;
        return std::vector<size_t>{};
      });

  void* next = alloc::raw_alloc(5 * page_);
  live_.push_back(next);
  EXPECT_EQ(hook_calls, 1);
  EXPECT_EQ(usage().reserved, 12 * page_);

  // Clearing the user hook restores built-in GC on the next miss.
  alloc::setPreAllocReclaimHook(nullptr);
  capAtPages(16); // threshold = 8p, reserved = 12p -> target = 4p -> frees old_blk
  void* after_clear = alloc::raw_alloc(5 * page_);
  live_.push_back(after_clear);
  EXPECT_EQ(usage(), (Usage{13 * page_, 13 * page_}));
}

TEST_F(
    AllocFailReclaimHookTest,
    BuiltInGcUnderExpandableSegmentsSkipsExpandableAndSmallBlocks) {
  // Populate cached large non-expandable (2p) + small non-expandable blocks.
  c10::CachingAllocator::setAllocatorSettings("expandable_segments:False");
  alloc::emptyCache();
  void* non_exp_free = alloc::raw_alloc(2 * page_);
  live_.push_back(non_exp_free);
  void* non_exp_keep = alloc::raw_alloc(2 * page_);
  live_.push_back(non_exp_keep);
  void* small_non_exp = alloc::raw_alloc(512ULL * 1024);
  release(non_exp_free);
  alloc::raw_delete(small_non_exp);
  const size_t small_non_exp_res = usage().reserved - 4 * page_;
  ASSERT_GT(small_non_exp_res, 0u);

  // Switch to expandable_segments:True with garbage_collection_threshold:0.5.
  // Use 3p (> 2p) so the expandable allocations do not reuse non_exp_free.
  c10::CachingAllocator::setAllocatorSettings(
      "expandable_segments:True,garbage_collection_threshold:0.5");
  void* exp_free = allocate(3);
  allocate(3);
  const auto side = c10::cuda::getStreamFromPool(false, 0);
  void* small_exp = alloc::raw_alloc_with_stream(512ULL * 1024, side.stream());
  release(exp_free);
  alloc::raw_delete(small_exp);

  const size_t reserved_before = usage().reserved;
  ASSERT_GT(reserved_before, 10 * page_);
  // Cap at 14 pages (threshold = 7p < reserved_before); a 4p miss cannot fit
  // in 2p non_exp_free or 3p exp_free, so built-in GC runs.
  capAtPages(14);
  const int64_t retries_before = retries();
  allocate(4);
  EXPECT_EQ(retries() - retries_before, 0);
  // Only the 2-page large non-expandable block is released; the 3-page
  // expandable block and all small-pool blocks remain reserved.
  EXPECT_EQ(usage().reserved, reserved_before - 2 * page_ + 4 * page_);

  // With only expandable + small blocks remaining cached above threshold
  // (cap 20p -> threshold 10p < 12p+), a miss releases 0 bytes.
  const size_t reserved_exp_only = usage().reserved;
  capAtPages(20);
  allocate(4);
  EXPECT_EQ(usage().reserved, reserved_exp_only + 4 * page_);
}

class CountingCustomCUDAAllocator final : public alloc::CUDAAllocator {
 public:
  std::atomic<int> alloc_count{0};
  std::atomic<int> free_count{0};
  std::atomic<int> lock_free_checks{0};

  c10::DataPtr allocate(size_t n) override {
    void* p = raw_alloc(n);
    return {p, p, [](void*) {}, c10::Device(c10::kCUDA, 0)};
  }
  void copy_data(void* dest, const void* src, std::size_t count)
      const override {
    C10_CUDA_CHECK(cudaMemcpy(dest, src, count, cudaMemcpyDeviceToDevice));
  }
  void* raw_alloc(size_t nbytes) override {
    void* ptr = nullptr;
    C10_CUDA_CHECK(cudaMalloc(&ptr, nbytes));
    alloc_count.fetch_add(1, std::memory_order_relaxed);
    return ptr;
  }
  void* raw_alloc_with_stream(size_t nbytes, cudaStream_t) override {
    return raw_alloc(nbytes);
  }
  void raw_delete(void* ptr) override {
    // Calling getDeviceStats verifies raw_delete runs outside the device
    // allocator mutex (deferred custom free drained after unlock).
    (void)alloc::getDeviceStats(0);
    lock_free_checks.fetch_add(1, std::memory_order_relaxed);
    C10_CUDA_CHECK(cudaFree(ptr));
    free_count.fetch_add(1, std::memory_order_relaxed);
  }
  void init(int) override {}
  bool initialized() override {
    return true;
  }
  double getMemoryFraction(c10::DeviceIndex) override {
    return 1.0;
  }
  void setMemoryFraction(double, c10::DeviceIndex) override {}
  std::vector<alloc::StreamSegmentSize> getExpandableSegmentSizes(
      c10::DeviceIndex) override {
    return {};
  }
  void enable(bool) override {}
  bool isEnabled() const override {
    return true;
  }
  void emptyCache(c10::MempoolId_t) override {}
  void cacheInfo(c10::DeviceIndex, size_t*) override {}
  void* getBaseAllocation(void* ptr, size_t*) override {
    return ptr;
  }
  void recordStream(const c10::DataPtr&, c10::cuda::CUDAStream) override {}
  alloc::DeviceStats getDeviceStats(c10::DeviceIndex) override {
    return {};
  }
  void resetAccumulatedStats(c10::DeviceIndex) override {}
  void resetPeakStats(c10::DeviceIndex) override {}
  alloc::SnapshotInfo snapshot(c10::MempoolId_t, bool) override {
    return {};
  }
  void beginAllocateToPool(
      c10::DeviceIndex,
      c10::MempoolId_t,
      std::function<bool(cudaStream_t)>) override {}
  void endAllocateToPool(c10::DeviceIndex, c10::MempoolId_t) override {}
  void releasePool(c10::DeviceIndex, c10::MempoolId_t) override {}
  alloc::ShareableHandle shareIpcHandle(void*) override {
    return {};
  }
  std::shared_ptr<void> getIpcDevPtr(std::string) override {
    return nullptr;
  }
  void recordHistory(
      bool,
      alloc::CreateContextFn,
      size_t,
      alloc::RecordContext,
      bool,
      const std::vector<std::string>&) override {}
  void attachOutOfMemoryObserver(alloc::OutOfMemoryObserver) override {}
  void attachOomRejectionObserver(alloc::OomRejectionObserver) override {}
  void attachAllocatorTraceTracker(alloc::AllocatorTraceTracker) override {}
  void enablePeerAccess(c10::DeviceIndex, c10::DeviceIndex) override {}
  cudaError_t memcpyAsync(
      void* dst,
      int,
      const void* src,
      int,
      size_t count,
      cudaStream_t stream,
      bool) override {
    return cudaMemcpyAsync(
        dst, src, count, cudaMemcpyDeviceToDevice, stream);
  }
  std::shared_ptr<alloc::AllocatorState> getCheckpointState(
      c10::DeviceIndex,
      c10::MempoolId_t) override {
    return nullptr;
  }
  alloc::CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex,
      std::shared_ptr<alloc::AllocatorState>) override {
    return {};
  }
  std::string name() override {
    return "counting_custom";
  }
};

TEST_F(
    AllocFailReclaimHookTest,
    CustomAllocatorMemPoolDeferredFreesDrainCleanlyWithPreAllocHook) {
  auto custom = std::make_shared<CountingCustomCUDAAllocator>();
  const auto stream = c10::cuda::getStreamFromPool(false, 0);

  // Side A: pre-alloc hook selects default-pool block during a custom-mempool
  // miss; custom-pool frees drain exactly once when the pool is released.
  {
    void* def_free = allocate(3);
    allocate(1);
    release(def_free);

    const c10::MempoolId_t pool_a{0, 515101};
    alloc::createOrIncrefPool(0, pool_a, custom);
    alloc::beginAllocateToPool(
        0, pool_a, [s = stream.stream()](cudaStream_t x) { return x == s; });

    void* c1 = alloc::raw_alloc_with_stream(2 * page_, stream.stream());
    alloc::raw_delete(c1);
    ASSERT_EQ(custom->alloc_count.load(), 1);
    ASSERT_EQ(custom->free_count.load(), 0);

    int pre_calls = 0;
    alloc::setPreAllocReclaimHook(
        [&](const ReclaimContext&,
            const alloc::ReclaimCandidateGetter& get_candidates) {
          ++pre_calls;
          std::vector<size_t> ids;
          for (const auto& c : get_candidates(alloc::ReclaimCandidateOptions{
                   /*include_small_pool=*/false,
                   /*include_expandable=*/true})) {
            ids.push_back(c.id);
          }
          return ids;
        });

    // Miss inside custom pool invokes pre-alloc hook (reclaiming default-pool
    // def_free) and allocates from custom allocator.
    void* c2 = alloc::raw_alloc_with_stream(3 * page_, stream.stream());
    EXPECT_EQ(pre_calls, 1);
    EXPECT_EQ(custom->alloc_count.load(), 2);
    alloc::raw_delete(c2);
    alloc::endAllocateToPool(0, pool_a);
    // Match both createOrIncrefPool and beginAllocateToPool refs.
    alloc::releasePool(0, pool_a);
    alloc::releasePool(0, pool_a);
    alloc::emptyCache();
    // Both custom blocks freed exactly once, outside allocator lock.
    EXPECT_EQ(custom->free_count.load(), 2);
    EXPECT_EQ(custom->lock_free_checks.load(), 2);
  }

  // Side B: pre-alloc hook selects nothing; deferred frees are neither leaked
  // nor stuck and drain cleanly when the pool is released.
  {
    const c10::MempoolId_t pool_b{0, 515102};
    alloc::createOrIncrefPool(0, pool_b, custom);
    alloc::beginAllocateToPool(
        0, pool_b, [s = stream.stream()](cudaStream_t x) { return x == s; });

    int noop_calls = 0;
    alloc::setPreAllocReclaimHook(
        [&](const ReclaimContext&, const alloc::ReclaimCandidateGetter&) {
          ++noop_calls;
          return std::vector<size_t>{};
        });

    void* c3 = alloc::raw_alloc_with_stream(2 * page_, stream.stream());
    EXPECT_EQ(noop_calls, 1);
    EXPECT_EQ(custom->alloc_count.load(), 3);
    alloc::raw_delete(c3);
    alloc::endAllocateToPool(0, pool_b);
    alloc::releasePool(0, pool_b);
    alloc::releasePool(0, pool_b);
    alloc::emptyCache();
    EXPECT_EQ(custom->free_count.load(), 3);
    EXPECT_EQ(custom->lock_free_checks.load(), 3);
  }
}

TEST_F(AllocFailReclaimHookTest, ConcurrentHookSwappingUnderAllocationLoad) {
  std::atomic<bool> stop{false};
  std::atomic<int> workers_ready{0};
  std::atomic<int> alloc_ops{0};
  std::atomic<int> dtor_probes{0};

  struct DestructorProbe {
    explicit DestructorProbe(std::atomic<int>* c) : counter(c) {}
    std::atomic<int>* counter;
    ~DestructorProbe() {
      // Accessing allocator stats in the hook destructor proves destruction
      // occurs outside allocator locks (no deadlock).
      (void)alloc::getDeviceStats(0);
      counter->fetch_add(1, std::memory_order_relaxed);
    }
  };

  auto worker = [&](int tid) {
    c10::cuda::set_device(0);
    const auto stream = c10::cuda::getStreamFromPool(false, 0);
    workers_ready.fetch_add(1, std::memory_order_release);
    while (!stop.load(std::memory_order_relaxed)) {
      const size_t pages = 1 + ((alloc_ops.load() + tid) % 3);
      void* p = alloc::raw_alloc_with_stream(pages * page_, stream.stream());
      alloc::raw_delete(p);
      alloc_ops.fetch_add(1, std::memory_order_relaxed);
    }
  };

  std::thread t1(worker, 0);
  std::thread t2(worker, 1);
  while (workers_ready.load(std::memory_order_acquire) < 2) {
    std::this_thread::yield();
  }

  int swaps = 0;
  while (swaps < 400 || alloc_ops.load(std::memory_order_relaxed) < 200) {
    auto probe = std::make_shared<DestructorProbe>(&dtor_probes);
    alloc::setPreAllocReclaimHook(
        [probe](
            const ReclaimContext&,
            const alloc::ReclaimCandidateGetter& get_candidates) {
          auto cands = get_candidates(alloc::ReclaimCandidateOptions{
              /*include_small_pool=*/false, /*include_expandable=*/true});
          return cands.empty() ? std::vector<size_t>{}
                               : std::vector<size_t>{cands[0].id};
        });
    alloc::setAllocFailReclaimHook(
        [probe](const ReclaimContext&, c10::ArrayRef<ReclaimCandidate>) {
          return std::vector<size_t>{};
        });
    alloc::setPreAllocReclaimHook(nullptr);
    alloc::setAllocFailReclaimHook(nullptr);
    ++swaps;
    if (swaps >= 4000) {
      break;
    }
  }

  stop.store(true, std::memory_order_relaxed);
  t1.join();
  t2.join();

  EXPECT_GE(alloc_ops.load(), 200);
  EXPECT_EQ(dtor_probes.load(), swaps);
}

TEST(PreInitPreAllocReclaimHookTest, HookSetBeforeInitIsUsed) {
  if (c10::cuda::device_count() == 0) {
    GTEST_SKIP() << "no CUDA device";
  }
  if (alloc::get()->initialized()) {
    GTEST_SKIP()
        << "allocator already initialized by an earlier test in this process; "
           "run with --gtest_filter=PreInitPreAllocReclaimHookTest.*";
  }
  int hook_calls = 0;
  alloc::setPreAllocReclaimHook(
      [&](const ReclaimContext&, const alloc::ReclaimCandidateGetter&) {
        ++hook_calls;
        return std::vector<size_t>{};
      });
  c10::cuda::set_device(0);
  alloc::init(c10::cuda::device_count());
  void* p = alloc::raw_alloc(20ULL * 1024 * 1024);
  alloc::raw_delete(p);
  alloc::setPreAllocReclaimHook(nullptr);
  alloc::emptyCache();
  EXPECT_GE(hook_calls, 1);
}

} // namespace
