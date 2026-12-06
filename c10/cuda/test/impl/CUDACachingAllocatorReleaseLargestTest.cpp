#include <c10/core/AllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>

#include <gtest/gtest.h>

#include <string>

namespace {

namespace alloc = c10::cuda::CUDACachingAllocator;

constexpr size_t kAggregate =
    static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kPage = 20 * kMiB;
constexpr size_t kSmallPage = 2 * kMiB;
constexpr size_t kCap = 120 * kPage;
constexpr size_t kLargeFree = 60 * kPage;
constexpr size_t kSmallFree = 10 * kPage;
constexpr size_t kKept = 10 * kPage;
constexpr size_t kRequest = 70 * kPage;

struct Usage {
  size_t reserved;
  size_t allocated;
};

struct CapMissResult {
  int64_t retries;
  Usage after_request;
  Usage after_cleanup;
};

bool initDeviceOrSkip() {
  if (c10::cuda::device_count() == 0) {
    return false;
  }
  c10::cuda::set_device(0);
  alloc::init(c10::cuda::device_count());
  return true;
}

size_t deviceTotalBytes() {
  cudaDeviceProp prop{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  return prop.totalGlobalMem;
}

Usage usage() {
  const auto stats = alloc::getDeviceStats(0);
  return Usage{
      static_cast<size_t>(stats.reserved_bytes[kAggregate].current),
      static_cast<size_t>(stats.allocated_bytes[kAggregate].current)};
}

int64_t retries() {
  return alloc::getDeviceStats(0).num_alloc_retries;
}

void startScenario(const std::string& conf, size_t cap) {
  c10::CachingAllocator::setAllocatorSettings(conf);
  alloc::emptyCache();
  alloc::setMemoryFraction(
      static_cast<double>(cap) / static_cast<double>(deviceTotalBytes()), 0);
}

Usage endScenario() {
  alloc::setMemoryFraction(1.0, 0);
  alloc::emptyCache();
  return usage();
}

CapMissResult runCapMiss(const std::string& conf) {
  startScenario(conf, kCap);

  void* large_free = alloc::raw_alloc(kLargeFree);
  void* kept_a = alloc::raw_alloc(kKept);
  void* small_free = alloc::raw_alloc(kSmallFree);
  void* kept_b = alloc::raw_alloc(kKept);
  alloc::raw_delete(large_free);
  alloc::raw_delete(small_free);

  const int64_t retries_before = retries();
  void* request = alloc::raw_alloc(kRequest);
  const int64_t retry_count = retries() - retries_before;
  const Usage after_request = usage();

  alloc::raw_delete(request);
  alloc::raw_delete(kept_a);
  alloc::raw_delete(kept_b);
  return CapMissResult{retry_count, after_request, endScenario()};
}

void expectEmpty(const Usage& u) {
  EXPECT_EQ(u.reserved, 0);
  EXPECT_EQ(u.allocated, 0);
}

} // namespace

TEST(ExpandableSegmentReleaseLargestTest, DefaultReleasesAllCachedBlocks) {
  if (!initDeviceOrSkip()) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto result = runCapMiss(
      "expandable_segments:True,expandable_segments_release_mb:0");

  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.after_request.allocated, 2 * kKept + kRequest);
  EXPECT_EQ(result.after_request.reserved, result.after_request.allocated);
  expectEmpty(result.after_cleanup);
}

TEST(ExpandableSegmentReleaseLargestTest, ReleasesOnlyLargestFreeBlock) {
  if (!initDeviceOrSkip()) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto result = runCapMiss(
      "expandable_segments:True,expandable_segments_release_mb:1");

  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.after_request.allocated, 2 * kKept + kRequest);
  EXPECT_EQ(
      result.after_request.reserved,
      result.after_request.allocated + kSmallFree);
  EXPECT_LE(result.after_request.reserved, kCap);
  expectEmpty(result.after_cleanup);
}

TEST(ExpandableSegmentReleaseLargestTest, ReleaseSizeAboveDeficitFreesMore) {
  if (!initDeviceOrSkip()) {
    GTEST_SKIP() << "no CUDA device";
  }
  const auto result = runCapMiss(
      "expandable_segments:True,expandable_segments_release_mb:1300");

  EXPECT_EQ(result.retries, 1);
  EXPECT_EQ(result.after_request.allocated, 2 * kKept + kRequest);
  EXPECT_EQ(result.after_request.reserved, result.after_request.allocated);
  expectEmpty(result.after_cleanup);
}

TEST(ExpandableSegmentReleaseLargestTest, ShortPartialFallsBackToFullRelease) {
  if (!initDeviceOrSkip()) {
    GTEST_SKIP() << "no CUDA device";
  }
  constexpr size_t kSmallAlloc = 512 * 1024;
  constexpr size_t kOnePage = kPage;
  constexpr size_t kFallbackKept = 10 * kPage;
  constexpr size_t kFallbackRequest = 20 * kPage;
  constexpr size_t kFallbackCap = kFallbackKept + kFallbackRequest + kMiB;
  startScenario(
      "expandable_segments:True,expandable_segments_release_mb:1",
      kFallbackCap);

  void* small = alloc::raw_alloc(kSmallAlloc);
  void* one_page = alloc::raw_alloc(kOnePage);
  void* kept = alloc::raw_alloc(kFallbackKept);
  alloc::raw_delete(small);
  alloc::raw_delete(one_page);
  const Usage before = usage();
  ASSERT_EQ(before.allocated, kFallbackKept);
  ASSERT_EQ(before.reserved, kSmallPage + kOnePage + kFallbackKept);

  const int64_t retries_before = retries();
  void* request = alloc::raw_alloc(kFallbackRequest);
  const Usage after = usage();

  EXPECT_NE(request, nullptr);
  EXPECT_EQ(retries() - retries_before, 1);
  EXPECT_EQ(after.allocated, kFallbackKept + kFallbackRequest);
  EXPECT_EQ(after.reserved, after.allocated);

  alloc::raw_delete(request);
  alloc::raw_delete(kept);
  expectEmpty(endScenario());
}

TEST(ExpandableSegmentReleaseLargestTest, GraphCaptureSkipsPartialRelease) {
  if (!initDeviceOrSkip()) {
    GTEST_SKIP() << "no CUDA device";
  }
  startScenario(
      "expandable_segments:True,expandable_segments_release_mb:1", kCap);

  void* large_free = alloc::raw_alloc(kLargeFree);
  void* kept = alloc::raw_alloc(kKept);
  alloc::raw_delete(large_free);
  const Usage before = usage();
  ASSERT_EQ(before.reserved, kLargeFree + kKept);

  const c10::MempoolId_t pool{0, 424242};
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  bool oom = false;
  {
    c10::cuda::CUDAStreamGuard guard(stream);
    alloc::beginAllocateToPool(
        0, pool, [s = stream.stream()](cudaStream_t x) { return x == s; });
    C10_CUDA_CHECK(
        cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeRelaxed));
    alloc::markCaptureBegin(0);
    try {
      alloc::raw_alloc(kRequest);
    } catch (const c10::OutOfMemoryError&) {
      oom = true;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t end_status = cudaStreamEndCapture(stream.stream(), &graph);
    alloc::markCaptureEnd(0);
    if (end_status == cudaSuccess && graph != nullptr) {
      C10_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    (void)cudaGetLastError();
    alloc::endAllocateToPool(0, pool);
    alloc::releasePool(0, pool);
  }

  EXPECT_TRUE(oom);
  EXPECT_EQ(usage().reserved, before.reserved);

  alloc::raw_delete(kept);
  expectEmpty(endScenario());
}
