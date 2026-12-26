#include <atomic>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <torch/nativert/executor/Executor.h>
#include <torch/nativert/graph/Graph.h>
#include <torch/torch.h>

namespace torch::nativert {
namespace {

class TestableExecutor : public Executor {
 public:
  using Executor::clearStaleExecutionFrames;
  using Executor::Executor;

  auto acquireFrame() {
    return getExecutorFrameFromPool();
  }
};

std::shared_ptr<Graph> makeSimpleMatmulGraph() {
  return stringToGraph(R"(
    graph(%x, %y):
      %out = torch.ops.aten.matmul.default(self=%x, other=%y)
      return(%out)
  )");
}

TestableExecutor makeTestExecutor(ExecutorConfig config) {
  auto graph = makeSimpleMatmulGraph();
  auto weights = std::make_shared<Weights>(graph.get());
  return TestableExecutor(std::move(config), std::move(graph), weights);
}

TEST(ExecutorTest, ClearStaleExecutionFramesPreservesMinFrames) {
  ExecutorConfig config;
  config.maxNumConcurrentThreads = 4;
  config.minNumExecutionFrames = 1;
  config.doExecutionFrameCleanup = false;

  auto executor = makeTestExecutor(config);

  // Populate the pool with 4 frames.
  {
    std::vector<decltype(executor.acquireFrame())> frames;
    frames.reserve(4);
    for (int i = 0; i < 4; ++i) {
      frames.push_back(executor.acquireFrame());
    }
    EXPECT_EQ(executor.getNumExecutionFrames(), 4);
  }

  // First cleanup moves all 4 active frames to inactive.
  executor.clearStaleExecutionFrames();
  EXPECT_EQ(executor.getNumExecutionFrames(), 4);

  // Use one frame so it moves back to active (1 active, 3 inactive).
  {
    auto f = executor.acquireFrame();
  }

  // Hold the 1 active frame in flight while running cleanup, as
  // returnExecutorFrameToPool runs cleanup before putting its frame back:
  // 1 inactive frame is kept for minNumExecutionFrames, 2 inactive frames are
  // freed, leaving 2 total frames (1 kept + 1 in flight).
  {
    auto held = executor.acquireFrame();
    executor.clearStaleExecutionFrames();
    EXPECT_EQ(executor.getNumExecutionFrames(), 2);
  }
  EXPECT_EQ(executor.getNumExecutionFrames(), 2);
}

TEST(ExecutorTest, ClearStaleExecutionFramesDoesNotLeakUnderConcurrentLoad) {
  constexpr int64_t kMaxThreads = 1024;
  constexpr int kNumWorkers = 8;
  constexpr int kCleanupIterations = 500;

  ExecutorConfig config;
  config.maxNumConcurrentThreads = kMaxThreads;
  config.minNumExecutionFrames = 0;
  config.doExecutionFrameCleanup = false;

  auto executor = makeTestExecutor(config);

  std::atomic<bool> stop{false};
  std::atomic<int> ready{0};
  std::vector<std::thread> workers;
  workers.reserve(kNumWorkers);

  for (int i = 0; i < kNumWorkers; ++i) {
    workers.emplace_back([&]() {
      ready.fetch_add(1, std::memory_order_release);
      while (!stop.load(std::memory_order_relaxed)) {
        auto frame = executor.acquireFrame();
      }
    });
  }

  while (ready.load(std::memory_order_acquire) < kNumWorkers) {
    std::this_thread::yield();
  }

  // Repeatedly trigger stale frame cleanup while workers are actively acquiring
  // and returning frames. Because kCleanupIterations < kMaxThreads -
  // kNumWorkers, even buggy code that leaks up to 1 frame per cleanup will
  // terminate instead of deadlocking, and the post-drain count catches leaks.
  for (int i = 0; i < kCleanupIterations; ++i) {
    executor.clearStaleExecutionFrames();
    std::this_thread::yield();
  }

  stop.store(true, std::memory_order_relaxed);
  for (auto& w : workers) {
    w.join();
  }

  // With minNumExecutionFrames == 0 and no in-flight executions, two cleanup
  // passes move all remaining active frames to inactive and then destroy them.
  // Any non-zero count indicates leaked frame slots in numExecutionFrames_.
  executor.clearStaleExecutionFrames();
  executor.clearStaleExecutionFrames();
  EXPECT_EQ(executor.getNumExecutionFrames(), 0);
}

TEST(ExecutorTest, ReturnFrameWithLargeCleanupIntervalDoesNotOverflow) {
  ExecutorConfig config;
  config.maxNumConcurrentThreads = 2;
  config.minNumExecutionFrames = 0;
  config.doExecutionFrameCleanup = true;
  config.executionFramePoolCleanupIntervalSec =
      std::numeric_limits<int64_t>::max();

  auto executor = makeTestExecutor(config);
  {
    auto f1 = executor.acquireFrame();
    auto f2 = executor.acquireFrame();
  }

  // If `lastClearedTimestamp_ + interval` overflowed, every return would run a
  // cleanup and free the frame that this loop leaves idle.
  for (int i = 0; i < 3; ++i) {
    auto frame = executor.acquireFrame();
  }
  EXPECT_EQ(executor.getNumExecutionFrames(), 2);
}

} // namespace
} // namespace torch::nativert
