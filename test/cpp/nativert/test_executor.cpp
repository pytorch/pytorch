#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <c10/util/ScopeExit.h>
#include <torch/nativert/executor/Executor.h>
#include <torch/nativert/graph/Graph.h>
#include <torch/torch.h>

namespace torch::nativert {
namespace {

class TestableExecutor : public Executor {
 public:
  using Executor::clearStaleExecutionFrames;
  using Executor::Executor;
  using Executor::getNumWaitingThreads;

  auto acquireFrame() {
    return getExecutorFrameFromPool();
  }

  const Graph* graph() const {
    return graph_.get();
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

// Waits up to 5 s for `n` callers to park on the pool's condition variable.
bool waitForParkedCallers(const TestableExecutor& executor, size_t n) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (executor.getNumWaitingThreads() < n &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  return executor.getNumWaitingThreads() == n;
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

TEST(ExecutorTest, ConstructorRejectsNonPositiveMaxConcurrentThreads) {
  ExecutorConfig zeroConfig;
  zeroConfig.maxNumConcurrentThreads = 0;
  EXPECT_THROW(makeTestExecutor(zeroConfig), c10::Error);

  ExecutorConfig negativeConfig;
  negativeConfig.maxNumConcurrentThreads = -1;
  EXPECT_THROW(makeTestExecutor(negativeConfig), c10::Error);
}

TEST(ExecutorTest, OverlimitCallerWaitsForReturnedFrame) {
  ExecutorConfig config;
  config.maxNumConcurrentThreads = 2;
  config.doExecutionFrameCleanup = false;

  auto executor = makeTestExecutor(config);

  // Hold all frames so an additional caller must wait.
  using FrameOpt = std::optional<decltype(executor.acquireFrame())>;
  FrameOpt held1(executor.acquireFrame());
  FrameOpt held2(executor.acquireFrame());

  std::atomic<bool> waiterAcquired{false};
  std::thread waiter([&]() {
    auto frame = executor.acquireFrame();
    waiterAcquired.store(true, std::memory_order_release);
  });

  // Release the frames and join the waiter even if an ASSERT below returns
  // early, so ~std::thread never sees a joinable thread.
  auto releaseAndJoin = c10::make_scope_exit([&]() {
    held1.reset();
    held2.reset();
    if (waiter.joinable()) {
      waiter.join();
    }
  });

  ASSERT_TRUE(waitForParkedCallers(executor, 1));

  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_FALSE(waiterAcquired.load(std::memory_order_acquire));

  held1.reset();
  waiter.join();
  EXPECT_TRUE(waiterAcquired.load(std::memory_order_acquire));
  EXPECT_EQ(executor.getNumWaitingThreads(), 0);
}

TEST(ExecutorTest, WaitingCallerUsesWeightsSwappedDuringWait) {
  ExecutorConfig config;
  config.maxNumConcurrentThreads = 1;
  config.doExecutionFrameCleanup = false;

  auto executor = makeTestExecutor(config);
  std::optional<decltype(executor.acquireFrame())> held(
      executor.acquireFrame());

  WeightVersion waiterWeightVersion = -1;
  std::thread waiter([&]() {
    auto frame = executor.acquireFrame();
    waiterWeightVersion = frame->weightVersion();
  });
  auto releaseAndJoin = c10::make_scope_exit([&]() {
    held.reset();
    if (waiter.joinable()) {
      waiter.join();
    }
  });
  ASSERT_TRUE(waitForParkedCallers(executor, 1));

  auto newWeights = std::make_shared<Weights>(executor.graph());
  ASSERT_NE(executor.getWeights()->version(), newWeights->version());
  executor.atomicSwapWeights(newWeights);
  held.reset();
  waiter.join();

  EXPECT_EQ(waiterWeightVersion, newWeights->version());
}

TEST(ExecutorTest, OverlimitConcurrentExecutionsWithCleanup) {
  constexpr int64_t kMaxThreads = 4;
  constexpr int kNumWorkers = 12;
  constexpr int kItersPerWorker = 200;

  ExecutorConfig config;
  config.maxNumConcurrentThreads = kMaxThreads;
  config.minNumExecutionFrames = 0;
  // The minimum interval makes every returned frame run cleanup as well.
  config.doExecutionFrameCleanup = true;
  config.executionFramePoolCleanupIntervalSec =
      std::numeric_limits<int64_t>::min();

  auto executor = makeTestExecutor(config);

  const auto x = at::ones({2, 2});
  const auto y = at::ones({2, 2});
  const auto expected = at::full({2, 2}, 2.0f);

  std::atomic<bool> stopCleanup{false};
  std::thread cleaner([&]() {
    while (!stopCleanup.load(std::memory_order_relaxed)) {
      executor.clearStaleExecutionFrames();
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  });

  std::vector<std::thread> workers;
  workers.reserve(kNumWorkers);
  for (int i = 0; i < kNumWorkers; ++i) {
    workers.emplace_back([&]() {
      for (int iter = 0; iter < kItersPerWorker; ++iter) {
        auto out = executor.execute({c10::IValue(x), c10::IValue(y)});
        ASSERT_EQ(out.size(), 1);
        ASSERT_TRUE(torch::allclose(out[0].toTensor(), expected));
      }
    });
  }

  for (auto& w : workers) {
    w.join();
  }
  stopCleanup.store(true, std::memory_order_relaxed);
  cleaner.join();

  executor.clearStaleExecutionFrames();
  executor.clearStaleExecutionFrames();
  EXPECT_EQ(executor.getNumExecutionFrames(), 0);
}

} // namespace
} // namespace torch::nativert
