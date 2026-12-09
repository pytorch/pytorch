/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Real CUPTI and CUDA: needs one GPU.
// The tests use the CuptiActivityApi singleton, because the CUPTI callbacks
// reach Kineto only through it.

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <signal.h> // NOLINT(modernize-deprecated-headers) kill
#include <stdlib.h> // NOLINT(modernize-deprecated-headers) unsetenv
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <set>
#include <thread>

#include "src/CuptiActivityApi.h"
#include "src/CuptiCallbackApi.h"

using namespace KINETO_NAMESPACE;
using namespace std::chrono_literals;

namespace {

constexpr int kMemsets = 4;
// Bounds a hang only: the child normally exits in milliseconds.
constexpr auto kChildTimeout = 60s;

const std::set<ActivityType>& traceKinds() {
  static const std::set<ActivityType> kinds{ActivityType::GPU_MEMSET};
  return kinds;
}

class CuptiTeardownTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    // These tests are about the flush alone, not about CUPTI teardown.
    ASSERT_EQ(unsetenv("TEARDOWN_CUPTI"), 0);

    int devices = 0;
    hasGpu_ = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;

    if (hasGpu_) {
      ASSERT_EQ(cudaMalloc(&devBuf_, 1024), cudaSuccess);
    }
  }

  void SetUp() override {
    if (!hasGpu_) {
      GTEST_SKIP() << "needs a GPU";
    }
  }

  static CuptiActivityApi& api() {
    return CuptiActivityApi::singleton();
  }

  static void startTrace() {
    api().setMaxBufferSize(64 * 1024 * 1024);
    api().enableCuptiActivities(traceKinds());
  }

  static void runMemsets() {
    for (int i = 0; i < kMemsets; ++i) {
      ASSERT_EQ(cudaMemset(devBuf_, i, 1024), cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  // Stops the trace and returns the number of memset records it got.
  static int stopAndCountMemsets() {
    api().disableCuptiActivities(traceKinds());
    auto buffers = api().activityBuffers();
    int count = 0;

    if (buffers) {
      api().processActivities(*buffers, [&](const CUpti_Activity* record) {
        count += record->kind == CUPTI_ACTIVITY_KIND_MEMSET ? 1 : 0;
      });
    }

    return count;
  }

  // What the profiler does at the end of a trace.
  static void resetTrace() {
    api().clearActivities();
    api().teardownContext();
  }

  // Returns the exit status of the child, or -1 if it did not exit in time.
  static int waitForChild(pid_t child) {
    const auto deadline = std::chrono::steady_clock::now() + kChildTimeout;
    int status = 0;

    while (waitpid(child, &status, WNOHANG) == 0) {
      if (std::chrono::steady_clock::now() > deadline) {
        kill(child, SIGKILL);
        waitpid(child, &status, 0);
        return -1;
      }

      std::this_thread::sleep_for(10ms);
    }

    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
  }

  static bool hasGpu_;
  static void* devBuf_;
};

bool CuptiTeardownTest::hasGpu_ = false;
void* CuptiTeardownTest::devBuf_ = nullptr;

} // namespace

// The parent forks during a GPU trace (for example a DataLoader worker), so
// CUPTI holds Kineto buffers. The child runs a CPU-only trace and a toggle
// (flushActivities). Each of them flushes CUPTI when buffers are in flight.
TEST_F(CuptiTeardownTest, ForkedChildDuringGpuTraceFinishesCpuTrace) {
  startTrace();
  runMemsets();

  const pid_t child = fork();
  ASSERT_NE(child, -1);

  if (child == 0) {
    // Child branch
    const std::set<ActivityType> cpuOnly{ActivityType::CPU_OP};

    api().enableCuptiActivities(cpuOnly);
    api().flushActivities();
    api().disableCuptiActivities(cpuOnly);
    api().activityBuffers();

    resetTrace();

    _exit(0);
  } else {
    // Parent branch
    EXPECT_EQ(waitForChild(child), 0)
        << "the child did not finish its CPU-only trace (-1: it hung)";

    EXPECT_EQ(stopAndCountMemsets(), kMemsets);
    resetTrace();
  }
}
