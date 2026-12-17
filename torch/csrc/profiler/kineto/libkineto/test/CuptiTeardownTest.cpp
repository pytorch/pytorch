/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Real CUPTI and CUDA: needs one GPU. TEARDOWN_CUPTI is left unset for the
// whole process, so the tests run with the default, which is teardown on.
// The tests use the CuptiActivityApi singleton, because the CUPTI callbacks
// reach Kineto only through it.

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <signal.h> // NOLINT(modernize-deprecated-headers) kill
#include <stdlib.h> // NOLINT(modernize-deprecated-headers) unsetenv
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <future>
#include <set>
#include <thread>

#include "include/Config.h"
#include "src/CuptiActivityApi.h"
#include "src/CuptiCallbackApi.h"

using namespace KINETO_NAMESPACE;
using namespace std::chrono_literals;

namespace {

using State = CuptiActivityApi::LifecycleState;

constexpr int kMemsets = 4;
constexpr auto kTimeout = 10s;
// Bounds a hang only: the child normally exits in milliseconds.
constexpr auto kChildTimeout = 60s;

const std::set<ActivityType>& traceKinds() {
  static const std::set<ActivityType> kinds{ActivityType::GPU_MEMSET};
  return kinds;
}

class CuptiTeardownTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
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

  // The start of a trace runs on another thread. This thread makes no CUDA
  // call meanwhile, so an acquire() that waits for the next CUDA API exit
  // callback (a deadlock in a single-threaded app) times out.
  static bool startTraceWithTimeout() {
    auto started = std::async(std::launch::async, [] {
      EXPECT_TRUE(api().acquire(Config().cuptiAcquireWait()));
      api().enableCuptiActivities(traceKinds());
    });

    if (started.wait_for(kTimeout) == std::future_status::ready) {
      return true;
    }
    // Release the thread before we fail.
    EXPECT_EQ(cudaFree(nullptr), cudaSuccess);
    started.wait();

    return false;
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
    api().release();
  }

  // Runs one trace around kMemsets memset calls and returns how many memset
  // records it got, or -1 if the start of the trace blocked.
  static int traceAndCountRecordedMemsets() {
    api().setMaxBufferSize(64 * 1024 * 1024);

    if (!startTraceWithTimeout()) {
      ADD_FAILURE() << "the start of the trace blocked";
      return -1;
    }

    runMemsets();

    return stopAndCountMemsets();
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

// torch.profiler schedule(wait=0, repeat>=2), two back-to-back sync traces,
// and a sync prepare that cancels an on-demand trace: the end of trace N arms
// cuptiFinalize for the next CUDA API exit, and trace N+1 starts before any
// CUDA call. The first CUDA call of trace N+1 must not finalize CUPTI.
TEST_F(CuptiTeardownTest, NextTraceCancelsPendingTeardown) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  resetTrace();
  ASSERT_EQ(api().lifecycleState(), State::TeardownPending);
  const auto subscriber = CuptiCallbackApi::singleton().getCuptiSubscriber();

  EXPECT_EQ(traceAndCountRecordedMemsets(), kMemsets)
      << "CUPTI was finalized inside the trace";
  // The teardown was cancelled, not run and followed by a resubscribe: the
  // trace still holds CUPTI, through the subscriber it had before.
  EXPECT_EQ(api().lifecycleState(), State::InUse);
  EXPECT_TRUE(CuptiCallbackApi::singleton().initSuccess());
  EXPECT_EQ(CuptiCallbackApi::singleton().getCuptiSubscriber(), subscriber);

  resetTrace();
  EXPECT_EQ(api().lifecycleState(), State::TeardownPending);
}

// With no new trace, the teardown still finalizes CUPTI at the next CUDA API
// exit, and the next trace resubscribes.
TEST_F(CuptiTeardownTest, IdleTeardownFinalizesAndNextTraceReinits) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  resetTrace();
  ASSERT_EQ(api().lifecycleState(), State::TeardownPending);

  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  EXPECT_EQ(api().lifecycleState(), State::Idle)
      << "CUPTI was not finalized at the API exit";
  EXPECT_FALSE(CuptiCallbackApi::singleton().initSuccess());

  EXPECT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  EXPECT_TRUE(CuptiCallbackApi::singleton().initSuccess());
  resetTrace();
}

// toggleCollectionDynamic(true) runs enableCuptiActivities() with no profiler
// lock, so it can arrive after its trace has ended. It must not take CUPTI
// back for that trace, and the armed teardown must keep its callback domain
// on, so that the next CUDA API exit finalizes CUPTI.
TEST_F(CuptiTeardownTest, EnableAfterTraceEndKeepsTeardownArmed) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  resetTrace();

  api().enableCuptiActivities(traceKinds());

  ASSERT_EQ(api().lifecycleState(), State::TeardownPending);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  EXPECT_EQ(api().lifecycleState(), State::Idle)
      << "teardown armed with its domain off";
}

// The same toggle arriving just before its trace ends enables the activities.
// The end of the trace must still arm a teardown that finalizes CUPTI.
TEST_F(CuptiTeardownTest, EnableBeforeTraceEndKeepsTeardownArmed) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);

  api().enableCuptiActivities(traceKinds());
  resetTrace();

  api().disableCuptiActivities(traceKinds());
  api().clearActivities();

  ASSERT_EQ(api().lifecycleState(), State::TeardownPending);
  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  EXPECT_EQ(api().lifecycleState(), State::Idle)
      << "teardown armed with its domain off";
}

// The same toggle arriving after the teardown has finalized CUPTI must not
// switch collection back on: no trace is left to switch it off.
TEST_F(CuptiTeardownTest, EnableAfterTeardownCollectsNothing) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  resetTrace();

  ASSERT_EQ(cudaFree(nullptr), cudaSuccess);
  ASSERT_EQ(api().lifecycleState(), State::Idle);

  api().enableCuptiActivities(traceKinds());
  runMemsets();

  EXPECT_EQ(stopAndCountMemsets(), 0);
}

// torch.profiler test_forked_process: the parent ends a trace, so a teardown
// is armed, and then forks. The child runs a CPU-only trace and makes no CUDA
// call. The child gets a copy of the Kineto CUPTI state but not the CUPTI
// threads, so a CUPTI flush or finalize in the child waits forever.
TEST_F(CuptiTeardownTest, ForkedChildWithPendingTeardownFinishesCpuTrace) {
  ASSERT_EQ(traceAndCountRecordedMemsets(), kMemsets);
  resetTrace();
  ASSERT_EQ(api().lifecycleState(), State::TeardownPending);

  const pid_t child = fork();
  ASSERT_NE(child, -1);

  if (child == 0) {
    // Child branch
    const std::set<ActivityType> cpuOnly{ActivityType::CPU_OP};

    if (!api().acquire(Config().cuptiAcquireWait())) {
      _exit(2);
    }
    api().enableCuptiActivities(cpuOnly);
    api().disableCuptiActivities(cpuOnly);
    api().activityBuffers();

    resetTrace();

    const auto state = api().lifecycleState();
    _exit(
        state != State::TeardownPending && state != State::Finalizing ? 0 : 1);
  } else {
    // Parent branch
    EXPECT_EQ(waitForChild(child), 0)
        << "the child did not finish its CPU-only trace (-1: it hung)";

    // The parent keeps its teardown, and the next trace cancels it.
    EXPECT_EQ(api().lifecycleState(), State::TeardownPending);
    EXPECT_EQ(traceAndCountRecordedMemsets(), kMemsets);
    EXPECT_TRUE(CuptiCallbackApi::singleton().initSuccess());
    resetTrace();
  }
}

// The parent forks during a GPU trace (for example a DataLoader worker), so
// CUPTI holds Kineto buffers. The child runs a CPU-only trace and a toggle
// (flushActivities). Each of them flushes CUPTI when buffers are in flight.
TEST_F(CuptiTeardownTest, ForkedChildDuringGpuTraceFinishesCpuTrace) {
  api().setMaxBufferSize(64 * 1024 * 1024);
  ASSERT_TRUE(startTraceWithTimeout());
  runMemsets();

  const pid_t child = fork();
  ASSERT_NE(child, -1);

  if (child == 0) {
    // Child branch
    const std::set<ActivityType> cpuOnly{ActivityType::CPU_OP};

    if (!api().acquire(Config().cuptiAcquireWait())) {
      _exit(2);
    }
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
