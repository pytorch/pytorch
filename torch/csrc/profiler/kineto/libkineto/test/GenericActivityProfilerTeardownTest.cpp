/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "include/Config.h"
#include "src/GenericActivityProfiler.h"
#include "src/output_membuf.h"

using namespace KINETO_NAMESPACE;
using namespace std::chrono;

namespace {

// Run one full synchronous trace and leave the profiler in the post-teardown
// state the guards protect: processTrace() -> finalizeTrace() std::move()s
// traceBuffers_ out (now null). The bare processTrace() does not call
// resetInternal(), so acceptCpuTraces_ stays true. Net: acceptCpuTraces_ ==
// true and traceBuffers_ == nullptr -- the state a late transferCpuTrace() or a
// redundant processTrace() can hit.
void runSyncTraceLeavingStaleState(
    GenericActivityProfiler& profiler,
    const Config& cfg) {
  const auto now = system_clock::now();
  profiler.configure(cfg, now);
  profiler.startTrace(now);
  profiler.stopTrace(now);
  MemoryTraceLogger logger(cfg);
  profiler.processTrace(logger);
}

// Records the order of the device hooks. `busy` makes acquireGpuTracing()
// fail, as a device tracing library that cannot be used right now.
// `loseGpuOnEnable` makes enableGpuTracing() find that there is no usable
// library after all.
class RecordingGpuProfiler : public GenericActivityProfiler {
 public:
  RecordingGpuProfiler() : GenericActivityProfiler(/*hasDeviceToTrace=*/true) {}

  bool busy{false};
  bool loseGpuOnEnable{false};
  std::vector<std::string> events;

  bool hasMetadata(const std::string& key) const {
    return metadata_.count(key) != 0;
  }

 protected:
  bool acquireGpuTracing() override {
    events.emplace_back("acquire");
    return !busy;
  }
  void releaseGpuTracing() override {
    events.emplace_back("release");
  }
  void setMaxGpuBufferSize(int64_t /*size*/) override {
    events.emplace_back("buffer_size");
  }
  void enableGpuTracing() override {
    events.emplace_back("enable");
    if (loseGpuOnEnable) {
      deviceTracingLibraryUsable_ = false;
    }
  }
  void disableGpuTracing() override {
    events.emplace_back("disable");
  }
  void clearGpuActivities() override {
    events.emplace_back("clear");
  }
  void processGpuActivities(ActivityLogger& /*logger*/) override {
    events.emplace_back("process");
  }
  void synchronizeGpuDevice() override {
    events.emplace_back("synchronize");
  }
  void onResetTraceData() override {
    events.emplace_back("on_reset");
  }
};

} // namespace

class GenericActivityProfilerTeardownTest : public ::testing::Test {
 protected:
  void SetUp() override {
    cfg_ = std::make_unique<Config>();
    cfg_->validate(system_clock::now());
  }
  std::unique_ptr<Config> cfg_;
};

// A span arriving after teardown must be discarded, not dereferenced.
// acceptCpuTraces_ is still true here, so the acceptCpuTraces_ gate alone is
// not enough -- transferCpuTrace() must also null-check traceBuffers_. Before
// the fix it ran cpu.push_back() on the null traceBuffers_ and crashed.
TEST_F(GenericActivityProfilerTeardownTest, LateTransferCpuTraceIsDiscarded) {
  GenericActivityProfiler profiler(/*hasDeviceToTrace=*/false);
  runSyncTraceLeavingStaleState(profiler, *cfg_);

  auto lateSpan = std::make_unique<CpuTraceBuffer>();
  lateSpan->span = TraceSpan(0, 0, "late span");
  lateSpan->gpuOpCount = 0;
  profiler.transferCpuTrace(std::move(lateSpan)); // must not crash
}

// A redundant processTrace() after teardown must be a no-op. Unlike
// transferCpuTrace(), processTraceInternal() has no acceptCpuTraces_ gate, so
// without the null guard it dereferences the moved-out traceBuffers_
// (cpu.size()).
TEST_F(GenericActivityProfilerTeardownTest, RedundantProcessTraceIsNoOp) {
  GenericActivityProfiler profiler(/*hasDeviceToTrace=*/false);
  runSyncTraceLeavingStaleState(profiler, *cfg_);

  MemoryTraceLogger logger(*cfg_);
  profiler.processTrace(logger); // must not crash
}

// The device library must be acquired before any other device hook runs, and
// released only at the end of the trace, not by the reset inside configure().
TEST_F(GenericActivityProfilerTeardownTest, AcquiresFirstAndReleasesLast) {
  RecordingGpuProfiler profiler;
  const std::vector<std::string> configureHooks{
      "acquire", "clear", "on_reset", "buffer_size", "enable"};
  const std::vector<std::string> resetHooks{"clear", "on_reset", "release"};

  profiler.configure(*cfg_, system_clock::now());
  EXPECT_EQ(profiler.events, configureHooks);

  profiler.events.clear();
  profiler.reset();
  EXPECT_EQ(profiler.events, resetHooks);
}

// If the device library cannot be acquired, the trace says so in its
// metadata and makes no other call into the library, and the next trace
// tries again.
TEST_F(GenericActivityProfilerTeardownTest, FailedAcquireSkipsGpuForOneTrace) {
  RecordingGpuProfiler profiler;
  profiler.busy = true;

  profiler.configure(*cfg_, system_clock::now());
  EXPECT_EQ(profiler.events, (std::vector<std::string>{"acquire"}));
  EXPECT_TRUE(profiler.hasMetadata("gpu_tracing_busy"));

  profiler.events.clear();
  profiler.reset();
  EXPECT_TRUE(profiler.events.empty());

  profiler.busy = false;
  profiler.configure(*cfg_, system_clock::now());
  EXPECT_EQ(
      profiler.events,
      (std::vector<std::string>{
          "acquire", "clear", "on_reset", "buffer_size", "enable"}));
  EXPECT_FALSE(profiler.hasMetadata("gpu_tracing_busy"));

  profiler.events.clear();
  profiler.reset();
  EXPECT_EQ(
      profiler.events,
      (std::vector<std::string>{"clear", "on_reset", "release"}));
}

// A trace can be reset more than once, for example by a cancel that follows
// its completion. Only the first reset releases, and the later ones make no
// call into the library.
TEST_F(GenericActivityProfilerTeardownTest, ReleasesOncePerAcquire) {
  RecordingGpuProfiler profiler;
  profiler.configure(*cfg_, system_clock::now());

  profiler.events.clear();
  profiler.reset();
  EXPECT_EQ(
      profiler.events,
      (std::vector<std::string>{"clear", "on_reset", "release"}));

  profiler.events.clear();
  profiler.reset();
  profiler.cancelTrace(system_clock::now());
  EXPECT_TRUE(profiler.events.empty());
}

// A trace that could not get the library makes no call into it at all, over
// a whole trace and however often it is reset.
TEST_F(GenericActivityProfilerTeardownTest, BusyTraceMakesNoLibraryCalls) {
  RecordingGpuProfiler profiler;
  profiler.busy = true;

  runSyncTraceLeavingStaleState(profiler, *cfg_);
  profiler.reset();
  profiler.cancelTrace(system_clock::now());
  EXPECT_EQ(profiler.events, (std::vector<std::string>{"acquire"}));
}

// Over a whole trace the acquire is the first call into the library and the
// release is the last.
TEST_F(GenericActivityProfilerTeardownTest, HeldTraceReleasesLast) {
  RecordingGpuProfiler profiler;

  runSyncTraceLeavingStaleState(profiler, *cfg_);
  profiler.reset();
  profiler.cancelTrace(system_clock::now());

  ASSERT_FALSE(profiler.events.empty());
  EXPECT_EQ(profiler.events.front(), "acquire");
  EXPECT_EQ(profiler.events.back(), "release");
  EXPECT_EQ(std::ranges::count(profiler.events, "release"), 1);
}

// The release follows from the acquire, not from whether the profiler still
// traces the GPU at reset: here GPU support is lost after the acquire.
TEST_F(GenericActivityProfilerTeardownTest, ReleasesAfterGpuSupportIsLost) {
  RecordingGpuProfiler profiler;
  profiler.loseGpuOnEnable = true;
  profiler.configure(*cfg_, system_clock::now());

  profiler.events.clear();
  profiler.reset();
  EXPECT_EQ(profiler.events, (std::vector<std::string>{"release"}));
}

// A trace that is configured again without a reset keeps its claim: the
// library is not acquired a second time, and is released once.
TEST_F(GenericActivityProfilerTeardownTest, ClaimCarriesOverWithoutReset) {
  RecordingGpuProfiler profiler;
  profiler.configure(*cfg_, system_clock::now());

  profiler.events.clear();
  profiler.configure(*cfg_, system_clock::now());
  EXPECT_EQ(
      profiler.events,
      (std::vector<std::string>{"clear", "on_reset", "buffer_size", "enable"}));

  profiler.events.clear();
  profiler.reset();
  EXPECT_EQ(
      profiler.events,
      (std::vector<std::string>{"clear", "on_reset", "release"}));
}
