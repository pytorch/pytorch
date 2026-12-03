/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>
#include <thread>

#include <cupti.h>

// TODO(T90238193)
// @lint-ignore-every CLANGTIDY facebook-hte-RelativeInclude
#include "ActivityType.h"
#include "CuptiActivityBuffer.h"
#include "CuptiCallbackApi.h"

namespace KINETO_NAMESPACE {

using namespace libkineto;

// CUPTI 13.0+ reports versions using major/minor/patch encoding.
inline constexpr uint32_t kCuptiVersion13_4 = 130400;
// CUDA driver versions use 1000 * major + 10 * minor.
inline constexpr int kCudaDriverVersion13_4 = 13040;

inline bool cudaEventDeviceTimestampsSupported(
    uint32_t cuptiVersion,
    int driverVersion) {
  return cuptiVersion >= kCuptiVersion13_4 &&
      driverVersion >= kCudaDriverVersion13_4;
}

inline bool isEnvVarSetToOne(const char* name) {
  const auto* value = std::getenv(name);
  return value != nullptr && std::string_view{value} == "1";
}

class CuptiActivityApi {
 public:
  enum CorrelationFlowType { Default, User };

  CuptiActivityApi() = default;
  CuptiActivityApi(const CuptiActivityApi&) = delete;
  CuptiActivityApi& operator=(const CuptiActivityApi&) = delete;
  CuptiActivityApi(CuptiActivityApi&&) = delete;
  CuptiActivityApi& operator=(CuptiActivityApi&&) = delete;

  virtual ~CuptiActivityApi() = default;

  static CuptiActivityApi& singleton();

  static void pushCorrelationID(int id, CorrelationFlowType type);
  static void popCorrelationID(CorrelationFlowType type);

  virtual bool isAvailable(uint32_t& version) const;
  void enableCuptiActivities(
      const std::set<ActivityType>& selected_activities,
      bool enablePerThreadBuffers = false);
  void disableCuptiActivities(
      const std::set<ActivityType>& selected_activities);
  void clearActivities();
  void flushActivities();

  // Claims CUPTI for a trace; until release(), Kineto's own teardown cannot
  // finalize it. Other CUPTI users in the process are not prevented from
  // calling cuptiFinalize(). Call before any other CUPTI use in the trace.
  // Resubscribes if a teardown detached CUPTI. Blocks, without a timeout,
  // while another thread is finalizing or resubscribing. No-op if already
  // held. Not safe to call concurrently with itself or release().
  void acquire();

  // Gives CUPTI back at the end of a trace. No-op if not held. With
  // TEARDOWN_CUPTI enabled, flushes CUPTI's buffers and arms a detach that
  // runs in the exit callback of a later CUDA call; returns without waiting
  // for it. Not safe to call concurrently with itself or acquire().
  void release();

  // For CuptiCallbackApi's exit callback only; safe from any thread. Returns
  // true to exactly one caller when a teardown is armed. That caller must run
  // cuptiFinalize() and then call finishFinalize(), or the next acquire()
  // blocks forever. Returns false otherwise, at the cost of one atomic load.
  [[nodiscard]] bool tryBeginFinalize();

  // Ends the finalize begun by tryBeginFinalize() and wakes any waiting
  // acquire(). Call only after cuptiFinalize() has returned and the
  // subscriber fields are cleared.
  void finishFinalize();

  virtual std::unique_ptr<CuptiActivityBufferMap> activityBuffers();

  virtual const std::pair<int, size_t> processActivities(
      CuptiActivityBufferMap&,
      const std::function<void(const CUpti_Activity*)>& handler);

  void setMaxBufferSize(int64_t size);
  void setDeviceBufferSize(size_t size);
  void setDeviceBufferPoolLimit(size_t limit);

  std::atomic_bool stopCollection{false};
  int64_t flushOverhead{0};

  static void forceLoadCupti();

  // CUPTI configuration that needs to be set before CUDA context creation
  static void preConfigureCUPTI();

 private:
  // Lifecycle of CUPTI across traces. Traces are serialized by the profiler,
  // so the only concurrent actors are the profiler thread, CUDA threads
  // running the exit callback, and resubscribeThread_. Each state lists every
  // transition out of it; any other transition is a bug.
  enum class LifecycleState : uint8_t {
    // No trace is running and no teardown is armed. CUPTI may or may not be
    // subscribed.
    //   -> InUse:         acquire()
    //   -> Resubscribing: resubscribeThread_, after a finalize
    Available,
    // A trace holds CUPTI, from acquire() to release(). Kineto's teardown
    // cannot finalize it in this state.
    //   -> TeardownPending: release(), with TEARDOWN_CUPTI enabled
    //   -> Available:       release(), otherwise
    InUse,
    // A trace ended and a teardown is armed.
    //   -> Finalizing: tryBeginFinalize(), on the next CUDA runtime API exit
    //   -> InUse:      acquire(), which cancels the teardown
    TeardownPending,
    // An exit callback is inside cuptiFinalize(). acquire() waits.
    //   -> Available: finishFinalize()
    Finalizing,
    // resubscribeThread_ is resubscribing (DISABLE_CUPTI_LAZY_REINIT=1 only).
    // acquire() waits.
    //   -> Available: resubscribeThread_, when done
    Resubscribing,
  };

  int64_t maxGpuBufferCount_{0};
  CuptiActivityBufferMap allocatedGpuTraceBuffers_;
  std::unique_ptr<CuptiActivityBufferMap> readyGpuTraceBuffers_;
  std::mutex mutex_;
  std::atomic<LifecycleState> state_{LifecycleState::Available};
  // Resubscribes right after finalize when lazy reinit is disabled.
  std::thread resubscribeThread_;
  std::atomic<bool> externalCorrelationEnabled_{false};
  std::atomic<bool> cudaEventActivityEnabled_{false};

  // Every change to state_ goes through one of these two. Both move it from
  // `from` to `to` only if it is currently `from`, and return whether they did.
  // Use tryTransition() where another thread may legitimately get there
  // first. Use expectTransition() where only the caller can be in `from`: a
  // failure there is a bug, so it logs an error and leaves the state
  // unchanged.
  [[nodiscard]] bool tryTransition(LifecycleState from, LifecycleState to);
  bool expectTransition(LifecycleState from, LifecycleState to);

  int processActivitiesForBuffer(
      uint8_t* buf,
      size_t validSize,
      const std::function<void(const CUpti_Activity*)>& handler);
  static void CUPTIAPI bufferRequestedTrampoline(
      uint8_t** buffer,
      size_t* size,
      size_t* maxNumRecords);
  static void CUPTIAPI bufferCompletedTrampoline(
      CUcontext ctx,
      uint32_t streamId,
      uint8_t* buffer,
      size_t /* unused */,
      size_t validSize);

 protected:
  bool canRejectBuffer_{false};
  void bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords);
  void bufferCompleted(
      CUcontext ctx,
      uint32_t streamId,
      uint8_t* buffer,
      size_t /* unused */,
      size_t validSize);
};

} // namespace KINETO_NAMESPACE
