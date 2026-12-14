/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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

inline bool isEnvVarSetToZero(const char* name) {
  const auto* value = std::getenv(name);
  return value != nullptr && std::string_view{value} == "0";
}

class CuptiActivityApi {
 public:
  enum CorrelationFlowType { Default, User };

  CuptiActivityApi() = default;
  CuptiActivityApi(const CuptiActivityApi&) = delete;
  CuptiActivityApi& operator=(const CuptiActivityApi&) = delete;
  CuptiActivityApi(CuptiActivityApi&&) = delete;
  CuptiActivityApi& operator=(CuptiActivityApi&&) = delete;

  virtual ~CuptiActivityApi();

  static CuptiActivityApi& singleton();

  static void pushCorrelationID(int id, CorrelationFlowType type);
  static void popCorrelationID(CorrelationFlowType type);

  virtual bool isAvailable(uint32_t& version) const;
  // Enables the CUPTI activity kinds for a trace that holds CUPTI. Does
  // nothing, with a log line, if no trace holds it: call acquire() first.
  // It never acquires CUPTI or cancels a teardown itself. Safe to call
  // concurrently with acquire() and release().
  void enableCuptiActivities(
      const std::set<ActivityType>& selected_activities,
      bool enablePerThreadBuffers = false);
  void disableCuptiActivities(
      const std::set<ActivityType>& selected_activities);
  void clearActivities();
  void flushActivities();

  // Who has CUPTI: no one, a trace, or a teardown in one of its stages. A
  // trace and a teardown never have it at the same time. Each state lists
  // every transition out of it; any other transition is a bug. A child of
  // fork() is outside this machine: see inForkedChild().
  enum class LifecycleState : uint8_t {
    // No trace holds CUPTI and no teardown is in flight. Kineto may or may
    // not be subscribed to CUPTI: a teardown that finalized it leaves it
    // unsubscribed.
    //   -> InUse:         acquire(), which resubscribes if teardown is enabled
    //   -> Resubscribing: resubscribeThread_, after a finalize
    Idle,
    // A trace holds CUPTI, from acquire() to release(). Kineto's teardown
    // cannot finalize it in this state.
    //   -> TeardownPending: release(), with TEARDOWN_CUPTI enabled
    //   -> Idle:            release(), otherwise
    InUse,
    // A trace ended and a teardown is armed.
    //   -> Finalizing: tryBeginFinalize(), on the next CUDA runtime API exit
    //   -> InUse:      acquire(), which cancels the teardown
    TeardownPending,
    // An exit callback is inside cuptiFinalize(). acquire() waits, up to its
    // limit.
    //   -> Idle: finishFinalize()
    Finalizing,
    // resubscribeThread_ is resubscribing (DISABLE_CUPTI_LAZY_REINIT=1 only).
    // acquire() waits, up to its limit.
    //   -> Idle: resubscribeThread_, whether or not the resubscribe worked
    Resubscribing,
  };

  // Claims CUPTI for a trace; until release(), Kineto's own teardown cannot
  // finalize it. Other CUPTI users in the process are not prevented from
  // calling cuptiFinalize(). Call before any other CUPTI use in the trace.
  // Cancels a teardown that no CUDA call has claimed yet, and resubscribes
  // if a teardown finalized CUPTI. Returns true once the trace holds CUPTI,
  // including when it already did. Blocks for up to 10 s while another
  // thread is finalizing or resubscribing; if that does not finish in time,
  // logs a warning and returns false, and the caller must run the trace
  // without CUPTI. A later call may succeed. Safe to call concurrently with
  // release() and enableCuptiActivities(). In a child of fork() it makes no
  // CUPTI call, never blocks, and returns true.
  [[nodiscard]] bool acquire();

  // Gives CUPTI back at the end of a trace. No-op if not held, so it is safe
  // to call for a trace that never acquired. With TEARDOWN_CUPTI enabled,
  // flushes CUPTI's buffers and arms a finalize that runs in the exit callback
  // of a later CUDA call; returns without waiting for it. Safe to call
  // concurrently with acquire() and enableCuptiActivities(). In a child of
  // fork() it makes no CUPTI call.
  void release();

  // For CuptiCallbackApi's exit callback only; safe from any thread, and
  // takes no lock. Returns true to exactly one caller when a teardown is
  // armed. That caller must run cuptiFinalize() and then call
  // finishFinalize(), or every later acquire() waits and then fails. Returns
  // false
  // otherwise, and always in a child of fork().
  [[nodiscard]] bool tryBeginFinalize();

  // Ends the finalize begun by tryBeginFinalize() and wakes any waiting
  // acquire(). Call only after cuptiFinalize() has returned and the
  // subscriber fields are cleared.
  void finishFinalize();

  // Test-only. Blocks until `target` waits for a state change have begun, or
  // the timeout elapses; returns true if the count was reached. A wait that
  // has begun stays blocked until the state changes, so a test can then
  // change the state knowing that the waiter is asleep.
  bool waitForStateWaitCountForTesting(
      uint64_t target,
      std::chrono::milliseconds timeout);

  // Current state, for tests and logging. It can change at any time.
  LifecycleState lifecycleState() const {
    return state_.load();
  }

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
  int64_t maxGpuBufferCount_{0};
  CuptiActivityBufferMap allocatedGpuTraceBuffers_;
  std::unique_ptr<CuptiActivityBufferMap> readyGpuTraceBuffers_;
  std::mutex mutex_;
  std::atomic<LifecycleState> state_{LifecycleState::Idle};
  // Serializes acquire(), release() and enableCuptiActivities(): they all
  // edit the CUPTI callback domains and activity kinds, and the last one is
  // reached without the profiler lock. No CUPTI callback and no
  // resubscribeThread_ takes it, so it can be held across CUPTI calls and
  // while waiting for either. Order: lifecycleMutex_, then mutex_ or
  // waitMutex_.
  std::mutex lifecycleMutex_;
  // For waiting on state_. A leaf: never held across a CUPTI call.
  std::mutex waitMutex_;
  std::condition_variable waitCond_;
  // Test-only. How many waits on state_ have begun, so that a test can know
  // that a thread is asleep. Guarded by waitMutex_.
  uint64_t stateWaitCount_{0};
  // Test-only. Notified each time stateWaitCount_ changes. Wait on it with
  // waitMutex_.
  std::condition_variable stateWaitCountCond_;
  // Resubscribes right after finalize when lazy reinit is disabled.
  std::thread resubscribeThread_;
  // The process that first acquired CUPTI. CUPTI state belongs to one
  // process: a child of fork() gets a copy of this object but not CUPTI's
  // threads, and it cannot use CUDA.
  std::atomic<int32_t> cuptiPid_{0};
  std::atomic<bool> externalCorrelationEnabled_{false};
  std::atomic<bool> cudaEventActivityEnabled_{false};

  // Stops an armed teardown that no callback has claimed yet, leaving the
  // state InUse. Returns false if there was none, or a callback got there
  // first.
  bool cancelPendingTeardown();
  // Wakes threads blocked in waitWhileState().
  void notifyStateChanged();
  // Blocks while state_ equals `state`, until `deadline` if one is given.
  // Returns false if the deadline passed first.
  bool waitWhileState(
      LifecycleState state,
      std::optional<std::chrono::steady_clock::time_point> deadline =
          std::nullopt);

  // True in a child of fork() of the process that acquired CUPTI. There a
  // CUPTI flush or finalize waits forever for a CUPTI thread, and locks and
  // threads copied from the parent may never be released or joined.
  bool inForkedChild() const;
  // cuptiActivityFlushAll, skipped in a forked child.
  void flushCupti(uint32_t flag);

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
  // How long acquire() waits for another thread to finish finalizing or
  // resubscribing. Protected so that tests can shorten it.
  std::chrono::milliseconds acquireWaitLimit_{std::chrono::seconds(10)};
  // Every change to state_ in the owning process goes through one of these
  // two. Both move it from `from` to `to` only if it is currently `from`, and
  // return whether they did. Use tryTransition() where another thread may
  // legitimately get there first. Use expectTransition() where only the
  // caller can be in `from`: a failure there is a bug, so it logs an error
  // and leaves the state unchanged. Protected so that tests can set up a
  // state without CUPTI.
  [[nodiscard]] bool tryTransition(LifecycleState from, LifecycleState to);
  bool expectTransition(LifecycleState from, LifecycleState to);
  void bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords);
  void bufferCompleted(
      CUcontext ctx,
      uint32_t streamId,
      uint8_t* buffer,
      size_t /* unused */,
      size_t validSize);
};

} // namespace KINETO_NAMESPACE
