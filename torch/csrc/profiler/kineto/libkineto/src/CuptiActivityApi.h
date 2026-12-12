/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>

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
  // Control Variables shared with CuptiCallbackApi for teardown
  std::atomic<uint32_t> teardownCupti_{0};
  std::mutex finalizeMutex_;
  std::condition_variable finalizeCond_;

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
  void teardownContext();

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
  std::atomic<uint32_t> tracingEnabled_{0};
  std::atomic<uint32_t> tearingDown_{0};
  std::atomic<bool> externalCorrelationEnabled_{false};
  std::atomic<bool> cudaEventActivityEnabled_{false};
  // The process that first enabled CUPTI activities. CUPTI state belongs to
  // one process: a child of fork() gets a copy of this object but not CUPTI's
  // threads, and it cannot use CUDA.
  std::atomic<int32_t> cuptiPid_{0};

  // True in a child of fork() of the process that enabled CUPTI. There a
  // CUPTI flush or finalize waits forever for a CUPTI thread.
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
  void bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords);
  void bufferCompleted(
      CUcontext ctx,
      uint32_t streamId,
      uint8_t* buffer,
      size_t /* unused */,
      size_t validSize);
};

} // namespace KINETO_NAMESPACE
