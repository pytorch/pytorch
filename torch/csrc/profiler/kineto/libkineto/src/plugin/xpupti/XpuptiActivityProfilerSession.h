/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "ActivityType.h"
#include "Config.h"
#include "GenericTraceActivity.h"
#include "IActivityProfiler.h"
#include "ITraceActivity.h"
#include "XpuptiActivityTypeMask.h"
#include "XpuptiProfilerMacros.h"
#include "libkineto.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pti/pti_view.h>

namespace KINETO_NAMESPACE {

class XpuptiActivityApi;

using DeviceUUIDsT = std::array<unsigned char, 16>;

// Device activity record versions this plugin consumes: the v2 records carry
// the hardware engine an operation ran on. Declared here rather than inside
// the session so the plugin tests build the same records it consumes.
using pti_view_record_kernel_t = pti_view_record_kernel_v2;
using pti_view_record_memcpy_t = pti_view_record_memory_copy_v2;
using pti_view_record_memcpy_p2p_t = pti_view_record_memory_copy_p2p_v2;
using pti_view_record_memfill_t = pti_view_record_memory_fill_v2;

class XpuptiActivityProfilerSession
    : public libkineto::IActivityProfilerSession {
 public:
  XpuptiActivityProfilerSession() = delete;
  XpuptiActivityProfilerSession(
      XpuptiActivityApi& xpti,
      const std::string& name,
      const libkineto::Config& config,
      const std::set<ActivityType>& activity_types);
  XpuptiActivityProfilerSession(const XpuptiActivityProfilerSession&) = delete;
  XpuptiActivityProfilerSession& operator=(
      const XpuptiActivityProfilerSession&) = delete;

  ~XpuptiActivityProfilerSession();

  void start() override;
  void stop() override;
  void toggleCollectionDynamic(const bool enable) override;
  std::vector<std::string> errors() override {
    return errors_;
  };
  void processTrace(ActivityLogger& logger) override;
  void processTrace(
      ActivityLogger& logger,
      libkineto::getLinkedActivityCallback get_linked_activity,
      int64_t captureWindowStartTime,
      int64_t captureWindowEndTime) override;
  std::unique_ptr<libkineto::DeviceInfo> getDeviceInfo() override {
    return {};
  }
  std::vector<libkineto::ResourceInfo> getResourceInfos() override;
  std::unique_ptr<libkineto::CpuTraceBuffer> getTraceBuffer() override;
  std::unordered_map<std::string, std::string> getMetadata() override;

  void pushCorrelationId(uint64_t id) override;
  void popCorrelationId() override;
  void pushUserCorrelationId(uint64_t id) override;
  void popUserCorrelationId() override;

 private:
  void checkTimestampOrder(const ITraceActivity* act1);
  void removeCorrelatedPtiActivities(const ITraceActivity* act1);
  static constexpr std::string_view kOutsideWindowError =
      "TraceActivity outside of profiling window: ";
  bool outOfRange(const ITraceActivity* act);
  // A record of the call that launched device work under its correlation id:
  // the runtime call, or the Level Zero call, which is the only one for work
  // submitted to Level Zero directly.
  static bool isLaunch(ActivityType type);
  void reportErrors();
  int64_t getMappedQueueId(uint64_t sycl_queue_id);
  const ITraceActivity* linkedActivity(
      int32_t correlationId,
      const std::unordered_map<int64_t, int64_t>& correlationMap);
  void handleCorrelationActivity(
      const pti_view_record_external_correlation* correlation);

  using pti_view_record_api_t = pti_view_record_api;

  template <typename PTI_VIEW>
  std::string getApiName(const PTI_VIEW* activity) {
    const char* api_name = nullptr;
    XPUPTI_CALL(ptiViewGetApiIdName(
        activity->_api_group, activity->_api_id, &api_name));
    return std::string(api_name);
  }

  // Which end of an Async CPU->GPU (ac2g) flow arrow a record is, if any.
  enum class Ac2gFlowRole { None, Source, Destination };

  // The role this session gives a record of the given activity type. Records
  // with no role keep flow id 0, which output_json's `flowId() > 0` guard
  // skips, so they get no arrow.
  Ac2gFlowRole ac2gFlowRole(ActivityType activityType) const;

  template <class pti_view_memory_record_type>
  void handleRuntimeKernelMemcpyMemsetActivities(
      ActivityType activityType,
      const pti_view_memory_record_type* activity,
      ActivityLogger& logger);

  void handleSynchronizationActivity(
      const pti_view_record_synchronization* activity,
      ActivityLogger& logger);
  void handleCommunicationActivity(
      const pti_view_record_comms* activity,
      ActivityLogger& logger);
  void handleOverheadActivity(
      const pti_view_record_overhead* activity,
      ActivityLogger& logger);
  void handlePtiActivity(
      const pti_view_record_base* record,
      ActivityLogger& logger);

  // enumerate XPU Device UUIDs from runtime for once
  void enumDeviceUUIDs();

  // get logical device index(int8) from the given UUID from runtime
  // for profiling activity creation
  DeviceIndex_t getDeviceIdxFromUUID(const uint8_t deviceUUID[16]);

  void addResouceInfo(int32_t device_id, int32_t sycl_queue_id);

 protected:
  static uint32_t iterationCount_;
  static std::vector<DeviceUUIDsT> deviceUUIDs_;

  int64_t captureWindowStartTime_{0};
  int64_t captureWindowEndTime_{0};
  int64_t profilerStartTs_{0};
  int64_t profilerEndTs_{0};
  std::unordered_map<int64_t, int64_t> cpuCorrelationMap_;
  std::unordered_map<int64_t, int64_t> userCorrelationMap_;
  std::unordered_map<int64_t, const ITraceActivity*> correlatedPtiActivities_;
  std::map<
      std::tuple<int32_t, int32_t, int64_t>,
      libkineto::GenericTraceActivity*>
      userAnnotationsByStream_;
  std::vector<std::string> errors_;

  // Trace records outside the profiling window, and the time they span.
  struct DroppedRecords {
    int64_t records = 0;
    int64_t deviceWork = 0;
    int64_t start = std::numeric_limits<int64_t>::max();
    int64_t end = std::numeric_limits<int64_t>::min();

    void add(int64_t recordStart, int64_t recordEnd, bool onDevice) {
      records++;
      deviceWork += onDevice;
      start = std::min(start, recordStart);
      end = std::max(end, recordEnd);
    }
  };
  // Where a record outside the profiling window came from. Ordered by weight:
  // of two records of one launch, the lower phase wins.
  enum class Phase : uint8_t { ProfiledSteps, Warmup, AfterWindow };
  // Trace records checked against the profiling window (PTI's own overhead
  // records not included), and those outside it: recorded during warmup,
  // belonging to the profiled steps yet outside the window, or recorded after
  // the window ended, before the plugin stopped collecting.
  struct WindowCounts {
    int64_t records = 0;
    int64_t deviceWork = 0;
    DroppedRecords warmup;
    DroppedRecords misplaced;
    DroppedRecords afterWindow;

    DroppedRecords& of(Phase phase) {
      switch (phase) {
        case Phase::Warmup:
          return warmup;
        case Phase::AfterWindow:
          return afterWindow;
        case Phase::ProfiledSteps:
          break;
      }
      return misplaced;
    }
  };
  // Dropped device work is sorted by its launch, which may come later in the
  // trace, so it waits for reportErrors().
  struct DroppedDeviceWork {
    int64_t correlationId;
    int64_t start;
    int64_t end;
    bool startedBeforeWindow;
  };
  // What processTrace() gathers for the report of one trace.
  struct TraceReport {
    WindowCounts counts;
    std::vector<DroppedDeviceWork> droppedDeviceWork;
    // Launch records outside the window, by correlation id. The launches kept
    // inside it are in traceBuffer_.
    std::unordered_map<int64_t, Phase> droppedLaunches;
    // Device work counted as warmup only by its device time: no launch record
    // says where it was launched.
    int64_t unlaunchedWarmup = 0;
    size_t firstError = 0;
  };
  TraceReport report_;

  libkineto::getLinkedActivityCallback cpuActivity_;

  XpuptiActivityApi& xpti_;
  libkineto::CpuTraceBuffer traceBuffer_;
  std::vector<std::pair<int32_t, int32_t>> resourceInfo_;
  std::unique_ptr<const libkineto::Config> config_;
  // The session's activity selection, kept only in this form so there is no
  // second representation to drift from. Fixed for the session's lifetime:
  // kineto builds a fresh session per configure().
  ActivityTypeMask tracedTypes_;
  std::string name_;

  struct KernelActivity {
    void emplace(
        int64_t startTime,
        int64_t endTime,
        int32_t device,
        int32_t resource) {
      startTime_ = startTime;
      endTime_ = endTime;
      device_ = device;
      resource_ = resource;
    }

    int64_t startTime_{0};
    int64_t endTime_{0};
    int32_t device_{0};
    int32_t resource_{0};
  };

  std::unordered_map<uint64_t, KernelActivity> kernelActivities_;
  uint64_t lastKernelActivityEndTime_{0};
};

} // namespace KINETO_NAMESPACE
