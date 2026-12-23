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

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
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
  void setCpuActivities(
      const std::vector<const ITraceActivity*>& activities) override;

  void pushCorrelationId(uint64_t id) override;
  void popCorrelationId() override;
  void pushUserCorrelationId(uint64_t id) override;
  void popUserCorrelationId() override;

 private:
  void checkTimestampOrder(const ITraceActivity* act1);
  void removeCorrelatedPtiActivities(const ITraceActivity* act1);
  bool outOfRange(const ITraceActivity* act);
  int64_t getMappedQueueId(uint64_t sycl_queue_id);
  const ITraceActivity* linkedActivity(
      int32_t correlationId,
      const std::unordered_map<int64_t, int64_t>& correlationMap);
  void handleCorrelationActivity(
      const pti_view_record_external_correlation* correlation);

  // A collective call on the host: its record_param_comms, which device work
  // links to, and the user annotation inside it that names the collective.
  struct CollectiveWindow {
    int64_t start{0};
    int64_t end{0};
    const ITraceActivity* paramComms{nullptr};
    const ITraceActivity* annotation{nullptr};
  };

  // oneCCL can queue a collective's device work from its own worker thread,
  // which has no correlation ids pushed. Such work is attributed to the only
  // collective running when it was queued, or to none. Work queued after its
  // collective's call returned is attributed to the next one it falls in.
  const CollectiveWindow* collectiveQueuedAt(
      int64_t threadId,
      int64_t queuedTime) const;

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
  // Sorted by start time.
  std::vector<CollectiveWindow> collectiveWindows_;
  // Latest end among collectiveWindows_[0..i].
  std::vector<int64_t> collectiveEndsMax_;
  std::unordered_set<int64_t> cpuThreads_;
  std::map<
      std::tuple<int32_t, int32_t, int64_t>,
      libkineto::GenericTraceActivity*>
      userAnnotationsByStream_;
  std::vector<std::string> errors_;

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
