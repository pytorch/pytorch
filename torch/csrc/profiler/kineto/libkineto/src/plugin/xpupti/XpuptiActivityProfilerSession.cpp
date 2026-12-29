/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiActivityProfilerSession.h"
#include "TraceSpan.h"
#include "XpuptiActivityApi.h"
#include "XpuptiActivityProfiler.h"
#include "XpuptiProfilerMacros.h"
#include "XpuptiScopeProfilerConfig.h"
#include "XpuptiSyclDevices.h"

#include "Logger.h"
#include "time_since_epoch.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <iterator>
#include <ostream>
#include <ranges>

#include <fmt/format.h>
#include <pti/pti_version.h>
#include <sycl/sycl.hpp>

namespace KINETO_NAMESPACE {

uint32_t XpuptiActivityProfilerSession::iterationCount_ = 0;

// =========== Session Constructor ============= //
XpuptiActivityProfilerSession::XpuptiActivityProfilerSession(
    XpuptiActivityApi& xpti,
    const std::string& name,
    const libkineto::Config& config,
    const std::set<ActivityType>& activity_types)
    : xpti_(xpti),
      config_(config.clone()),
      torchDeviceUuids_(XpuptiScopeProfilerConfig::torchDeviceUuids(*config_)),
      tracedTypes_(activity_types),
      name_(name) {
  enumDeviceUUIDs();
  xpti_.enableXpuptiActivities(tracedTypes_);
}

XpuptiActivityProfilerSession::~XpuptiActivityProfilerSession() {
  xpti_.clearActivities();
}

// =========== Session Public Methods ============= //
void XpuptiActivityProfilerSession::start() {
  profilerStartTs_ =
      libkineto::timeSinceEpoch(std::chrono::system_clock::now());
}

void XpuptiActivityProfilerSession::stop() {
  xpti_.disablePtiActivities(tracedTypes_);
  profilerEndTs_ = libkineto::timeSinceEpoch(std::chrono::system_clock::now());
}

void XpuptiActivityProfilerSession::toggleCollectionDynamic(const bool enable) {
  if (enable) {
    xpti_.enableXpuptiActivities(tracedTypes_);
  } else {
    xpti_.disablePtiActivities(tracedTypes_);
  }
}

void XpuptiActivityProfilerSession::processTrace(ActivityLogger& logger) {
  traceBuffer_.span =
      libkineto::TraceSpan(profilerStartTs_, profilerEndTs_, name_);
  traceBuffer_.span.iteration = iterationCount_++;
  auto gpuBuffer = xpti_.activityBuffers();
  if (gpuBuffer) {
    const auto stats = xpti_.processActivities(
        *gpuBuffer,
        [this, &logger](const pti_view_record_base* record) -> void {
          handlePtiActivity(record, logger);
        });
    LOG(INFO) << "Processed " << stats.activitiesCount << " GPU records ("
              << stats.buffersSize << " bytes)";
    LOGGER_OBSERVER_ADD_EVENT_COUNT(stats.activitiesCount);
  }
  for (auto& kv : userAnnotationsByStream_) {
    kv.second->log(logger);
  }
  userAnnotationsByStream_.clear();
}

void XpuptiActivityProfilerSession::processTrace(
    ActivityLogger& logger,
    libkineto::getLinkedActivityCallback get_linked_activity,
    int64_t captureWindowStartTime,
    int64_t captureWindowEndTime) {
  captureWindowStartTime_ = captureWindowStartTime;
  captureWindowEndTime_ = captureWindowEndTime;
  cpuActivity_ = get_linked_activity;
  processTrace(logger);
}

std::unique_ptr<libkineto::CpuTraceBuffer> XpuptiActivityProfilerSession::
    getTraceBuffer() {
  return std::make_unique<libkineto::CpuTraceBuffer>(std::move(traceBuffer_));
}

std::vector<libkineto::ResourceInfo> XpuptiActivityProfilerSession::
    getResourceInfos() {
  std::vector<libkineto::ResourceInfo> result;
  for (const auto& [device_id, sycl_queue_id] : resourceInfo_) {
    result.push_back(
        {.id = sycl_queue_id,
         .sortIndex = sycl_queue_id,
         .deviceId = device_id,
         .name = fmt::format("Stream {}", sycl_queue_id)});
  }
  resourceInfo_.clear();
  return result;
}

std::unordered_map<std::string, std::string> XpuptiActivityProfilerSession::
    getMetadata() {
  const char* version = ptiVersionString();
  return {
      {"xpupti_version",
       fmt::format("\"{}\"", version != nullptr ? version : "unknown")}};
}

void XpuptiActivityProfilerSession::pushCorrelationId(uint64_t id) {
  xpti_.pushCorrelationID(id, XpuptiActivityApi::CorrelationFlowType::Default);
}

void XpuptiActivityProfilerSession::popCorrelationId() {
  xpti_.popCorrelationID(XpuptiActivityApi::CorrelationFlowType::Default);
}

void XpuptiActivityProfilerSession::pushUserCorrelationId(uint64_t id) {
  xpti_.pushCorrelationID(id, XpuptiActivityApi::CorrelationFlowType::User);
}

void XpuptiActivityProfilerSession::popUserCorrelationId() {
  xpti_.popCorrelationID(XpuptiActivityApi::CorrelationFlowType::User);
}

void XpuptiActivityProfilerSession::enumDeviceUUIDs() {
  // So that the device of a record is its torch.xpu device index.
  for (const auto& device : enumerateXpuDevices(torchDeviceUuids_)) {
    if (const auto uuid = xpuDeviceUuid(device)) {
      deviceUUIDs_.push_back(*uuid);
    } else {
      LOG(WARNING) << "An XPU device has no UUID, so its records are shown on "
                      "device 0";
      deviceUUIDs_.push_back(XpuDeviceUuid{});
    }
  }
}

std::string XpuptiActivityProfilerSession::getDeviceProperties() {
  // Only device records name a device, so a session that traces none, as with
  // an empty XPU activity filter, describes no devices.
  constexpr ActivityType kDeviceRecordTypes[]{
      ActivityType::CONCURRENT_KERNEL,
      ActivityType::GPU_MEMCPY,
      ActivityType::GPU_MEMSET,
      ActivityType::XPU_SCOPE_PROFILER,
  };
  if (std::ranges::none_of(kDeviceRecordTypes, [this](ActivityType type) {
        return tracedTypes_.contains(type);
      })) {
    return {};
  }
  return getXpuDeviceProperties(torchDeviceUuids_);
}

DeviceIndex_t XpuptiActivityProfilerSession::getDeviceIdxFromUUID(
    const uint8_t deviceUUID[16]) {
  auto it = std::ranges::find_if(
      deviceUUIDs_, [deviceUUID](const XpuDeviceUuid& deviceUUIDinVec) {
        return std::equal(
            deviceUUIDinVec.begin(),
            deviceUUIDinVec.end(),
            deviceUUID,
            deviceUUID + 16);
      });
  if (it == deviceUUIDs_.end()) {
    std::cerr
        << "Warnings: Can't find the legal XPU device from the given UUID."
        << std::endl;
    return static_cast<DeviceIndex_t>(0);
  }
  return static_cast<DeviceIndex_t>(std::distance(deviceUUIDs_.begin(), it));
}

} // namespace KINETO_NAMESPACE
