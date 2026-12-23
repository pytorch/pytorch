/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiActivityProfilerSession.h"
#include "MetadataFieldCatalog.h"
#include "TraceSpan.h"
#include "XpuptiActivityApi.h"
#include "XpuptiProfilerMacros.h"

#include "Logger.h"
#include "time_since_epoch.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <iterator>
#include <ostream>
#include <ranges>
#include <string_view>
#include <tuple>
#include <utility>

#include <fmt/format.h>
#include <pti/pti_version.h>
#include <sycl/sycl.hpp>

namespace KINETO_NAMESPACE {

uint32_t XpuptiActivityProfilerSession::iterationCount_ = 0;
std::vector<DeviceUUIDsT> XpuptiActivityProfilerSession::deviceUUIDs_ = {};

// =========== Session Constructor ============= //
XpuptiActivityProfilerSession::XpuptiActivityProfilerSession(
    XpuptiActivityApi& xpti,
    const std::string& name,
    const libkineto::Config& config,
    const std::set<ActivityType>& activity_types)
    : xpti_(xpti),
      config_(config.clone()),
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
  collectiveWindows_.clear();
  collectiveEndsMax_.clear();
  cpuThreads_.clear();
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

void XpuptiActivityProfilerSession::setCpuActivities(
    const std::vector<const ITraceActivity*>& activities) {
  collectiveWindows_.clear();
  collectiveEndsMax_.clear();
  cpuThreads_.clear();
  std::vector<const ITraceActivity*> paramComms;
  std::vector<const ITraceActivity*> annotations;
  for (const auto* act : activities) {
    cpuThreads_.insert(act->resourceId());
    if (act->type() == ActivityType::USER_ANNOTATION) {
      annotations.push_back(act);
    } else if (
        act->type() == ActivityType::CPU_OP &&
        act->name() ==
            libkineto::CollectiveMetadataFields::kParamCommsCallName) {
      paramComms.push_back(act);
    }
  }

  // The annotation is "xccl:<op>" or "<op>", depending on the process group;
  // a record_param_comms without one (e.g. a wait) is not a collective call.
  // The outermost enclosed annotation names it: the earliest, then longest.
  auto threadAndStart = [](const ITraceActivity* act) {
    return std::pair{act->resourceId(), act->timestamp()};
  };
  std::ranges::sort(annotations, [](const auto* a, const auto* b) {
    return std::tuple{a->resourceId(), a->timestamp(), b->duration()} <
        std::tuple{b->resourceId(), b->timestamp(), a->duration()};
  });
  for (const auto* op : paramComms) {
    const int64_t thread = op->resourceId();
    const int64_t end = op->timestamp() + op->duration();
    for (auto it = std::ranges::lower_bound(
             annotations, threadAndStart(op), {}, threadAndStart);
         it != annotations.end() && (*it)->resourceId() == thread &&
         (*it)->timestamp() <= end;
         ++it) {
      if ((*it)->timestamp() + (*it)->duration() <= end) {
        collectiveWindows_.push_back(
            {.start = op->timestamp(),
             .end = end,
             .paramComms = op,
             .annotation = *it});
        break;
      }
    }
  }
  std::ranges::sort(collectiveWindows_, {}, &CollectiveWindow::start);
  collectiveEndsMax_.reserve(collectiveWindows_.size());
  for (const auto& window : collectiveWindows_) {
    collectiveEndsMax_.push_back(
        collectiveEndsMax_.empty()
            ? window.end
            : std::max(collectiveEndsMax_.back(), window.end));
  }
}

const XpuptiActivityProfilerSession::CollectiveWindow*
XpuptiActivityProfilerSession::collectiveQueuedAt(
    int64_t threadId,
    int64_t queuedTime) const {
  // Work queued from a thread with CPU ops belongs to that thread's ops.
  if (cpuThreads_.contains(threadId)) {
    return nullptr;
  }
  const auto firstAfter = std::ranges::upper_bound(
      collectiveWindows_, queuedTime, {}, &CollectiveWindow::start);
  const CollectiveWindow* match = nullptr;
  for (auto i = static_cast<size_t>(
           std::distance(collectiveWindows_.begin(), firstAfter));
       i > 0 && collectiveEndsMax_[i - 1] >= queuedTime;
       --i) {
    const auto& window = collectiveWindows_[i - 1];
    if (window.end >= queuedTime) {
      if (match != nullptr) {
        return nullptr;
      }
      match = &window;
    }
  }
  return match;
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
  if (!deviceUUIDs_.empty()) {
    return;
  }
  auto platform_list = sycl::platform::get_platforms();
  // Enumerated GPU devices from the specific platform.
  for (const auto& platform : platform_list) {
    if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) {
      continue;
    }
    auto device_list = platform.get_devices();
    for (const auto& device : device_list) {
      if (device.is_gpu()) {
        if (device.has(sycl::aspect::ext_intel_device_info_uuid)) {
          deviceUUIDs_.push_back(
              device.get_info<sycl::ext::intel::info::device::uuid>());
        } else {
          std::cerr
              << "Warnings: UUID is not supported for this XPU device. The device index of records will be 0."
              << std::endl;
          deviceUUIDs_.push_back(DeviceUUIDsT{});
        }
      }
    }
  }
}

DeviceIndex_t XpuptiActivityProfilerSession::getDeviceIdxFromUUID(
    const uint8_t deviceUUID[16]) {
  auto it = std::ranges::find_if(
      deviceUUIDs_, [deviceUUID](const DeviceUUIDsT& deviceUUIDinVec) {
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
