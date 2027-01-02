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
#include "XpuptiProfilerMacros.h"

#include "Logger.h"
#include "time_since_epoch.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iostream>
#include <iterator>
#include <ostream>
#include <ranges>
#include <unordered_map>
#include <unordered_set>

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
  report_ = {};
  report_.firstError = errors_.size();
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
  reportErrors();
}

// errors_ holds a line per record, so it is summarized once per trace. The
// profiler collects during warmup on purpose, so records from warmup are only a
// debug note, and so are records from after the window ended. Records of the
// profiled steps that fell outside the window are a warning, and an error when
// they took the last device work. The other errors are routine.
void XpuptiActivityProfilerSession::reportErrors() {
  auto& counts = report_.counts;
  // Device work belongs where it was launched, wherever its device time
  // landed; without a launch record, where its device time started. A launch
  // kept inside the window outweighs one of the same work outside it.
  if (!report_.droppedDeviceWork.empty()) {
    auto& launches = report_.droppedLaunches;
    std::unordered_set<int64_t> dropped;
    for (const auto& work : report_.droppedDeviceWork) {
      dropped.insert(work.correlationId);
    }
    for (const auto& act : traceBuffer_.activities) {
      if (isLaunch(act->type()) && dropped.contains(act->correlationId())) {
        launches[act->correlationId()] = Phase::ProfiledSteps;
      }
    }
    for (const auto& work : report_.droppedDeviceWork) {
      const auto launch = launches.find(work.correlationId);
      const bool launched = launch != launches.end();
      // Without a launch, a device start after the window proves nothing: the
      // work may have been launched inside it and run late.
      const auto phase = launched    ? launch->second
          : work.startedBeforeWindow ? Phase::Warmup
                                     : Phase::ProfiledSteps;
      report_.unlaunchedWarmup += phase == Phase::Warmup && !launched;
      counts.of(phase).add(work.start, work.end, true);
    }
  }
  const auto describe = [&counts](const DroppedRecords& dropped) {
    return fmt::format(
        "{} of {} XPU trace records ({} of {} kernels, memory copies and "
        "fills)",
        dropped.records,
        counts.records,
        dropped.deviceWork,
        counts.deviceWork);
  };
  const auto window = fmt::format(
      "the profiling window [{}, {}] ns",
      captureWindowStartTime_,
      captureWindowEndTime_);
  const auto span = [&window](const DroppedRecords& dropped) {
    return fmt::format(
        "their times span [{}, {}] ns, against {}.",
        dropped.start,
        dropped.end,
        window);
  };
  const auto& warmup = counts.warmup;
  const auto& misplaced = counts.misplaced;
  const auto& afterWindow = counts.afterWindow;
  const auto deviceWorkLeft = counts.deviceWork - warmup.deviceWork -
      misplaced.deviceWork - afterWindow.deviceWork;
  if (warmup.records > 0) {
    // Without launch records, a device clock behind the host's looks like
    // warmup too; when that leaves no device work, it must not be silent.
    if (report_.unlaunchedWarmup > 0 && deviceWorkLeft == 0 &&
        misplaced.deviceWork == 0) {
      LOG(WARNING) << describe(warmup)
                   << " started before the profiling window and were dropped "
                      "as warmup; "
                   << span(warmup) << " No launch record confirms that "
                   << report_.unlaunchedWarmup
                   << " of them came from warmup, and the trace has no XPU "
                      "kernels, memory copies or fills. If the profiled steps "
                      "ran device work, the device and host clocks may "
                      "disagree.";
    } else {
      VLOG(0) << describe(warmup) << " came from warmup and were dropped; "
              << span(warmup);
    }
  }
  if (afterWindow.records > 0) {
    VLOG(0) << describe(afterWindow)
            << " came after the profiled steps and were dropped; "
            << span(afterWindow);
  }
  if (misplaced.records > 0) {
    const auto summary = fmt::format(
        "{} belong to the profiled steps but fell outside {}, and were "
        "dropped; their times span [{}, {}] ns. The device and host clocks "
        "may disagree, or device work was still running when the profiler "
        "stopped.",
        describe(misplaced),
        window,
        misplaced.start,
        misplaced.end);
    if (misplaced.deviceWork > 0 && deviceWorkLeft == 0) {
      std::string elsewhere;
      if (warmup.deviceWork > 0) {
        elsewhere +=
            fmt::format("; {} more came from warmup", warmup.deviceWork);
      }
      if (afterWindow.deviceWork > 0) {
        elsewhere += fmt::format(
            "; {} more came after the profiled steps", afterWindow.deviceWork);
      }
      LOG(ERROR) << summary
                 << " The trace has no XPU kernels, memory copies or fills"
                 << elsewhere << ".";
    } else {
      LOG(WARNING) << summary;
    }
  }
  const auto traceErrors = std::ranges::subrange(
      errors_.begin() + static_cast<std::ptrdiff_t>(report_.firstError),
      errors_.end());
  const auto isOther = [](const std::string& error) {
    return !error.starts_with(kOutsideWindowError);
  };
  if (const auto others = std::ranges::count_if(traceErrors, isOther);
      others > 0) {
    LOG(INFO) << others << " other XPU trace error(s), the first: "
              << *std::ranges::find_if(traceErrors, isOther);
  }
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
