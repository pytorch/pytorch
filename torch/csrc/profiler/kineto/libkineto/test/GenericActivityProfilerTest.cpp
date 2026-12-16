/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <chrono>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "include/Config.h"
#include "include/output_base.h"
#include "src/ActivityBuffers.h"
#include "src/GenericActivityProfiler.h"
#include "test/MockActivitySubProfiler.h"

using namespace KINETO_NAMESPACE;
using namespace std::chrono;

namespace {

class OverheadInfoLogger : public ActivityLogger {
 public:
  std::vector<std::string> overheadLaneNames;

  void handleOverheadInfo(const OverheadInfo& info, int64_t) override {
    overheadLaneNames.push_back(info.name);
  }

  void handleDeviceInfo(const DeviceInfo&, int64_t) override {}
  void handleResourceInfo(const ResourceInfo&, int64_t) override {}
  void handleTraceSpan(const TraceSpan&) override {}
  void handleActivity(const ITraceActivity&) override {}
  void handleGenericActivity(const GenericTraceActivity&) override {}
  void handleTraceStart(
      const std::unordered_map<std::string, std::string>&,
      const std::string&) override {}
  void finalizeMemoryTrace(const std::string&, const Config&) override {}
  void finalizeTrace(const Config&, std::unique_ptr<ActivityBuffers>, int64_t)
      override {}
};

} // namespace

TEST(GenericActivityProfilerTest, FinalizeTraceLogsSessionOverheadLaneName) {
  Config cfg;
  cfg.validate(system_clock::now());

  std::deque<GenericTraceActivity> activities;
  auto child = std::make_unique<MockActivityProfiler>(activities);
  child->overhead_lane_name = "Mock Overhead";

  GenericActivityProfiler profiler(/*hasDeviceToTrace=*/false);
  profiler.addChildActivityProfiler(std::move(child));

  const auto now = system_clock::now();
  profiler.configure(cfg, now);
  profiler.startTrace(now);
  profiler.stopTrace(now);

  OverheadInfoLogger logger;
  profiler.processTrace(logger);

  EXPECT_EQ(
      logger.overheadLaneNames, std::vector<std::string>{"Mock Overhead"});
}
