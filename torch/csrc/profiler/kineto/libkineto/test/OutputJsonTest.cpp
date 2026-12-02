/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "include/Config.h"
#include "include/GenericTraceActivity.h"
#include "include/ThreadUtil.h"
#include "include/TraceSpan.h"
#include "src/ActivityTrace.h"
#include "src/output_json.h"
#include "test/TestUtils.h"

using namespace KINETO_NAMESPACE;
using namespace libkineto;

namespace {

// Exposes the protected finalizeTrace(endTime) overload so the test can flush a
// trace without constructing a Config / ActivityBuffers.
class TestableChromeTraceLogger : public ChromeTraceLogger {
 public:
  explicit TestableChromeTraceLogger(const std::string& file)
      : ChromeTraceLogger(file) {}
  using ChromeTraceLogger::finalizeTrace;
};

std::string readFile(const std::string& path) {
  std::ifstream f(path);
  return std::string(
      (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void addChromeFileProtocol(ActivityLoggerFactory& factory) {
  factory.addProtocol(
      "file", [](const std::string& url) -> std::unique_ptr<ActivityLogger> {
        return std::make_unique<ChromeTraceLogger>(url);
      });
}

// Write a trace containing a single CPU-op event with the given name, parse it
// back, and assert the trace is valid JSON and the name round-trips exactly.
void expectEventNameRoundTrips(const std::string& eventName) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");

  TraceSpan span(0, 0, "test_span");
  GenericTraceActivity act(span, ActivityType::CPU_OP, eventName);
  act.startTime = 100;
  act.endTime = 200;
  act.device = 0;
  act.resource = 0;

  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleGenericActivity(act);
  logger.finalizeTrace(/*endTime=*/300);

  nlohmann::json data;
  ASSERT_NO_THROW(data = nlohmann::json::parse(readFile(traceFile.path())));

  bool found = false;
  for (const auto& event : data["traceEvents"]) {
    if (event.contains("ph") && event["ph"] == "X" && event.contains("name") &&
        event["name"].get<std::string>() == eventName) {
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found) << "event name did not round-trip: " << eventName;
}

// Write a trace with one CONCURRENT_KERNEL GPU event linked to a
// record_param_comms CPU op carrying collective metadata, flush it, and parse
// the result. `quoted` selects whether string fields use the legacy RawJson
// path with surrounding double quotes or the typed path with bare values.
// Kineto must emit identical valid JSON either way.
nlohmann::json writeCollectiveTrace(bool quoted) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");

  TraceSpan span(0, 0, "test_span");
  GenericTraceActivity recordOp(
      span, ActivityType::CPU_OP, "record_param_comms");
  auto addStringMetadata = [&](std::string_view key, const std::string& value) {
    if (quoted) {
      recordOp.addMetadata(std::string{key}, "\"" + value + "\"");
    } else {
      recordOp.addMetadata(MetadataField<std::string>{key}, value);
    }
  };
  addStringMetadata("Collective name", "allreduce");
  addStringMetadata("dtype", "Float");
  addStringMetadata("Process Group Name", "0");
  addStringMetadata("Process Group Description", "default_pg");
  addStringMetadata("In split size", "[1, 2]");
  addStringMetadata("Out split size", "[3, 4]");
  addStringMetadata("Process Group Ranks", "[0, 1, 2, 3, 4, 5, 6, 7]");
  addStringMetadata("Input Tensors start", "[[4096, 8192]]");
  addStringMetadata("Output Tensors start", "[[12288]]");
  recordOp.addMetadata(MetadataField<int64_t>{"In msg nelems"}, int64_t{1024});
  recordOp.addMetadata(MetadataField<int64_t>{"Out msg nelems"}, int64_t{512});
  recordOp.addMetadata(MetadataField<int64_t>{"Group size"}, int64_t{8});
  recordOp.addMetadata(MetadataField<int64_t>{"Rank"}, int64_t{0});
  recordOp.addMetadata(MetadataField<int64_t>{"Src Rank"}, int64_t{1});
  recordOp.addMetadata(MetadataField<int64_t>{"Dst Rank"}, int64_t{2});
  recordOp.addMetadata(MetadataField<int64_t>{"Seq"}, int64_t{3});
  recordOp.addMetadata(MetadataField<uint64_t>{"Comms Id"}, uint64_t{4});

  GenericTraceActivity kernel(
      span, ActivityType::CONCURRENT_KERNEL, "nccl:all_reduce");
  kernel.startTime = 100;
  kernel.endTime = 200;
  kernel.device = 0;
  kernel.resource = 0;
  kernel.linked = &recordOp;

  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleActivity(kernel);
  logger.finalizeTrace(/*endTime=*/300);

  return nlohmann::json::parse(readFile(traceFile.path()));
}

// Return the "args" object of the single collective GPU-kernel event.
nlohmann::json collectiveArgs(const nlohmann::json& trace) {
  for (const auto& event : trace["traceEvents"]) {
    if (event.contains("name") && event["name"] == "nccl:all_reduce" &&
        event.contains("args")) {
      return event["args"];
    }
  }
  return nlohmann::json::object();
}

} // namespace

// Reproduces pytorch/pytorch#146900: with with_stack=True an event name can
// contain `"` (e.g. dynamo co_filenames like {"device": "cpu"}). The writer
// must JSON-escape those quotes so the trace stays valid JSON.
TEST(OutputJsonTest, EventNameWithQuotesProducesValidJson) {
  expectEventNameRoundTrips(
      R"({"device": "cpu", "dtype": "float32"}(12): run)");
}

TEST(OutputJsonTest, PlainEventNameIsUnchanged) {
  expectEventNameRoundTrips("aten::addmm");
}

TEST(OutputJsonTest, InstructionFlowIsAttachedToDurationSlices) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");
  TraceSpan span(0, 0, "test_span");

  GenericTraceActivity receive(span, ActivityType::MTIA_INSIGHT, "sdin r1, r2");
  receive.startTime = 100;
  receive.endTime = 200;
  receive.device = 10;
  receive.resource = 20;
  receive.flow.id = 123;
  receive.flow.type = kLinkAsyncCpuGpu;
  receive.flow.start = true;
  receive.addMetadataQuoted("event_type", "instruction_trace");

  GenericTraceActivity dispatch = receive;
  dispatch.startTime = 300;
  dispatch.endTime = 400;
  dispatch.resource = 21;
  dispatch.flow.start = false;

  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleGenericActivity(receive);
  logger.handleGenericActivity(dispatch);
  logger.finalizeTrace(/*endTime=*/500);

  const auto trace = nlohmann::json::parse(readFile(traceFile.path()));
  std::vector<nlohmann::json> slices;
  size_t standaloneFlows = 0;
  for (const auto& event : trace["traceEvents"]) {
    if (event.value("ph", "") == "s" || event.value("ph", "") == "f") {
      ++standaloneFlows;
    }
    if (event.value("name", "") == "sdin r1, r2") {
      slices.push_back(event);
    }
  }
  ASSERT_EQ(slices.size(), 2);
  EXPECT_EQ(slices[0]["bind_id"], 123);
  EXPECT_TRUE(slices[0]["flow_out"]);
  EXPECT_FALSE(slices[0].contains("flow_in"));
  EXPECT_EQ(slices[1]["bind_id"], 123);
  EXPECT_TRUE(slices[1]["flow_in"]);
  EXPECT_FALSE(slices[1].contains("flow_out"));
  EXPECT_EQ(standaloneFlows, 0);
}

TEST(OutputJsonTest, DisplayContainsThreadNameAndTID) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");
  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleResourceInfo(
      ResourceInfo{
          /*id=*/12345,
          /*sortIndex=*/0,
          /*deviceId=*/processId(),
          /*name=*/"worker",
          /*resourceType=*/ResourceType::HOST_THREAD},
      /*time=*/100);
  logger.finalizeTrace(/*endTime=*/300);

  const auto trace = nlohmann::json::parse(readFile(traceFile.path()));
  bool found = false;
  for (const auto& event : trace["traceEvents"]) {
    if (event.value("name", "") == "thread_name" &&
        event["args"].value("name", "") == "thread 12345 (worker)") {
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found);
}

// Collective strings arrive quoted from the legacy RawJson path and unquoted
// from the typed path. Kineto must strip and re-quote them so the GPU-kernel
// args and distributedInfo have identical string shapes.
TEST(OutputJsonTest, CollectiveMetadataToleratesQuotedAndUnquotedForms) {
  const nlohmann::json quoted = writeCollectiveTrace(/*quoted=*/true);
  const nlohmann::json unquoted = writeCollectiveTrace(/*quoted=*/false);

  const nlohmann::json expectedArgs = {
      {"Collective name", "allreduce"},
      {"In msg nelems", 1024},
      {"Out msg nelems", 512},
      {"Group size", 8},
      {"dtype", "Float"},
      {"Input Tensors start", "[[4096, 8192]]"},
      {"Output Tensors start", "[[12288]]"},
      {"In split size", "[1, 2]"},
      {"Out split size", "[3, 4]"},
      {"Process Group Name", "0"},
      {"Process Group Description", "default_pg"},
      {"Process Group Ranks", "[0, 1, 2, 3, 4, 5, 6, 7]"},
      {"Src Rank", 1},
      {"Dst Rank", 2},
      {"Seq", 3},
      {"Comms Id", 4},
  };
  const nlohmann::json expectedDistInfo = {
      {"backend", "nccl"},
      {"rank", 0},
      {"world_size", 8},
      {"pg_count", 1},
      {"pg_config",
       {{{"pg_name", "0"},
         {"pg_desc", "default_pg"},
         {"backend_config", "cuda:nccl"},
         {"pg_size", 8},
         {"ranks", "[0, 1, 2, 3, 4, 5, 6, 7]"}}}},
      {"nccl_version", "unknown"},
  };
  // Both input forms must normalize to the same collective args and
  // distributedInfo; only environment-specific fields (e.g. traceName) differ.
  EXPECT_EQ(collectiveArgs(quoted), expectedArgs);
  EXPECT_EQ(collectiveArgs(unquoted), expectedArgs);
  EXPECT_EQ(quoted["distributedInfo"], expectedDistInfo);
  EXPECT_EQ(unquoted["distributedInfo"], expectedDistInfo);
}

TEST(OutputJsonTest, ResourceInfoWithQuotesProducesValidJson) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("kineto_resource_info.", ".json");
  ResourceInfo info(0, 0, 0, R"(thread "with" quotes)");

  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleResourceInfo(info, 100);
  logger.finalizeTrace(/*endTime=*/300);

  std::ifstream f(traceFile.path());
  std::string jsonStr(
      (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  nlohmann::json data;
  ASSERT_NO_THROW(data = nlohmann::json::parse(jsonStr));

  bool found = false;
  for (const auto& event : data["traceEvents"]) {
    if (event.contains("ph") && event["ph"] == "M" && event.contains("name") &&
        event["name"] == "thread_name" && event.contains("args") &&
        event["args"].contains("name") &&
        event["args"]["name"].get<std::string>() == R"(thread "with" quotes)") {
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found);
}

TEST(OutputJsonTest, HardwareCountersUseDedicatedGpuCounterTrack) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");

  const int64_t timestamp = ChromeTraceBaseTime::singleton().get() + 123456;
  TraceSpan span(timestamp, 0, "test_span");
  GenericTraceActivity activity(
      span, ActivityType::HARDWARE_COUNTERS, "CUPTI PM Sampling");
  activity.startTime = timestamp;
  activity.endTime = timestamp + 1000;
  activity.device = 2;
  activity.resource = 7;
  activity.addCounterValue("sm__cycles_active.avg", 1.25);
  activity.addCounterValue("dram__bytes_read.sum", 2048.0);

  TestableChromeTraceLogger logger(traceFile.path());
  logger.handleTraceStart({}, "");
  logger.handleActivity(activity);
  logger.finalizeTrace(timestamp + 2000);

  const auto trace = nlohmann::json::parse(readFile(traceFile.path()));
  std::map<std::string, double> counters;
  for (const auto& event : trace["traceEvents"]) {
    if (event.value("ph", "") != "C" ||
        event.value("cat", "") != "hardware_counters") {
      continue;
    }

    EXPECT_EQ(event["pid"], "GPU 2 Counters");
    EXPECT_EQ(event["tid"], 7);
    EXPECT_DOUBLE_EQ(event["ts"].get<double>(), 123.456);
    ASSERT_TRUE(event.contains("args"));
    ASSERT_TRUE(event["args"].contains(""));
    counters.emplace(
        event["name"].get<std::string>(), event["args"][""].get<double>());
  }

  ASSERT_EQ(counters.size(), 2);
  EXPECT_DOUBLE_EQ(counters.at("sm__cycles_active.avg"), 1.25);
  EXPECT_DOUBLE_EQ(counters.at("dram__bytes_read.sum"), 2048.0);
}

TEST(OutputJsonTest, MissingDirectoryReportsWriteError) {
  const std::string bogusPath = "/kineto-test-nonexistent-dir/trace.json";

  TestableChromeTraceLogger logger(bogusPath);
  logger.handleTraceStart({}, "");
  logger.finalizeTrace(/*endTime=*/300);

  const auto error = logger.writeError();
  EXPECT_EQ(error, std::errc::no_such_file_or_directory) << error.message();
}

// A non-empty directory at the destination can be neither removed nor
// replaced, so the trace is written but the final rename fails.
TEST(OutputJsonTest, RenameFailureReportsWriteError) {
  namespace fs = std::filesystem;
  const fs::path destination = fs::temp_directory_path() /
      ("OutputJsonTest.rename." + std::to_string(processId()));
  fs::create_directories(destination / "blocker");

  TestableChromeTraceLogger logger(destination.string());
  logger.handleTraceStart({}, "");
  logger.finalizeTrace(/*endTime=*/300);
  const auto error = logger.writeError();

  std::error_code ignored;
  fs::remove_all(destination, ignored);
  fs::remove(destination.string() + ".tmp", ignored);
  EXPECT_TRUE(error) << "rename onto a non-empty directory was not reported";
}

// A failed save must raise and leave the trace intact for a retry.
TEST(OutputJsonTest, FailedSaveRaisesAndCanBeRetried) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");
  const std::string bogusPath = "/kineto-test-nonexistent-dir/trace.json";

  Config cfg;
  auto memLogger = std::make_unique<MemoryTraceLogger>(cfg);
  TraceSpan span(0, 0, "test_span");
  GenericTraceActivity act(span, ActivityType::CPU_OP, "retried_op");
  act.startTime = 100;
  act.endTime = 200;
  act.device = 0;
  act.resource = 0;
  memLogger->handleTraceStart({}, "");
  memLogger->handleGenericActivity(act);
  memLogger->finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 300);

  ActivityLoggerFactory factory;
  addChromeFileProtocol(factory);
  ActivityTrace trace(std::move(memLogger), factory);

  try {
    trace.save(bogusPath);
    FAIL() << "save to a missing directory did not throw";
  } catch (const std::system_error& e) {
    EXPECT_EQ(e.code(), std::errc::no_such_file_or_directory) << e.what();
    EXPECT_NE(std::string(e.what()).find(bogusPath), std::string::npos)
        << e.what();
  }

  trace.save(traceFile.path());
  const auto data = nlohmann::json::parse(readFile(traceFile.path()));
  bool found = false;
  for (const auto& event : data["traceEvents"]) {
    if (event.value("ph", "") == "X" &&
        event.value("name", "") == "retried_op") {
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found) << "retried save is missing the buffered event";
}

// Sync profiling buffers into MemoryTraceLogger.
// Overhead info must survive the replay on save.
TEST(OutputJsonTest, MemoryLoggerReplaysOverheadInfo) {
  const auto traceFile =
      libkineto::test::createTempTraceFile("OutputJsonTest.", ".json");

  Config cfg;
  auto memLogger = std::make_unique<MemoryTraceLogger>(cfg);
  memLogger->handleTraceStart({}, "");
  memLogger->handleOverheadInfo(
      ActivityLogger::OverheadInfo("XPU Overhead & Sync"), /*time=*/100);
  memLogger->finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 300);

  ActivityLoggerFactory factory;
  addChromeFileProtocol(factory);
  ActivityTrace trace(std::move(memLogger), factory);
  trace.save(traceFile.path());

  const auto data = nlohmann::json::parse(readFile(traceFile.path()));
  std::optional<std::string> laneName;
  for (const auto& event : data["traceEvents"]) {
    if (event.value("name", "") == "process_name" && event.contains("pid") &&
        event["pid"] == -1) {
      laneName = event.at("args").at("name").get<std::string>();
    }
  }
  EXPECT_EQ(laneName, "XPU Overhead & Sync");
}
