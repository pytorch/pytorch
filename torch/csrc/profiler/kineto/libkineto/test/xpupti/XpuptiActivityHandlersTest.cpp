/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "include/MetadataFieldCatalog.h"
#include "include/output_base.h"
#include "src/ActivityBuffers.h"
#include "src/Logger.h"
#include "src/LoggerCollector.h" // empty with USE_GOOGLE_LOG
#include "src/plugin/xpupti/XpuptiActivityApi.h"
#include "src/plugin/xpupti/XpuptiActivityProfilerSession.h"

#include "src/plugin/xpupti/XpuptiProfilerMacros.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace KN = KINETO_NAMESPACE;
using namespace libkineto;

// Tests below pass &record._view_kind as a pti_view_record_base* (the handler
// casts it back by view kind, the PTI C-API idiom). That is only valid if the
// base record is the first member -- enforce it at compile time.
static_assert(
    offsetof(pti_view_record_api, _view_kind) == 0,
    "base record must be first member");
static_assert(
    offsetof(KN::pti_view_record_kernel_t, _view_kind) == 0,
    "base record must be first member");
static_assert(
    offsetof(KN::pti_view_record_memcpy_t, _view_kind) == 0,
    "base record must be first member");
static_assert(
    offsetof(KN::pti_view_record_memfill_t, _view_kind) == 0,
    "base record must be first member");
static_assert(
    offsetof(KN::pti_view_record_memcpy_p2p_t, _view_kind) == 0,
    "base record must be first member");
static_assert(
    offsetof(pti_view_record_overhead, _view_kind) == 0,
    "base record must be first member");

// Mock XpuptiActivityApi that delivers hand-crafted PTI records
// through the virtual processActivities without needing PTI runtime.
class MockXpuptiActivityApi : public KN::XpuptiActivityApi {
 public:
  std::vector<const pti_view_record_base*> records;

  std::unique_ptr<KN::XpuptiActivityBufferMap> activityBuffers() override {
    // Return a non-null map so processTrace enters the processing path.
    return std::make_unique<KN::XpuptiActivityBufferMap>();
  }

  KN::ActivitiesStats processActivities(
      KN::XpuptiActivityBufferMap&,
      const std::function<void(const pti_view_record_base*)>& handler)
      override {
    for (auto* record : records) {
      handler(record);
    }
    return {.activitiesCount = records.size(), .buffersSize = 0};
  }
};

// Minimal ActivityLogger that captures logged GenericTraceActivity objects.
class MockActivityLogger : public ActivityLogger {
 public:
  std::vector<const GenericTraceActivity*> logged_activities;

  void handleDeviceInfo(const DeviceInfo&, int64_t) override {}
  void handleResourceInfo(const ResourceInfo&, int64_t) override {}
  void handleOverheadInfo(const OverheadInfo&, int64_t) override {}
  void handleTraceSpan(const TraceSpan&) override {}

  void handleActivity(const ITraceActivity&) override {}

  void handleGenericActivity(const GenericTraceActivity& activity) override {
    logged_activities.push_back(&activity);
  }

  void handleTraceStart(
      const std::unordered_map<std::string, std::string>&,
      const std::string&) override {}

  void finalizeMemoryTrace(const std::string&, const Config&) override {}

  void finalizeTrace(
      const Config&,
      std::unique_ptr<KINETO_NAMESPACE::ActivityBuffers>,
      int64_t) override {}
};

class XpuptiActivityHandlersTest : public ::testing::Test {
 protected:
  MockXpuptiActivityApi mockApi_;
  MockActivityLogger logger_;
  Config config_;
  // What a full XPU session collects: both host views plus device work. A test
  // that needs a view filtered out erases it before building the session.
  // The session keeps a reference to this set, so it must outlive the session.
  std::set<ActivityType> activityTypes_ = {
      ActivityType::COLLECTIVE_COMM,
      ActivityType::XPU_SYNC,
      ActivityType::XPU_RUNTIME,
      ActivityType::XPU_DRIVER,
      ActivityType::CONCURRENT_KERNEL,
      ActivityType::GPU_MEMCPY,
      ActivityType::GPU_MEMSET};

  // Processes all records in mockApi_ through the handler pipeline and returns
  // the session, so both the trace buffer and the lane (ResourceInfo) state it
  // built can be inspected.
  std::unique_ptr<KN::XpuptiActivityProfilerSession> processAndGetSession(
      int64_t windowStart = 0,
      int64_t windowEnd = 1000) {
    auto session = std::make_unique<KN::XpuptiActivityProfilerSession>(
        mockApi_, "__test_profiler__", config_, activityTypes_);
    session->processTrace(
        logger_,
        [](int64_t) -> const ITraceActivity* { return nullptr; },
        windowStart,
        windowEnd);
    return session;
  }

  std::unique_ptr<CpuTraceBuffer> processAndGetTrace(
      int64_t windowStart = 0,
      int64_t windowEnd = 1000) {
    return processAndGetSession(windowStart, windowEnd)->getTraceBuffer();
  }
};

TEST_F(XpuptiActivityHandlersTest, SessionMetadataIncludesPtiVersion) {
  Config config;
  std::set<ActivityType> activity_types = {ActivityType::COLLECTIVE_COMM};
  KN::XpuptiActivityProfilerSession session(
      mockApi_, "__test_profiler__", config, activity_types);

  const auto metadata = session.getMetadata();
  ASSERT_TRUE(metadata.contains("xpupti_version"));
  EXPECT_FALSE(metadata.at("xpupti_version").empty());
}

// --- Communication Activity Tests ---

TEST_F(XpuptiActivityHandlersTest, CommunicationActivityHasXcclPrefix) {
  pti_view_record_comms comms_record{};
  comms_record._view_kind._view_kind = PTI_VIEW_COMMUNICATION;
  comms_record._name = "allreduce";
  comms_record._start_timestamp = 100;
  comms_record._end_timestamp = 200;
  comms_record._process_id = 1;
  comms_record._thread_id = 42;
  comms_record._communicator_id = 7;

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&comms_record));

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.name(), "xccl::allreduce");
  EXPECT_EQ(activity.type(), ActivityType::COLLECTIVE_COMM);
}

TEST_F(XpuptiActivityHandlersTest, CommunicationActivityFields) {
  pti_view_record_comms comms_record{};
  comms_record._view_kind._view_kind = PTI_VIEW_COMMUNICATION;
  comms_record._name = "broadcast";
  comms_record._start_timestamp = 300;
  comms_record._end_timestamp = 500;
  comms_record._process_id = 10;
  comms_record._thread_id = 77;
  comms_record._communicator_id = 99;

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&comms_record));

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.timestamp(), 300);
  EXPECT_EQ(activity.duration(), 200);
  EXPECT_EQ(activity.deviceId(), 10);
  EXPECT_EQ(activity.resourceId(), 77);
  EXPECT_EQ(activity.getThreadId(), 77);
  EXPECT_EQ(activity.getMetadataValue("Communicator_id"), "99");
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kCommunicatorId),
      std::optional<uint64_t>{99});
}

TEST_F(XpuptiActivityHandlersTest, CommunicationActivityOutOfRange) {
  pti_view_record_comms comms_record{};
  comms_record._view_kind._view_kind = PTI_VIEW_COMMUNICATION;
  comms_record._name = "allgather";
  comms_record._start_timestamp = 2000;
  comms_record._end_timestamp = 3000;
  comms_record._process_id = 1;
  comms_record._thread_id = 1;
  comms_record._communicator_id = 1;

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&comms_record));

  auto traceBuffer = processAndGetTrace(100, 500);
  EXPECT_EQ(traceBuffer->activities.size(), 0);
}

// --- Synchronization Activity Tests ---

TEST_F(XpuptiActivityHandlersTest, SynchronizationActivityDeviceIsNegativeOne) {
  pti_view_record_synchronization sync_record{};
  sync_record._view_kind._view_kind = PTI_VIEW_DEVICE_SYNCHRONIZATION;
  sync_record._synch_type = PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_EVENT;
  sync_record._start_timestamp = 100;
  sync_record._end_timestamp = 200;
  sync_record._thread_id = 55;
  sync_record._correlation_id = 1;
  sync_record._api_id = 84; // zeEventHostSynchronize_id
  sync_record._api_group =
      static_cast<pti_api_group_id>(1); // PTI_API_GROUP_LEVELZERO

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&sync_record));

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.deviceId(), -1);
  EXPECT_EQ(activity.type(), ActivityType::XPU_SYNC);
}

TEST_F(XpuptiActivityHandlersTest, SynchronizationActivityMetadata) {
  pti_view_record_synchronization sync_record{};
  sync_record._view_kind._view_kind = PTI_VIEW_DEVICE_SYNCHRONIZATION;
  sync_record._synch_type = PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_FENCE;
  sync_record._context_handle = nullptr;
  sync_record._queue_handle = nullptr;
  sync_record._event_handle = nullptr;
  sync_record._start_timestamp = 400;
  sync_record._end_timestamp = 600;
  sync_record._thread_id = 88;
  sync_record._correlation_id = 5;
  sync_record._number_wait_events = 3;
  sync_record._return_code = 0;
  sync_record._api_id = 84; // zeEventHostSynchronize_id
  sync_record._api_group =
      static_cast<pti_api_group_id>(1); // PTI_API_GROUP_LEVELZERO

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&sync_record));

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.timestamp(), 400);
  EXPECT_EQ(activity.duration(), 200);
  EXPECT_EQ(activity.resourceId(), 88);
  EXPECT_EQ(activity.getMetadataValue("Type"), "HOST_FENCE");
  EXPECT_EQ(activity.getMetadataValue("Number_wait_events"), "3");
  EXPECT_EQ(activity.getMetadataValue("Return_code"), "0");
  EXPECT_EQ(activity.getMetadataValue("correlation"), "5");
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kNumberWaitEvents),
      std::optional<uint64_t>{3});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kReturnCode),
      std::optional<int64_t>{0});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kCorrelation),
      std::optional<uint64_t>{5});
}

TEST_F(XpuptiActivityHandlersTest, ZeroDurationMemoryCopyOmitsBandwidth) {
  KN::pti_view_record_memcpy_t memory_record{};
  memory_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY;
  memory_record._name = "zeCommandListAppendMemoryCopy(M2D)";
  memory_record._start_timestamp = 100;
  memory_record._end_timestamp = 100;
  memory_record._thread_id = 7;
  memory_record._correlation_id = 11;
  memory_record._sycl_queue_id = 3;
  memory_record._mem_op_id = 4;
  memory_record._bytes = 1024;

  mockApi_.records.push_back(&memory_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kBytes),
      std::optional<uint64_t>{1024});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kMemoryBandwidthGbps),
      std::nullopt);
  EXPECT_EQ(
      activity.metadataJson().find(
          XpuMetadataFields::kMemoryBandwidthGbps.name),
      std::string::npos);
}

// --- Hardware engine metadata tests ---

TEST_F(XpuptiActivityHandlersTest, KernelActivityExposesEngineIds) {
  KN::pti_view_record_kernel_t kernel_record{};
  kernel_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_KERNEL;
  kernel_record._name = "test_kernel";
  kernel_record._start_timestamp = 100;
  kernel_record._end_timestamp = 200;
  kernel_record._thread_id = 7;
  kernel_record._correlation_id = 21;
  kernel_record._sycl_queue_id = 64;
  kernel_record._kernel_id = 1;
  kernel_record._engine_ordinal = 0;
  kernel_record._engine_index = 2;

  mockApi_.records.push_back(&kernel_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.type(), ActivityType::CONCURRENT_KERNEL);
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kEngineOrdinal),
      std::optional<uint64_t>{0});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kEngineIndex),
      std::optional<uint64_t>{2});
}

TEST_F(XpuptiActivityHandlersTest, MemoryCopyActivityExposesEngineIds) {
  KN::pti_view_record_memcpy_t memory_record{};
  memory_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY;
  memory_record._name = "zeCommandListAppendMemoryCopy(M2D)";
  memory_record._start_timestamp = 100;
  memory_record._end_timestamp = 200;
  memory_record._thread_id = 7;
  memory_record._correlation_id = 22;
  memory_record._sycl_queue_id = 64;
  memory_record._mem_op_id = 4;
  memory_record._bytes = 1024;
  memory_record._engine_ordinal = 1;
  memory_record._engine_index = 3;

  mockApi_.records.push_back(&memory_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.type(), ActivityType::GPU_MEMCPY);
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kEngineOrdinal),
      std::optional<uint64_t>{1});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kEngineIndex),
      std::optional<uint64_t>{3});
}

TEST_F(XpuptiActivityHandlersTest, SwimLanesStayPerSyclQueueNotPerEngine) {
  // A kernel on a compute engine and a copy on a copy engine, both submitted to
  // the SAME SYCL queue, must share one swim lane named after that queue.
  // Engine identity belongs in metadata; CUDA groups lanes by stream likewise.
  KN::pti_view_record_kernel_t kernel_record{};
  kernel_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_KERNEL;
  kernel_record._name = "test_kernel";
  kernel_record._start_timestamp = 100;
  kernel_record._end_timestamp = 200;
  kernel_record._thread_id = 7;
  kernel_record._correlation_id = 31;
  kernel_record._sycl_queue_id = 64;
  kernel_record._kernel_id = 1;
  kernel_record._engine_ordinal = 0;
  kernel_record._engine_index = 0;

  KN::pti_view_record_memcpy_t memory_record{};
  memory_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY;
  memory_record._name = "zeCommandListAppendMemoryCopy(M2D)";
  memory_record._start_timestamp = 300;
  memory_record._end_timestamp = 400;
  memory_record._thread_id = 7;
  memory_record._correlation_id = 32;
  memory_record._sycl_queue_id = 64;
  memory_record._mem_op_id = 2;
  memory_record._bytes = 1024;
  memory_record._engine_ordinal = 1;
  memory_record._engine_index = 0;

  mockApi_.records.push_back(&kernel_record._view_kind);
  mockApi_.records.push_back(&memory_record._view_kind);

  auto session = processAndGetSession();
  auto traceBuffer = session->getTraceBuffer();
  ASSERT_EQ(traceBuffer->activities.size(), 2);
  EXPECT_EQ(traceBuffer->activities[0]->resourceId(), 64);
  EXPECT_EQ(traceBuffer->activities[1]->resourceId(), 64);
  // The stream metadata is the same SYCL queue id the lane is keyed by.
  EXPECT_EQ(
      traceBuffer->activities[0]->getMetadataValue(XpuMetadataFields::kStream),
      std::optional<int64_t>{64});
  EXPECT_EQ(
      traceBuffer->activities[1]->getMetadataValue(XpuMetadataFields::kStream),
      std::optional<int64_t>{64});

  const auto resourceInfos = session->getResourceInfos();
  ASSERT_EQ(resourceInfos.size(), 1);
  EXPECT_EQ(resourceInfos[0].id, 64);
  EXPECT_EQ(resourceInfos[0].name, "Stream 64");
}

TEST_F(XpuptiActivityHandlersTest, SynchronizationAllTypes) {
  struct SyncTypeTestCase {
    pti_view_synchronization_type type;
    std::string expected_name;
  };
  std::vector<SyncTypeTestCase> cases = {
      {PTI_VIEW_SYNCHRONIZATION_TYPE_UNKNOWN, "UNKNOWN"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_GPU_BARRIER_EXECUTION,
       "GPU_BARRIER_EXECUTION"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_GPU_BARRIER_MEMORY, "GPU_BARRIER_MEMORY"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_FENCE, "HOST_FENCE"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_EVENT, "HOST_EVENT"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_COMMAND_LIST, "HOST_COMMAND_LIST"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_COMMAND_QUEUE, "HOST_COMMAND_QUEUE"},
      {PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_DEVICE, "HOST_DEVICE"},
  };

  for (const auto& tc : cases) {
    mockApi_.records.clear();

    pti_view_record_synchronization sync_record{};
    sync_record._view_kind._view_kind = PTI_VIEW_DEVICE_SYNCHRONIZATION;
    sync_record._synch_type = tc.type;
    sync_record._start_timestamp = 100;
    sync_record._end_timestamp = 200;
    sync_record._thread_id = 1;
    sync_record._correlation_id = 1;
    sync_record._api_id = 84; // zeEventHostSynchronize_id
    sync_record._api_group =
        static_cast<pti_api_group_id>(1); // PTI_API_GROUP_LEVELZERO

    mockApi_.records.push_back(
        reinterpret_cast<const pti_view_record_base*>(&sync_record));

    auto traceBuffer = processAndGetTrace();
    ASSERT_EQ(traceBuffer->activities.size(), 1)
        << "Failed for type: " << tc.expected_name;

    auto& activity = *traceBuffer->activities[0];
    EXPECT_EQ(activity.getMetadataValue("Type"), tc.expected_name)
        << "Wrong string for synchronization type " << tc.type;
  }
}

TEST_F(XpuptiActivityHandlersTest, SynchronizationActivityOutOfRange) {
  pti_view_record_synchronization sync_record{};
  sync_record._view_kind._view_kind = PTI_VIEW_DEVICE_SYNCHRONIZATION;
  sync_record._synch_type = PTI_VIEW_SYNCHRONIZATION_TYPE_HOST_FENCE;
  sync_record._start_timestamp = 50;
  sync_record._end_timestamp = 80;
  sync_record._thread_id = 1;
  sync_record._correlation_id = 1;
  sync_record._api_id = 84; // zeEventHostSynchronize_id
  sync_record._api_group =
      static_cast<pti_api_group_id>(1); // PTI_API_GROUP_LEVELZERO

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&sync_record));

  auto traceBuffer = processAndGetTrace(100, 500);
  EXPECT_EQ(traceBuffer->activities.size(), 0);
}

// --- ac2g flow role tests ---

// A SYCL "submit" (XPU_RUNTIME), its nested Level Zero append (XPU_DRIVER) and
// the resulting device kernel all share one correlation id. While both host
// views are collected, only the runtime record (source) and the kernel record
// (destination) may be ac2g flow endpoints. The driver record must then carry
// no flow, otherwise Perfetto draws a
// redundant host->host arrow from the runtime "submit" slice to its nested ze*
// child. Uses _api_id/_api_group 84/LEVELZERO for the api records so
// ptiViewGetApiIdName() resolves a name (same as the synchronization tests).
TEST_F(
    XpuptiActivityHandlersTest,
    DriverRecordCarriesNoFlowKernelAndRuntimeDo) {
  constexpr uint32_t kCorrelationId = 42;

  pti_view_record_api runtime_record{};
  runtime_record._view_kind._view_kind = PTI_VIEW_RUNTIME_API;
  runtime_record._start_timestamp = 100;
  runtime_record._end_timestamp = 150;
  runtime_record._process_id = 1;
  runtime_record._thread_id = 7;
  runtime_record._correlation_id = kCorrelationId;
  runtime_record._api_id = 84;
  runtime_record._api_group = static_cast<pti_api_group_id>(1);

  pti_view_record_api driver_record{};
  driver_record._view_kind._view_kind = PTI_VIEW_DRIVER_API;
  driver_record._start_timestamp = 110;
  driver_record._end_timestamp = 140;
  driver_record._process_id = 1;
  driver_record._thread_id = 7;
  driver_record._correlation_id = kCorrelationId;
  driver_record._api_id = 84;
  driver_record._api_group = static_cast<pti_api_group_id>(1);

  KN::pti_view_record_kernel_t kernel_record{};
  kernel_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_KERNEL;
  kernel_record._name = "gemm_kernel";
  kernel_record._start_timestamp = 200;
  kernel_record._end_timestamp = 260;
  kernel_record._thread_id = 7;
  kernel_record._correlation_id = kCorrelationId;
  kernel_record._sycl_queue_id = 3;
  kernel_record._kernel_id = 9;

  mockApi_.records.push_back(&runtime_record._view_kind);
  mockApi_.records.push_back(&driver_record._view_kind);
  mockApi_.records.push_back(&kernel_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 3);

  auto& runtime_activity = *traceBuffer->activities[0];
  EXPECT_EQ(runtime_activity.type(), ActivityType::XPU_RUNTIME);
  EXPECT_EQ(runtime_activity.flowId(), kCorrelationId);
  EXPECT_EQ(runtime_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_TRUE(runtime_activity.flowStart());

  auto& driver_activity = *traceBuffer->activities[1];
  EXPECT_EQ(driver_activity.type(), ActivityType::XPU_DRIVER);
  // The regression: no flow endpoint on the driver record (id stays 0, so
  // output_json's `flowId() > 0` guard emits no link -> no redundant arrow).
  EXPECT_EQ(driver_activity.flowId(), 0);
  EXPECT_FALSE(driver_activity.flowStart());
  // Id and type must be set together: an id with type 0 reaches
  // handleGenericLink(), which logs "Unknown flow type" per record.
  EXPECT_EQ(driver_activity.flowType(), 0);

  auto& kernel_activity = *traceBuffer->activities[2];
  EXPECT_EQ(kernel_activity.type(), ActivityType::CONCURRENT_KERNEL);
  EXPECT_EQ(kernel_activity.flowId(), kCorrelationId);
  EXPECT_EQ(kernel_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_FALSE(kernel_activity.flowStart());
}

// With the runtime view filtered out, the ze* record is the only host record
// left for that correlation id, so it takes over as the flow source -- the
// device work keeps its CPU->GPU arrow instead of losing it to the filter.
TEST_F(
    XpuptiActivityHandlersTest,
    DriverRecordIsFlowSourceWhenRuntimeNotTraced) {
  constexpr uint32_t kCorrelationId = 43;

  pti_view_record_api driver_record{};
  driver_record._view_kind._view_kind = PTI_VIEW_DRIVER_API;
  driver_record._start_timestamp = 110;
  driver_record._end_timestamp = 140;
  driver_record._process_id = 1;
  driver_record._thread_id = 7;
  driver_record._correlation_id = kCorrelationId;
  driver_record._api_id = 84;
  driver_record._api_group = static_cast<pti_api_group_id>(1);

  KN::pti_view_record_kernel_t kernel_record{};
  kernel_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_KERNEL;
  kernel_record._name = "gemm_kernel";
  kernel_record._start_timestamp = 200;
  kernel_record._end_timestamp = 260;
  kernel_record._thread_id = 7;
  kernel_record._correlation_id = kCorrelationId;
  kernel_record._sycl_queue_id = 3;
  kernel_record._kernel_id = 9;

  mockApi_.records.push_back(&driver_record._view_kind);
  mockApi_.records.push_back(&kernel_record._view_kind);

  activityTypes_.erase(ActivityType::XPU_RUNTIME);
  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 2);

  auto& driver_activity = *traceBuffer->activities[0];
  EXPECT_EQ(driver_activity.type(), ActivityType::XPU_DRIVER);
  EXPECT_EQ(driver_activity.flowId(), kCorrelationId);
  EXPECT_EQ(driver_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_TRUE(driver_activity.flowStart());

  auto& kernel_activity = *traceBuffer->activities[1];
  EXPECT_EQ(kernel_activity.type(), ActivityType::CONCURRENT_KERNEL);
  EXPECT_EQ(kernel_activity.flowId(), kCorrelationId);
  EXPECT_EQ(kernel_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_FALSE(kernel_activity.flowStart());
}

// Memcpy and memset are device-side work like kernels, so they are flow
// destinations too. Each carries its own correlation id, matching one submit.
TEST_F(XpuptiActivityHandlersTest, MemcpyAndMemsetRecordsAreFlowDestinations) {
  constexpr uint32_t kMemcpyCorrelationId = 51;
  constexpr uint32_t kMemsetCorrelationId = 52;

  KN::pti_view_record_memcpy_t memcpy_record{};
  memcpy_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY;
  memcpy_record._name = "zeCommandListAppendMemoryCopy";
  memcpy_record._start_timestamp = 200;
  memcpy_record._end_timestamp = 240;
  memcpy_record._thread_id = 7;
  memcpy_record._correlation_id = kMemcpyCorrelationId;
  memcpy_record._sycl_queue_id = 3;
  memcpy_record._bytes = 4096;
  memcpy_record._memcpy_type = PTI_VIEW_MEMCPY_TYPE_H2D;
  memcpy_record._mem_src = PTI_VIEW_MEMORY_TYPE_HOST;
  memcpy_record._mem_dst = PTI_VIEW_MEMORY_TYPE_DEVICE;

  KN::pti_view_record_memfill_t memset_record{};
  memset_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_FILL;
  memset_record._name = "zeCommandListAppendMemoryFill";
  memset_record._start_timestamp = 300;
  memset_record._end_timestamp = 330;
  memset_record._thread_id = 7;
  memset_record._correlation_id = kMemsetCorrelationId;
  memset_record._sycl_queue_id = 3;
  memset_record._bytes = 1024;
  memset_record._mem_type = PTI_VIEW_MEMORY_TYPE_DEVICE;
  memset_record._value_for_set = 0;

  mockApi_.records.push_back(&memcpy_record._view_kind);
  mockApi_.records.push_back(&memset_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 2);

  auto& memcpy_activity = *traceBuffer->activities[0];
  EXPECT_EQ(memcpy_activity.type(), ActivityType::GPU_MEMCPY);
  EXPECT_EQ(memcpy_activity.flowId(), kMemcpyCorrelationId);
  EXPECT_EQ(memcpy_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_FALSE(memcpy_activity.flowStart());

  auto& memset_activity = *traceBuffer->activities[1];
  EXPECT_EQ(memset_activity.type(), ActivityType::GPU_MEMSET);
  EXPECT_EQ(memset_activity.flowId(), kMemsetCorrelationId);
  EXPECT_EQ(memset_activity.flowType(), kLinkAsyncCpuGpu);
  EXPECT_FALSE(memset_activity.flowStart());
}

TEST_F(XpuptiActivityHandlersTest, PeerToPeerMemcpyIsGpuMemcpy) {
  constexpr uint32_t kCorrelationId = 53;

  KN::pti_view_record_memcpy_p2p_t p2p_record{};
  p2p_record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY_P2P;
  p2p_record._name = "zeCommandListAppendMemoryCopy(D2D - P2P)";
  p2p_record._start_timestamp = 200;
  p2p_record._end_timestamp = 240;
  p2p_record._thread_id = 7;
  p2p_record._correlation_id = kCorrelationId;
  p2p_record._sycl_queue_id = 3;
  p2p_record._mem_op_id = 5;
  p2p_record._bytes = 4096;
  p2p_record._memcpy_type = PTI_VIEW_MEMCPY_TYPE_D2D;
  p2p_record._mem_src = PTI_VIEW_MEMORY_TYPE_DEVICE;
  p2p_record._mem_dst = PTI_VIEW_MEMORY_TYPE_DEVICE;

  mockApi_.records.push_back(&p2p_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.type(), ActivityType::GPU_MEMCPY);
  EXPECT_EQ(activity.name(), "Memcpy D2D (Device -> Device)");
  EXPECT_EQ(activity.resourceId(), 3);
  EXPECT_EQ(activity.flowId(), kCorrelationId);
  EXPECT_FALSE(activity.flowStart());
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kBytes),
      std::optional<uint64_t>{4096});
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kFromDevice),
      std::optional<int64_t>{activity.deviceId()});
  EXPECT_TRUE(
      activity.getMetadataValue(XpuMetadataFields::kToDevice).has_value());
}

// --- Overhead Activity Tests ---

TEST_F(XpuptiActivityHandlersTest, OverheadActivityReportsApiId) {
  pti_view_record_overhead overhead_record{};
  overhead_record._view_kind._view_kind = PTI_VIEW_COLLECTION_OVERHEAD;
  overhead_record._overhead_kind = PTI_VIEW_OVERHEAD_KIND_TIME;
  overhead_record._overhead_start_timestamp_ns = 100;
  overhead_record._overhead_end_timestamp_ns = 200;
  overhead_record._overhead_thread_id = 42;
  overhead_record._overhead_duration_ns = 50;
  overhead_record._overhead_count = 1;
  overhead_record._api_id = zeEventHostSynchronize_id;

  mockApi_.records.push_back(&overhead_record._view_kind);

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 1);

  auto& activity = *traceBuffer->activities[0];
  EXPECT_EQ(activity.type(), ActivityType::OVERHEAD);
  EXPECT_EQ(activity.name(), "Instrumentation");
  EXPECT_EQ(
      activity.getMetadataValue(XpuMetadataFields::kOverheadApiId),
      std::optional<uint64_t>{zeEventHostSynchronize_id});
}

// --- Mixed dispatch test ---

TEST_F(XpuptiActivityHandlersTest, MixedCommunicationAndSynchronization) {
  pti_view_record_comms comms_record{};
  comms_record._view_kind._view_kind = PTI_VIEW_COMMUNICATION;
  comms_record._name = "reduce_scatter";
  comms_record._start_timestamp = 100;
  comms_record._end_timestamp = 200;
  comms_record._process_id = 1;
  comms_record._thread_id = 10;
  comms_record._communicator_id = 5;

  pti_view_record_synchronization sync_record{};
  sync_record._view_kind._view_kind = PTI_VIEW_DEVICE_SYNCHRONIZATION;
  sync_record._synch_type = PTI_VIEW_SYNCHRONIZATION_TYPE_GPU_BARRIER_EXECUTION;
  sync_record._start_timestamp = 300;
  sync_record._end_timestamp = 400;
  sync_record._thread_id = 20;
  sync_record._correlation_id = 2;
  sync_record._api_id = 84; // zeEventHostSynchronize_id
  sync_record._api_group =
      static_cast<pti_api_group_id>(1); // PTI_API_GROUP_LEVELZERO

  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&comms_record));
  mockApi_.records.push_back(
      reinterpret_cast<const pti_view_record_base*>(&sync_record));

  auto traceBuffer = processAndGetTrace();
  ASSERT_EQ(traceBuffer->activities.size(), 2);

  auto& comms_activity = *traceBuffer->activities[0];
  EXPECT_EQ(comms_activity.name(), "xccl::reduce_scatter");
  EXPECT_EQ(comms_activity.type(), ActivityType::COLLECTIVE_COMM);

  auto& sync_activity = *traceBuffer->activities[1];
  EXPECT_EQ(sync_activity.deviceId(), -1);
  EXPECT_EQ(sync_activity.type(), ActivityType::XPU_SYNC);
  EXPECT_EQ(sync_activity.getMetadataValue("Type"), "GPU_BARRIER_EXECUTION");
}

// --- Profiling window report tests ---
// They read the log through LoggerCollector, which does not exist under glog.
#if !USE_GOOGLE_LOG

// Captures what the session logs while it is alive, VLOG(0) included.
class LogCapture {
 public:
  LogCapture() : verboseLevel_(KN::Logger::verboseLogLevel()) {
    KN::Logger::setVerboseLogLevel(0);
    KN::Logger::addLoggerObserver(&collector_);
  }
  ~LogCapture() {
    KN::Logger::removeLoggerObserver(&collector_);
    KN::Logger::setVerboseLogLevel(verboseLevel_);
  }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;

  std::vector<std::string> messages(
      LoggerOutputType level,
      std::string_view part) {
    std::vector<std::string> result;
    for (const auto& message : collector_.all.at(level)) {
      if (message.find(part) != std::string::npos) {
        result.push_back(message);
      }
    }
    return result;
  }

 private:
  // LoggerCollector drops VERBOSE messages, which are what VLOG writes.
  struct Collector : KN::LoggerCollector {
    std::array<std::vector<std::string>, LoggerTypeCount> all;
    void write(const std::string& message, LoggerOutputType ot) override {
      all.at(ot).push_back(message);
    }
  };
  Collector collector_;
  int verboseLevel_;
};

constexpr std::array kReportLevels = {
    LoggerOutputType::VERBOSE,
    LoggerOutputType::INFO,
    LoggerOutputType::WARNING,
    LoggerOutputType::ERROR};

KN::pti_view_record_kernel_t kernelRecord(
    uint64_t start,
    uint64_t end,
    uint32_t correlationId) {
  KN::pti_view_record_kernel_t record{};
  record._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_KERNEL;
  record._name = "test_kernel";
  record._start_timestamp = start;
  record._end_timestamp = end;
  record._thread_id = 7;
  record._correlation_id = correlationId;
  record._sycl_queue_id = 64;
  return record;
}

TEST_F(XpuptiActivityHandlersTest, RecordsInsideWindowReportNothing) {
  // A record may start at the window's start and end at its end.
  auto first = kernelRecord(100, 200, 1);
  auto last = kernelRecord(400, 500, 2);
  mockApi_.records = {&first._view_kind, &last._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 2);
  EXPECT_TRUE(session->errors().empty());
  for (auto level : kReportLevels) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
    EXPECT_TRUE(log.messages(level, "XPU trace error").empty());
  }
}

TEST_F(XpuptiActivityHandlersTest, WarmupRecordsAreOnlyADebugNote) {
  auto before = kernelRecord(10, 20, 1);
  auto acrossStart = kernelRecord(90, 150, 2);
  auto inside = kernelRecord(150, 200, 3);
  mockApi_.records = {
      &before._view_kind, &acrossStart._view_kind, &inside._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 1);
  // Each dropped record stays in errors().
  EXPECT_EQ(session->errors().size(), 2);
  for (auto level :
       {LoggerOutputType::INFO,
        LoggerOutputType::WARNING,
        LoggerOutputType::ERROR}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
  const auto notes = log.messages(LoggerOutputType::VERBOSE, "from warmup");
  ASSERT_EQ(notes.size(), 1);
  EXPECT_NE(
      notes[0].find("2 of 3 XPU trace records (2 of 3 kernels, memory copies "
                    "and fills) came from warmup and were dropped"),
      std::string::npos)
      << notes[0];
  EXPECT_NE(
      notes[0].find("against the profiling window [100, 500] ns."),
      std::string::npos)
      << notes[0];
  EXPECT_NE(notes[0].find("span [10, 150] ns"), std::string::npos) << notes[0];
}

// With no launch record, device work is placed by where its device time starts.
TEST_F(XpuptiActivityHandlersTest, UnlaunchedWarmupLeavingSomeIsADebugNote) {
  auto early = kernelRecord(10, 20, 1);
  auto inside = kernelRecord(150, 200, 2);
  mockApi_.records = {&early._view_kind, &inside._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 1);
  for (auto level : {LoggerOutputType::WARNING, LoggerOutputType::ERROR}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
  EXPECT_EQ(log.messages(LoggerOutputType::VERBOSE, "from warmup").size(), 1);
}

// A device clock behind the host's also puts device work before the window, so
// warmup no launch record confirms must not take the last device work quietly.
TEST_F(XpuptiActivityHandlersTest, UnlaunchedWarmupLeavingNoneWarns) {
  auto first = kernelRecord(10, 20, 1);
  auto second = kernelRecord(30, 40, 2);
  mockApi_.records = {&first._view_kind, &second._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 0);
  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  EXPECT_TRUE(
      log.messages(LoggerOutputType::ERROR, "profiling window").empty());
  const auto warnings = log.messages(LoggerOutputType::WARNING, "from warmup");
  ASSERT_EQ(warnings.size(), 1);
  EXPECT_NE(
      warnings[0].find("2 of 2 XPU trace records (2 of 2 kernels"),
      std::string::npos)
      << warnings[0];
  EXPECT_NE(
      warnings[0].find("No launch record confirms that 2 of them came from "
                       "warmup, and the trace has no XPU kernels"),
      std::string::npos)
      << warnings[0];
}

TEST_F(XpuptiActivityHandlersTest, LateRecordsWarnOnce) {
  auto inside = kernelRecord(150, 200, 1);
  auto acrossEnd = kernelRecord(450, 600, 2);
  auto after = kernelRecord(600, 700, 3);
  mockApi_.records = {
      &inside._view_kind, &acrossEnd._view_kind, &after._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 1);
  EXPECT_TRUE(
      log.messages(LoggerOutputType::ERROR, "profiling window").empty());
  const auto warnings =
      log.messages(LoggerOutputType::WARNING, "profiling window");
  ASSERT_EQ(warnings.size(), 1);
  EXPECT_NE(
      warnings[0].find("2 of 3 XPU trace records (2 of 3 kernels, memory "
                       "copies and fills) belong to the profiled steps but "
                       "fell outside the profiling window [100, 500] ns"),
      std::string::npos)
      << warnings[0];
  EXPECT_NE(warnings[0].find("span [450, 700] ns"), std::string::npos)
      << warnings[0];
}

TEST_F(XpuptiActivityHandlersTest, OneTickOutsideTheWindowIsDropped) {
  auto first = kernelRecord(100, 200, 1);
  auto last = kernelRecord(400, 500, 2);
  auto early = kernelRecord(99, 150, 3);
  auto late = kernelRecord(450, 501, 4);
  mockApi_.records = {
      &first._view_kind, &last._view_kind, &early._view_kind, &late._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 2);
  EXPECT_EQ(log.messages(LoggerOutputType::VERBOSE, "1 of 4").size(), 1);
  EXPECT_EQ(log.messages(LoggerOutputType::WARNING, "1 of 4").size(), 1);
  EXPECT_TRUE(
      log.messages(LoggerOutputType::ERROR, "profiling window").empty());
}

TEST_F(XpuptiActivityHandlersTest, LateDeviceWorkLeavingNoneIsAnError) {
  auto first = kernelRecord(2000, 2100, 1);
  auto second = kernelRecord(3000, 3100, 2);
  mockApi_.records = {&first._view_kind, &second._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 0);
  EXPECT_EQ(session->errors().size(), 2);
  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("2 of 2 XPU trace records (2 of 2 kernels"),
      std::string::npos)
      << errors[0];
  EXPECT_NE(errors[0].find("span [2000, 3100] ns"), std::string::npos)
      << errors[0];
  EXPECT_NE(
      errors[0].find("no XPU kernels, memory copies or fills"),
      std::string::npos)
      << errors[0];
  for (auto level : {LoggerOutputType::INFO, LoggerOutputType::WARNING}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
}

TEST_F(XpuptiActivityHandlersTest, WarmupAndLateLeavingNoneIsAnError) {
  auto early = kernelRecord(10, 20, 1);
  auto late = kernelRecord(600, 700, 2);
  mockApi_.records = {&early._view_kind, &late._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(log.messages(LoggerOutputType::VERBOSE, "from warmup").size(), 1);
  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("1 of 2 XPU trace records (1 of 2 kernels"),
      std::string::npos)
      << errors[0];
  EXPECT_NE(errors[0].find("; 1 more came from warmup."), std::string::npos)
      << errors[0];
  EXPECT_TRUE(
      log.messages(LoggerOutputType::WARNING, "profiling window").empty());
}

pti_view_record_api runtimeRecord(
    uint64_t start,
    uint64_t end,
    uint32_t correlationId) {
  pti_view_record_api record{};
  record._view_kind._view_kind = PTI_VIEW_RUNTIME_API;
  record._start_timestamp = start;
  record._end_timestamp = end;
  record._process_id = 1;
  record._thread_id = 7;
  record._correlation_id = correlationId;
  record._api_id = 84;
  record._api_group = static_cast<pti_api_group_id>(1);
  return record;
}

// The launch and its device work arrive in either order.
class LaunchOrderTest : public XpuptiActivityHandlersTest,
                        public ::testing::WithParamInterface<bool> {
 protected:
  void addLaunchAndWork(
      const pti_view_record_api& launch,
      const KN::pti_view_record_kernel_t& work) {
    if (GetParam()) {
      mockApi_.records.push_back(&launch._view_kind);
      mockApi_.records.push_back(&work._view_kind);
    } else {
      mockApi_.records.push_back(&work._view_kind);
      mockApi_.records.push_back(&launch._view_kind);
    }
  }
};

INSTANTIATE_TEST_SUITE_P(
    Order,
    LaunchOrderTest,
    ::testing::Bool(),
    [](const auto& info) { return info.param ? "LaunchFirst" : "WorkFirst"; });

TEST_P(LaunchOrderTest, WorkLaunchedInWindowButTimedBeforeItWarns) {
  auto launch = runtimeRecord(150, 160, 1);
  auto early = kernelRecord(50, 60, 1);
  auto inside = kernelRecord(200, 300, 2);
  addLaunchAndWork(launch, early);
  mockApi_.records.push_back(&inside._view_kind);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  EXPECT_TRUE(
      log.messages(LoggerOutputType::ERROR, "profiling window").empty());
  const auto warnings =
      log.messages(LoggerOutputType::WARNING, "profiling window");
  ASSERT_EQ(warnings.size(), 1);
  EXPECT_NE(
      warnings[0].find("1 of 3 XPU trace records (1 of 2 kernels, memory "
                       "copies and fills) belong to the profiled steps"),
      std::string::npos)
      << warnings[0];
  EXPECT_NE(warnings[0].find("span [50, 60] ns"), std::string::npos)
      << warnings[0];
}

TEST_P(LaunchOrderTest, AllWorkLaunchedInWindowButTimedBeforeItIsAnError) {
  auto launch = runtimeRecord(150, 160, 1);
  auto early = kernelRecord(50, 60, 1);
  addLaunchAndWork(launch, early);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("1 of 2 XPU trace records (1 of 1 kernels"),
      std::string::npos)
      << errors[0];
  EXPECT_NE(
      errors[0].find("no XPU kernels, memory copies or fills."),
      std::string::npos)
      << errors[0];
}

TEST_P(LaunchOrderTest, WorkLaunchedBeforeWindowIsWarmup) {
  // Its device time decides nothing: before the window or after it.
  auto launch = runtimeRecord(50, 55, 1);
  auto early = kernelRecord(60, 70, 1);
  auto secondLaunch = runtimeRecord(60, 65, 2);
  auto late = kernelRecord(600, 700, 2);
  auto inside = kernelRecord(200, 300, 3);
  addLaunchAndWork(launch, early);
  addLaunchAndWork(secondLaunch, late);
  mockApi_.records.push_back(&inside._view_kind);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  for (auto level : {LoggerOutputType::WARNING, LoggerOutputType::ERROR}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
  const auto notes = log.messages(LoggerOutputType::VERBOSE, "from warmup");
  ASSERT_EQ(notes.size(), 1);
  EXPECT_NE(
      notes[0].find("4 of 5 XPU trace records (2 of 3 kernels"),
      std::string::npos)
      << notes[0];
}

// Here a launch record shows the work came from warmup, so leaving no device
// work is no reason to warn: the profiled steps ran none.
TEST_P(LaunchOrderTest, LaunchedWarmupLeavingNoneIsADebugNote) {
  auto launch = runtimeRecord(50, 55, 1);
  auto early = kernelRecord(60, 70, 1);
  addLaunchAndWork(launch, early);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 0);
  for (auto level : {LoggerOutputType::WARNING, LoggerOutputType::ERROR}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
  EXPECT_EQ(log.messages(LoggerOutputType::VERBOSE, "from warmup").size(), 1);
}

TEST_P(LaunchOrderTest, LevelZeroOnlyLaunchPlacesWork) {
  // Work submitted to Level Zero directly has no runtime record, even while
  // the runtime view is traced.
  auto launch = runtimeRecord(150, 160, 1);
  launch._view_kind._view_kind = PTI_VIEW_DRIVER_API;
  auto early = kernelRecord(50, 60, 1);
  addLaunchAndWork(launch, early);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  EXPECT_EQ(
      log.messages(LoggerOutputType::ERROR, "profiling window").size(), 1);
}

TEST_P(LaunchOrderTest, WorkOfALaunchPastTheWindowIsMisplaced) {
  auto launch = runtimeRecord(450, 600, 1);
  auto early = kernelRecord(50, 60, 1);
  auto inside = kernelRecord(200, 300, 2);
  addLaunchAndWork(launch, early);
  mockApi_.records.push_back(&inside._view_kind);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  const auto warnings =
      log.messages(LoggerOutputType::WARNING, "profiling window");
  ASSERT_EQ(warnings.size(), 1);
  EXPECT_NE(
      warnings[0].find("2 of 3 XPU trace records (1 of 2 kernels"),
      std::string::npos)
      << warnings[0];
}

// The window ends before the plugin stops collecting, so a launch can come
// after it. The profiled steps ran no device work, so the trace lost none.
TEST_P(LaunchOrderTest, WorkOfALaunchAfterTheWindowIsADebugNote) {
  auto launch = runtimeRecord(600, 610, 1);
  auto late = kernelRecord(620, 700, 1);
  addLaunchAndWork(launch, late);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->getTraceBuffer()->activities.size(), 0);
  for (auto level : {LoggerOutputType::WARNING, LoggerOutputType::ERROR}) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
  }
  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  const auto notes =
      log.messages(LoggerOutputType::VERBOSE, "after the profiled steps");
  ASSERT_EQ(notes.size(), 1);
  EXPECT_NE(
      notes[0].find("2 of 2 XPU trace records (1 of 1 kernels, memory copies "
                    "and fills) came after the profiled steps and were "
                    "dropped; their times span [600, 700] ns"),
      std::string::npos)
      << notes[0];
}

TEST_F(XpuptiActivityHandlersTest, LateAndAfterWindowLeavingNoneIsAnError) {
  auto late = kernelRecord(450, 600, 1);
  auto launch = runtimeRecord(600, 610, 2);
  auto afterWindow = kernelRecord(620, 700, 2);
  mockApi_.records = {
      &late._view_kind, &launch._view_kind, &afterWindow._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("1 of 3 XPU trace records (1 of 2 kernels"),
      std::string::npos)
      << errors[0];
  EXPECT_NE(
      errors[0].find("; 1 more came after the profiled steps."),
      std::string::npos)
      << errors[0];
}

// The runtime and the Level Zero record of one launch arrive in either order.
class LaunchRecordOrderTest : public XpuptiActivityHandlersTest,
                              public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(
    Order,
    LaunchRecordOrderTest,
    ::testing::Bool(),
    [](const auto& info) {
      return info.param ? "RuntimeFirst" : "LevelZeroFirst";
    });

// The runtime call started in warmup, but its Level Zero call started inside
// the window, so the work belongs to the profiled steps.
TEST_P(LaunchRecordOrderTest, LaunchInsideTheWindowWins) {
  auto runtime = runtimeRecord(90, 520, 1);
  auto levelZero = runtimeRecord(110, 510, 1);
  levelZero._view_kind._view_kind = PTI_VIEW_DRIVER_API;
  auto work = kernelRecord(200, 600, 1);
  if (GetParam()) {
    mockApi_.records = {&runtime._view_kind, &levelZero._view_kind};
  } else {
    mockApi_.records = {&levelZero._view_kind, &runtime._view_kind};
  }
  mockApi_.records.push_back(&work._view_kind);

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(
      log.messages(LoggerOutputType::WARNING, "profiling window").empty());
  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("2 of 3 XPU trace records (1 of 1 kernels"),
      std::string::npos)
      << errors[0];
  const auto notes = log.messages(LoggerOutputType::VERBOSE, "from warmup");
  ASSERT_EQ(notes.size(), 1);
  EXPECT_NE(
      notes[0].find("1 of 3 XPU trace records (0 of 1 kernels"),
      std::string::npos)
      << notes[0];
}

TEST_F(XpuptiActivityHandlersTest, MemoryCopyIsPlacedByItsLaunch) {
  auto launch = runtimeRecord(150, 160, 1);
  KN::pti_view_record_memcpy_t copy{};
  copy._view_kind._view_kind = PTI_VIEW_DEVICE_GPU_MEM_COPY;
  copy._name = "zeCommandListAppendMemoryCopy(M2D)";
  copy._start_timestamp = 50;
  copy._end_timestamp = 60;
  copy._thread_id = 7;
  copy._correlation_id = 1;
  copy._sycl_queue_id = 64;
  copy._bytes = 1024;
  mockApi_.records = {&copy._view_kind, &launch._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_TRUE(log.messages(LoggerOutputType::VERBOSE, "from warmup").empty());
  const auto errors = log.messages(LoggerOutputType::ERROR, "profiling window");
  ASSERT_EQ(errors.size(), 1);
  EXPECT_NE(
      errors[0].find("1 of 2 XPU trace records (1 of 1 kernels"),
      std::string::npos)
      << errors[0];
}

TEST_F(XpuptiActivityHandlersTest, OtherErrorsAreSummarizedOnce) {
  pti_view_record_base unknown{};
  unknown._view_kind = PTI_VIEW_INVALID;
  auto inside = kernelRecord(150, 200, 1);
  mockApi_.records = {&unknown, &unknown, &inside._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  EXPECT_EQ(session->errors().size(), 2);
  const auto infos = log.messages(LoggerOutputType::INFO, "XPU trace error");
  ASSERT_EQ(infos.size(), 1);
  EXPECT_NE(
      infos[0].find(
          "2 other XPU trace error(s), the first: Unexpected activity type: 0"),
      std::string::npos)
      << infos[0];
}

TEST_F(XpuptiActivityHandlersTest, OverheadOutsideWindowIsNotReported) {
  auto inside = kernelRecord(150, 200, 1);
  pti_view_record_overhead overhead{};
  overhead._view_kind._view_kind = PTI_VIEW_COLLECTION_OVERHEAD;
  overhead._overhead_kind = PTI_VIEW_OVERHEAD_KIND_TIME;
  overhead._overhead_start_timestamp_ns = 450;
  overhead._overhead_end_timestamp_ns = 600;
  overhead._overhead_thread_id = 42;
  overhead._overhead_count = 1;
  overhead._api_id = zeEventHostSynchronize_id;
  mockApi_.records = {&inside._view_kind, &overhead._view_kind};

  LogCapture log;
  auto session = processAndGetSession(100, 500);

  // Still in errors(), but PTI's own overhead is not trace content.
  EXPECT_EQ(session->errors().size(), 1);
  for (auto level : kReportLevels) {
    EXPECT_TRUE(log.messages(level, "profiling window").empty());
    EXPECT_TRUE(log.messages(level, "XPU trace error").empty());
  }
}

#endif // !USE_GOOGLE_LOG
