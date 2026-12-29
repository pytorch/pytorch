/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <vector>

#ifdef KINETO_PERFETTO_AMALGAMATED
#include <perfetto.h>
#else
#include <protos/perfetto/common/builtin_clock.pbzero.h>
#include <protos/perfetto/common/gpu_counter_descriptor.pbzero.h>
#include <protos/perfetto/common/system_info.pbzero.h>
#include <protos/perfetto/trace/clock_snapshot.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_counter_event.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_render_stage_event.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_track_event.pbzero.h>
#include <protos/perfetto/trace/interned_data/interned_data.pbzero.h>
#include <protos/perfetto/trace/system_info/gpu_info.pbzero.h>
#include <protos/perfetto/trace/trace_packet.pbzero.h>
#include <protos/perfetto/trace/trace_packet_defaults.pbzero.h>
#include <protos/perfetto/trace/trace_uuid.pbzero.h>
#include <protos/perfetto/trace/track_event/process_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/thread_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/track_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/track_dimension.pbzero.h>
#include <protos/perfetto/trace/track_event/track_event.pbzero.h>
#endif

#include "GenericTraceActivity.h"
#include "MetadataFieldCatalog.h"
#include "TestUtils.h"
#include "ThreadUtil.h"
#include "TraceSpan.h"
#include "include/Config.h"
#include "output_perfetto.h"
#include "src/ActivityLoggerFactory.h"
#include "src/ActivityProfilerController.h"
#include "src/ActivityTrace.h"
#include "src/output_membuf.h"

using namespace KINETO_NAMESPACE;
using namespace libkineto::test;

namespace {

// CPU-side activities and their ResourceInfo entries throughout this
// file carry `deviceId == processId()`. This matches what real kineto
// producers deliver: `GenericActivityProfiler::processActivity`
// normalizes any CPU activity with `deviceId == 0` to `processId()`
// (= `processId()` on Linux). `PerfettoTraceLogger::handleActivity` relies on
// the same contract: an activity with any other deviceId is device work, and
// it never draws on a host thread track.

// Drives a single PerfettoTraceLogger session that emits one
// recognizable thread name, then returns the raw bytes of the
// produced .pftrace. Used by the compression tests to assert whether
// the recognizable name is or isn't present as a raw substring.
std::vector<uint8_t> emitTraceWithThreadName(
    const std::string& outputPath,
    const std::string& threadName,
    bool packetCompressionEnabled) {
  {
    PerfettoTraceLogger logger(packetCompressionEnabled);
    EXPECT_TRUE(logger.initializeOutputStream(outputPath));

    const int32_t kPid = processId();
    libkineto::ResourceInfo resource{
        /*id=*/42,
        /*sortIndex=*/0,
        /*deviceId=*/kPid,
        /*name=*/threadName};
    logger.handleResourceInfo(resource);

    libkineto::GenericTraceActivity act;
    act.startTime = 1000;
    act.endTime = 2000;
    act.activityType = libkineto::ActivityType::CPU_OP;
    act.activityName = "kineto_test_op";
    act.device = kPid;
    act.resource = 42;
    act.threadId = 100;
    logger.handleActivity(act);

    logger.finalizeTrace();
  }

  std::ifstream f(outputPath, std::ios::binary);
  return {
      (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()};
}

} // namespace

TEST(OutputPerfettoTest, GetOutputFileNameEmptyByDefault) {
  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  EXPECT_EQ(logger.getOutputFileName(), "");
}

TEST(OutputPerfettoTest, SetOutputFileNameReplacesJsonWithPftrace) {
  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  logger.setOutputFileName("/tmp/trace.json");
  EXPECT_EQ(logger.getOutputFileName(), "/tmp/trace.pftrace");
}

TEST(OutputPerfettoTest, SetOutputFileNamePreservesSuffixAfterJson) {
  // Callers writing via a temporary file pass the in-flight chrome JSON name
  // including its `.tmp` suffix; the .pftrace must end up alongside (i.e.
  // .pftrace.tmp), not lose the trailing .tmp.
  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  logger.setOutputFileName("/tmp/trace.json.tmp");
  EXPECT_EQ(logger.getOutputFileName(), "/tmp/trace.pftrace.tmp");
}

TEST(OutputPerfettoTest, SetOutputFileNameAppendsPftraceWhenNoJson) {
  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  logger.setOutputFileName("/tmp/trace");
  EXPECT_EQ(logger.getOutputFileName(), "/tmp/trace.pftrace");
}

TEST(OutputPerfettoTest, FormatsPerfettoThreadNames) {
  // Disable packet compression so the pbzero decoders below can walk
  // top-level TracePackets directly instead of decoding the
  // zstd_compressed_packets field. Compression is exercised separately below.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr const char* kResourceName = "kineto_test_thread_a1b2c3";
  constexpr const char* kNamedThread = "Thread (kineto_test_thread_a1b2c3)";
  const int32_t kPid = processId();
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    logger.handleResourceInfo(libkineto::ResourceInfo{
        /*id=*/42,
        /*sortIndex=*/0,
        /*deviceId=*/kPid,
        /*name=*/kResourceName});
    libkineto::GenericTraceActivity act;
    act.startTime = 1000;
    act.endTime = 2000;
    act.activityType = libkineto::ActivityType::CPU_OP;
    act.activityName = "kineto_test_op";
    act.device = kPid;
    act.resource = 42;
    act.threadId = 100;
    logger.handleActivity(act);

    // No ResourceInfo exists for this activity, so leave its Perfetto thread
    // name unset and let the system track naming apply.
    act.resource = 43;
    act.threadId = 101;
    logger.handleActivity(act);

    logger.finalizeTrace();
  }

  std::ifstream f(outputPath, std::ios::binary);
  std::vector<uint8_t> data(
      (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  ASSERT_FALSE(data.empty()) << "no trace bytes were written";

  std::map<int32_t, std::optional<std::string>> threadNames;
  protozero::ProtoDecoder dec(data.data(), data.size());
  for (auto field = dec.ReadField(); field.valid(); field = dec.ReadField()) {
    if (field.id() != 1) {
      continue;
    }
    const auto pktBytes = field.as_bytes();
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_descriptor()) {
      continue;
    }
    perfetto::protos::pbzero::TrackDescriptor_Decoder track(
        pkt.track_descriptor());
    if (!track.has_thread()) {
      continue;
    }
    perfetto::protos::pbzero::ThreadDescriptor_Decoder thread(track.thread());
    if (!thread.has_tid()) {
      continue;
    }
    threadNames[static_cast<int32_t>(thread.tid())] = thread.has_thread_name()
        ? std::optional<std::string>(thread.thread_name().ToStdString())
        : std::nullopt;
  }

  ASSERT_TRUE(threadNames.contains(100));
  EXPECT_EQ(threadNames.at(100), kNamedThread);
  ASSERT_TRUE(threadNames.contains(101));
  EXPECT_FALSE(threadNames.at(101).has_value());
}

TEST(OutputPerfettoTest, MultipleInstancesCoexist) {
  // Drive two PerfettoTraceLogger instances through fully overlapping
  // event-handling sequences and verify each instance writes only its own
  // packets and track descriptors to its own output file, without sharing
  // mutable per-trace state across instances.
  //
  // Compression off so the pbzero decoders below can walk TracePackets
  // directly without decoding `zstd_compressed_packets`.
  const auto fileA = createTempTraceFile("PerfettoTraceLoggerTest.A.", "");
  const auto fileB = createTempTraceFile("PerfettoTraceLoggerTest.B.", "");
  const std::string& pathA = fileA.path();
  const std::string& pathB = fileB.path();

  constexpr const char* kThreadA = "kineto_test_thread_A_aaa111";
  constexpr const char* kThreadB = "kineto_test_thread_B_bbb222";

  const int32_t kPid = processId();
  {
    PerfettoTraceLogger a(/*packet_compression_enabled=*/false);
    PerfettoTraceLogger b(/*packet_compression_enabled=*/false);
    // Both sessions are alive concurrently from this point on.
    ASSERT_TRUE(a.initializeOutputStream(pathA));
    ASSERT_TRUE(b.initializeOutputStream(pathB));

    // Use the same (deviceId, resourceId) so A's and B's track
    // descriptors land at the same routing key — if per-instance state leaked
    // between loggers, both files would receive both names.
    // (The activities' threadIds differ, which surfaces as different
    // ThreadDescriptor.tid values, but the assertion below is on
    // thread_name only, which comes from the per-logger ResourceInfo.)
    libkineto::ResourceInfo rA{
        /*id=*/1,
        /*sortIndex=*/0,
        /*deviceId=*/kPid,
        /*name=*/kThreadA};
    libkineto::ResourceInfo rB{
        /*id=*/1,
        /*sortIndex=*/0,
        /*deviceId=*/kPid,
        /*name=*/kThreadB};
    a.handleResourceInfo(rA);
    b.handleResourceInfo(rB);

    libkineto::GenericTraceActivity actA;
    actA.startTime = 1000;
    actA.endTime = 2000;
    actA.activityType = libkineto::ActivityType::CPU_OP;
    actA.activityName = "kineto_test_op_A";
    actA.device = kPid;
    actA.resource = 1;
    actA.threadId = 100;
    a.handleActivity(actA);

    libkineto::GenericTraceActivity actB;
    actB.startTime = 1000;
    actB.endTime = 2000;
    actB.activityType = libkineto::ActivityType::CPU_OP;
    actB.activityName = "kineto_test_op_B";
    actB.device = kPid;
    actB.resource = 1;
    actB.threadId = 200;
    b.handleActivity(actB);

    a.finalizeTrace();
    b.finalizeTrace();
  }

  // Collect every thread_name appearing in any TrackDescriptor in the
  // given trace file.
  auto threadNamesIn = [](const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> data(
        (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::set<std::string> names;
    protozero::ProtoDecoder dec(data.data(), data.size());
    for (auto field = dec.ReadField(); field.valid(); field = dec.ReadField()) {
      if (field.id() != 1) {
        continue;
      }
      const auto pktBytes = field.as_bytes();
      perfetto::protos::pbzero::TracePacket_Decoder pkt(
          pktBytes.data, pktBytes.size);
      if (!pkt.has_track_descriptor()) {
        continue;
      }
      const auto td = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder tdd(td.data, td.size);
      if (!tdd.has_thread()) {
        continue;
      }
      const auto th = tdd.thread();
      perfetto::protos::pbzero::ThreadDescriptor_Decoder thd(th.data, th.size);
      if (thd.has_thread_name()) {
        names.insert(thd.thread_name().ToStdString());
      }
    }
    return names;
  };

  const std::set<std::string> namesInA = threadNamesIn(pathA);
  const std::set<std::string> namesInB = threadNamesIn(pathB);
  const std::string formattedThreadA = "Thread (" + std::string(kThreadA) + ")";
  const std::string formattedThreadB = "Thread (" + std::string(kThreadB) + ")";

  EXPECT_TRUE(namesInA.count(formattedThreadA))
      << "A's .pftrace is missing A's thread_name";
  EXPECT_FALSE(namesInA.count(formattedThreadB))
      << "A's .pftrace leaked B's thread_name (cross-talk between sessions)";
  EXPECT_TRUE(namesInB.count(formattedThreadB))
      << "B's .pftrace is missing B's thread_name";
  EXPECT_FALSE(namesInB.count(formattedThreadA))
      << "B's .pftrace leaked A's thread_name (cross-talk between sessions)";
}

namespace {

// Helper: returns true iff `needle` appears anywhere in `haystack`.
// Used to assert whether a recognizable string survived as a raw
// substring or got hidden inside a zstd-compressed packet.
bool containsBytes(
    const std::vector<uint8_t>& haystack,
    const std::string& needle) {
  if (needle.empty() || haystack.size() < needle.size()) {
    return false;
  }
  return !std::ranges::search(haystack, needle).empty();
}

} // namespace

TEST(OutputPerfettoTest, PacketCompressionDisabledLeavesRawStrings) {
  // With compression off, the writer emits raw TracePackets directly to the
  // file, so our recognizable thread name survives as a raw substring in
  // the file bytes.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.uncompressed.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  constexpr const char* kThreadName = "kineto_test_thread_uncompressed_zzz999";

  const std::vector<uint8_t> data = emitTraceWithThreadName(
      outputPath, kThreadName, /*packetCompressionEnabled=*/false);

  ASSERT_FALSE(data.empty()) << "no trace bytes were written";
  EXPECT_TRUE(containsBytes(data, kThreadName))
      << "uncompressed .pftrace should contain the thread name verbatim";
}

TEST(OutputPerfettoTest, PacketCompressionEnabledUsesZstd) {
  if (!PerfettoTraceLogger::isPacketCompressionSupported()) {
    GTEST_SKIP() << "PerfettoTraceLogger was built without ZSTD compression";
  }
  // With compression on, the writer wraps groups of packets into
  // `zstd_compressed_packets` fields, so our recognizable thread name no
  // longer appears as a raw substring in the file bytes.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.compressed.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  constexpr const char* kThreadName = "kineto_test_thread_compressed_qqq000";

  const std::vector<uint8_t> data = emitTraceWithThreadName(
      outputPath, kThreadName, /*packetCompressionEnabled=*/true);

  ASSERT_FALSE(data.empty()) << "no trace bytes were written";
  EXPECT_FALSE(containsBytes(data, kThreadName))
      << "compressed .pftrace should not contain the thread name verbatim — "
      << "if it does, compression is not actually being applied";

  bool sawZstdCompressedPackets = false;
  protozero::ProtoDecoder trace(data.data(), data.size());
  for (auto field = trace.ReadField(); field.valid();
       field = trace.ReadField()) {
    if (field.id() != 1) {
      continue;
    }
    const auto packetBytes = field.as_bytes();
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        packetBytes.data, packetBytes.size);
    EXPECT_FALSE(packet.has_compressed_packets())
        << "trace unexpectedly contains legacy deflate packets";
    sawZstdCompressedPackets |= packet.has_zstd_compressed_packets();
  }
  EXPECT_TRUE(sawZstdCompressedPackets)
      << "trace does not contain any zstd-compressed packets";
}

namespace {

// Reads `path` and invokes `fn(packet_bytes)` for every TracePacket
// (field 1) in the resulting Trace proto. Compression must be off so
// packets are individually addressable from the top-level decoder.
template <typename Fn>
void forEachTracePacket(const std::string& path, Fn fn) {
  std::ifstream f(path, std::ios::binary);
  std::vector<uint8_t> data(
      (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  protozero::ProtoDecoder dec(data.data(), data.size());
  for (auto field = dec.ReadField(); field.valid(); field = dec.ReadField()) {
    if (field.id() != 1) {
      continue;
    }
    fn(field.as_bytes());
  }
}

// Converts packet timestamps back to CLOCK_REALTIME nanoseconds, as Trace
// Processor does. Call `resolve` for every packet, in file order: a packet that
// uses an incremental clock is relative to the previous one that used it.
class PacketTimestamps {
 public:
  uint64_t resolve(const perfetto::protos::pbzero::TracePacket_Decoder& pkt) {
    if (pkt.has_clock_snapshot()) {
      perfetto::protos::pbzero::ClockSnapshot_Decoder snapshot(
          pkt.clock_snapshot());
      for (auto it = snapshot.clocks(); it; ++it) {
        perfetto::protos::pbzero::ClockSnapshot_Clock_Decoder clock(*it);
        if (clock.is_incremental()) {
          incrementalClocks_[clock.clock_id()] = clock.timestamp();
        }
      }
    }
    const auto it = incrementalClocks_.find(pkt.timestamp_clock_id());
    return it == incrementalClocks_.end() ? pkt.timestamp()
                                          : it->second += pkt.timestamp();
  }

 private:
  std::map<uint32_t, uint64_t> incrementalClocks_;
};

// Returns the first repeated `length-delimited` field with id
// `fieldId` inside `blob`, or an empty ConstBytes if absent. Used to
// pull extension fields (e.g. GpuTrackEvent.gpu_correlation at field
// 3000) out of a TrackEvent blob since the typed Decoder caps its
// MAX_FIELD_ID well below the extension range.
protozero::ConstBytes findExtensionField(
    const protozero::ConstBytes& blob,
    uint32_t fieldId) {
  protozero::ProtoDecoder dec(blob.data, blob.size);
  for (auto field = dec.ReadField(); field.valid(); field = dec.ReadField()) {
    if (field.id() == fieldId) {
      return field.as_bytes();
    }
  }
  return {nullptr, 0};
}

// Returns the first varint with id `fieldId` inside `blob`, or
// nullopt if absent. Used to read extension scalars (e.g. gpu_api at
// field 3001).
std::optional<uint64_t> findExtensionVarint(
    const protozero::ConstBytes& blob,
    uint32_t fieldId) {
  protozero::ProtoDecoder dec(blob.data, blob.size);
  for (auto field = dec.ReadField(); field.valid(); field = dec.ReadField()) {
    if (field.id() == fieldId) {
      return field.as_uint64();
    }
  }
  return std::nullopt;
}

struct GenericGpuDescriptor {
  bool present{false};
  std::optional<int32_t> gpuId;
  std::optional<uint64_t> hwQueueId;
  std::optional<uint64_t> logicalQueueId;
};

GenericGpuDescriptor decodeGenericGpuDescriptor(
    const protozero::ConstBytes& trackDescriptor) {
  GenericGpuDescriptor result;
  protozero::ProtoDecoder descriptor(
      trackDescriptor.data, trackDescriptor.size);
  for (auto field = descriptor.ReadField(); field.valid();
       field = descriptor.ReadField()) {
    if (field.id() !=
        perfetto::protos::pbzero::GpuTrackDescriptorExtension::
            kGpuTrackFieldNumber) {
      continue;
    }
    result.present = true;
    const auto gpuBytes = field.as_bytes();
    perfetto::protos::pbzero::GpuTrackDescriptor_Decoder gpu(
        gpuBytes.data, gpuBytes.size);
    if (gpu.has_gpu_id()) {
      result.gpuId = gpu.gpu_id();
    }
    if (gpu.has_hw_queue_id()) {
      result.hwQueueId = gpu.hw_queue_id();
    }
    if (gpu.has_logical_queue_id()) {
      result.logicalQueueId = gpu.logical_queue_id();
    }
    break;
  }
  return result;
}

// Each test trace below has one packet sequence. Resolve the event IIDs
// separately for each trace, not across producers.
std::map<uint64_t, uint64_t> hardwareQueueIdsByIid(const std::string& path) {
  std::map<uint64_t, uint64_t> ids;
  forEachTracePacket(path, [&](const protozero::ConstBytes& bytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(bytes.data, bytes.size);
    if (!pkt.has_interned_data()) {
      return;
    }
    perfetto::protos::pbzero::InternedData_Decoder data(pkt.interned_data());
    for (auto it = data.gpu_specifications(); it; ++it) {
      perfetto::protos::pbzero::InternedGpuRenderStageSpecification_Decoder
          spec(*it);
      if (spec.has_hw_queue_id()) {
        ids[spec.iid()] = spec.hw_queue_id();
      }
    }
  });
  return ids;
}

} // namespace

TEST(OutputPerfettoTest, EmitsDistributedRankAsTrackDimension) {
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.rank_dimension.", "");
  const std::string& outputPath = traceFile.path();
  const int32_t pid = processId();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        {{"distributedInfo", R"({"rank":3,"world_size":8})"}}, "");
    logger.handleDeviceInfo(libkineto::DeviceInfo{
        /*id=*/pid,
        /*sortIndex=*/0,
        /*name=*/"python3",
        /*label=*/""});

    libkineto::GenericTraceActivity activity;
    activity.startTime = 1000;
    activity.endTime = 2000;
    activity.activityType = libkineto::ActivityType::CPU_OP;
    activity.activityName = "kineto_test_op";
    activity.device = pid;
    activity.resource = 42;
    activity.threadId = 100;
    logger.handleActivity(activity);

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1100;
    kernel.endTime = 1500;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "matmul";
    kernel.device = 0;
    kernel.resource = 7;
    kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});
    kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  bool foundProcess = false;
  bool foundGpuRoot = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        pktBytes.data, pktBytes.size);
    if (!packet.has_track_descriptor()) {
      return;
    }
    const auto tdBlob = packet.track_descriptor();
    perfetto::protos::pbzero::TrackDescriptor_Decoder track(tdBlob);
    if (track.has_process()) {
      perfetto::protos::pbzero::ProcessDescriptor_Decoder process(
          track.process());
      ASSERT_TRUE(process.has_process_name());
      EXPECT_EQ(process.process_name().ToStdString(), "python3");
      EXPECT_FALSE(process.has_process_labels());
      auto dims = track.dimensions();
      ASSERT_TRUE(dims);
      perfetto::protos::pbzero::TrackDimension_Decoder dim(*dims);
      ASSERT_TRUE(dim.has_name());
      EXPECT_EQ(dim.name().ToStdString(), "rank");
      ASSERT_TRUE(dim.has_int_value());
      EXPECT_EQ(dim.int_value(), 3);
      ++dims;
      EXPECT_FALSE(dims);
      foundProcess = true;
      return;
    }

    const auto gpu = decodeGenericGpuDescriptor(tdBlob);
    if (!track.has_parent_uuid() && gpu.gpuId && *gpu.gpuId == 0) {
      auto dims = track.dimensions();
      ASSERT_TRUE(dims);
      perfetto::protos::pbzero::TrackDimension_Decoder dim(*dims);
      ASSERT_TRUE(dim.has_name());
      EXPECT_EQ(dim.name().ToStdString(), "rank");
      ASSERT_TRUE(dim.has_int_value());
      EXPECT_EQ(dim.int_value(), 3);
      ++dims;
      EXPECT_FALSE(dims);
      foundGpuRoot = true;
    }
  });

  EXPECT_TRUE(foundProcess)
      << "process descriptor with distributed rank not found";
  EXPECT_TRUE(foundGpuRoot)
      << "top-level GPU track descriptor with distributed rank not found";
}

TEST(OutputPerfettoTest, DevicePropertiesFillGpuIdentity) {
  // A device name that names no vendor resolves to no graphics API, so
  // nothing can be derived and the producer reports the identity itself.
  // Custom accelerators may report their vendor without always knowing a
  // specific part, and an unknown part must not become an empty architecture
  // string.
  struct Case {
    const char* deviceProps;
    const char* name;
    const char* architecture;
  };
  const Case cases[] = {
      {R"({"id": 0, "name": "ACCEL_A", "vendor": "ExampleVendor",
           "architecture": "ACCEL_A"})",
       "ACCEL_A",
       "ACCEL_A"},
      {R"({"id": 0, "name": "ACCEL_UNKNOWN", "vendor": "ExampleVendor",
           "architecture": ""})",
       "ACCEL_UNKNOWN",
       nullptr},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.deviceProps);
    const auto traceFile =
        createTempTraceFile("PerfettoTraceLoggerTest.gpu_identity.", "");
    const std::string& outputPath = traceFile.path();

    {
      PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
      ASSERT_TRUE(logger.initializeOutputStream(outputPath));
      logger.handleTraceStart(/*metadata=*/{}, c.deviceProps);
      logger.finalizeTrace();
    }

    int gpuCount = 0;
    forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
      perfetto::protos::pbzero::TracePacket_Decoder packet(
          pktBytes.data, pktBytes.size);
      if (!packet.has_gpu_info()) {
        return;
      }
      perfetto::protos::pbzero::GpuInfo_Decoder info(packet.gpu_info());
      for (auto it = info.gpus(); it; ++it) {
        perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
        ++gpuCount;
        EXPECT_EQ(gpu.name().ToStdString(), c.name);
        EXPECT_EQ(gpu.vendor().ToStdString(), "ExampleVendor");
        if (c.architecture != nullptr) {
          EXPECT_EQ(gpu.architecture().ToStdString(), c.architecture);
        } else {
          EXPECT_FALSE(gpu.has_architecture());
        }
      }
    });

    EXPECT_EQ(gpuCount, 1) << "expected one GpuInfo.gpus entry for " << c.name;
  }
}

TEST(OutputPerfettoTest, DevicePropertiesWithoutIdentityLeaveFieldsUnset) {
  // A device whose name names no vendor leaves nothing to derive, and it
  // reports no identity of its own, so both fields stay absent rather
  // than becoming empty strings. A consumer must be able to tell
  // "unknown" from "known, and not a part I handle".
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gpu_no_identity.", "");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "Some Accelerator"})");
    logger.finalizeTrace();
  }

  int gpuCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        pktBytes.data, pktBytes.size);
    if (!packet.has_gpu_info()) {
      return;
    }
    perfetto::protos::pbzero::GpuInfo_Decoder info(packet.gpu_info());
    for (auto it = info.gpus(); it; ++it) {
      perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
      ++gpuCount;
      EXPECT_EQ(gpu.name().ToStdString(), "Some Accelerator");
      EXPECT_FALSE(gpu.has_vendor());
      EXPECT_FALSE(gpu.has_architecture());
    }
  });

  EXPECT_EQ(gpuCount, 1) << "expected one GpuInfo.gpus entry";
}

TEST(OutputPerfettoTest, DevicePropertiesFillPciBdf) {
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gpu_pci_bdf.", "");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{},
        R"({"id": 0, "name": "Some Accelerator", "pciBdf": "0000:01:00.0"},)"
        R"({"id": 1, "name": "Some Accelerator"},)"
        R"({"id": 2, "name": "Some Accelerator", "pciBdf": ""})");
    logger.finalizeTrace();
  }

  std::vector<std::optional<std::string>> bdfs;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        pktBytes.data, pktBytes.size);
    if (!packet.has_gpu_info()) {
      return;
    }
    perfetto::protos::pbzero::GpuInfo_Decoder info(packet.gpu_info());
    for (auto it = info.gpus(); it; ++it) {
      perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
      bdfs.push_back(
          gpu.has_pci_bdf()
              ? std::optional<std::string>(gpu.pci_bdf().ToStdString())
              : std::nullopt);
    }
  });

  const std::vector<std::optional<std::string>> expected{
      "0000:01:00.0", std::nullopt, std::nullopt};
  EXPECT_EQ(bdfs, expected);
}

TEST(OutputPerfettoTest, DevicePropertiesFillPeClock) {
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gpu_pe_clock.", "");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{},
        R"({"id": 0, "name": "ACCEL_A", "peClockMhz": 1375},)"
        R"({"id": 1, "name": "ACCEL_A"})");
    logger.finalizeTrace();
  }

  std::vector<std::optional<std::string>> clocks;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        pktBytes.data, pktBytes.size);
    if (!packet.has_gpu_info()) {
      return;
    }
    perfetto::protos::pbzero::GpuInfo_Decoder info(packet.gpu_info());
    for (auto it = info.gpus(); it; ++it) {
      perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
      std::optional<std::string> clock;
      for (auto kv = gpu.extra_info(); kv; ++kv) {
        perfetto::protos::pbzero::GpuInfo_Gpu_KeyValue_Decoder entry(*kv);
        if (entry.key().ToStdString() == "pe_clock_mhz") {
          clock = entry.value().ToStdString();
        }
      }
      clocks.push_back(clock);
    }
  });

  const std::vector<std::optional<std::string>> expected{"1375", std::nullopt};
  EXPECT_EQ(clocks, expected);
}

TEST(OutputPerfettoTest, DevicePropertiesDeriveNvidiaAndAmdIdentity) {
  // A device name that names its own vendor resolves to a graphics API,
  // and the identity is derived from that. NVIDIA also gets an
  // architecture, from the compute capability. Neither producer reports
  // an identity field, so this is the same resolution step the reporting
  // producers take, with a different source.
  struct Case {
    const char* deviceProps;
    const char* vendor;
    const char* architecture;
  };
  const Case cases[] = {
      {R"({"id": 0, "name": "NVIDIA A100-SXM4-80GB",
           "computeMajor": 8, "computeMinor": 0})",
       "NVIDIA",
       "Ampere"},
      // Kepler predates the table, so the architecture stays unset rather
      // than becoming an empty string.
      {R"({"id": 0, "name": "NVIDIA Tesla K80",
           "computeMajor": 3, "computeMinor": 7})",
       "NVIDIA",
       nullptr},
      {R"({"id": 0, "name": "AMD Radeon Pro VII"})", "AMD", nullptr},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.deviceProps);
    const auto traceFile =
        createTempTraceFile("PerfettoTraceLoggerTest.gpu_derived.", "");
    const std::string& outputPath = traceFile.path();

    {
      PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
      ASSERT_TRUE(logger.initializeOutputStream(outputPath));
      logger.handleTraceStart(/*metadata=*/{}, c.deviceProps);
      logger.finalizeTrace();
    }

    int gpuCount = 0;
    forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
      perfetto::protos::pbzero::TracePacket_Decoder packet(
          pktBytes.data, pktBytes.size);
      if (!packet.has_gpu_info()) {
        return;
      }
      perfetto::protos::pbzero::GpuInfo_Decoder info(packet.gpu_info());
      for (auto it = info.gpus(); it; ++it) {
        perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
        ++gpuCount;
        EXPECT_EQ(gpu.vendor().ToStdString(), c.vendor);
        if (c.architecture != nullptr) {
          EXPECT_EQ(gpu.architecture().ToStdString(), c.architecture);
        } else {
          EXPECT_FALSE(gpu.has_architecture());
        }
      }
    });

    EXPECT_EQ(gpuCount, 1) << "expected one GpuInfo.gpus entry for "
                           << c.vendor;
  }
}

TEST(OutputPerfettoTest, EmitsGpuRenderStageAndHostCorrelation) {
  // Drive a single CONCURRENT_KERNEL (→ structured GpuRenderStageEvent)
  // and a CUDA_RUNTIME launch sharing the same correlation_id (→
  // GpuTrackEvent extension on the host TrackEvent with
  // gpu_correlation.render_stage_submission_event_ids matching the
  // kernel's event_id). Asserts the ac2g linking shape end-to-end:
  //   - exactly one packet carries gpu_render_stage_event(event_id=X)
  //   - at least one TrackEvent packet carries the GpuCorrelation
  //     extension (field 3000) with X in the submission ids and the
  //     GpuApi extension (field 3001) set to CUDA.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gpu_flow.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kCorrelationId = 42;
  constexpr int32_t kGpuDevice = 0;
  constexpr int32_t kGpuStream = 7;
  const int32_t kCpuPid = processId();
  constexpr int32_t kCpuTid = 100;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    // Drive `handleTraceStart` with a CUDA-shaped deviceProperties
    // JSON so `graphicsContextApi_` resolves to CUDA from the
    // "NVIDIA" name match. Both surfaces (InternedGraphicsContext +
    // per-event gpu_api) read from this — without it both would
    // emit UNDEFINED.
    const std::string deviceProps =
        R"({"id": 0, "name": "NVIDIA GeForce RTX 3090"})";
    logger.handleTraceStart(/*metadata=*/{}, deviceProps);

    libkineto::ResourceInfo cpuThread{
        /*id=*/kCpuTid,
        /*sortIndex=*/0,
        /*deviceId=*/kCpuPid,
        /*name=*/"cpu_thread"};
    logger.handleResourceInfo(cpuThread);

    // GPU kernel — emitGpuRenderStage path.
    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 2000;
    kernel.endTime = 2500;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "test_kernel";
    kernel.device = kGpuDevice;
    kernel.resource = kGpuStream;
    kernel.id = kCorrelationId;
    kernel.addMetadata(
        libkineto::CudaMetadataFields::kStream,
        static_cast<int64_t>(kGpuStream));
    kernel.addMetadata(
        libkineto::CudaMetadataFields::kDevice,
        static_cast<int64_t>(kGpuDevice));

    // CPU-side CUDA runtime launch — emitBeginEvent path with the
    // GpuTrackEvent extension. linkedActivity surfaces the typed
    // external_id field on the KinetoActivity extension.
    libkineto::GenericTraceActivity launch;
    launch.startTime = 1000;
    launch.endTime = 1100;
    launch.activityType = libkineto::ActivityType::CUDA_RUNTIME;
    launch.activityName = "cudaLaunchKernel";
    launch.device = kCpuPid;
    launch.resource = kCpuTid;
    launch.threadId = kCpuTid;
    launch.id = kCorrelationId;
    launch.linked = &kernel;

    // Order matters slightly: the runtime fires first (CPU-side
    // launch), then the GPU kernel completes.
    logger.handleActivity(launch);
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  // Collect every gpu_render_stage_event and every TrackEvent
  // packet's raw bytes for inspection.
  int kernelStageCount = 0;
  bool foundKernelEvent = false;
  uint64_t observedHwQueueIid = 0;
  bool foundHostCorrelation = false;
  bool foundCudaApi = false;
  bool foundNamedGpuRoot = false;
  bool foundChannelsGroup = false;
  std::set<uint64_t> boundHardwareQueues;
  std::set<uint64_t> boundLogicalQueues;
  std::optional<uint64_t> eventLogicalQueue;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      auto blob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder descriptor(
          blob.data, blob.size);
      const auto generic = decodeGenericGpuDescriptor(blob);
      if (generic.present && descriptor.has_name()) {
        const std::string descriptorName = descriptor.name().ToStdString();
        foundNamedGpuRoot |= descriptorName == "NVIDIA GeForce RTX 3090" &&
            generic.gpuId == kGpuDevice;
        foundChannelsGroup |= descriptorName == "Channels";
      }
      if (generic.hwQueueId) {
        boundHardwareQueues.insert(*generic.hwQueueId);
      }
      if (generic.logicalQueueId) {
        boundLogicalQueues.insert(*generic.logicalQueueId);
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      auto blob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          blob.data, blob.size);
      // Kernel stage uses stage_iid = kGpuKernelStageIid (= 1 in the
      // producer). Filter to kernel events only — memcpy / memset
      // would use 2 / 3.
      if (ev.stage_iid() == 1) {
        ++kernelStageCount;
        if (ev.event_id() == static_cast<uint64_t>(kCorrelationId)) {
          foundKernelEvent = true;
          EXPECT_EQ(ev.gpu_id(), kGpuDevice);
          EXPECT_EQ(ev.duration(), 500u);
          EXPECT_TRUE(ev.has_kernel_iid());
          EXPECT_TRUE(ev.has_hw_queue_iid());
          EXPECT_TRUE(ev.has_logical_queue_id());
          EXPECT_EQ(ev.logical_queue_id(), static_cast<uint64_t>(kGpuStream));
          observedHwQueueIid = ev.hw_queue_iid();
          eventLogicalQueue = ev.logical_queue_id();
        }
      }
    }
    if (pkt.has_track_event()) {
      auto teBlob = pkt.track_event();
      // gpu_correlation lives at extension field 3000 (above
      // TrackEvent_Decoder's MAX_FIELD_ID), so reach for it via raw
      // field iteration.
      auto gpuCorrBlob = findExtensionField(teBlob, /*fieldId=*/3000);
      if (gpuCorrBlob.size > 0) {
        // GpuCorrelation.render_stage_submission_event_ids = field 1
        // (repeated uint64). Iterate raw fields and look for our
        // correlation id.
        protozero::ProtoDecoder dec(gpuCorrBlob.data, gpuCorrBlob.size);
        for (auto f = dec.ReadField(); f.valid(); f = dec.ReadField()) {
          if (f.id() == 1 &&
              f.as_uint64() == static_cast<uint64_t>(kCorrelationId)) {
            foundHostCorrelation = true;
          }
        }
      }
      auto gpuApi = findExtensionVarint(teBlob, /*fieldId=*/3001);
      if (gpuApi.has_value() && *gpuApi == 4 /* GPU_API_CUDA */) {
        foundCudaApi = true;
      }
    }
  });

  EXPECT_EQ(kernelStageCount, 1)
      << "expected exactly one kernel-stage gpu_render_stage_event";
  EXPECT_TRUE(foundKernelEvent)
      << "kernel-stage event with event_id=" << kCorrelationId
      << " not found in trace";
  EXPECT_GT(observedHwQueueIid, 0u)
      << "kernel hw_queue_iid should be derived from the stream/channel "
      << "(allocated by getOrCreateHwQueueIid, starting past the fixed "
      << "stage iids 1-5)";
  EXPECT_TRUE(foundHostCorrelation)
      << "host TrackEvent missing GpuCorrelation extension (field 3000) "
      << "with render_stage_submission_event_ids=" << kCorrelationId;
  EXPECT_TRUE(foundCudaApi)
      << "host TrackEvent missing GpuApi=CUDA extension (field 3001)";
  EXPECT_TRUE(foundNamedGpuRoot)
      << "missing generic GPU placement anchor named from GpuInfo";
  EXPECT_TRUE(foundChannelsGroup) << "missing generic Channels group";
  const auto queueIds = hardwareQueueIdsByIid(outputPath);
  ASSERT_TRUE(queueIds.contains(observedHwQueueIid));
  EXPECT_TRUE(boundHardwareQueues.contains(queueIds.at(observedHwQueueIid)));
  ASSERT_TRUE(eventLogicalQueue.has_value())
      << "render event missing logical_queue_id";
  EXPECT_GT(*eventLogicalQueue, 0u);
  EXPECT_TRUE(boundLogicalQueues.contains(*eventLogicalQueue))
      << "logical descriptor must bind the render event's logical queue";
}

TEST(OutputPerfettoTest, MultiGpuLogicalQueuesAndNamesAreDistinct) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.multi_gpu_generic.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{},
        R"({"id": 0, "name": "NVIDIA H100"},)"
        R"({"id": 1, "name": "NVIDIA H100"})");

    for (int32_t device = 0; device < 2; ++device) {
      libkineto::GenericTraceActivity kernel;
      kernel.startTime = 1000 + device * 1000;
      kernel.endTime = kernel.startTime + 500;
      kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
      kernel.activityName = "kernel";
      kernel.device = device;
      kernel.resource = 7;
      kernel.id = device + 1;
      kernel.addMetadata(
          libkineto::CudaMetadataFields::kDevice, int64_t{device});
      kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
      kernel.addMetadata(libkineto::CudaMetadataFields::kChannel, uint64_t{2});
      logger.handleActivity(kernel);
    }
    logger.finalizeTrace();
  }

  std::map<int32_t, uint64_t> logicalQueueByGpu;
  std::map<int32_t, uint64_t> hwQueueByGpu;
  std::set<std::string> gpuRootNames;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_gpu_render_stage_event()) {
      const auto blob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder event(
          blob.data, blob.size);
      if (event.has_hw_queue_iid()) {
        hwQueueByGpu[event.gpu_id()] = event.hw_queue_iid();
      }
      if (event.has_logical_queue_id()) {
        logicalQueueByGpu[event.gpu_id()] = event.logical_queue_id();
      }
    }
    if (pkt.has_track_descriptor()) {
      const auto blob = pkt.track_descriptor();
      const auto generic = decodeGenericGpuDescriptor(blob);
      if (generic.gpuId && !generic.hwQueueId && !generic.logicalQueueId) {
        perfetto::protos::pbzero::TrackDescriptor_Decoder descriptor(
            blob.data, blob.size);
        if (descriptor.has_name() && !descriptor.has_parent_uuid()) {
          gpuRootNames.insert(descriptor.name().ToStdString());
        }
      }
    }
  });

  ASSERT_EQ(logicalQueueByGpu.size(), 2u);
  EXPECT_NE(logicalQueueByGpu.at(0), logicalQueueByGpu.at(1));
  ASSERT_EQ(hwQueueByGpu.size(), 2u);
  EXPECT_NE(hwQueueByGpu.at(0), hwQueueByGpu.at(1))
      << "same channel ID on different GPUs must bind distinct hw_queue_iid";
  const auto queueIds = hardwareQueueIdsByIid(outputPath);
  EXPECT_EQ(queueIds.at(hwQueueByGpu.at(0)), 2u);
  EXPECT_EQ(queueIds.at(hwQueueByGpu.at(1)), 2u);
  EXPECT_TRUE(gpuRootNames.contains("NVIDIA H100 #1"));
  EXPECT_TRUE(gpuRootNames.contains("NVIDIA H100 #2"));
}

TEST(OutputPerfettoTest, GenericQueueIdentitiesDoNotDependOnOrder) {
  const auto fileA =
      createTempTraceFile("PerfettoTraceLoggerTest.queue_order_a.", "");
  const auto fileB =
      createTempTraceFile("PerfettoTraceLoggerTest.queue_order_b.", "");

  auto emit = [](const std::string& path, bool reverse) {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    EXPECT_TRUE(logger.initializeOutputStream(path));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "NVIDIA H100"})");
    const std::array<int32_t, 2> forward{7, 9};
    const std::array<int32_t, 2> backward{9, 7};
    const auto& streams = reverse ? backward : forward;
    for (int32_t stream : streams) {
      libkineto::GenericTraceActivity copy;
      copy.startTime = 1000 + stream;
      copy.endTime = 1500 + stream;
      copy.activityType = libkineto::ActivityType::GPU_MEMCPY;
      copy.activityName = "copy";
      copy.device = 0;
      copy.resource = stream;
      copy.id = stream;
      copy.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});
      copy.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{stream});
      const uint64_t channel = stream == 7 ? 0 : 42;
      copy.addMetadata(libkineto::CudaMetadataFields::kChannel, channel);
      logger.handleActivity(copy);
    }
    logger.finalizeTrace();
  };
  emit(fileA.path(), /*reverse=*/false);
  emit(fileB.path(), /*reverse=*/true);

  struct QueueIdentities {
    std::map<std::string, uint64_t> hardwareQueueId;
    std::map<std::string, uint64_t> hardwareTrackUuid;
    std::map<uint64_t, uint64_t> iidByChannel;
    std::map<std::string, uint64_t> logicalQueueId;
  };
  auto identities = [](const std::string& path) {
    QueueIdentities result;
    const auto queueIds = hardwareQueueIdsByIid(path);
    forEachTracePacket(path, [&](const protozero::ConstBytes& pktBytes) {
      perfetto::protos::pbzero::TracePacket_Decoder pkt(
          pktBytes.data, pktBytes.size);
      if (pkt.has_gpu_render_stage_event()) {
        perfetto::protos::pbzero::GpuRenderStageEvent_Decoder event(
            pkt.gpu_render_stage_event());
        const auto iid = event.hw_queue_iid();
        ASSERT_TRUE(queueIds.contains(iid));
        EXPECT_EQ(queueIds.at(iid), event.event_id() == 7 ? 0u : 42u);
        result.iidByChannel[queueIds.at(iid)] = iid;
      }
      if (!pkt.has_track_descriptor()) {
        return;
      }
      const auto blob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder descriptor(
          blob.data, blob.size);
      if (!descriptor.has_name()) {
        return;
      }
      const auto generic = decodeGenericGpuDescriptor(blob);
      const std::string name = descriptor.name().ToStdString();
      if (generic.hwQueueId) {
        result.hardwareQueueId[name] = *generic.hwQueueId;
        result.hardwareTrackUuid[name] = descriptor.uuid();
      }
      if (generic.logicalQueueId) {
        result.logicalQueueId[name] = *generic.logicalQueueId;
      }
    });
    return result;
  };

  const auto a = identities(fileA.path());
  const auto b = identities(fileB.path());
  const std::map<std::string, uint64_t> expected{
      {"Channel #0", 0}, {"Channel #42", 42}};
  EXPECT_EQ(a.hardwareQueueId, expected);
  EXPECT_EQ(b.hardwareQueueId, expected);
  EXPECT_EQ(a.hardwareTrackUuid, b.hardwareTrackUuid);
  EXPECT_EQ(a.logicalQueueId, b.logicalQueueId);
  EXPECT_EQ(a.logicalQueueId.size(), 2u);

  // Reversing encounter order swaps only the local interning references.
  ASSERT_EQ(a.iidByChannel.size(), 2u);
  ASSERT_EQ(b.iidByChannel.size(), 2u);
  EXPECT_NE(a.iidByChannel.at(0), b.iidByChannel.at(0));
  EXPECT_EQ(a.iidByChannel.at(0), b.iidByChannel.at(42));
  EXPECT_EQ(a.iidByChannel.at(42), b.iidByChannel.at(0));
}

TEST(OutputPerfettoTest, GpuAnnotationUsesLogicalQueueTrackEvent) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.gpu_annotation.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "NVIDIA GeForce RTX 3090"})");

    const int32_t pid = processId();
    libkineto::ResourceInfo cpuThread{
        /*id=*/42,
        /*sortIndex=*/0,
        /*deviceId=*/pid,
        /*name=*/"cpu_thread"};
    logger.handleResourceInfo(cpuThread);
    libkineto::GenericTraceActivity cpuInstant;
    cpuInstant.startTime = 500;
    cpuInstant.endTime = 500;
    cpuInstant.activityType = libkineto::ActivityType::CPU_INSTANT_EVENT;
    cpuInstant.activityName = "set_default_track";
    cpuInstant.device = pid;
    cpuInstant.resource = 42;
    cpuInstant.threadId = 42;
    logger.handleActivity(cpuInstant);

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "kernel";
    kernel.device = 0;
    kernel.resource = 7;
    kernel.id = 1;
    kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});
    kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
    logger.handleActivity(kernel);

    libkineto::GenericTraceActivity annotation;
    annotation.startTime = 1000;
    annotation.endTime = 2000;
    annotation.activityType = libkineto::ActivityType::GPU_USER_ANNOTATION;
    annotation.activityName = "ProfilerStep#1";
    annotation.device = 0;
    annotation.resource = 7;
    logger.handleActivity(annotation);

    libkineto::GenericTraceActivity nestedAnnotation;
    nestedAnnotation.startTime = 1500;
    nestedAnnotation.endTime = 1800;
    nestedAnnotation.activityType =
        libkineto::ActivityType::GPU_USER_ANNOTATION;
    nestedAnnotation.activityName = "Inner#1";
    nestedAnnotation.device = 0;
    nestedAnnotation.resource = 7;
    logger.handleActivity(nestedAnnotation);

    libkineto::GenericTraceActivity nextAnnotation;
    nextAnnotation.startTime = 2000;
    nextAnnotation.endTime = 3000;
    nextAnnotation.activityType = libkineto::ActivityType::GPU_USER_ANNOTATION;
    nextAnnotation.activityName = "ProfilerStep#2";
    nextAnnotation.device = 0;
    nextAnnotation.resource = 7;
    logger.handleActivity(nextAnnotation);
    logger.finalizeTrace();
  }

  int renderStageCount = 0;
  std::optional<uint64_t> kernelStart;
  std::optional<uint64_t> kernelEnd;
  std::vector<uint64_t> beginTimestamps;
  std::vector<uint64_t> endTimestamps;
  std::optional<uint64_t> logicalTrackUuid;
  bool annotationUsesLogicalTrack = true;
  bool foundLogicalQueue = false;
  PacketTimestamps timestamps;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    const uint64_t timestamp = timestamps.resolve(pkt);
    if (pkt.has_gpu_render_stage_event()) {
      ++renderStageCount;
      const auto blob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder event(
          blob.data, blob.size);
      kernelStart = timestamp;
      kernelEnd = timestamp + event.duration();
    }
    if (pkt.has_track_descriptor()) {
      const auto blob = pkt.track_descriptor();
      const auto generic = decodeGenericGpuDescriptor(blob);
      if (generic.logicalQueueId) {
        foundLogicalQueue = true;
        perfetto::protos::pbzero::TrackDescriptor_Decoder descriptor(
            blob.data, blob.size);
        logicalTrackUuid = descriptor.uuid();
      }
    }
    if (pkt.has_track_event()) {
      const auto blob = pkt.track_event();
      perfetto::protos::pbzero::TrackEvent_Decoder event(blob.data, blob.size);
      if (event.type() ==
          perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN) {
        beginTimestamps.push_back(timestamp);
        annotationUsesLogicalTrack &= logicalTrackUuid.has_value() &&
            event.has_track_uuid() && event.track_uuid() == *logicalTrackUuid;
      }
      if (event.type() ==
          perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END) {
        endTimestamps.push_back(timestamp);
        annotationUsesLogicalTrack &= logicalTrackUuid.has_value() &&
            event.has_track_uuid() && event.track_uuid() == *logicalTrackUuid;
      }
    }
  });

  EXPECT_TRUE(foundLogicalQueue);
  EXPECT_TRUE(annotationUsesLogicalTrack);
  ASSERT_TRUE(kernelStart.has_value());
  ASSERT_TRUE(kernelEnd.has_value());
  EXPECT_EQ(*kernelStart, 1000u);
  EXPECT_EQ(*kernelEnd, 2000u);
  EXPECT_EQ(beginTimestamps, (std::vector<uint64_t>{1000u, 1500u, 2000u}));
  EXPECT_EQ(endTimestamps, (std::vector<uint64_t>{2000u, 1800u, 3000u}));
  EXPECT_EQ(renderStageCount, 1)
      << "only the kernel, not the resolved annotation, is a render stage";
}

TEST(OutputPerfettoTest, UnresolvedGpuAnnotationUsesFallbackLane) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.gpu_annotation_fallback.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "NVIDIA GeForce RTX 3090"})");

    libkineto::GenericTraceActivity annotation;
    annotation.startTime = 1000;
    annotation.endTime = 2000;
    annotation.activityType = libkineto::ActivityType::GPU_USER_ANNOTATION;
    annotation.activityName = "unresolved";
    annotation.device = 0;
    annotation.resource = -1;
    logger.handleActivity(annotation);
    logger.finalizeTrace();
  }

  int renderStageCount = 0;
  int rangeTrackEventCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    renderStageCount += pkt.has_gpu_render_stage_event();
    if (pkt.has_track_event()) {
      const auto blob = pkt.track_event();
      perfetto::protos::pbzero::TrackEvent_Decoder event(blob.data, blob.size);
      rangeTrackEventCount += event.type() ==
              perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN ||
          event.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END;
    }
  });

  EXPECT_EQ(renderStageCount, 1);
  EXPECT_EQ(rangeTrackEventCount, 0);
}

TEST(OutputPerfettoTest, HipChannelUsesQueueName) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.hip_channel_name.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "AMD MI300X"})");

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 1500;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "hip_kernel";
    kernel.device = 0;
    kernel.resource = 7;
    kernel.id = 1;
    kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});
    kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
    kernel.addMetadata(libkineto::CudaMetadataFields::kChannel, uint64_t{3});
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  std::optional<std::string> queueTrackName;
  bool foundQueuesGroup = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_descriptor()) {
      return;
    }
    const auto blob = pkt.track_descriptor();
    const auto generic = decodeGenericGpuDescriptor(blob);
    perfetto::protos::pbzero::TrackDescriptor_Decoder descriptor(
        blob.data, blob.size);
    if (!descriptor.has_name()) {
      return;
    }
    const std::string name = descriptor.name().ToStdString();
    foundQueuesGroup |= generic.present && !generic.gpuId &&
        !generic.hwQueueId && !generic.logicalQueueId && name == "Queues";
    if (generic.hwQueueId) {
      queueTrackName = name;
    }
  });

  EXPECT_TRUE(foundQueuesGroup);
  EXPECT_EQ(queueTrackName, "Queue #3");
}

TEST(OutputPerfettoTest, HsaQueueKeysRocmHwQueueLane) {
  // Within a process, kernels on the same HSA queue share a lane regardless
  // of HIP stream. The display ordinal ("Queue #N") is not the queue ID.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.hsa_queue.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int32_t kDevice = 1;
  // Equal low bits catch accidental truncation of the raw HSA queue ID.
  constexpr uint64_t kQueueA = 7;
  constexpr uint64_t kQueueB = (uint64_t{1} << 32) | kQueueA;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(/*metadata=*/{}, /*deviceProperties=*/"");

    auto makeKernel = [](const char* name, int32_t stream, uint64_t hsaQueue) {
      libkineto::GenericTraceActivity act;
      act.startTime = 1000 + stream;
      act.endTime = 1500 + stream;
      act.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
      act.activityName = name;
      act.device = kDevice;
      act.resource = stream;
      act.id = stream;
      act.addMetadata(
          libkineto::RocmMetadataFields::kDevice,
          static_cast<int64_t>(kDevice));
      act.addMetadata(
          libkineto::RocmMetadataFields::kStream, static_cast<int64_t>(stream));
      act.addMetadata(libkineto::RocmMetadataFields::kHsaQueue, hsaQueue);
      return act;
    };

    // Same queue, different streams -> should share a lane.
    logger.handleActivity(makeKernel("k0", /*stream=*/1, kQueueA));
    logger.handleActivity(makeKernel("k1", /*stream=*/2, kQueueA));
    // Same stream as k0, different queue -> distinct lane.
    logger.handleActivity(makeKernel("k2", /*stream=*/1, kQueueB));
    logger.finalizeTrace();
  }

  std::map<uint64_t, std::string> nameByIid;
  std::vector<uint64_t> hwQueueIids;
  std::map<std::string, uint64_t> idByTrackName;

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_interned_data()) {
      auto blob = pkt.interned_data();
      perfetto::protos::pbzero::InternedData_Decoder interned(
          blob.data, blob.size);
      for (auto it = interned.gpu_specifications(); it; ++it) {
        perfetto::protos::pbzero::InternedGpuRenderStageSpecification_Decoder
            spec(*it);
        if (spec.has_iid()) {
          nameByIid[spec.iid()] = spec.name().ToStdString();
        }
      }
    }
    if (pkt.has_track_descriptor()) {
      const auto blob = pkt.track_descriptor();
      const auto gpu = decodeGenericGpuDescriptor(blob);
      if (gpu.hwQueueId) {
        perfetto::protos::pbzero::TrackDescriptor_Decoder td(blob);
        idByTrackName[td.name().ToStdString()] = *gpu.hwQueueId;
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      auto blob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          blob.data, blob.size);
      hwQueueIids.push_back(ev.hw_queue_iid());
    }
  });

  ASSERT_EQ(hwQueueIids.size(), 3u) << "expected 3 gpu_render_stage events";
  const auto queueIds = hardwareQueueIdsByIid(outputPath);
  ASSERT_TRUE(queueIds.contains(hwQueueIids[0]));
  ASSERT_TRUE(queueIds.contains(hwQueueIids[2]));
  const auto idA = queueIds.at(hwQueueIids[0]);
  const auto idB = queueIds.at(hwQueueIids[2]);
  EXPECT_NE(idA, idB);
  EXPECT_NE(idA & (uint64_t{1} << 63), 0u);
  EXPECT_NE(idB & (uint64_t{1} << 63), 0u);
  const std::map<std::string, uint64_t> expectedTracks{
      {"Queue #1", idA}, {"Queue #2", idB}};
  EXPECT_EQ(idByTrackName, expectedTracks);
  EXPECT_EQ(hwQueueIids[0], hwQueueIids[1])
      << "kernels on the same hsa_queue must share a hw-queue lane "
      << "regardless of stream";
  EXPECT_NE(hwQueueIids[0], hwQueueIids[2])
      << "kernels on different hsa_queues must land on distinct lanes "
      << "even when they share a stream";
  EXPECT_EQ(nameByIid[hwQueueIids[0]], "Queue #1")
      << "first hsa_queue on the device is named Queue #1";
  EXPECT_EQ(nameByIid[hwQueueIids[2]], "Queue #2")
      << "second hsa_queue on the device is named Queue #2";
}

TEST(OutputPerfettoTest, ChannelAndStreamFallbackWithSameIdDoNotCollide) {
  // On any device, a CUDA activity with CUPTI `channelID == N` and an activity
  // without a channel/hsa_queue falling back to `streamId == N` must receive
  // distinct HW-queue IIDs and distinct hardware queue TrackDescriptors.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.channel_stream_disjoint.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity withChannel;
    withChannel.startTime = 1000;
    withChannel.endTime = 2000;
    withChannel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    withChannel.activityName = "kernel_on_channel_7";
    withChannel.device = 1;
    withChannel.resource = 7;
    withChannel.id = 1;
    withChannel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{1});
    withChannel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
    withChannel.addMetadata(
        libkineto::CudaMetadataFields::kChannel, uint64_t{7});
    logger.handleActivity(withChannel);

    libkineto::GenericTraceActivity streamFallback;
    streamFallback.startTime = 2000;
    streamFallback.endTime = 3000;
    streamFallback.activityType = libkineto::ActivityType::GPU_MEMCPY;
    streamFallback.activityName = "memcpy_stream_7_no_channel";
    streamFallback.device = 1;
    streamFallback.resource = 7;
    streamFallback.id = 2;
    streamFallback.addMetadata(
        libkineto::CudaMetadataFields::kDevice, int64_t{1});
    streamFallback.addMetadata(
        libkineto::CudaMetadataFields::kStream, int64_t{7});
    logger.handleActivity(streamFallback);

    logger.finalizeTrace();
  }

  std::vector<uint64_t> hwQueueIids;
  std::map<uint64_t, std::string> nameByIid;
  const auto hwQueueIdByIid = hardwareQueueIdsByIid(outputPath);
  std::map<uint64_t, uint64_t> trackUuidByHwQueueId;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_interned_data()) {
      perfetto::protos::pbzero::InternedData_Decoder interned(
          pkt.interned_data());
      for (auto it = interned.gpu_specifications(); it; ++it) {
        perfetto::protos::pbzero::InternedGpuRenderStageSpecification_Decoder
            spec(*it);
        if (spec.has_iid() && spec.has_name()) {
          nameByIid[spec.iid()] = spec.name().ToStdString();
        }
      }
    }
    if (pkt.has_track_descriptor()) {
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          pkt.track_descriptor());
      const auto gpu = decodeGenericGpuDescriptor(pkt.track_descriptor());
      if (gpu.hwQueueId && td.has_uuid()) {
        trackUuidByHwQueueId[*gpu.hwQueueId] = td.uuid();
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          pkt.gpu_render_stage_event());
      if (ev.has_hw_queue_iid()) {
        hwQueueIids.push_back(ev.hw_queue_iid());
      }
    }
  });

  ASSERT_EQ(hwQueueIids.size(), 2u);
  EXPECT_NE(hwQueueIids[0], hwQueueIids[1]);
  EXPECT_EQ(nameByIid[hwQueueIids[0]], "Channel #7");
  EXPECT_EQ(nameByIid[hwQueueIids[1]], "Stream #7");
  const auto channel = hwQueueIdByIid.at(hwQueueIids[0]);
  const auto fallback = hwQueueIdByIid.at(hwQueueIids[1]);
  EXPECT_EQ(channel, 7u);
  EXPECT_NE(channel, fallback);
  EXPECT_NE(
      trackUuidByHwQueueId.at(channel), trackUuidByHwQueueId.at(fallback));
}

TEST(OutputPerfettoTest, EmitsAllTypeMetaDtypesAsScalarTypeEnums) {
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.dtypes.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity op;
    op.startTime = 1000;
    op.endTime = 2000;
    op.activityType = libkineto::ActivityType::CPU_OP;
    op.activityName = "aten::dtype_test";
    op.device = processId();
    op.resource = 777;
    op.threadId = 777;
    op.id = 1;
    op.addMetadata(
        libkineto::GenericMetadataFields::kInputType,
        std::vector<std::string>{
            "unsigned char",
            "signed char",
            "short",
            "int",
            "long",
            "c10::Half",
            "float",
            "double",
            "c10::complex<Half>",
            "c10::complex<float>",
            "c10::complex<double>",
            "bool",
            "c10::qint8",
            "c10::quint8",
            "c10::qint32",
            "c10::BFloat16",
            "c10::quint4x2",
            "c10::quint2x4",
            "c10::bits1x8",
            "c10::bits2x4",
            "c10::bits4x2",
            "c10::bits8",
            "c10::bits16",
            "c10::Float8_e5m2",
            "c10::Float8_e4m3fn",
            "c10::Float8_e5m2fnuz",
            "c10::Float8_e4m3fnuz",
            "unsigned short",
            "unsigned int",
            "unsigned long",
            "c10::dummy_uint1_7_t<1>",
            "c10::dummy_uint1_7_t<2>",
            "c10::dummy_uint1_7_t<3>",
            "c10::dummy_uint1_7_t<4>",
            "c10::dummy_uint1_7_t<5>",
            "c10::dummy_uint1_7_t<6>",
            "c10::dummy_uint1_7_t<7>",
            "c10::dummy_int1_7_t<1>",
            "c10::dummy_int1_7_t<2>",
            "c10::dummy_int1_7_t<3>",
            "c10::dummy_int1_7_t<4>",
            "c10::dummy_int1_7_t<5>",
            "c10::dummy_int1_7_t<6>",
            "c10::dummy_int1_7_t<7>",
            "c10::Float8_e8m0fnu",
            "c10::Float4_e2m1fn_x2",
            "c10::complex<BFloat16>",
            "c10::Float8_e5m3fnu",
            "c10::Float6_e2m3fn_x4"});

    logger.handleActivity(op);
    logger.finalizeTrace();
  }

  std::vector<uint64_t> emittedDtypes;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_event()) {
      return;
    }
    auto te = pkt.track_event();
    auto kineto = findExtensionField(te, /*fieldId=*/3092);
    if (kineto.size == 0) {
      return;
    }
    protozero::ProtoDecoder inputs(kineto.data, kineto.size);
    for (auto field = inputs.ReadField(); field.valid();
         field = inputs.ReadField()) {
      if (field.id() != 5) {
        continue;
      }
      const auto dtype = findExtensionVarint(field.as_bytes(), /*fieldId=*/3);
      if (dtype.has_value()) {
        emittedDtypes.push_back(*dtype);
      }
    }
  });

  std::vector<uint64_t> expectedDtypes;
  for (uint64_t dtype = 0; dtype <= 48; ++dtype) {
    expectedDtypes.push_back(dtype);
  }
  EXPECT_EQ(emittedDtypes, expectedDtypes);
}

TEST(OutputPerfettoTest, EmitsTensorListInputFromTypedMetadata) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.typed_tensorlist.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity op;
    op.startTime = 1000;
    op.endTime = 2000;
    op.activityType = libkineto::ActivityType::CPU_OP;
    op.activityName = "aten::cat";
    op.device = processId();
    op.resource = 777;
    op.threadId = 777;
    op.id = 1;
    namespace fields = libkineto::GenericMetadataFields;
    // arg 0: a TensorList of two [2, 2] tensors; arg 1: a scalar slot (empty).
    op.addMetadata(
        fields::kInputDims,
        libkineto::InputShapes{
            libkineto::TensorListShapes{{2, 2}, {2, 2}},
            std::vector<int64_t>{}});
    op.addMetadata(
        fields::kInputStrides,
        libkineto::InputShapes{
            libkineto::TensorListShapes{{4, 1}, {4, 1}},
            std::vector<int64_t>{}});
    op.addMetadata(
        fields::kInputType, std::vector<std::string>{"TensorList", "Scalar"});

    logger.handleActivity(op);
    logger.finalizeTrace();
  }

  bool foundTensorList = false;
  int tensorCount = 0;
  int tensorsWithStrides = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_event()) {
      return;
    }
    auto te = pkt.track_event();
    auto kineto = findExtensionField(te, /*fieldId=*/3092);
    if (kineto.size == 0) {
      return;
    }
    protozero::ProtoDecoder inputs(kineto.data, kineto.size);
    for (auto f = inputs.ReadField(); f.valid(); f = inputs.ReadField()) {
      if (f.id() != 5) {
        continue;
      }
      auto input = f.as_bytes();
      auto tl = findExtensionField(input, /*fieldId=*/6); // tensor_list
      if (tl.size == 0) {
        continue;
      }
      foundTensorList = true;
      protozero::ProtoDecoder tensors(tl.data, tl.size);
      for (auto tf = tensors.ReadField(); tf.valid();
           tf = tensors.ReadField()) {
        if (tf.id() != 1) {
          continue;
        }
        ++tensorCount;
        auto tensor = tf.as_bytes();
        if (findExtensionField(tensor, /*fieldId=*/2).size > 0) {
          ++tensorsWithStrides;
        }
      }
    }
  });

  EXPECT_TRUE(foundTensorList)
      << "typed InputShapes should emit a nested TensorInput.tensor_list";
  EXPECT_EQ(tensorCount, 2) << "tensor_list should hold one entry per tensor";
  EXPECT_EQ(tensorsWithStrides, 2)
      << "each nested tensor should carry its own strides";
}

TEST(OutputPerfettoTest, HipApiCallTaggedAsHipNotCuda) {
  // On an AMD capture, kineto's HIP backend reports `hip*` runtime
  // calls under `CUDA_RUNTIME` ActivityType (the activity-type
  // taxonomy predates a separate HIP namespace). Without a HIP
  // signal from `handleTraceStart` deviceProperties, every host API
  // call would land in `gpu_api = GPU_API_UNDEFINED`. With an AMD
  // device advertised, both the per-event `gpu_api` extension and
  // the one-shot `InternedGraphicsContext::api` must come out as
  // HIP.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.hip_api.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  const int32_t kCpuPid = processId();
  constexpr int32_t kCpuTid = 100;
  constexpr int32_t kGpuDevice = 0;
  constexpr int32_t kGpuStream = 1;
  constexpr int64_t kCorrelationId = 7;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    // Drive `handleTraceStart` with an AMD-shaped deviceProperties
    // JSON so `graphicsContextApi_` resolves to HIP from the "AMD"
    // name match.
    const std::string deviceProps =
        R"({"id": 0, "name": "AMD Radeon Pro VII"})";
    logger.handleTraceStart(/*metadata=*/{}, deviceProps);

    libkineto::ResourceInfo cpuThread{
        /*id=*/kCpuTid,
        /*sortIndex=*/0,
        /*deviceId=*/kCpuPid,
        /*name=*/"cpu_thread"};
    logger.handleResourceInfo(cpuThread);

    libkineto::GenericTraceActivity launch;
    launch.startTime = 1000;
    launch.endTime = 1100;
    // kineto's RocprofActivity backend reports HIP runtime calls with
    // this ActivityType — see `RocprofActivity.h::type()`.
    launch.activityType = libkineto::ActivityType::CUDA_RUNTIME;
    launch.activityName = "hipLaunchKernel";
    launch.device = kCpuPid;
    launch.resource = kCpuTid;
    launch.threadId = kCpuTid;
    launch.id = kCorrelationId;

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 2000;
    kernel.endTime = 2500;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "test_kernel";
    kernel.device = kGpuDevice;
    kernel.resource = kGpuStream;
    kernel.id = kCorrelationId;
    kernel.addMetadata(
        libkineto::CudaMetadataFields::kStream,
        static_cast<int64_t>(kGpuStream));
    kernel.addMetadata(
        libkineto::CudaMetadataFields::kDevice,
        static_cast<int64_t>(kGpuDevice));

    logger.handleActivity(launch);
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  bool foundHipApi = false;
  bool foundCudaApi = false;
  bool foundHipContext = false;
  bool foundCudaContext = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_event()) {
      auto teBlob = pkt.track_event();
      auto gpuApi = findExtensionVarint(teBlob, /*fieldId=*/3001);
      if (gpuApi.has_value()) {
        if (*gpuApi == 5 /* GPU_API_HIP */) {
          foundHipApi = true;
        } else if (*gpuApi == 4 /* GPU_API_CUDA */) {
          foundCudaApi = true;
        }
      }
    }
    if (pkt.has_interned_data()) {
      perfetto::protos::pbzero::InternedData_Decoder interned(
          pkt.interned_data());
      for (auto it = interned.graphics_contexts(); it; ++it) {
        perfetto::protos::pbzero::InternedGraphicsContext_Decoder ctx(*it);
        if (ctx.has_api()) {
          int api = ctx.api();
          if (api ==
              perfetto::protos::pbzero::InternedGraphicsContext_Api::HIP) {
            foundHipContext = true;
          } else if (
              api ==
              perfetto::protos::pbzero::InternedGraphicsContext_Api::CUDA) {
            foundCudaContext = true;
          }
        }
      }
    }
  });

  EXPECT_TRUE(foundHipApi)
      << "hipLaunchKernel TrackEvent should carry gpu_api=GPU_API_HIP";
  EXPECT_FALSE(foundCudaApi)
      << "hipLaunchKernel TrackEvent must not carry gpu_api=GPU_API_CUDA";
  EXPECT_TRUE(foundHipContext)
      << "InternedGraphicsContext must carry api=HIP after a hip* host call";
  EXPECT_FALSE(foundCudaContext)
      << "InternedGraphicsContext must not carry api=CUDA on a HIP capture";
}

TEST(OutputPerfettoTest, GpuApiDefaultsToUndefinedWithoutDeviceMatch) {
  // Detection in `handleTraceStart` matches GPU `name` substrings:
  // "NVIDIA" → CUDA, "AMD" → HIP, anything else (or no
  // `handleTraceStart` call at all) → UNDEFINED. Without a
  // recognisable vendor, the UI falls back to its own categorisation
  // rather than getting a wrong tag. Drive a session that emits a
  // kernel + host API call without calling `handleTraceStart` and
  // assert both the per-event `gpu_api` and the
  // `InternedGraphicsContext::api` come out as UNDEFINED.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.undefined_api.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    // No handleTraceStart — graphicsContextApi_ stays at the default
    // UNDEFINED.

    libkineto::GenericTraceActivity launch;
    launch.startTime = 1000;
    launch.endTime = 1100;
    launch.activityType = libkineto::ActivityType::CUDA_RUNTIME;
    launch.activityName = "cudaLaunchKernel";
    launch.device = processId();
    launch.resource = 100;
    launch.threadId = 100;
    launch.id = 1;

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 2000;
    kernel.endTime = 2500;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "test_kernel";
    kernel.device = 0;
    kernel.resource = 1;
    kernel.id = 1;
    kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{1});
    kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});

    logger.handleActivity(launch);
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  bool foundCudaApi = false;
  bool foundHipApi = false;
  bool foundCudaContext = false;
  bool foundHipContext = false;
  bool foundUndefinedContext = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_event()) {
      auto teBlob = pkt.track_event();
      auto gpuApi = findExtensionVarint(teBlob, /*fieldId=*/3001);
      if (gpuApi.has_value()) {
        if (*gpuApi == 4 /* CUDA */) {
          foundCudaApi = true;
        } else if (*gpuApi == 5 /* HIP */) {
          foundHipApi = true;
        }
      }
    }
    if (pkt.has_interned_data()) {
      perfetto::protos::pbzero::InternedData_Decoder interned(
          pkt.interned_data());
      for (auto it = interned.graphics_contexts(); it; ++it) {
        perfetto::protos::pbzero::InternedGraphicsContext_Decoder ctx(*it);
        if (ctx.has_api()) {
          int api = ctx.api();
          using ContextApi =
              perfetto::protos::pbzero::InternedGraphicsContext_Api;
          if (api == ContextApi::CUDA) {
            foundCudaContext = true;
          } else if (api == ContextApi::HIP) {
            foundHipContext = true;
          } else if (api == ContextApi::UNDEFINED) {
            foundUndefinedContext = true;
          }
        }
      }
    }
  });

  EXPECT_FALSE(foundCudaApi);
  EXPECT_FALSE(foundHipApi);
  EXPECT_FALSE(foundCudaContext);
  EXPECT_FALSE(foundHipContext);
  EXPECT_TRUE(foundUndefinedContext);
}

TEST(OutputPerfettoTest, EmitsKernelMetadataAndLaunchArgs) {
  // Drive a single CONCURRENT_KERNEL with typed CUPTI metadata
  // (grid / block / occupancy / channel / device / stream / registers)
  // and assert that the producer surfaces:
  //   - launch.grid_size / launch.workgroup_size Dim3 fields
  //   - launch.args entries keyed by ComputeArgIid values (device,
  //     stream, shared_mem_dynamic, occupancy_*)
  //   - InternedComputeKernel record (field 1000 on InternedData)
  //     with the demangled name and process information
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.gpu_metadata.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kCorrelationId = 99;
  constexpr int32_t kGpuDevice = 1;
  constexpr int32_t kGpuStream = 3;
  // Stable iids that mirror the producer-side ComputeArgIid enum
  // (PerfettoTraceLogger.cpp). Reproduced here so the test breaks
  // loudly if the enum values shift unintentionally. Only args a known
  // consumer reads by name get a stable iid; the rest (channel,
  // channel_type, queued, graph_id/graph_node_id) ride the dynamic
  // fallback and are checked by name below.
  constexpr uint64_t kIidWorkgroupSize = 1;
  constexpr uint64_t kIidGridSize = 2;
  constexpr uint64_t kIidThreadCount = 3;
  constexpr uint64_t kIidSharedMemDynamic = 4;
  constexpr uint64_t kIidRegistersPerThread = 5;
  constexpr uint64_t kIidOccupancyLimitBlocks = 6;
  constexpr uint64_t kIidOccupancyLimitRegisters = 7;
  constexpr uint64_t kIidOccupancyLimitSharedMem = 8;
  constexpr uint64_t kIidOccupancyLimitWarps = 9;
  constexpr uint64_t kIidOccupancyLimitBarriers = 10;
  constexpr uint64_t kIidProcessName = 13;
  constexpr uint64_t kIidProcessId = 14;
  constexpr uint64_t kIidDevice = 15;
  constexpr uint64_t kIidStream = 16;
  constexpr uint64_t kIidContext = 17;
  // First dynamic compute-arg-name iid; mirrors
  // kFirstDynamicComputeArgNameIid in PerfettoTraceLogger.cpp.
  constexpr uint64_t kFirstDynamicIid = 64;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "metadata_test_kernel";
    kernel.device = kGpuDevice;
    kernel.resource = kGpuStream;
    kernel.id = kCorrelationId;
    namespace fields = libkineto::CudaMetadataFields;
    kernel.addMetadata(fields::kGrid, std::vector<int64_t>{2, 3, 4});
    kernel.addMetadata(fields::kBlock, std::vector<int64_t>{5, 6, 7});
    kernel.addMetadata(fields::kDevice, static_cast<int64_t>(kGpuDevice));
    kernel.addMetadata(fields::kStream, static_cast<int64_t>(kGpuStream));
    kernel.addMetadata(fields::kChannel, uint64_t{2});
    kernel.addMetadata(fields::kChannelType, int64_t{1}); // 1 = COMPUTE
    kernel.addMetadata(fields::kRegistersPerThread, uint64_t{42});
    kernel.addMetadata(fields::kSharedMemory, int64_t{128});
    kernel.addMetadata(fields::kQueued, uint64_t{555});
    kernel.addMetadata(fields::kContext, uint64_t{7});
    kernel.addMetadata(fields::kGraphId, uint64_t{88});
    kernel.addMetadata(fields::kGraphNodeId, uint64_t{99});
    kernel.addMetadata(fields::kBlockLimitRegs, int64_t{10});
    kernel.addMetadata(fields::kBlockLimitSharedMem, int64_t{11});
    kernel.addMetadata(fields::kBlockLimitWarps, int64_t{12});
    kernel.addMetadata(fields::kBlockLimitBlocks, int64_t{13});
    kernel.addMetadata(fields::kBlockLimitBarriers, int64_t{14});
    kernel.addMetadata(fields::kAllocatedRegistersPerBlock, int64_t{256});
    kernel.addMetadata(fields::kAllocatedSharedMemPerBlock, uint64_t{2048});
    kernel.addMetadata(fields::kActiveBlocksPerMultiprocessor, int64_t{2});
    kernel.addMetadata(fields::kLimitingFactors, std::string{"WARPS"});

    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  // Walk the trace and capture the kernel event + the InternedData
  // bytes that arrived alongside it.
  bool foundKernelEvent = false;
  std::map<uint64_t, uint64_t> launchArgsUint;
  std::optional<std::array<uint32_t, 3>> gridDim;
  std::optional<std::array<uint32_t, 3>> blockDim;
  std::set<uint64_t> kernelIids;
  std::string demangledName;
  std::map<uint64_t, uint64_t> kernelInternedArgsUint;
  std::map<uint64_t, std::string> kernelInternedArgsString;
  std::map<uint64_t, std::string> computeArgNames; // iid -> name

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    // Pull the InternedComputeKernel record (field 1000) and the
    // InternedComputeArgName records (field 1001) on InternedData — both
    // sit above InternedData_Decoder's MAX_FIELD_ID, so reach for them via
    // raw field iteration over the InternedData blob.
    if (pkt.has_interned_data()) {
      auto idBlob = pkt.interned_data();
      protozero::ProtoDecoder dec(idBlob.data, idBlob.size);
      for (auto f = dec.ReadField(); f.valid(); f = dec.ReadField()) {
        if (f.id() == 1001) {
          auto nBlob = f.as_bytes();
          perfetto::protos::pbzero::InternedComputeArgName_Decoder n(
              nBlob.data, nBlob.size);
          if (n.has_iid() && n.has_name()) {
            computeArgNames[n.iid()] = n.name().ToStdString();
          }
          continue;
        }
        if (f.id() != 1000) {
          continue;
        }
        auto kBlob = f.as_bytes();
        perfetto::protos::pbzero::InternedComputeKernel_Decoder k(
            kBlob.data, kBlob.size);
        if (k.has_iid()) {
          kernelIids.insert(k.iid());
        }
        if (k.has_demangled_name()) {
          demangledName = k.demangled_name().ToStdString();
        }
        // Each ExtraComputeArg: name_iid + one of {uint,int,double,
        // string}_value. Capture uint + string values so the
        // assertions below can probe specific iids without re-parsing.
        if (k.has_args()) {
          for (auto it = k.args(); it; ++it) {
            perfetto::protos::pbzero::
                GpuRenderStageEvent_ExtraComputeArg_Decoder arg(*it);
            const uint64_t nameIid = arg.name_iid();
            if (arg.has_uint_value()) {
              kernelInternedArgsUint[nameIid] = arg.uint_value();
            }
            if (arg.has_string_value()) {
              kernelInternedArgsString[nameIid] =
                  arg.string_value().ToStdString();
            }
          }
        }
      }
    }

    if (!pkt.has_gpu_render_stage_event()) {
      return;
    }
    auto evBlob = pkt.gpu_render_stage_event();
    perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
        evBlob.data, evBlob.size);
    if (ev.event_id() != static_cast<uint64_t>(kCorrelationId)) {
      return;
    }
    foundKernelEvent = true;
    ASSERT_TRUE(ev.has_launch())
        << "kernel event missing ComputeKernelLaunch sub-message";
    auto launchBlob = ev.launch();
    perfetto::protos::pbzero::GpuRenderStageEvent_ComputeKernelLaunch_Decoder
        launch(launchBlob.data, launchBlob.size);
    if (launch.has_grid_size()) {
      auto g = launch.grid_size();
      perfetto::protos::pbzero::GpuRenderStageEvent_Dim3_Decoder d(
          g.data, g.size);
      gridDim = std::array<uint32_t, 3>{d.x(), d.y(), d.z()};
    }
    if (launch.has_workgroup_size()) {
      auto w = launch.workgroup_size();
      perfetto::protos::pbzero::GpuRenderStageEvent_Dim3_Decoder d(
          w.data, w.size);
      blockDim = std::array<uint32_t, 3>{d.x(), d.y(), d.z()};
    }
    for (auto it = launch.args(); it; ++it) {
      perfetto::protos::pbzero::GpuRenderStageEvent_ExtraComputeArg_Decoder arg(
          *it);
      if (arg.has_uint_value()) {
        launchArgsUint[arg.name_iid()] = arg.uint_value();
      }
    }
  });

  ASSERT_TRUE(foundKernelEvent) << "kernel event was not emitted";

  // --- Dim3 fields surfaced on the typed launch sub-message ---
  ASSERT_TRUE(gridDim) << "launch.grid_size missing";
  EXPECT_EQ((*gridDim)[0], 2u);
  EXPECT_EQ((*gridDim)[1], 3u);
  EXPECT_EQ((*gridDim)[2], 4u);
  ASSERT_TRUE(blockDim) << "launch.workgroup_size missing";
  EXPECT_EQ((*blockDim)[0], 5u);
  EXPECT_EQ((*blockDim)[1], 6u);
  EXPECT_EQ((*blockDim)[2], 7u);

  // --- Per-launch args keyed by ComputeArgIid ---
  // Scalar grid/workgroup/thread counts are derived from the Dim3 fields:
  // workgroup = 5*6*7 = 210; grid = 2*3*4 = 24; threads = 24*210 = 5040.
  EXPECT_EQ(launchArgsUint[kIidWorkgroupSize], 210u);
  EXPECT_EQ(launchArgsUint[kIidGridSize], 24u);
  EXPECT_EQ(launchArgsUint[kIidThreadCount], 5040u);
  EXPECT_EQ(launchArgsUint[kIidSharedMemDynamic], 128u);
  EXPECT_EQ(launchArgsUint[kIidOccupancyLimitBlocks], 13u);
  EXPECT_EQ(launchArgsUint[kIidOccupancyLimitRegisters], 10u);
  EXPECT_EQ(launchArgsUint[kIidOccupancyLimitSharedMem], 11u);
  EXPECT_EQ(launchArgsUint[kIidOccupancyLimitWarps], 12u);
  EXPECT_EQ(launchArgsUint[kIidOccupancyLimitBarriers], 14u);
  EXPECT_EQ(launchArgsUint[kIidDevice], static_cast<uint64_t>(kGpuDevice));
  EXPECT_EQ(launchArgsUint[kIidStream], static_cast<uint64_t>(kGpuStream));
  EXPECT_EQ(launchArgsUint[kIidContext], 7u);
  // Kernel attributes stay on each launch because a name does not uniquely
  // identify a kernel.
  EXPECT_EQ(launchArgsUint[kIidRegistersPerThread], 42u);

  // --- Demoted fields ride the dynamic fallback (no stable iid) ---
  // channel, channel_type, queued, graph_id/graph_node_id and the two
  // `allocated*PerBlock` occupancy values have no consumer that reads them
  // by name, so they're emitted via dynamically-interned names (iid >=
  // kFirstDynamicIid) rather than the stable enum. Resolve each by name and
  // confirm its value survived the move.
  std::map<std::string, uint64_t> iidByName;
  for (const auto& [iid, name] : computeArgNames) {
    iidByName[name] = iid;
  }
  const std::map<std::string, uint64_t> fallbackExpected = {
      {"channel", 2u},
      {"channel_type", 1u},
      {"queued", 555u},
      {"graph id", 88u},
      {"graph node id", 99u},
      {"allocatedRegistersPerBlock", 256u},
      {"allocatedSharedMemPerBlock", 2048u},
  };
  for (const auto& [name, value] : fallbackExpected) {
    auto it = iidByName.find(name);
    ASSERT_NE(it, iidByName.end())
        << "demoted field '" << name << "' missing from compute_arg_names";
    EXPECT_GE(it->second, kFirstDynamicIid)
        << "demoted field '" << name << "' should use a dynamic iid";
    EXPECT_EQ(launchArgsUint[it->second], value)
        << "demoted fallback arg '" << name << "' has wrong value";
  }
  // The derived occupancy fields are excluded (a consumer
  // recomputes them from the block limits), so they must NOT be emitted.
  EXPECT_EQ(iidByName.find("activeBlocksPerMultiprocessor"), iidByName.end())
      << "derived activeBlocksPerMultiprocessor should not be emitted";
  EXPECT_EQ(iidByName.find("limitingFactors"), iidByName.end())
      << "derived limitingFactors should not be emitted";

  // --- Per-record metadata via InternedComputeKernel ---
  ASSERT_FALSE(kernelIids.empty()) << "no InternedComputeKernel was emitted";
  EXPECT_EQ(demangledName, "metadata_test_kernel");
  EXPECT_EQ(kernelInternedArgsUint.count(kIidRegistersPerThread), 0u);
  EXPECT_FALSE(kernelInternedArgsString[kIidProcessName].empty())
      << "process_name should be set on the InternedComputeKernel record";
  EXPECT_GT(kernelInternedArgsUint[kIidProcessId], 0u);
}

namespace {

// Decodes the GpuRenderStageEvent with the given correlation id plus the
// InternedComputeKernel / InternedComputeArgName records that arrived with it,
// so the typed-metadata tests don't each re-walk the trace.
struct DecodedGpuEvent {
  bool found = false;
  std::optional<std::array<uint32_t, 3>> gridDim;
  std::optional<std::array<uint32_t, 3>> workgroupDim;
  std::map<uint64_t, uint64_t> launchArgs; // per-launch ExtraComputeArg uints
  std::map<uint64_t, std::string> launchStringArgs;
  std::string kernelName; // InternedComputeKernel demangled_name
  std::map<uint64_t, uint64_t> kernelArgs; // InternedComputeKernel arg uints
  std::map<std::string, uint64_t> argIidByName; // InternedComputeArgName
};

DecodedGpuEvent decodeGpuEvent(const std::string& path, int64_t correlationId) {
  DecodedGpuEvent out;
  forEachTracePacket(path, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_interned_data()) {
      auto idBlob = pkt.interned_data();
      protozero::ProtoDecoder dec(idBlob.data, idBlob.size);
      for (auto f = dec.ReadField(); f.valid(); f = dec.ReadField()) {
        auto blob = f.as_bytes();
        if (f.id() == 1001) {
          perfetto::protos::pbzero::InternedComputeArgName_Decoder n(
              blob.data, blob.size);
          if (n.has_iid() && n.has_name()) {
            out.argIidByName[n.name().ToStdString()] = n.iid();
          }
        } else if (f.id() == 1000) {
          perfetto::protos::pbzero::InternedComputeKernel_Decoder k(
              blob.data, blob.size);
          if (k.has_demangled_name()) {
            out.kernelName = k.demangled_name().ToStdString();
          }
          for (auto it = k.args(); it; ++it) {
            perfetto::protos::pbzero::
                GpuRenderStageEvent_ExtraComputeArg_Decoder arg(*it);
            if (arg.has_uint_value()) {
              out.kernelArgs[arg.name_iid()] = arg.uint_value();
            }
          }
        }
      }
    }
    if (!pkt.has_gpu_render_stage_event()) {
      return;
    }
    auto evBlob = pkt.gpu_render_stage_event();
    perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
        evBlob.data, evBlob.size);
    if (ev.event_id() != static_cast<uint64_t>(correlationId)) {
      return;
    }
    out.found = true;
    if (!ev.has_launch()) {
      return;
    }
    auto launchBlob = ev.launch();
    perfetto::protos::pbzero::GpuRenderStageEvent_ComputeKernelLaunch_Decoder
        launch(launchBlob.data, launchBlob.size);
    auto toDim3 = [](protozero::ConstBytes b) {
      perfetto::protos::pbzero::GpuRenderStageEvent_Dim3_Decoder d(
          b.data, b.size);
      return std::array<uint32_t, 3>{d.x(), d.y(), d.z()};
    };
    if (launch.has_grid_size()) {
      out.gridDim = toDim3(launch.grid_size());
    }
    if (launch.has_workgroup_size()) {
      out.workgroupDim = toDim3(launch.workgroup_size());
    }
    for (auto it = launch.args(); it; ++it) {
      perfetto::protos::pbzero::GpuRenderStageEvent_ExtraComputeArg_Decoder arg(
          *it);
      if (arg.has_uint_value()) {
        out.launchArgs[arg.name_iid()] = arg.uint_value();
      } else if (arg.has_string_value()) {
        out.launchStringArgs[arg.name_iid()] = arg.string_value().ToStdString();
      }
    }
  });
  return out;
}

// A GPU activity whose launch metadata is delivered only via
// visitTypedMetadata.
class TypedGpuActivity : public libkineto::GenericTraceActivity {
 public:
  void visitTypedMetadata(
      libkineto::ITypedMetadataVisitor& visitor) const override {
    namespace f = libkineto::CudaMetadataFields;
    visitor.visit(f::kGrid, std::vector<int64_t>{2, 3, 4});
    visitor.visit(f::kBlock, std::vector<int64_t>{5, 6, 7});
    visitor.visit(f::kDevice, int64_t{1}); // stage-agnostic
    visitor.visit(f::kSharedMemory, int64_t{128}); // kernel-only
    visitor.visit(f::kRegistersPerThread, uint64_t{42});
    visitor.visit(f::kChannel, uint64_t{2});
    visitor.visit(f::kOccupancy, [](auto& dict) {
      namespace f = libkineto::CudaMetadataFields;
      dict.visit(f::kBlockLimitWarps, int64_t{12}); // → stable occupancy slot
      dict.visit(f::kAllocatedRegistersPerBlock, int64_t{256}); // → fallback
      dict.visit(f::kActiveBlocksPerMultiprocessor, int64_t{2}); // dropped
      dict.visit(f::kLimitingFactors, std::string{"WARPS"}); // dropped
    });
  }
};

} // namespace

TEST(OutputPerfettoTest, EmitsKernelMetadataFromTypedMetadata) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.typed_metadata.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kCorrelationId = 99;
  constexpr int32_t kGpuDevice = 1;
  constexpr int32_t kGpuStream = 3;
  constexpr uint64_t kIidWorkgroupSize = 1;
  constexpr uint64_t kIidGridSize = 2;
  constexpr uint64_t kIidThreadCount = 3;
  constexpr uint64_t kIidSharedMemDynamic = 4;
  constexpr uint64_t kIidRegistersPerThread = 5;
  constexpr uint64_t kIidOccupancyLimitWarps = 9;
  constexpr uint64_t kIidDevice = 15;
  constexpr uint64_t kFirstDynamicIid = 64;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    TypedGpuActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "metadata_test_kernel";
    kernel.device = kGpuDevice;
    kernel.resource = kGpuStream;
    kernel.id = kCorrelationId;
    // No addMetadata: this drives the typed-metadata visitor path only.
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  auto ev = decodeGpuEvent(outputPath, kCorrelationId);
  ASSERT_TRUE(ev.found) << "kernel event was not emitted";

  // grid/block Dim3, plus the scalars derived from them (24, 210, 5040).
  EXPECT_EQ(ev.gridDim, (std::array<uint32_t, 3>{2u, 3u, 4u}));
  EXPECT_EQ(ev.workgroupDim, (std::array<uint32_t, 3>{5u, 6u, 7u}));
  EXPECT_EQ(ev.launchArgs[kIidGridSize], 24u);
  EXPECT_EQ(ev.launchArgs[kIidWorkgroupSize], 210u);
  EXPECT_EQ(ev.launchArgs[kIidThreadCount], 5040u);

  // Stable per-launch args: an all-stage slot (device), a kernel-only slot
  // (shared mem), and an occupancy-limit slot from the nested dict.
  EXPECT_EQ(ev.launchArgs[kIidDevice], 1u);
  EXPECT_EQ(ev.launchArgs[kIidSharedMemDynamic], 128u);
  EXPECT_EQ(ev.launchArgs[kIidOccupancyLimitWarps], 12u);

  // The interned description contains no register-count attributes.
  EXPECT_EQ(ev.kernelName, "metadata_test_kernel");
  EXPECT_EQ(ev.kernelArgs.count(kIidRegistersPerThread), 0u);
  EXPECT_EQ(ev.launchArgs[kIidRegistersPerThread], 42u);

  // Unmodeled fields ride the dynamic fallback (iid >= kFirstDynamicIid):
  // channel dual-routes to the hw_queue and the arg stream; allocated* is
  // hoisted out of the occupancy dict.
  const std::array<std::pair<std::string, uint64_t>, 2> dynamicArgs{
      {{"channel", 2u}, {"allocatedRegistersPerBlock", 256u}}};
  for (const auto& [name, value] : dynamicArgs) {
    auto it = ev.argIidByName.find(name);
    ASSERT_NE(it, ev.argIidByName.end()) << name << " missing from fallback";
    EXPECT_GE(it->second, kFirstDynamicIid);
    EXPECT_EQ(ev.launchArgs[it->second], value);
  }

  // Derived occupancy fields are dropped, not emitted.
  EXPECT_EQ(ev.argIidByName.count("activeBlocksPerMultiprocessor"), 0u);
  EXPECT_EQ(ev.argIidByName.count("limitingFactors"), 0u);
}

TEST(OutputPerfettoTest, SameNamedKernelsKeepTheirRegisterCounts) {
  // Inductor reuses Triton kernel names across graphs. The name description
  // can be shared, but every launch must retain its own register count,
  // including the distinction between missing metadata and an explicit zero.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.same_name_registers.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  constexpr uint64_t kIidRegistersPerThread = 5;
  const std::map<int32_t, std::optional<uint64_t>> registersByCorrelation{
      {1, std::nullopt}, {2, 0}, {3, 30}, {4, 23}, {5, 30}, {6, std::nullopt}};

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    for (const auto& [correlationId, registers] : registersByCorrelation) {
      libkineto::GenericTraceActivity kernel;
      kernel.startTime = 1000 * static_cast<int64_t>(correlationId);
      kernel.endTime = kernel.startTime + 500;
      kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
      kernel.activityName = "triton_red_fused_sum_2";
      kernel.device = correlationId % 2;
      kernel.resource = 7;
      kernel.id = correlationId;
      if (registers) {
        kernel.addMetadata(
            libkineto::CudaMetadataFields::kRegistersPerThread, *registers);
      }
      logger.handleActivity(kernel);
    }
    logger.finalizeTrace();
  }

  std::set<uint64_t> kernelIids;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_gpu_render_stage_event()) {
      auto evBlob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          evBlob.data, evBlob.size);
      EXPECT_TRUE(ev.has_kernel_iid());
      EXPECT_NE(ev.kernel_iid(), 0u);
      kernelIids.insert(ev.kernel_iid());
    }
  });
  EXPECT_EQ(kernelIids.size(), 1u);

  for (const auto& [correlationId, registers] : registersByCorrelation) {
    SCOPED_TRACE(correlationId);
    const auto event = decodeGpuEvent(outputPath, correlationId);
    ASSERT_TRUE(event.found);
    EXPECT_EQ(event.kernelName, "triton_red_fused_sum_2");
    EXPECT_EQ(event.kernelArgs.count(kIidRegistersPerThread), 0u);
    const auto it = event.launchArgs.find(kIidRegistersPerThread);
    if (registers) {
      ASSERT_NE(it, event.launchArgs.end());
      EXPECT_EQ(it->second, *registers);
    } else {
      EXPECT_EQ(it, event.launchArgs.end());
    }
  }
}

TEST(OutputPerfettoTest, EmitsUnmodeledMetadataAsStrings) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.unmodeled_metadata_strings.", /*suffix=*/"");
  constexpr int64_t kGpuCorrelationId = 101;
  constexpr libkineto::MetadataField<libkineto::RawJson> kCpuRawJson{
      "cpu_raw_json"};
  constexpr libkineto::MetadataField<libkineto::RawJson> kGpuRawJson{
      "gpu_raw_json"};
  const std::string cpuRawValue = R"({"cpu":"raw-json-value"})";
  const std::string gpuRawValue = R"([1,{"gpu":"raw-json-value"}])";

  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  ASSERT_TRUE(logger.initializeOutputStream(traceFile.path()));

  libkineto::GenericTraceActivity cpuActivity;
  cpuActivity.startTime = 1000;
  cpuActivity.endTime = 1500;
  cpuActivity.activityType = libkineto::ActivityType::CPU_OP;
  cpuActivity.activityName = "raw_json_cpu";
  cpuActivity.device = processId();
  cpuActivity.resource = 1;
  cpuActivity.threadId = 1;
  cpuActivity.addMetadata(kCpuRawJson, libkineto::RawJson{cpuRawValue});
  cpuActivity.addTypedMetadata(
      "custom_shapes", libkineto::InputShapes{std::vector<int64_t>{2, 3}});
  logger.handleActivity(cpuActivity);

  libkineto::GenericTraceActivity gpuActivity;
  gpuActivity.startTime = 2000;
  gpuActivity.endTime = 2500;
  gpuActivity.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
  gpuActivity.activityName = "raw_json_gpu";
  gpuActivity.device = 1;
  gpuActivity.resource = 3;
  gpuActivity.id = kGpuCorrelationId;
  gpuActivity.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{1});
  gpuActivity.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{3});
  gpuActivity.addMetadata(kGpuRawJson, libkineto::RawJson{gpuRawValue});
  gpuActivity.addTypedMetadata(
      "custom_shapes", libkineto::InputShapes{std::vector<int64_t>{4, 5}});
  logger.handleActivity(gpuActivity);

  logger.finalizeTrace();

  std::ifstream trace(traceFile.path(), std::ios::binary);
  const std::vector<uint8_t> bytes(
      (std::istreambuf_iterator<char>(trace)),
      std::istreambuf_iterator<char>());
  EXPECT_TRUE(containsBytes(bytes, cpuRawValue));
  EXPECT_TRUE(containsBytes(bytes, "[[2, 3]]"));

  const DecodedGpuEvent gpuEvent =
      decodeGpuEvent(traceFile.path(), kGpuCorrelationId);
  ASSERT_TRUE(gpuEvent.found);
  const auto gpuRawIid =
      gpuEvent.argIidByName.find(std::string{kGpuRawJson.name});
  ASSERT_NE(gpuRawIid, gpuEvent.argIidByName.end());
  EXPECT_EQ(gpuEvent.launchStringArgs.at(gpuRawIid->second), gpuRawValue);
  EXPECT_EQ(
      gpuEvent.launchStringArgs.at(gpuEvent.argIidByName.at("custom_shapes")),
      "[[4, 5]]");
}

TEST(OutputPerfettoTest, ClampsSignedTypedMetadataValues) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.clamped_metadata.", /*suffix=*/"");
  constexpr int64_t kCorrelationId = 100;
  constexpr uint64_t kIidDevice = 15;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(traceFile.path()));
    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "clamped_metadata_test_kernel";
    kernel.device = 1;
    kernel.resource = 3;
    kernel.id = kCorrelationId;
    namespace fields = libkineto::CudaMetadataFields;
    kernel.addMetadata(
        fields::kGrid,
        std::vector<int64_t>{
            std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::max(),
            3});
    kernel.addMetadata(fields::kBlock, std::vector<int64_t>{1, 1, 1});
    kernel.addMetadata(fields::kDevice, std::numeric_limits<int64_t>::min());
    kernel.addMetadata(fields::kChannel, std::numeric_limits<uint64_t>::max());
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  auto ev = decodeGpuEvent(traceFile.path(), kCorrelationId);
  ASSERT_TRUE(ev.found);
  EXPECT_EQ(
      ev.gridDim,
      (std::array<uint32_t, 3>{0u, std::numeric_limits<uint32_t>::max(), 3u}));
  ASSERT_EQ(ev.launchArgs.count(kIidDevice), 1u);
  EXPECT_EQ(ev.launchArgs.at(kIidDevice), 0u);
}

TEST(OutputPerfettoTest, KernelOnlyArgsSuppressedOnNonKernelStage) {
  // The same typed metadata as the kernel test, but run on a non-kernel
  // (memcpy) stage: the stage gate drops the kernel-only args (shared mem,
  // occupancy) while the stage-agnostic arg (device) still emits.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gate.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  constexpr int64_t kCorrelationId = 7777;
  constexpr uint64_t kIidSharedMemDynamic = 4;
  constexpr uint64_t kIidOccupancyLimitWarps = 9;
  constexpr uint64_t kIidDevice = 15;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    TypedGpuActivity memcpy;
    memcpy.startTime = 1000;
    memcpy.endTime = 2000;
    memcpy.activityType = libkineto::ActivityType::GPU_MEMCPY;
    memcpy.activityName = "Memcpy HtoD";
    memcpy.device = 1;
    memcpy.resource = 3;
    memcpy.id = kCorrelationId;
    logger.handleActivity(memcpy);
    logger.finalizeTrace();
  }

  auto ev = decodeGpuEvent(outputPath, kCorrelationId);
  ASSERT_TRUE(ev.found) << "memcpy render-stage event was not emitted";
  EXPECT_EQ(ev.launchArgs[kIidDevice], 1u); // stage-agnostic → emitted
  EXPECT_EQ(ev.launchArgs.count(kIidSharedMemDynamic), 0u)
      << "shared mem (kernel-only) must not appear on a memcpy launch";
  EXPECT_EQ(ev.launchArgs.count(kIidOccupancyLimitWarps), 0u)
      << "occupancy (kernel-only) must not appear on a memcpy launch";
}

TEST(OutputPerfettoTest, EmitsDynamicArgsForUnmodeledMetadataFields) {
  // Drive a peer-to-peer GPU_MEMCPY whose typed metadata carries the
  // P2P-only keys (fromDevice / inDevice / toDevice, fromContext /
  // inContext / toContext) that have no stable ComputeArgIid. This is the
  // render-stage analog of the TrackEvent debug_annotations fallback:
  // assert the producer
  //   - keeps the curated stable args on their `ComputeArgIid` iids, and
  //   - routes every unmodeled key to a dynamically-interned compute-arg
  //     name (iid >= kFirstDynamicComputeArgNameIid) with a matching
  //     launch.arg, so nothing is silently dropped.
  // The mechanism is stage-independent; exercising the P2P memcpy keeps
  // the test tied to the concrete coverage gap that motivated it. `stream`
  // keeps its stable iid; `bytes` is a demoted field, so it rides the
  // fallback under its raw kineto key.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.gpu_fallback.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kCorrelationId = 4242;
  constexpr int32_t kGpuDevice = 2; // matches inDevice
  constexpr int32_t kGpuStream = 5;
  constexpr uint64_t kIidStream = 16;
  // First dynamic compute-arg-name iid; mirrors
  // kFirstDynamicComputeArgNameIid in PerfettoTraceLogger.cpp. Reproduced
  // here so the test breaks loudly if the base shifts into the stable
  // enum range.
  constexpr uint64_t kFirstDynamicIid = 64;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity memcpy;
    memcpy.startTime = 1000;
    memcpy.endTime = 2000;
    memcpy.activityType = libkineto::ActivityType::GPU_MEMCPY;
    memcpy.activityName = "Memcpy PtoP (Device -> Device)";
    memcpy.device = kGpuDevice;
    memcpy.resource = kGpuStream;
    memcpy.id = kCorrelationId;
    // CUPTI MemcpyPtoP-shaped metadata (CuptiActivity.h): the peer-to-peer
    // record carries from/in/to device + context instead of the plain
    // device / context the regular memcpy emits, so all six are unmodeled
    // and must flow through the fallback.
    namespace fields = libkineto::CudaMetadataFields;
    memcpy.addMetadata(fields::kFromDevice, uint64_t{1});
    memcpy.addMetadata(fields::kInDevice, static_cast<uint64_t>(kGpuDevice));
    memcpy.addMetadata(fields::kToDevice, uint64_t{3});
    memcpy.addMetadata(fields::kFromContext, uint64_t{7});
    memcpy.addMetadata(fields::kInContext, uint64_t{8});
    memcpy.addMetadata(fields::kToContext, uint64_t{9});
    memcpy.addMetadata(fields::kStream, static_cast<int64_t>(kGpuStream));
    memcpy.addMetadata(fields::kBytes, uint64_t{4096});

    logger.handleActivity(memcpy);
    logger.finalizeTrace();
  }

  bool foundEvent = false;
  std::map<uint64_t, uint64_t> launchArgsUint;
  std::map<uint64_t, std::string> computeArgNames; // iid -> name

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    // InternedComputeArgName lives at field 1001 on InternedData (above
    // InternedData_Decoder's MAX_FIELD_ID), so reach for it via raw field
    // iteration — same approach the kernel test uses for field 1000.
    if (pkt.has_interned_data()) {
      auto idBlob = pkt.interned_data();
      protozero::ProtoDecoder dec(idBlob.data, idBlob.size);
      for (auto f = dec.ReadField(); f.valid(); f = dec.ReadField()) {
        if (f.id() != 1001) {
          continue;
        }
        auto nBlob = f.as_bytes();
        perfetto::protos::pbzero::InternedComputeArgName_Decoder n(
            nBlob.data, nBlob.size);
        if (n.has_iid() && n.has_name()) {
          computeArgNames[n.iid()] = n.name().ToStdString();
        }
      }
    }

    if (!pkt.has_gpu_render_stage_event()) {
      return;
    }
    auto evBlob = pkt.gpu_render_stage_event();
    perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
        evBlob.data, evBlob.size);
    if (ev.event_id() != static_cast<uint64_t>(kCorrelationId)) {
      return;
    }
    foundEvent = true;
    ASSERT_TRUE(ev.has_launch())
        << "memcpy event missing ComputeKernelLaunch sub-message";
    auto launchBlob = ev.launch();
    perfetto::protos::pbzero::GpuRenderStageEvent_ComputeKernelLaunch_Decoder
        launch(launchBlob.data, launchBlob.size);
    for (auto it = launch.args(); it; ++it) {
      perfetto::protos::pbzero::GpuRenderStageEvent_ExtraComputeArg_Decoder arg(
          *it);
      if (arg.has_uint_value()) {
        launchArgsUint[arg.name_iid()] = arg.uint_value();
      }
    }
  });

  ASSERT_TRUE(foundEvent) << "memcpy render-stage event was not emitted";

  // `stream` keeps its stable iid.
  EXPECT_EQ(launchArgsUint[kIidStream], static_cast<uint64_t>(kGpuStream));

  // Build name -> iid from the interned table. This carries BOTH the
  // static `kGpuComputeArgNames` entries and the dynamic fallback names —
  // they share field 1001 — so the stable-range check below is scoped to
  // the fallback keys specifically.
  std::map<std::string, uint64_t> iidByName;
  for (const auto& [iid, name] : computeArgNames) {
    iidByName[name] = iid;
  }

  // Every unmodeled P2P key — plus the demoted `bytes` field (which keeps
  // its raw kineto key, no longer renamed to `num_bytes`) — is recoverable
  // via a dynamically-interned name (clear of the stable enum range) plus
  // a matching launch arg carrying its value.
  const std::map<std::string, uint64_t> expected = {
      {"fromDevice", 1u},
      {"inDevice", static_cast<uint64_t>(kGpuDevice)},
      {"toDevice", 3u},
      {"fromContext", 7u},
      {"inContext", 8u},
      {"toContext", 9u},
      {"bytes", 4096u},
  };
  for (const auto& [name, value] : expected) {
    auto it = iidByName.find(name);
    ASSERT_NE(it, iidByName.end())
        << "no InternedComputeArgName emitted for fallback key '" << name
        << "'";
    EXPECT_GE(it->second, kFirstDynamicIid)
        << "fallback key '" << name << "' collided with the stable iid range";
    EXPECT_EQ(launchArgsUint[it->second], value)
        << "fallback launch arg '" << name << "' has wrong value";
  }
}

namespace {

// The track tree and the slices of a trace written with compression off.
struct TrackTree {
  struct Track {
    std::string name;
    uint64_t parentUuid = 0;
    int32_t childOrdering = 0;
    std::optional<int32_t> gpuId;
  };
  std::map<uint64_t, Track> tracks;
  // The track of each slice, in trace order.
  std::vector<uint64_t> sliceTrackUuids;
  std::vector<std::string> gpuNames;
  size_t renderStageCount = 0;
  // The `gpu_id` of each render stage, in trace order.
  std::vector<int32_t> renderStageGpuIds;
  // The `logical_queue_id` of each render stage, in trace order.
  std::vector<std::optional<uint64_t>> renderStageLogicalQueueIds;
};

TrackTree readTrackTree(const std::string& path) {
  TrackTree tree;
  forEachTracePacket(path, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      auto blob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          blob.data, blob.size);
      std::optional<int32_t> gpuId;
      auto gpuTrackBlob = findExtensionField(
          blob,
          perfetto::protos::pbzero::GpuTrackDescriptorExtension::
              kGpuTrackFieldNumber);
      if (gpuTrackBlob.size > 0) {
        perfetto::protos::pbzero::GpuTrackDescriptor_Decoder gpuTrack(
            gpuTrackBlob.data, gpuTrackBlob.size);
        if (gpuTrack.has_gpu_id()) {
          gpuId = gpuTrack.gpu_id();
        }
      }
      tree.tracks[td.uuid()] = {
          td.name().ToStdString(),
          td.parent_uuid(),
          td.child_ordering(),
          gpuId};
    }
    if (pkt.has_gpu_info()) {
      auto blob = pkt.gpu_info();
      perfetto::protos::pbzero::GpuInfo_Decoder info(blob.data, blob.size);
      for (auto it = info.gpus(); it; ++it) {
        perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
        tree.gpuNames.push_back(gpu.name().ToStdString());
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      ++tree.renderStageCount;
      auto blob = pkt.gpu_render_stage_event();
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          blob.data, blob.size);
      tree.renderStageGpuIds.push_back(ev.gpu_id());
      tree.renderStageLogicalQueueIds.push_back(
          ev.has_logical_queue_id()
              ? std::optional<uint64_t>{ev.logical_queue_id()}
              : std::nullopt);
    }
    if (pkt.has_track_event()) {
      auto blob = pkt.track_event();
      perfetto::protos::pbzero::TrackEvent_Decoder ev(blob.data, blob.size);
      if (ev.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN &&
          ev.has_track_uuid()) {
        tree.sliceTrackUuids.push_back(ev.track_uuid());
      }
    }
  });
  return tree;
}

} // namespace

namespace {

// The names `GpuInfo` gives its GPUs, by position, for `deviceProperties`.
std::vector<std::string> gpuInfoNames(const std::string& deviceProperties) {
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.gpu_info.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    EXPECT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(/*metadata=*/{}, deviceProperties);
    logger.finalizeTrace();
  }
  return readTrackTree(outputPath).gpuNames;
}

} // namespace

TEST(OutputPerfettoTest, DevicePropertiesPlaceGpuInfoAtDeviceId) {
  // A process that sees only device 3 (one visible device per rank) lists it
  // first. Its device tracks carry gpu_id 3, and Perfetto resolves a gpu_id to
  // the GpuInfo entry at that position, so the entry belongs at position 3.
  const std::vector<std::string> expected{"", "", "", "ACCEL_A"};
  EXPECT_EQ(
      gpuInfoNames(
          R"({"id": 3, "name": "ACCEL_A", "vendor": "ExampleVendor"},)"
          R"({"id": 1003, "parentId": 3, "name": "Core 0", "vendor": "ExampleVendor"})"),
      expected);
}

TEST(OutputPerfettoTest, DevicePropertiesKeepFirstGpuInfoForDuplicateId) {
  const std::vector<std::string> expected{"", "ACCEL_A"};
  EXPECT_EQ(
      gpuInfoNames(
          R"({"id": 1, "name": "ACCEL_A", "vendor": "ExampleVendor"},)"
          R"({"id": 1, "name": "ACCEL_B", "vendor": "ExampleVendor"})"),
      expected);
}

// -----------------------------------------------------------------
// Producer-protocol conformance tests — each test asserts one of the
// trace-protocol invariants that consumers (trace_processor, the
// Perfetto UI) rely on. PerfettoTraceLogger writes protobuf trace packets
// directly via protozero (managing sequence id, sequence flags, incremental
// state, clock snapshots, and trace UUID itself without the Perfetto SDK's
// service backend). These tests guard those wire-format invariants against
// regressions.
namespace {

// Drive a representative session that exercises every emit path
// (CPU op, GPU kernel, host CUDA runtime with ac2g link, counter).
// Returns an owning temp-file handle so each conformance test below can
// walk it independently; the file is removed when the handle goes out of
// scope.
TempTraceFile emitRepresentativeTrace(const std::string& tag) {
  auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest." + tag + ".", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  EXPECT_TRUE(logger.initializeOutputStream(outputPath));

  const int32_t kPid = processId();
  libkineto::ResourceInfo cpuThread{
      /*id=*/100,
      /*sortIndex=*/0,
      /*deviceId=*/kPid,
      /*name=*/"cpu"};
  logger.handleResourceInfo(cpuThread);

  libkineto::GenericTraceActivity cpuOp;
  cpuOp.startTime = 1000;
  cpuOp.endTime = 1050;
  cpuOp.activityType = libkineto::ActivityType::CPU_OP;
  cpuOp.activityName = "aten::test";
  cpuOp.device = kPid;
  cpuOp.resource = 100;
  cpuOp.threadId = 100;
  logger.handleActivity(cpuOp);

  libkineto::GenericTraceActivity kernel;
  kernel.startTime = 2000;
  kernel.endTime = 2500;
  kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
  kernel.activityName = "conformance_kernel";
  kernel.device = 1;
  kernel.resource = 7;
  kernel.id = 42;
  kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{1});
  kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});

  libkineto::GenericTraceActivity launch;
  launch.startTime = 1100;
  launch.endTime = 1200;
  launch.activityType = libkineto::ActivityType::CUDA_RUNTIME;
  launch.activityName = "cudaLaunchKernel";
  launch.device = kPid;
  launch.resource = 100;
  launch.threadId = 100;
  launch.id = 42;
  launch.linked = &kernel;
  logger.handleActivity(launch);
  logger.handleActivity(kernel);

  libkineto::GenericTraceActivity counter;
  counter.startTime = 1500;
  counter.endTime = 1500;
  counter.activityType = libkineto::ActivityType::HARDWARE_COUNTERS;
  counter.activityName = "test_counter";
  counter.device = 1;
  counter.addCounterValue("gpu_util", 0.42);
  logger.handleActivity(counter);

  libkineto::GenericTraceActivity overhead;
  overhead.startTime = 1300;
  overhead.endTime = 1400;
  overhead.activityType = libkineto::ActivityType::OVERHEAD;
  overhead.activityName = "Buffer Flush";
  overhead.device = kPid;
  overhead.resource = 100;
  overhead.threadId = 100;
  logger.handleActivity(overhead);

  overhead.startTime = 1410;
  overhead.endTime = 1450;
  overhead.activityName = "Driver Compiler";
  logger.handleActivity(overhead);

  // Per-iteration TraceSpan — mirrors what kineto's GenericActivityProfiler
  // emits at finalize time for each profiled iteration.
  libkineto::TraceSpan span(/*opCount=*/3, /*it=*/0, "iteration", "step_");
  span.startTime = 1000;
  span.endTime = 2500;
  logger.handleTraceSpan(span);

  logger.finalizeTrace();
  return traceFile;
}

} // namespace

TEST(OutputPerfettoTest, EveryTrackEventHasTimestamp) {
  // Appendix row: "Every TrackEvent carries TracePacket.timestamp".
  // A TrackEvent packet without a top-level timestamp is silently
  // dropped by trace_processor as a `track_event_missing_timestamp`
  // import error. PerfettoTraceLogger sets `packet->set_timestamp(...)`
  // on every emit path (emitBeginEvent, emitEndEvent, emitGpuRenderStage,
  // handleCounterActivity, handleTraceSpan).
  const auto traceFile = emitRepresentativeTrace("ts");
  const std::string& outputPath = traceFile.path();

  int trackEventCount = 0;
  int trackEventMissingTimestamp = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_event()) {
      return;
    }
    ++trackEventCount;
    if (!pkt.has_timestamp()) {
      ++trackEventMissingTimestamp;
    }
  });

  EXPECT_GT(trackEventCount, 0)
      << "the representative trace produced zero TrackEvent packets";
  EXPECT_EQ(trackEventMissingTimestamp, 0)
      << "found " << trackEventMissingTimestamp << "/" << trackEventCount
      << " TrackEvent packets without a TracePacket.timestamp — "
      << "trace_processor would drop these as "
      << "`track_event_missing_timestamp` import errors";
}

TEST(OutputPerfettoTest, FirstPacketPerSequenceCarriesIncrementalStateCleared) {
  // Appendix row: "First packet sets SEQ_INCREMENTAL_STATE_CLEARED".
  // PerfettoTraceLogger's `setSequenceFlags` helper sets
  // SEQ_INCREMENTAL_STATE_CLEARED on the first packet of each
  // sequence and SEQ_NEEDS_INCREMENTAL_STATE on every packet that
  // touches interned data. Without the cleared bit on the first
  // packet, the consumer carries over stale iids from a previous
  // sequence's interning dictionary.
  const auto traceFile = emitRepresentativeTrace("isc");
  const std::string& outputPath = traceFile.path();
  constexpr uint32_t kIncrementalStateCleared =
      1; // SEQ_INCREMENTAL_STATE_CLEARED
  constexpr uint32_t kNeedsIncrementalState = 2; // SEQ_NEEDS_INCREMENTAL_STATE

  // Track which producer sequences have been seen yet and whether
  // their first observed packet was marked correctly.
  std::set<uint32_t> producerSequencesSeen;
  std::set<uint32_t> producerSequencesMissingClear;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_trusted_packet_sequence_id() || !pkt.has_sequence_flags()) {
      return;
    }
    const uint32_t sequenceId = pkt.trusted_packet_sequence_id();
    const uint32_t flags = pkt.sequence_flags();
    // Only count sequences our producer actually wrote into — the SDK
    // also opens its own admin sequence (clock_snapshot, service
    // events) which never carries SEQ_INCREMENTAL_STATE_CLEARED.
    // Producer-driven packets are the ones that touch incremental
    // state.
    if ((flags & kNeedsIncrementalState) == 0) {
      return;
    }
    auto [it, inserted] = producerSequencesSeen.insert(sequenceId);
    if (inserted && (flags & kIncrementalStateCleared) == 0) {
      producerSequencesMissingClear.insert(sequenceId);
    }
  });

  EXPECT_FALSE(producerSequencesSeen.empty())
      << "no producer-emitted sequences with SEQ_NEEDS_INCREMENTAL_STATE "
      << "found in the trace";
  EXPECT_TRUE(producerSequencesMissingClear.empty())
      << producerSequencesMissingClear.size()
      << " sequence(s) emitted their first incremental-state packet "
      << "without SEQ_INCREMENTAL_STATE_CLEARED — consumers would carry "
      << "over stale iids from any prior sequence's interning dictionary";
}

TEST(OutputPerfettoTest, FirstPacketPerSequenceCarriesFirstPacketOnSequence) {
  // Appendix row: "First packet sets first_packet_on_sequence: true".
  // The SDK's TraceWriter stamps this automatically (perfetto.cc
  // calls `cur_packet_->set_first_packet_on_sequence(true)` once per
  // sequence). We assert here that the SDK's auto-stamping reaches
  // our output — catching a regression where a future change to the
  // producer path side-steps `ctx.NewTracePacket()` or otherwise
  // bypasses the TraceWriter.
  const auto traceFile = emitRepresentativeTrace("fpos");
  const std::string& outputPath = traceFile.path();

  // Identify producer-driven sequences by the presence of a
  // track_descriptor / track_event / gpu_render_stage_event /
  // interned_data packet. SDK admin sequences (clock_snapshot,
  // synchronization_marker) don't go through TraceWriter so they
  // never carry first_packet_on_sequence.
  std::map<uint32_t, int> firstPacketCountBySequence;
  std::set<uint32_t> producerSequencesSeen;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_trusted_packet_sequence_id()) {
      return;
    }
    const uint32_t sequenceId = pkt.trusted_packet_sequence_id();
    if (pkt.has_track_event() || pkt.has_track_descriptor() ||
        pkt.has_gpu_render_stage_event() || pkt.has_interned_data()) {
      producerSequencesSeen.insert(sequenceId);
    }
    if (pkt.has_first_packet_on_sequence() && pkt.first_packet_on_sequence()) {
      ++firstPacketCountBySequence[sequenceId];
    }
  });

  EXPECT_FALSE(producerSequencesSeen.empty())
      << "no producer-emitted sequences found in the trace";
  // Each producer sequence must carry exactly one fpos=true packet.
  for (uint32_t sequenceId : producerSequencesSeen) {
    EXPECT_EQ(firstPacketCountBySequence[sequenceId], 1)
        << "producer sequence " << sequenceId << " has "
        << firstPacketCountBySequence[sequenceId]
        << " packets marked first_packet_on_sequence=true; expected exactly 1";
  }
  // No sequence (producer or admin) should carry the marker more
  // than once — the SDK is supposed to flip the flag false after the
  // first emit. A duplicate would mean we've sidestepped TraceWriter.
  for (const auto& [sequenceId, count] : firstPacketCountBySequence) {
    EXPECT_LE(count, 1) << "sequence " << sequenceId
                        << " carries first_packet_on_sequence on " << count
                        << " packets";
  }
}

TEST(OutputPerfettoTest, TraceCarriesStableSequenceId) {
  // Appendix row: "Stable `trusted_packet_sequence_id`". The legacy
  // builder uses a single sequence "by accident". PerfettoTraceLogger
  // delegates sequence-id assignment to the SDK's per-instance
  // TraceWriter — each PerfettoTraceLogger gets one stable
  // non-zero sequence id for its producer packets. (The SDK opens
  // an additional admin sequence for clock snapshots / service
  // events, hence we assert the *producer* packets all carry the
  // same id by filtering on SEQ_NEEDS_INCREMENTAL_STATE.)
  const auto traceFile = emitRepresentativeTrace("seq");
  const std::string& outputPath = traceFile.path();
  constexpr uint32_t kNeedsIncrementalState = 2;

  std::set<uint32_t> producerSequenceIds;
  int packetsWithoutSeqId = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_sequence_flags() ||
        (pkt.sequence_flags() & kNeedsIncrementalState) == 0) {
      return;
    }
    if (!pkt.has_trusted_packet_sequence_id()) {
      ++packetsWithoutSeqId;
      return;
    }
    producerSequenceIds.insert(pkt.trusted_packet_sequence_id());
  });

  EXPECT_EQ(packetsWithoutSeqId, 0)
      << packetsWithoutSeqId << " producer packet(s) carry "
      << "SEQ_NEEDS_INCREMENTAL_STATE but no trusted_packet_sequence_id";
  EXPECT_EQ(producerSequenceIds.size(), 1u)
      << "producer packets span " << producerSequenceIds.size()
      << " sequence ids; expected exactly 1 per PerfettoTraceLogger instance";
  if (!producerSequenceIds.empty()) {
    EXPECT_GT(*producerSequenceIds.begin(), 0u)
        << "producer sequence id is zero — the SDK should assign a stable "
        << "non-zero id per writer";
  }
}

TEST(OutputPerfettoTest, TraceCarriesClockSnapshot) {
  // Appendix row: "Clock-source coordination for multi-producer
  // alignment (`clock_snapshot` packets)". PerfettoTraceLogger writes a
  // single uncompressed ClockSnapshot preamble packet at offset 0 so
  // BOOTTIME and REALTIME (plus MONOTONIC on Linux) are defined before any
  // producer (`CLOCK_REALTIME`) packet arrives.
  using BuiltinClock = perfetto::protos::pbzero::BuiltinClock;
  const auto traceFile = emitRepresentativeTrace("clock");
  const std::string& outputPath = traceFile.path();

  int packetIndex = 0;
  int clockSnapshotCount = 0;
  int firstClockSnapshotIndex = -1;
  uint32_t snapshotMachineId = 0;
  uint32_t producerMachineId = 0;
  int32_t primaryTraceClock = 0;
  std::map<uint32_t, uint64_t> clockReadings;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    const int idx = packetIndex++;
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_event() && producerMachineId == 0 &&
        pkt.has_machine_id()) {
      producerMachineId = pkt.machine_id();
    }
    // The event sequence has another snapshot, for its incremental clocks.
    constexpr uint32_t kServiceSequenceId = 1;
    if (pkt.has_clock_snapshot() &&
        pkt.trusted_packet_sequence_id() == kServiceSequenceId) {
      if (firstClockSnapshotIndex < 0) {
        firstClockSnapshotIndex = idx;
      }
      ++clockSnapshotCount;
      if (pkt.has_machine_id()) {
        snapshotMachineId = pkt.machine_id();
      }
      perfetto::protos::pbzero::ClockSnapshot_Decoder snap(
          pkt.clock_snapshot());
      primaryTraceClock = snap.primary_trace_clock();
      for (auto it = snap.clocks(); it; ++it) {
        perfetto::protos::pbzero::ClockSnapshot_Clock_Decoder clk(*it);
        clockReadings[clk.clock_id()] = clk.timestamp();
      }
    }
  });

  EXPECT_EQ(clockSnapshotCount, 1)
      << "expected exactly one preamble clock_snapshot packet";
  EXPECT_EQ(firstClockSnapshotIndex, 0) << "clock_snapshot must be Packet #0";
  EXPECT_EQ(primaryTraceClock, BuiltinClock::BUILTIN_CLOCK_BOOTTIME);
  EXPECT_GT(clockReadings[BuiltinClock::BUILTIN_CLOCK_BOOTTIME], 0u);
  EXPECT_GT(clockReadings[BuiltinClock::BUILTIN_CLOCK_REALTIME], 0u)
      << "BUILTIN_CLOCK_REALTIME must be present in ClockSnapshot so "
      << "Kineto's CLOCK_REALTIME events resolve to trace time";
#if defined(__linux__)
  EXPECT_GT(clockReadings[BuiltinClock::BUILTIN_CLOCK_MONOTONIC], 0u);
#endif
  EXPECT_EQ(snapshotMachineId, producerMachineId)
      << "ClockSnapshot machine_id must match producer packets";
}

TEST(OutputPerfettoTest, IncrementalClocksKeepEventTimes) {
  constexpr int64_t kStart = 1'800'000'000'000'000'000;
  std::vector<std::pair<int64_t, int64_t>> spans;
  // Nested ops: each one ends before its parent. There are only enough clocks
  // for the ends of the four outermost ones.
  for (int64_t i = 0; i < 20; ++i) {
    spans.emplace_back(kStart + (i * 1000), kStart + 100'000 - (i * 1000));
  }
  // Before the first event, where no clock can reach.
  spans.emplace_back(kStart - 5000, kStart - 4000);
  // Far ahead, then back to where the other clocks are.
  spans.emplace_back(kStart + 60'000'000'000, kStart + 60'000'001'000);
  for (int64_t i = 0; i < 100; ++i) {
    spans.emplace_back(
        kStart + 200'000 + (i * 1000), kStart + 200'500 + (i * 1000));
  }

  std::vector<int64_t> kernels;

  const auto traceFile = createTempTraceFile("OutputPerfettoTest.clocks.", "");
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(traceFile.path()));
    for (const auto& [start, end] : spans) {
      libkineto::GenericTraceActivity act;
      act.startTime = start;
      act.endTime = end;
      act.activityType = libkineto::ActivityType::CPU_OP;
      act.activityName = "op";
      act.device = processId();
      act.resource = 42;
      act.threadId = 42;
      logger.handleActivity(act);
    }
    // GPU work is written last but starts before most of the ops end.
    for (int64_t i = 0; i < 100; ++i) {
      kernels.push_back(kStart + 1000 + (i * 1000));
      libkineto::GenericTraceActivity kernel;
      kernel.startTime = kernels.back();
      kernel.endTime = kernels.back() + 500;
      kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
      kernel.activityName = "kernel";
      kernel.device = 0;
      kernel.resource = 7;
      kernel.addMetadata(libkineto::CudaMetadataFields::kDevice, int64_t{0});
      kernel.addMetadata(libkineto::CudaMetadataFields::kStream, int64_t{7});
      logger.handleActivity(kernel);
    }
    logger.finalizeTrace();
  }

  using Event = perfetto::protos::pbzero::TrackEvent;
  PacketTimestamps timestamps;
  std::vector<std::pair<int64_t, int64_t>> decoded;
  std::vector<int64_t> decodedKernels;
  size_t incrementalSnapshots = 0;
  size_t fullTimestamps = 0;
  forEachTracePacket(traceFile.path(), [&](const protozero::ConstBytes& bytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(bytes.data, bytes.size);
    const auto timestamp = static_cast<int64_t>(timestamps.resolve(pkt));
    if (pkt.has_clock_snapshot() && pkt.trusted_packet_sequence_id() != 1) {
      ++incrementalSnapshots;
    }
    if (!pkt.has_track_event() && !pkt.has_gpu_render_stage_event()) {
      return;
    }
    // A step back would show up here as a value near 2^64.
    EXPECT_LE(pkt.timestamp(), static_cast<uint64_t>(spans[21].second));
    fullTimestamps += pkt.timestamp() >= static_cast<uint64_t>(spans[20].first);
    if (pkt.has_gpu_render_stage_event()) {
      decodedKernels.push_back(timestamp);
    } else if (
        Event::Decoder(pkt.track_event()).type() == Event::TYPE_SLICE_BEGIN) {
      decoded.emplace_back(timestamp, 0);
    } else {
      ASSERT_FALSE(decoded.empty());
      decoded.back().second = timestamp;
    }
  });

  EXPECT_EQ(decoded, spans);
  EXPECT_EQ(decodedKernels, kernels);
  // Trace Processor drops a clock that is set again to an earlier time.
  EXPECT_EQ(incrementalSnapshots, 1);
  // The ends of the 16 deepest ops, and the start and end of the early one.
  EXPECT_EQ(fullTimestamps, 18);
}

TEST(OutputPerfettoTest, TracePreambleCarriesUuidAndSystemInfo) {
  const auto traceFile = emitRepresentativeTrace("sysinfo");
  const std::string& outputPath = traceFile.path();

  int traceUuidCount = 0;
  bool sawNonZeroUuid = false;
  bool sawSystemInfo = false;
  bool sawNonEmptySysname = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_trace_uuid()) {
      ++traceUuidCount;
      perfetto::protos::pbzero::TraceUuid_Decoder uuid(pkt.trace_uuid());
      if (uuid.msb() != 0 || uuid.lsb() != 0) {
        sawNonZeroUuid = true;
      }
    }
    if (pkt.has_system_info()) {
      sawSystemInfo = true;
      perfetto::protos::pbzero::SystemInfo_Decoder info(pkt.system_info());
      if (info.has_utsname()) {
        perfetto::protos::pbzero::Utsname_Decoder uts(info.utsname());
        sawNonEmptySysname = uts.sysname().size > 0;
      }
    }
  });

  EXPECT_EQ(traceUuidCount, 1)
      << "each trace must carry at most one TraceUuid packet";
  EXPECT_TRUE(sawNonZeroUuid) << "fallback TraceUuid must be non-zero";
  EXPECT_TRUE(sawSystemInfo) << "preamble must emit a SystemInfo packet";
#if defined(__unix__) || defined(__APPLE__)
  EXPECT_TRUE(sawNonEmptySysname);
#endif

  // Explicit 32-hex `trace_id` in `handleTraceStart` must emit that exact
  // TraceUuid without emitting a second fallback TraceUuid.
  const auto customFile =
      createTempTraceFile("PerfettoTraceLoggerTest.custom_uuid.", "");
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(customFile.path()));
    std::unordered_map<std::string, std::string> metadata = {
        {"trace_id", "0123456789abcdef89abcdef01234567"},
    };
    logger.handleTraceStart(metadata, "");
    logger.finalizeTrace();
  }
  int customUuidCount = 0;
  uint64_t gotMsb = 0;
  uint64_t gotLsb = 0;
  forEachTracePacket(
      customFile.path(), [&](const protozero::ConstBytes& pktBytes) {
        perfetto::protos::pbzero::TracePacket_Decoder pkt(
            pktBytes.data, pktBytes.size);
        if (pkt.has_trace_uuid()) {
          ++customUuidCount;
          perfetto::protos::pbzero::TraceUuid_Decoder uuid(pkt.trace_uuid());
          gotMsb = static_cast<uint64_t>(uuid.msb());
          gotLsb = static_cast<uint64_t>(uuid.lsb());
        }
      });
  EXPECT_EQ(customUuidCount, 1);
  EXPECT_EQ(gotMsb, 0x0123456789abcdefULL);
  EXPECT_EQ(gotLsb, 0x89abcdef01234567ULL);
}

TEST(OutputPerfettoTest, SpansAndOverheadRespectDrainInterval) {
  if (!PerfettoTraceLogger::isPacketCompressionSupported()) {
    GTEST_SKIP() << "PerfettoTraceLogger was built without ZSTD compression";
  }
  const auto spanFile =
      createTempTraceFile("PerfettoTraceLoggerTest.span_drain.", "");
  {
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/true,
        /*drain_every_n_events=*/8);
    ASSERT_TRUE(logger.initializeOutputStream(spanFile.path()));
    for (int i = 0; i < 16; ++i) {
      libkineto::TraceSpan span(
          1000 + (static_cast<int64_t>(i) * 20),
          1010 + (static_cast<int64_t>(i) * 20),
          "Step");
      span.iteration = i;
      logger.handleTraceSpan(span);
    }
    logger.finalizeTrace();
  }
  int spanChunks = 0;
  forEachTracePacket(
      spanFile.path(), [&](const protozero::ConstBytes& pktBytes) {
        perfetto::protos::pbzero::TracePacket_Decoder pkt(
            pktBytes.data, pktBytes.size);
        if (pkt.has_zstd_compressed_packets()) {
          ++spanChunks;
        }
      });
  EXPECT_GE(spanChunks, 3);

  const auto overheadFile =
      createTempTraceFile("PerfettoTraceLoggerTest.overhead_drain.", "");
  {
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/true,
        /*drain_every_n_events=*/4);
    ASSERT_TRUE(logger.initializeOutputStream(overheadFile.path()));
    libkineto::ActivityLogger::OverheadInfo overhead{"CUPTI"};
    for (int i = 0; i < 16; ++i) {
      logger.handleOverheadInfo(
          overhead, 1000 + (static_cast<int64_t>(i) * 10));
    }
    logger.finalizeTrace();
  }
  int overheadChunks = 0;
  forEachTracePacket(
      overheadFile.path(), [&](const protozero::ConstBytes& pktBytes) {
        perfetto::protos::pbzero::TracePacket_Decoder pkt(
            pktBytes.data, pktBytes.size);
        if (pkt.has_zstd_compressed_packets()) {
          ++overheadChunks;
        }
      });
  EXPECT_GE(overheadChunks, 4)
      << "standalone overhead records must flush batches incrementally";
}

TEST(OutputPerfettoTest, FinalizeOutputFileReturnsEmptyOnWriteFailure) {
  const auto finalBase =
      createTempTraceFile("PerfettoTraceLoggerTest.failed_finalize.", ".json");
  const auto bystander =
      createTempTraceFile("PerfettoTraceLoggerTest.bystander.", ".pftrace");
  {
    std::ofstream out(bystander.path());
    out << "keep";
  }
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    // Pre-populating `outputFileName_` before a failed open must not cause
    // `finalizeOutputFile` to delete that unrelated path.
    logger.setOutputFileName(
        bystander.path().substr(0, bystander.path().size() - 8) + ".json");
    EXPECT_FALSE(
        logger.initializeOutputStream("/nonexistent_dir_kineto_test/out.tmp"));
    EXPECT_EQ(logger.finalizeOutputFile(finalBase.path()), "");
    EXPECT_TRUE(std::filesystem::exists(bystander.path()));
  }
  {
    // A failed initial `initializeOutputStream` must not poison a subsequent
    // retry against a writable path.
    const auto retryTemp =
        createTempTraceFile("PerfettoTraceLoggerTest.retry_temp.", ".tmp");
    const auto retryJson =
        createTempTraceFile("PerfettoTraceLoggerTest.retry_final.", ".json");
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    EXPECT_FALSE(
        logger.initializeOutputStream("/nonexistent_dir_kineto_test/out.tmp"));
    ASSERT_TRUE(logger.initializeOutputStream(retryTemp.path()));
    libkineto::TraceSpan span(1000, 1010, "RetryStep");
    logger.handleTraceSpan(span);
    const std::string finalPftrace =
        logger.finalizeOutputFile(retryJson.path());
    ASSERT_FALSE(finalPftrace.empty());
    EXPECT_TRUE(std::filesystem::exists(finalPftrace));
    std::error_code ec;
    std::filesystem::remove(finalPftrace, ec);
  }

#if defined(__linux__)
  // Simulate ENOSPC mid-trace by redirecting the open temp fd to `/dev/full`
  // after `initializeOutputStream` has written the preamble.
  const int devFull = ::open("/dev/full", O_WRONLY);
  if (devFull >= 0) {
    const auto tempFile =
        createTempTraceFile("PerfettoTraceLoggerTest.mid_fail.", ".tmp");
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/false,
        /*drain_every_n_events=*/2);
    ASSERT_TRUE(logger.initializeOutputStream(tempFile.path()));

    std::error_code canonEc;
    const auto canonicalTempPath =
        std::filesystem::weakly_canonical(tempFile.path(), canonEc);
    const auto expectedTempPath =
        canonEc ? std::filesystem::path(tempFile.path()) : canonicalTempPath;

    int loggerFd = -1;
    for (const auto& entry :
         std::filesystem::directory_iterator("/proc/self/fd")) {
      std::error_code ec;
      const auto target = std::filesystem::read_symlink(entry.path(), ec);
      if (!ec) {
        std::error_code targetCanonEc;
        const auto canonicalTarget =
            std::filesystem::weakly_canonical(target, targetCanonEc);
        const auto resolvedTarget = targetCanonEc ? target : canonicalTarget;
        if (resolvedTarget == expectedTempPath) {
          loggerFd = std::stoi(entry.path().filename().string());
          break;
        }
      }
    }
    ASSERT_GE(loggerFd, 0);
    ASSERT_EQ(::dup2(devFull, loggerFd), loggerFd);
    ::close(devFull);

    libkineto::TraceSpan span(1000, 1010, "Step");
    logger.handleTraceSpan(span);
    EXPECT_EQ(logger.finalizeOutputFile(finalBase.path()), "");
    EXPECT_FALSE(std::filesystem::exists(tempFile.path()))
        << "truncated temp trace must be removed on write failure";
  }
#endif
}

TEST(
    OutputPerfettoTest,
    CompressedMultiBatchTraceKeepsUncompressedPreambleAndZstdChunks) {
  if (!PerfettoTraceLogger::isPacketCompressionSupported()) {
    GTEST_SKIP() << "PerfettoTraceLogger was built without ZSTD compression";
  }
  using BuiltinClock = perfetto::protos::pbzero::BuiltinClock;
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.zstd_batches.", "");
  const std::string& outputPath = traceFile.path();
  {
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/true,
        /*drain_every_n_events=*/8);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    for (int i = 0; i < 32; ++i) {
      const int64_t start = 1000 + (static_cast<int64_t>(i) * 10);
      libkineto::TraceSpan span(
          start, start + 5, "zstd_batch_span_" + std::to_string(i));
      logger.handleTraceSpan(span);
    }
    logger.finalizeTrace();
  }

  int packetIndex = 0;
  int firstClockSnapshotIndex = -1;
  int zstdChunkCount = 0;
  bool hasRealtime = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    const int idx = packetIndex++;
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_clock_snapshot() && firstClockSnapshotIndex < 0) {
      firstClockSnapshotIndex = idx;
      perfetto::protos::pbzero::ClockSnapshot_Decoder snap(
          pkt.clock_snapshot());
      for (auto it = snap.clocks(); it; ++it) {
        perfetto::protos::pbzero::ClockSnapshot_Clock_Decoder clk(*it);
        if (clk.clock_id() == BuiltinClock::BUILTIN_CLOCK_REALTIME &&
            clk.timestamp() > 0) {
          hasRealtime = true;
        }
      }
    }
    if (pkt.has_zstd_compressed_packets()) {
      ++zstdChunkCount;
    }
  });

  EXPECT_EQ(firstClockSnapshotIndex, 0);
  EXPECT_TRUE(hasRealtime);
  EXPECT_GE(zstdChunkCount, 4)
      << "32 ops with drain_every_n_events=8 should flush >= 4 zstd chunks";
}

TEST(OutputPerfettoTest, TraceOmitsServiceEventPackets) {
  // Kineto emits the whole trace in one burst at finalize, not in timestamp
  // order; service lifecycle `service_event` packets
  // (all_data_sources_flushed / read_tracing_buffers_completed) would make
  // trace_processor sort incrementally and drop out-of-order events. The
  // direct protozero writer never emits service_event packets, and this test
  // guards against any future regression introducing them.
  const auto traceFile = emitRepresentativeTrace("svc");
  const std::string& outputPath = traceFile.path();

  int serviceEventCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_service_event()) {
      ++serviceEventCount;
    }
  });

  EXPECT_EQ(serviceEventCount, 0)
      << "service_event packets present — trace_processor would sort "
      << "incrementally and drop kineto's out-of-order events";
}

TEST(OutputPerfettoTest, TraceSpanEmitsParentedSliceBeginEnd) {
  // `handleTraceSpan` must produce a `PyTorch Profiler` group under the main
  // process and a sibling-merged `Spans` source track carrying the matched
  // SLICE_BEGIN/SLICE_END pair.
  const auto traceFile = emitRepresentativeTrace("span");
  const std::string& outputPath = traceFile.path();

  // Pull processUuid_ from the descriptor that ProcessTrack emits for
  // this process.
  uint64_t processUuid = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_descriptor()) {
      return;
    }
    perfetto::protos::pbzero::TrackDescriptor_Decoder td(
        pkt.track_descriptor());
    if (td.has_process() && processUuid == 0) {
      processUuid = td.uuid();
    }
  });
  ASSERT_NE(processUuid, 0u)
      << "no process TrackDescriptor in the trace — handleTraceSpan can't "
      << "parent its child track without one";

  uint64_t profilerGroupUuid = 0;
  uint64_t spanTrackUuid = 0;
  bool foundBegin = false;
  bool foundEnd = false;
  uint64_t beginTimestamp = 0;
  uint64_t endTimestamp = 0;
  PacketTimestamps timestamps;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    const uint64_t timestamp = timestamps.resolve(pkt);
    if (pkt.has_track_descriptor()) {
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          pkt.track_descriptor());
      if (td.has_name() && td.name().ToStdString() == "PyTorch Profiler" &&
          td.has_parent_uuid() && td.parent_uuid() == processUuid) {
        profilerGroupUuid = td.uuid();
      } else if (
          td.has_name() && td.name().ToStdString() == "Spans" &&
          td.has_parent_uuid() && td.parent_uuid() == profilerGroupUuid) {
        EXPECT_EQ(
            td.sibling_merge_behavior(),
            perfetto::protos::pbzero::TrackDescriptor::
                SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
        EXPECT_EQ(td.sibling_merge_key().ToStdString(), "kineto.spans");
        spanTrackUuid = td.uuid();
      }
    }
    if (!pkt.has_track_event()) {
      return;
    }
    perfetto::protos::pbzero::TrackEvent_Decoder te(pkt.track_event());
    if (!te.has_track_uuid() || te.track_uuid() != spanTrackUuid) {
      return;
    }
    if (te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN) {
      foundBegin = true;
      beginTimestamp = timestamp;
    } else if (
        te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END) {
      foundEnd = true;
      endTimestamp = timestamp;
    }
  });

  EXPECT_NE(profilerGroupUuid, 0u)
      << "no PyTorch Profiler TrackDescriptor parented to processUuid_";
  EXPECT_NE(spanTrackUuid, 0u)
      << "no sibling-merged Spans track parented to PyTorch Profiler";
  EXPECT_TRUE(foundBegin) << "TraceSpan produced no SLICE_BEGIN";
  EXPECT_TRUE(foundEnd) << "TraceSpan produced no SLICE_END";
  EXPECT_EQ(beginTimestamp, 1000u)
      << "SLICE_BEGIN timestamp doesn't match the input span.startTime";
  EXPECT_EQ(endTimestamp, 2500u)
      << "SLICE_END timestamp doesn't match the input span.endTime";
}

TEST(OutputPerfettoTest, OverheadTracksAreGroupedAndMerged) {
  const auto traceFile = emitRepresentativeTrace("overhead");
  const std::string& outputPath = traceFile.path();

  uint64_t processUuid = 0;
  uint64_t profilerGroupUuid = 0;
  std::set<uint64_t> overheadTrackUuids;
  int beginCount = 0;
  int endCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        pktBytes.data, pktBytes.size);
    if (packet.has_track_descriptor()) {
      perfetto::protos::pbzero::TrackDescriptor_Decoder track(
          packet.track_descriptor());
      if (track.has_process()) {
        processUuid = track.uuid();
      } else if (
          track.has_name() &&
          track.name().ToStdString() == "PyTorch Profiler" &&
          track.has_parent_uuid() && track.parent_uuid() == processUuid) {
        profilerGroupUuid = track.uuid();
      } else if (
          track.has_name() && track.name().ToStdString() == "Overhead" &&
          track.has_parent_uuid() && track.parent_uuid() == profilerGroupUuid &&
          track.has_sibling_merge_key() &&
          track.sibling_merge_key().ToStdString() == "kineto.overhead") {
        EXPECT_EQ(
            track.sibling_merge_behavior(),
            perfetto::protos::pbzero::TrackDescriptor::
                SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
        overheadTrackUuids.insert(track.uuid());
      }
    }
    if (!packet.has_track_event()) {
      return;
    }
    perfetto::protos::pbzero::TrackEvent_Decoder event(packet.track_event());
    if (!event.has_track_uuid() ||
        !overheadTrackUuids.contains(event.track_uuid())) {
      return;
    }
    beginCount +=
        event.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN;
    endCount +=
        event.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END;
  });

  EXPECT_NE(profilerGroupUuid, 0u);
  EXPECT_EQ(overheadTrackUuids.size(), 2u);
  EXPECT_EQ(beginCount, 2);
  EXPECT_EQ(endCount, 2);
}

namespace {

void checkCounterIntervals(libkineto::ActivityType activityType) {
  // A counter value is only valid over its own interval. The producer reports
  // each interval's real [start, end]; the logger emits the value at the
  // interval start (spec value_direction = FORWARDS_LOOKING, so it holds
  // forward over the interval) and folds a closing zero in at each interval
  // end. Where the next interval starts, the real value overwrites that zero
  // (contiguous -> no spurious drop); where nothing is profiled (a gap, or
  // after the last interval) the zero survives so the counter reads 0. Drives
  // two contiguous intervals, then a gap, then one more, and checks the wire.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.fwd_counter.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
  ASSERT_TRUE(logger.initializeOutputStream(outputPath));

  struct Sample {
    int64_t start;
    int64_t end;
    double value;
  };
  // A [1000,1010) and B [1010,1020) are contiguous; then a GAP [1020,1040);
  // then C [1040,1050).
  const std::vector<Sample> samples = {
      {1000, 1010, 10.0}, {1010, 1020, 20.0}, {1040, 1050, 30.0}};
  for (const auto& s : samples) {
    libkineto::GenericTraceActivity counter;
    counter.startTime = s.start;
    counter.endTime = s.end;
    counter.activityType = activityType;
    counter.activityName = "test_counter";
    counter.device = 1;
    counter.addCounterValue("gpu_util", s.value);
    logger.handleActivity(counter);
  }
  logger.finalizeTrace();

  // First pass: resolve the descriptor iid + counter_id for "gpu_util" and
  // confirm the spec is forward-looking.
  uint64_t descriptorIid = 0;
  uint32_t counterId = 0;
  bool forwardLooking = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_interned_data()) {
      return;
    }
    perfetto::protos::pbzero::InternedData_Decoder interned(
        pkt.interned_data());
    for (auto it = interned.gpu_counter_descriptors(); it; ++it) {
      perfetto::protos::pbzero::InternedGpuCounterDescriptor_Decoder desc(*it);
      if (!desc.has_gpu_id() || desc.gpu_id() != 1 ||
          !desc.has_counter_descriptor()) {
        continue;
      }
      perfetto::protos::pbzero::GpuCounterDescriptor_Decoder cd(
          desc.counter_descriptor());
      for (auto specIt = cd.specs(); specIt; ++specIt) {
        perfetto::protos::pbzero::GpuCounterDescriptor_GpuCounterSpec_Decoder
            spec(*specIt);
        if (spec.has_name() && spec.name().ToStdString() == "gpu_util") {
          descriptorIid = desc.iid();
          counterId = spec.counter_id();
          forwardLooking = spec.value_direction() ==
              perfetto::protos::pbzero::GpuCounterDescriptor_GpuCounterSpec::
                  VALUE_DIRECTION_FORWARDS_LOOKING;
        }
      }
    }
  });
  ASSERT_NE(descriptorIid, 0u);
  ASSERT_NE(counterId, 0u);
  EXPECT_TRUE(forwardLooking)
      << "counter spec must set value_direction=FORWARDS_LOOKING";

  // Second pass: collect (timestamp, value) for our counter in file order.
  std::vector<std::pair<uint64_t, double>> emitted;
  PacketTimestamps timestamps;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    const uint64_t timestamp = timestamps.resolve(pkt);
    if (!pkt.has_gpu_counter_event()) {
      return;
    }
    perfetto::protos::pbzero::GpuCounterEvent_Decoder event(
        pkt.gpu_counter_event());
    if (!event.has_counter_descriptor_iid() ||
        event.counter_descriptor_iid() != descriptorIid) {
      return;
    }
    for (auto it = event.counters(); it; ++it) {
      perfetto::protos::pbzero::GpuCounterEvent_GpuCounter_Decoder c(*it);
      if (c.has_counter_id() && c.counter_id() == counterId &&
          c.has_double_value()) {
        emitted.emplace_back(timestamp, c.double_value());
      }
    }
  });

  // Each activity emits its value at the interval start and a closing zero at
  // the interval end as separate packets. Where one interval's end shares a
  // timestamp with the next interval's start (A's zero at 1010, B's value at
  // 1010), both packets survive -- they are not merged. Order is A.value,
  // A.zero, B.value, B.zero, C.value, C.zero.
  const std::vector<std::pair<uint64_t, double>> expected = {
      {1000u, 10.0},
      {1010u, 0.0},
      {1010u, 20.0},
      {1020u, 0.0},
      {1040u, 30.0},
      {1050u, 0.0}};
  EXPECT_EQ(emitted, expected);
}

} // namespace

TEST(
    OutputPerfettoTest,
    HardwareCounterValuesCoverTheirIntervalAndZeroWhenNotProfiled) {
  checkCounterIntervals(libkineto::ActivityType::HARDWARE_COUNTERS);
}

TEST(OutputPerfettoTest, SubdeviceCounterEmitsRootGpuIdAndDomainId) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.subdevice_counter.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kGpu = 2;
  constexpr int64_t kSubdevice = 900002;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        {},
        R"({"id": 2, "name": "ACCEL_A", "vendor": "ExampleVendor"},)"
        R"({"id": 900002, "parentId": 2, "name": "PE 0"})");

    libkineto::GenericTraceActivity rootCounter;
    rootCounter.startTime = 1000;
    rootCounter.endTime = 1100;
    rootCounter.activityType = libkineto::ActivityType::HARDWARE_COUNTERS;
    rootCounter.activityName = "root_counters";
    rootCounter.device = kGpu;
    rootCounter.addCounterValue("hbm_bw", 42.0);
    logger.handleActivity(rootCounter);

    libkineto::GenericTraceActivity subCounter;
    subCounter.startTime = 1000;
    subCounter.endTime = 1100;
    subCounter.activityType = libkineto::ActivityType::HARDWARE_COUNTERS;
    subCounter.activityName = "pe_counters";
    subCounter.device = kSubdevice;
    subCounter.addCounterValue("pe_util", 0.75);
    logger.handleActivity(subCounter);

    logger.finalizeTrace();
  }

  std::optional<uint64_t> rootDescIid;
  std::optional<uint64_t> subDescIid;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_interned_data()) {
      return;
    }
    perfetto::protos::pbzero::InternedData_Decoder interned(
        pkt.interned_data());
    for (auto it = interned.gpu_counter_descriptors(); it; ++it) {
      perfetto::protos::pbzero::InternedGpuCounterDescriptor_Decoder desc(*it);
      ASSERT_TRUE(desc.has_gpu_id());
      EXPECT_EQ(desc.gpu_id(), static_cast<int32_t>(kGpu));
      if (desc.has_gpu_domain_id()) {
        EXPECT_EQ(desc.gpu_domain_id(), static_cast<uint32_t>(kSubdevice));
        subDescIid = desc.iid();
      } else {
        rootDescIid = desc.iid();
      }
    }
  });

  ASSERT_TRUE(rootDescIid.has_value())
      << "root GPU counter descriptor not found";
  ASSERT_TRUE(subDescIid.has_value())
      << "subdevice GPU counter descriptor with gpu_domain_id not found";
  EXPECT_NE(*rootDescIid, *subDescIid)
      << "root and subdevice counter domains must use distinct descriptor iids";
}

TEST(OutputPerfettoTest, CpuInstantEventEmittedAsInstant) {
  // CPU_INSTANT_EVENT is a host-side point-like event (e.g. the "[memory]"
  // allocation records): it has no meaningful duration, so it must be emitted
  // as a single TYPE_INSTANT TrackEvent with no matching end. A
  // TYPE_SLICE_BEGIN/END pair would give it a spurious duration (the bug this
  // guards).
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.instant.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  const int32_t kPid = processId();
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity op;
    // A non-zero start/end span that must NOT surface as a duration.
    op.startTime = 1000;
    op.endTime = 2000;
    op.activityType = libkineto::ActivityType::CPU_INSTANT_EVENT;
    op.activityName = "[memory]";
    // CPU activities carry deviceId == processId() (see file-top note).
    op.device = kPid;
    op.resource = 777;
    op.threadId = 777;
    logger.handleActivity(op);
    logger.finalizeTrace();
  }

  int instantCount = 0;
  int sliceBeginCount = 0;
  int sliceEndCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_event()) {
      return;
    }
    auto teBlob = pkt.track_event();
    perfetto::protos::pbzero::TrackEvent_Decoder te(teBlob.data, teBlob.size);
    switch (te.type()) {
      case perfetto::protos::pbzero::TrackEvent::TYPE_INSTANT:
        ++instantCount;
        break;
      case perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN:
        ++sliceBeginCount;
        break;
      case perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END:
        ++sliceEndCount;
        break;
      default:
        break;
    }
  });

  EXPECT_EQ(instantCount, 1)
      << "CPU_INSTANT_EVENT should emit exactly one TYPE_INSTANT TrackEvent";
  EXPECT_EQ(sliceBeginCount, 0)
      << "an instant event must not emit a TYPE_SLICE_BEGIN";
  EXPECT_EQ(sliceEndCount, 0)
      << "an instant event must not emit a TYPE_SLICE_END";
}

TEST(OutputPerfettoTest, LargeBurstDrainsWithoutDroppingPackets) {
  // Pin a short drain interval and emit thousands of activities across many
  // consecutive drains to verify every emitted op survives in the output
  // without dropping packets or corrupting incremental state.
  constexpr int kNumOps = 4000;
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.burst.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  const int32_t kPid = processId();
  {
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/false,
        /*drain_every_n_events=*/8);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    for (int i = 0; i < kNumOps; ++i) {
      libkineto::GenericTraceActivity op;
      op.startTime = 1000 + (static_cast<int64_t>(i) * 10);
      op.endTime = op.startTime + 5;
      op.activityType = libkineto::ActivityType::CPU_OP;
      op.activityName = "burst_op";
      op.device = kPid;
      op.resource = 100;
      op.threadId = 100;
      op.id = i;
      logger.handleActivity(op);
    }
    logger.finalizeTrace();
  }

  int sliceBeginCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_track_event()) {
      return;
    }
    auto teBlob = pkt.track_event();
    perfetto::protos::pbzero::TrackEvent_Decoder te(teBlob.data, teBlob.size);
    if (te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN) {
      ++sliceBeginCount;
    }
  });
  EXPECT_EQ(sliceBeginCount, kNumOps)
      << "not all emitted ops survived the drain (a chunk was dropped): "
      << "expected " << kNumOps << ", got " << sliceBeginCount;
}

TEST(OutputPerfettoTest, CpuAnnotationsMergeVisuallyWithoutSharingStack) {
  using Descriptor = perfetto::protos::pbzero::TrackDescriptor;
  using Event = perfetto::protos::pbzero::TrackEvent;
  const auto file =
      createTempTraceFile("PerfettoTraceLoggerTest.host_merge.", "");
  const int32_t pid = processId();
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(file.path()));
    const auto emit = [&](ActivityType type,
                          const char* name,
                          int32_t tid,
                          int64_t start,
                          int64_t end) {
      libkineto::GenericTraceActivity activity;
      activity.activityType = type;
      activity.activityName = name;
      activity.device = pid;
      activity.resource = tid;
      activity.threadId = tid;
      activity.startTime = start;
      activity.endTime = end;
      logger.handleActivity(activity);
    };
    logger.handleResourceInfo(libkineto::ResourceInfo{
        /*id=*/pid,
        /*sortIndex=*/0,
        /*deviceId=*/pid,
        /*name=*/"training"});
    for (int32_t tid : {pid, pid + 1}) {
      emit(ActivityType::PYTHON_FUNCTION, "python", tid, 1000, 3000);
      emit(ActivityType::CPU_OP, "op", tid, 1200, 1500);
      emit(ActivityType::USER_ANNOTATION, "ProfilerStep#1", tid, 2000, 5000);
      emit(ActivityType::USER_ANNOTATION, "forward", tid, 2500, 4000);
    }
    logger.finalizeTrace();
  }

  std::map<uint64_t, int32_t> threadTids;
  std::map<uint64_t, std::vector<uint64_t>> sourceTracks;
  using Endpoint = std::pair<int32_t, uint64_t>;
  std::map<uint64_t, std::vector<Endpoint>> endpoints;
  uint64_t defaultTrackUuid = 0;
  PacketTimestamps timestamps;
  forEachTracePacket(file.path(), [&](const protozero::ConstBytes& bytes) {
    perfetto::protos::pbzero::TracePacket_Decoder packet(
        bytes.data, bytes.size);
    const uint64_t timestamp = timestamps.resolve(packet);
    if (packet.has_trace_packet_defaults()) {
      perfetto::protos::pbzero::TracePacketDefaults_Decoder defaults(
          packet.trace_packet_defaults());
      perfetto::protos::pbzero::TrackEventDefaults::Decoder events(
          defaults.track_event_defaults());
      defaultTrackUuid = events.track_uuid();
    }
    if (packet.has_track_descriptor()) {
      Descriptor::Decoder descriptor(packet.track_descriptor());
      if (descriptor.has_thread()) {
        perfetto::protos::pbzero::ThreadDescriptor_Decoder thread(
            descriptor.thread());
        if (thread.tid() == pid) {
          EXPECT_EQ(thread.thread_name().ToStdString(), "Thread (training)");
        } else if (thread.tid() == pid + 1) {
          EXPECT_FALSE(thread.has_thread_name());
        }
        threadTids.emplace(descriptor.uuid(), thread.tid());
      } else if (
          descriptor.has_sibling_merge_key() &&
          descriptor.sibling_merge_key().ToStdString() == "kineto.cpu") {
        EXPECT_EQ(descriptor.name().ToStdString(), "[NULL]");
        EXPECT_EQ(
            descriptor.sibling_merge_behavior(),
            Descriptor::SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
        sourceTracks[descriptor.parent_uuid()].push_back(descriptor.uuid());
      }
    }
    if (packet.has_track_event()) {
      Event::Decoder event(packet.track_event());
      if (event.type() == Event::TYPE_SLICE_BEGIN ||
          event.type() == Event::TYPE_SLICE_END) {
        const auto uuid =
            event.has_track_uuid() ? event.track_uuid() : defaultTrackUuid;
        endpoints[uuid].emplace_back(event.type(), timestamp);
      }
    }
  });

  ASSERT_EQ(sourceTracks.size(), 2);
  EXPECT_EQ(endpoints.size(), 4);
  std::set<int32_t> tids;
  for (const auto& [parent, tracks] : sourceTracks) {
    ASSERT_TRUE(threadTids.contains(parent));
    tids.insert(threadTids.at(parent));
    ASSERT_EQ(tracks.size(), 2);
    EXPECT_NE(tracks[0], tracks[1]);
    EXPECT_FALSE(endpoints.contains(parent));
    EXPECT_EQ(
        endpoints[tracks[0]],
        (std::vector<Endpoint>{
            {Event::TYPE_SLICE_BEGIN, 1000},
            {Event::TYPE_SLICE_END, 3000},
            {Event::TYPE_SLICE_BEGIN, 1200},
            {Event::TYPE_SLICE_END, 1500}}));
    EXPECT_EQ(
        endpoints[tracks[1]],
        (std::vector<Endpoint>{
            {Event::TYPE_SLICE_BEGIN, 2000},
            {Event::TYPE_SLICE_END, 5000},
            {Event::TYPE_SLICE_BEGIN, 2500},
            {Event::TYPE_SLICE_END, 4000}}));
  }
  EXPECT_EQ(tids, (std::set<int32_t>{pid, pid + 1}));
}

TEST(OutputPerfettoTest, UnresolvedTidEventsFoldOntoMainThread) {
  // A CPU activity whose thread id can't be resolved derives tid=0. tid=0 can't
  // back a Perfetto ThreadTrack, so rather than dropping the activity it folds
  // onto the process's main thread (tid == pid) — the least-bad way to preserve
  // it on a real track.
  const auto traceFile =
      createTempTraceFile("PerfettoTraceLoggerTest.tid0.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();
  const int32_t kPid = processId();
  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    libkineto::GenericTraceActivity act;
    act.startTime = 1000;
    act.endTime = 2000;
    act.activityType = libkineto::ActivityType::CPU_OP;
    act.activityName = "tid0_op";
    act.device = kPid;
    act.resource = 0; // no resource id -> derived tid stays 0
    act.threadId = 0; // unresolved thread id
    logger.handleActivity(act);

    logger.finalizeTrace();
  }

  bool foundMainThreadTrack = false;
  int sliceBeginCount = 0;
  int sliceEndCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      auto tdBlob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder tdd(
          tdBlob.data, tdBlob.size);
      if (tdd.has_thread()) {
        auto th = tdd.thread();
        perfetto::protos::pbzero::ThreadDescriptor_Decoder thd(
            th.data, th.size);
        if (thd.has_tid() && thd.tid() == kPid) {
          foundMainThreadTrack = true;
        }
      }
    }
    if (pkt.has_track_event()) {
      auto teBlob = pkt.track_event();
      perfetto::protos::pbzero::TrackEvent_Decoder te(teBlob.data, teBlob.size);
      if (te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN) {
        ++sliceBeginCount;
      } else if (
          te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END) {
        ++sliceEndCount;
      }
    }
  });

  EXPECT_TRUE(foundMainThreadTrack)
      << "the tid=0 activity should fold onto the main-thread track (tid == pid)";
  EXPECT_EQ(sliceBeginCount, 1)
      << "the tid=0 activity must be emitted (not dropped) as one slice begin";
  EXPECT_EQ(sliceEndCount, 1)
      << "the tid=0 activity's slice end must be emitted";
}

TEST(
    OutputPerfettoTest,
    SubdeviceHwQueuesParentUnderSubdeviceWithResourceOrder) {
  // When an activity carries a registered subdevice as deviceId, its hardware
  // queue hangs directly under that subdevice track (inheriting gpu_id from
  // the root GPU track) instead of creating a `Channels`/`Queues` group on the
  // root. The queue track uses the registered resource name and sort order so
  // render-stage events and resource slices align under the same subdevice.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.subdevice_hw_queue.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kRootDeviceId = 2;
  constexpr int64_t kSubdeviceId = 100;
  constexpr int64_t kComputeResId = 0;
  constexpr int64_t kDmaLane0ResId = 1 + (1 << 8);
  constexpr int64_t kDmaLane1ResId = 1 + (2 << 8);
  constexpr int64_t kStatsResId = 3;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    const std::string deviceProperties =
        R"({"id": 2, "name": "Accel", "vendor": "Example"},)"
        R"({"id": 100, "parentId": 2, "name": "Subdevice A"})";
    logger.handleTraceStart({}, deviceProperties);
    logger.handleDeviceInfo({kRootDeviceId, 0, "Device 2", "Device 2"});
    logger.handleDeviceInfo({kSubdeviceId, 0, "Subdevice A", "Subdevice A"});
    logger.handleResourceInfo({kComputeResId, 0, kSubdeviceId, "Compute"});
    logger.handleResourceInfo({kDmaLane0ResId, 1, kSubdeviceId, "DMA"});
    logger.handleResourceInfo({kDmaLane1ResId, 1, kSubdeviceId, "DMA"});
    logger.handleResourceInfo({kStatsResId, 3, kSubdeviceId, "Stats"});

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "subdevice_gemm";
    kernel.device = kSubdeviceId;
    kernel.resource = kComputeResId;
    logger.handleActivity(kernel);

    libkineto::GenericTraceActivity dma0;
    dma0.startTime = 2100;
    dma0.endTime = 2400;
    dma0.activityType = libkineto::ActivityType::GPU_MEMCPY;
    dma0.activityName = "dma_h2d_0";
    dma0.device = kSubdeviceId;
    dma0.resource = kDmaLane0ResId;
    logger.handleActivity(dma0);

    libkineto::GenericTraceActivity dma1;
    dma1.startTime = 2500;
    dma1.endTime = 2800;
    dma1.activityType = libkineto::ActivityType::GPU_MEMCPY;
    dma1.activityName = "dma_h2d_1";
    dma1.device = kSubdeviceId;
    dma1.resource = kDmaLane1ResId;
    logger.handleActivity(dma1);

    // Generic resource slices on Subdevice A: one on a sibling resource
    // ("Stats") and one sharing the "Compute" resource with the render-stage
    // queue.
    libkineto::GenericTraceActivity statsSlice;
    statsSlice.startTime = 3000;
    statsSlice.endTime = 3500;
    statsSlice.activityType = libkineto::ActivityType::USER_ANNOTATION;
    statsSlice.activityName = "stat_slice";
    statsSlice.device = kSubdeviceId;
    statsSlice.resource = kStatsResId;
    logger.handleActivity(statsSlice);

    libkineto::GenericTraceActivity computeSlice;
    computeSlice.startTime = 3600;
    computeSlice.endTime = 4000;
    computeSlice.activityType = libkineto::ActivityType::USER_ANNOTATION;
    computeSlice.activityName = "compute_resource_slice";
    computeSlice.device = kSubdeviceId;
    computeSlice.resource = kComputeResId;
    logger.handleActivity(computeSlice);

    logger.finalizeTrace();
  }

  struct TrackDesc {
    uint64_t uuid{0};
    uint64_t parentUuid{0};
    std::string name;
    std::optional<int32_t> siblingOrderRank;
    std::optional<int32_t> gpuId;
    std::optional<uint64_t> hwQueueId;
  };
  std::vector<TrackDesc> tracks;
  std::vector<std::pair<std::optional<int32_t>, uint64_t>>
      renderStageGpuAndQueue;

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      const auto tdBlob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          tdBlob.data, tdBlob.size);
      TrackDesc desc;
      desc.uuid = td.uuid();
      desc.parentUuid = td.parent_uuid();
      if (td.has_name()) {
        desc.name = td.name().ToStdString();
      }
      if (td.has_sibling_order_rank()) {
        desc.siblingOrderRank = td.sibling_order_rank();
      }
      const auto generic = decodeGenericGpuDescriptor(tdBlob);
      desc.gpuId = generic.gpuId;
      desc.hwQueueId = generic.hwQueueId;
      tracks.push_back(std::move(desc));
    }
    if (pkt.has_gpu_render_stage_event()) {
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          pkt.gpu_render_stage_event());
      std::optional<int32_t> gpuId;
      if (ev.has_gpu_id()) {
        gpuId = ev.gpu_id();
      }
      renderStageGpuAndQueue.emplace_back(gpuId, ev.hw_queue_iid());
    }
  });

  // No `Channels`, `Queues`, or `"Device 2"` placeholder track should be
  // created.
  for (const auto& t : tracks) {
    EXPECT_NE(t.name, "Channels");
    EXPECT_NE(t.name, "Queues");
    EXPECT_NE(t.name, "Device 2");
  }

  // Find root Accel #3 track and Subdevice A track (each emitted once).
  uint64_t rootUuid = 0;
  uint64_t subdeviceUuid = 0;
  int rootCount = 0;
  int subdeviceCount = 0;
  for (const auto& t : tracks) {
    if (t.name == "Accel #3") {
      rootUuid = t.uuid;
      ++rootCount;
      EXPECT_EQ(t.parentUuid, 0u);
      EXPECT_EQ(t.gpuId, std::optional<int32_t>{kRootDeviceId});
    } else if (t.name == "Subdevice A") {
      subdeviceUuid = t.uuid;
      ++subdeviceCount;
      EXPECT_EQ(t.parentUuid, rootUuid);
      EXPECT_FALSE(t.gpuId.has_value());
    }
  }
  ASSERT_EQ(rootCount, 1);
  ASSERT_EQ(subdeviceCount, 1);
  ASSERT_NE(rootUuid, 0u);
  ASSERT_NE(subdeviceUuid, 0u);

  // Verify HW queues and resource tracks all parent directly under Subdevice A
  // with matching resource names and sort indices.
  std::optional<uint64_t> computeHwQueueId;
  std::optional<uint64_t> dmaHwQueueId;
  bool foundStats = false;
  bool foundComputeResourceTrack = false;
  for (const auto& t : tracks) {
    if (t.name == "Compute" && t.hwQueueId.has_value()) {
      EXPECT_EQ(t.parentUuid, subdeviceUuid);
      EXPECT_EQ(t.siblingOrderRank, std::optional<int32_t>{0});
      computeHwQueueId = t.hwQueueId;
    } else if (t.name == "Compute" && !t.hwQueueId.has_value()) {
      EXPECT_EQ(t.parentUuid, subdeviceUuid);
      EXPECT_EQ(t.siblingOrderRank, std::optional<int32_t>{0});
      foundComputeResourceTrack = true;
    } else if (t.name == "DMA" && t.hwQueueId.has_value()) {
      EXPECT_EQ(t.parentUuid, subdeviceUuid);
      EXPECT_EQ(t.siblingOrderRank, std::optional<int32_t>{1});
      dmaHwQueueId = t.hwQueueId;
    } else if (t.name == "Stats") {
      EXPECT_EQ(t.parentUuid, subdeviceUuid);
      EXPECT_EQ(t.siblingOrderRank, std::optional<int32_t>{3});
      foundStats = true;
    }
  }
  ASSERT_TRUE(computeHwQueueId.has_value());
  ASSERT_TRUE(dmaHwQueueId.has_value());
  EXPECT_NE(*computeHwQueueId, *dmaHwQueueId);
  EXPECT_TRUE(foundStats);
  EXPECT_TRUE(foundComputeResourceTrack);

  // All 3 render-stage events carry root gpu_id == 2; both DMA lanes share the
  // same DMA hw_queue_iid, which resolves to the descriptor's hw_queue_id.
  const auto queueIds = hardwareQueueIdsByIid(outputPath);
  ASSERT_EQ(renderStageGpuAndQueue.size(), 3u);
  EXPECT_EQ(renderStageGpuAndQueue[0].first, std::optional<int32_t>{2});
  EXPECT_EQ(queueIds.at(renderStageGpuAndQueue[0].second), *computeHwQueueId);
  EXPECT_EQ(renderStageGpuAndQueue[1].first, std::optional<int32_t>{2});
  EXPECT_EQ(queueIds.at(renderStageGpuAndQueue[1].second), *dmaHwQueueId);
  EXPECT_EQ(renderStageGpuAndQueue[2].first, std::optional<int32_t>{2});
  EXPECT_EQ(queueIds.at(renderStageGpuAndQueue[2].second), *dmaHwQueueId);
}

TEST(OutputPerfettoTest, SubdeviceRenderStageEmitsUnregisteredRootGpuTrack) {
  // Even if `handleDeviceInfo` was never called for the root physical GPU,
  // `emitDeviceChainDescriptors` must emit the physical GPU root matching
  // `rootDeviceId()` so the track tree and `GpuRenderStageEvent.gpu_id` agree,
  // and a later `handleDeviceInfo` + resource slice must reuse that same UUID.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.subdevice_unregistered_root.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kRootDeviceId = 2;
  constexpr int64_t kSubdeviceId = 900002;
  constexpr int64_t kComputeResId = 0;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    logger.handleTraceStart(
        {},
        R"({"id": 2, "name": "Accel", "vendor": "Example"},)"
        R"({"id": 900002, "parentId": 2, "name": "Subdevice A"})");
    logger.handleDeviceInfo({kSubdeviceId, 0, "Subdevice A", "Subdevice A"});
    logger.handleResourceInfo({kComputeResId, 0, kSubdeviceId, "Compute"});

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "subdevice_kernel";
    kernel.device = kSubdeviceId;
    kernel.resource = kComputeResId;
    logger.handleActivity(kernel);

    // Register root device later and emit a direct resource slice on it.
    logger.handleDeviceInfo({kRootDeviceId, 0, "Device 2", "Device 2"});
    logger.handleResourceInfo({7, 0, kRootDeviceId, "Root Resource"});
    libkineto::GenericTraceActivity rootSlice;
    rootSlice.startTime = 2100;
    rootSlice.endTime = 2500;
    rootSlice.activityType = libkineto::ActivityType::USER_ANNOTATION;
    rootSlice.activityName = "root_slice";
    rootSlice.device = kRootDeviceId;
    rootSlice.resource = 7;
    logger.handleActivity(rootSlice);

    logger.finalizeTrace();
  }

  int accelRootCount = 0;
  uint64_t accelRootUuid = 0;
  uint64_t subdeviceUuid = 0;
  uint64_t rootResourceUuid = 0;
  std::optional<int32_t> eventGpuId;

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      const auto tdBlob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          tdBlob.data, tdBlob.size);
      const std::string name = td.has_name() ? td.name().ToStdString() : "";
      const auto generic = decodeGenericGpuDescriptor(tdBlob);
      if (name == "Accel #3") {
        ++accelRootCount;
        accelRootUuid = td.uuid();
        EXPECT_EQ(td.parent_uuid(), 0u);
        EXPECT_EQ(generic.gpuId, std::optional<int32_t>{kRootDeviceId});
      } else if (name == "Subdevice A") {
        subdeviceUuid = td.uuid();
        EXPECT_EQ(td.parent_uuid(), accelRootUuid);
        EXPECT_FALSE(generic.gpuId.has_value());
      } else if (name == "Root Resource") {
        rootResourceUuid = td.uuid();
        EXPECT_EQ(td.parent_uuid(), accelRootUuid);
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          pkt.gpu_render_stage_event());
      ASSERT_TRUE(ev.has_gpu_id());
      eventGpuId = ev.gpu_id();
    }
  });

  EXPECT_EQ(accelRootCount, 1)
      << "root physical GPU track must be emitted once";
  EXPECT_NE(accelRootUuid, 0u);
  EXPECT_NE(subdeviceUuid, 0u);
  EXPECT_NE(rootResourceUuid, 0u);
  EXPECT_EQ(eventGpuId, std::optional<int32_t>{kRootDeviceId});
}

TEST(
    OutputPerfettoTest,
    OrphanSubdeviceResourceThenRenderStageUsesConsistentRoot) {
  // When a subdevice names a parent that is neither registered via
  // `handleDeviceInfo` nor declared in `deviceProperties`, a resource slice
  // arriving before a render stage must not emit the subdevice as a fake
  // physical GPU root with its own `gpu_id`. When the render stage later
  // resolves the unregistered parent root, the subdevice is reparented under
  // that root so the hierarchy and `GpuRenderStageEvent.gpu_id` agree.
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.orphan_subdevice_order.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  constexpr int64_t kOrphanSubdeviceId = 700001;
  constexpr int64_t kUnknownParentId = 700099;
  constexpr int64_t kResourceId = 3;

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));

    logger.handleTraceStart(
        {}, R"({"id": 700001, "parentId": 700099, "name": "Orphan"})");
    logger.handleDeviceInfo({kOrphanSubdeviceId, 0, "Orphan", "Orphan"});
    logger.handleResourceInfo({kResourceId, 0, kOrphanSubdeviceId, "Orphan Q"});

    // Resource slice arrives first.
    libkineto::GenericTraceActivity resSlice;
    resSlice.startTime = 1000;
    resSlice.endTime = 1500;
    resSlice.activityType = libkineto::ActivityType::USER_ANNOTATION;
    resSlice.activityName = "orphan_slice";
    resSlice.device = kOrphanSubdeviceId;
    resSlice.resource = kResourceId;
    logger.handleActivity(resSlice);

    // Render stage arrives second on the same subdevice.
    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1600;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "orphan_kernel";
    kernel.device = kOrphanSubdeviceId;
    kernel.resource = kResourceId;
    logger.handleActivity(kernel);

    logger.finalizeTrace();
  }

  std::vector<int32_t> rootGpuIds;
  std::optional<int32_t> renderStageGpuId;
  uint64_t parentRootUuid = 0;
  uint64_t subdeviceUuid = 0;
  uint64_t subdeviceFinalParentUuid = 0;
  uint64_t resourceTrackParentUuid = 0;
  uint64_t hwQueueParentUuid = 0;

  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_track_descriptor()) {
      const auto tdBlob = pkt.track_descriptor();
      perfetto::protos::pbzero::TrackDescriptor_Decoder td(
          tdBlob.data, tdBlob.size);
      const std::string name = td.has_name() ? td.name().ToStdString() : "";
      const auto generic = decodeGenericGpuDescriptor(tdBlob);
      if (generic.gpuId.has_value()) {
        rootGpuIds.push_back(*generic.gpuId);
        if (*generic.gpuId == kUnknownParentId) {
          parentRootUuid = td.uuid();
        }
      }
      if (name == "Orphan") {
        EXPECT_FALSE(generic.gpuId.has_value())
            << "subdevice must never be emitted with a fake physical gpu_id";
        subdeviceUuid = td.uuid();
        subdeviceFinalParentUuid = td.parent_uuid();
      } else if (name == "Orphan Q") {
        if (generic.hwQueueId.has_value()) {
          hwQueueParentUuid = td.parent_uuid();
        } else {
          resourceTrackParentUuid = td.parent_uuid();
        }
      }
    }
    if (pkt.has_gpu_render_stage_event()) {
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          pkt.gpu_render_stage_event());
      ASSERT_TRUE(ev.has_gpu_id());
      renderStageGpuId = ev.gpu_id();
    }
  });

  EXPECT_EQ(
      rootGpuIds, std::vector<int32_t>{static_cast<int32_t>(kUnknownParentId)});
  EXPECT_NE(parentRootUuid, 0u);
  EXPECT_NE(subdeviceUuid, 0u);
  EXPECT_EQ(subdeviceFinalParentUuid, parentRootUuid);
  EXPECT_EQ(resourceTrackParentUuid, subdeviceUuid);
  EXPECT_EQ(hwQueueParentUuid, subdeviceUuid);
  EXPECT_EQ(
      renderStageGpuId,
      std::optional<int32_t>{static_cast<int32_t>(kUnknownParentId)});
}

TEST(
    OutputPerfettoTest,
    DevicePropertiesResolvesVendorPerDeviceAndCudaViaComputeMajor) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.per_device_vendor.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    // Device 0 is a Tesla V100 with no "NVIDIA" substring in its name,
    // identified as CUDA via computeMajor + CUDA-only regsPerMultiprocessor.
    // Device 1 is a co-resident plugin accelerator with explicit vendor/arch.
    // Device 2 is a ROCm GPU with computeMajor +
    // maxSharedMemoryPerMultiProcessor and no "AMD" in its name, which must
    // resolve to AMD (never NVIDIA).
    logger.handleTraceStart(
        /*metadata=*/{},
        R"({"id": 0, "name": "Tesla V100-SXM2-16GB", "computeMajor": 7, "computeMinor": 0, "regsPerMultiprocessor": 65536},)"
        R"({"id": 1, "name": "CustomAccel", "vendor": "CustomVendor", "architecture": "CustomArch"},)"
        R"({"id": 2, "name": "Radeon RX 7900 XTX", "computeMajor": 11, "computeMinor": 0, "maxSharedMemoryPerMultiProcessor": 65536})");
    logger.finalizeTrace();
  }

  std::vector<std::tuple<std::string, std::string, std::string>> gpus;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_gpu_info()) {
      return;
    }
    perfetto::protos::pbzero::GpuInfo_Decoder info(pkt.gpu_info());
    for (auto it = info.gpus(); it; ++it) {
      perfetto::protos::pbzero::GpuInfo_Gpu_Decoder gpu(*it);
      gpus.emplace_back(
          gpu.has_name() ? gpu.name().ToStdString() : "",
          gpu.has_vendor() ? gpu.vendor().ToStdString() : "",
          gpu.has_architecture() ? gpu.architecture().ToStdString() : "");
    }
  });

  ASSERT_EQ(gpus.size(), 3u);
  EXPECT_EQ(std::get<0>(gpus[0]), "Tesla V100-SXM2-16GB");
  EXPECT_EQ(std::get<1>(gpus[0]), "NVIDIA");
  EXPECT_EQ(std::get<2>(gpus[0]), "Volta");
  EXPECT_EQ(std::get<0>(gpus[1]), "CustomAccel");
  EXPECT_EQ(std::get<1>(gpus[1]), "CustomVendor");
  EXPECT_EQ(std::get<2>(gpus[1]), "CustomArch");
  EXPECT_EQ(std::get<0>(gpus[2]), "Radeon RX 7900 XTX");
  EXPECT_EQ(std::get<1>(gpus[2]), "AMD");
  EXPECT_EQ(std::get<2>(gpus[2]), "");
}

TEST(OutputPerfettoTest, SkipsNonFiniteWarpsPerSmAndOccupancyFailureSentinels) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.occupancy_sentinels.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "NVIDIA H100"})");

    libkineto::GenericTraceActivity kernel;
    kernel.startTime = 1000;
    kernel.endTime = 2000;
    kernel.activityType = libkineto::ActivityType::CONCURRENT_KERNEL;
    kernel.activityName = "failed_occ_kernel";
    kernel.device = 0;
    kernel.resource = 7;
    kernel.id = 1;
    namespace fields = libkineto::CudaMetadataFields;
    kernel.addMetadata(fields::kDevice, int64_t{0});
    kernel.addMetadata(fields::kStream, int64_t{7});
    kernel.addMetadata(fields::kBlockLimitBlocks, int64_t{0});
    kernel.addMetadata(fields::kBlockLimitRegs, int64_t{0});
    kernel.addMetadata(fields::kBlockLimitSharedMem, int64_t{0});
    kernel.addMetadata(fields::kBlockLimitWarps, int64_t{0});
    kernel.addMetadata(fields::kBlockLimitBarriers, int64_t{0});
    kernel.addMetadata(fields::kEstAchievedOccupancyPercent, int64_t{-100});
    kernel.addMetadata(
        fields::kWarpsPerSm, std::numeric_limits<double>::infinity());
    logger.handleActivity(kernel);
    logger.finalizeTrace();
  }

  std::set<uint64_t> emittedArgIids;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_gpu_render_stage_event()) {
      return;
    }
    perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
        pkt.gpu_render_stage_event());
    if (!ev.has_launch()) {
      return;
    }
    perfetto::protos::pbzero::GpuRenderStageEvent_ComputeKernelLaunch_Decoder
        launch(ev.launch());
    for (auto it = launch.args(); it; ++it) {
      perfetto::protos::pbzero::GpuRenderStageEvent_ExtraComputeArg_Decoder arg(
          *it);
      if (arg.has_name_iid()) {
        emittedArgIids.insert(arg.name_iid());
      }
    }
  });

  // Stable ComputeArgIid values 6..12 cover occupancy_limit_* (6..10) and
  // sm__maximum_warps_* (11..12); none may be emitted on failure sentinels.
  for (uint64_t iid = 6; iid <= 12; ++iid) {
    EXPECT_EQ(emittedArgIids.count(iid), 0u)
        << "unexpected sentinel ComputeArgIid " << iid;
  }
}

TEST(
    OutputPerfettoTest,
    FallbackGpuAnnotationOmitsEventIdAndUsesRegisteredResourceTrack) {
  const auto traceFile = createTempTraceFile(
      "PerfettoTraceLoggerTest.annotation_fallback_routing.", /*suffix=*/"");
  const std::string& outputPath = traceFile.path();

  {
    PerfettoTraceLogger logger(/*packet_compression_enabled=*/false);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    logger.handleTraceStart(
        /*metadata=*/{}, R"({"id": 0, "name": "Intel(R) Data Center GPU"})");
    logger.handleDeviceInfo(libkineto::DeviceInfo(0, 0, "XPU 0", "XPU 0"));
    logger.handleResourceInfo(libkineto::ResourceInfo(
        /*id=*/1, /*sortIndex=*/1, /*deviceId=*/0, "stream 1"));

    // Registered resource track: stays on its per-resource track.
    libkineto::GenericTraceActivity onResource;
    onResource.startTime = 1000;
    onResource.endTime = 2000;
    onResource.activityType = libkineto::ActivityType::GPU_USER_ANNOTATION;
    onResource.activityName = "xpu_annot";
    onResource.device = 0;
    onResource.resource = 1;
    onResource.id = 42;
    logger.handleActivity(onResource);

    // Unregistered resource: falls back to synthetic render-stage lane with no
    // event_id (avoids colliding with runtime launch correlation ids).
    libkineto::GenericTraceActivity unregistered;
    unregistered.startTime = 3000;
    unregistered.endTime = 4000;
    unregistered.activityType = libkineto::ActivityType::GPU_USER_ANNOTATION;
    unregistered.activityName = "unregistered_annot";
    unregistered.device = 0;
    unregistered.resource = -1;
    unregistered.id = 99;
    logger.handleActivity(unregistered);
    logger.finalizeTrace();
  }

  int renderStageCount = 0;
  bool fallbackHasEventId = false;
  int resourceSliceBeginCount = 0;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (pkt.has_gpu_render_stage_event()) {
      ++renderStageCount;
      perfetto::protos::pbzero::GpuRenderStageEvent_Decoder ev(
          pkt.gpu_render_stage_event());
      fallbackHasEventId |= ev.has_event_id();
    }
    if (pkt.has_track_event()) {
      perfetto::protos::pbzero::TrackEvent_Decoder ev(pkt.track_event());
      if (ev.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN) {
        ++resourceSliceBeginCount;
      }
    }
  });

  EXPECT_EQ(renderStageCount, 1);
  EXPECT_FALSE(fallbackHasEventId);
  EXPECT_EQ(resourceSliceBeginCount, 1);
}

TEST(OutputPerfettoTest, ActivityTraceSavePerfettoWritesToExactPath) {
  const auto traceFile = createTempTraceFile(
      "OutputPerfettoTest.activity_trace.", /*suffix=*/".pftrace");
  const std::string& outputPath = traceFile.path();

  Config cfg;
  auto memLogger = std::make_unique<MemoryTraceLogger>(cfg);
  memLogger->handleTraceStart({}, "");

  const int32_t kPid = processId();
  memLogger->handleDeviceInfo(DeviceInfo(kPid, 0, "cpu", "CPU"), 0);
  memLogger->handleResourceInfo(
      ResourceInfo(/*id=*/77, /*sortIndex=*/0, /*deviceId=*/kPid, "worker_t"),
      0);

  auto buffers = std::make_unique<ActivityBuffers>();
  auto cpuBuf = std::make_unique<CpuTraceBuffer>();
  cpuBuf->span = TraceSpan(1000, 3000, "PyTorch Profiler");
  GenericTraceActivity act(
      cpuBuf->span, ActivityType::CPU_OP, "aten::add_perfetto_save");
  act.startTime = 1200;
  act.endTime = 2400;
  act.device = kPid;
  act.resource = 77;
  act.threadId = 77;
  memLogger->handleGenericActivity(act);
  buffers->cpu.push_back(std::move(cpuBuf));
  memLogger->finalizeTrace(cfg, std::move(buffers), 3000);

  ActivityLoggerFactory factory;
  factory.addProtocol(
      "file", TraceFormat::Perfetto, [](const std::string& path) {
        return std::unique_ptr<ActivityLogger>(new PerfettoTraceLogger(
            path, /*packet_compression_enabled=*/false));
      });

  ActivityTrace trace(std::move(memLogger), factory);
  trace.save(outputPath, TraceFormat::Perfetto);

  ASSERT_TRUE(std::filesystem::exists(outputPath));
  EXPECT_FALSE(std::filesystem::exists(outputPath + ".tmp"));

  bool foundOpName = false;
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
    if (!pkt.has_interned_data()) {
      return;
    }
    perfetto::protos::pbzero::InternedData_Decoder interned(
        pkt.interned_data());
    for (auto it = interned.event_names(); it; ++it) {
      perfetto::protos::pbzero::EventName_Decoder ev(*it);
      if (ev.has_name() &&
          ev.name().ToStdString() == "aten::add_perfetto_save") {
        foundOpName = true;
      }
    }
  });
  EXPECT_TRUE(foundOpName)
      << "ActivityTrace::save(Perfetto) must emit GenericTraceActivity slices";
}

TEST(
    OutputPerfettoTest,
    ActivityTraceSavePerfettoReportsWriteErrorOnMissingDir) {
  Config cfg;
  auto memLogger = std::make_unique<MemoryTraceLogger>(cfg);
  memLogger->handleTraceStart({}, "");
  memLogger->finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 0);

  ActivityLoggerFactory factory;
  factory.addProtocol(
      "file", TraceFormat::Perfetto, [](const std::string& path) {
        return std::unique_ptr<ActivityLogger>(new PerfettoTraceLogger(
            path, /*packet_compression_enabled=*/false));
      });

  ActivityTrace trace(std::move(memLogger), factory);
  EXPECT_THROW(
      trace.save(
          "/kineto-test-nonexistent-dir/trace.pftrace", TraceFormat::Perfetto),
      std::system_error);
}

TEST(OutputPerfettoTest, ActivityTraceSavePerfettoRejectsEmptyPath) {
  Config cfg;
  auto memLogger = std::make_unique<MemoryTraceLogger>(cfg);
  memLogger->handleTraceStart({}, "");
  memLogger->finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 0);

  ActivityLoggerFactory factory;
  factory.addProtocol(
      "file", TraceFormat::Perfetto, [](const std::string& path) {
        return std::unique_ptr<ActivityLogger>(new PerfettoTraceLogger(
            path, /*packet_compression_enabled=*/false));
      });

  ActivityTrace trace(std::move(memLogger), factory);
  for (const std::string& emptyUrl :
       {std::string(""), std::string("file://")}) {
    try {
      trace.save(emptyUrl, TraceFormat::Perfetto);
      FAIL() << "expected std::system_error for empty URL '" << emptyUrl << "'";
    } catch (const std::system_error& err) {
      EXPECT_EQ(err.code(), std::make_error_code(std::errc::invalid_argument));
    }
  }
}

TEST(OutputPerfettoTest, BaseActivityTraceInterfaceRejectsUnsupportedFormat) {
  class LegacyJsonOnlyTrace : public ActivityTraceInterface {
   public:
    using ActivityTraceInterface::save;
    void save(const std::string& path) override {
      savedPath = path;
    }
    std::string savedPath;
  };

  LegacyJsonOnlyTrace trace;
  trace.save("/tmp/legacy.json", TraceFormat::ChromeJson);
  EXPECT_EQ(trace.savedPath, "/tmp/legacy.json");
  EXPECT_THROW(
      trace.save("/tmp/legacy.pftrace", TraceFormat::Perfetto),
      std::invalid_argument);
}

#ifdef KINETO_HAS_PERFETTO
TEST(
    OutputPerfettoTest,
    ActivityProfilerControllerRegistersFilePerfettoFactory) {
  const auto traceFile = createTempTraceFile(
      "OutputPerfettoTest.controller_factory.", /*suffix=*/".pftrace");
  const std::string& outputPath = traceFile.path();

  auto logger = ActivityProfilerController::loggerFactory().makeLogger(
      "file://" + outputPath, TraceFormat::Perfetto);
  ASSERT_NE(logger, nullptr);
  ASSERT_NE(dynamic_cast<PerfettoTraceLogger*>(logger.get()), nullptr);

  Config cfg;
  logger->handleTraceStart({}, "");
  GenericTraceActivity act;
  act.startTime = 1000;
  act.endTime = 2000;
  act.activityType = ActivityType::CPU_OP;
  act.activityName = "controller_factory_op";
  act.device = processId();
  act.resource = 42;
  act.threadId = 42;
  logger->handleGenericActivity(act);
  logger->finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 2000);

  EXPECT_FALSE(logger->writeError());
  ASSERT_TRUE(std::filesystem::exists(outputPath));
  EXPECT_GT(std::filesystem::file_size(outputPath), 0u);
}
#endif

TEST(OutputPerfettoTest, CStringPathConstructorBindsToPathNotBool) {
  const auto traceFile = createTempTraceFile(
      "OutputPerfettoTest.cstr_ctor.", /*suffix=*/".pftrace");
  const std::string& outputPath = traceFile.path();

  Config cfg;
  PerfettoTraceLogger logger(
      outputPath.c_str(), /*packet_compression_enabled=*/false);
  logger.handleTraceStart({}, "");
  logger.finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 0);

  EXPECT_FALSE(logger.writeError());
  ASSERT_TRUE(std::filesystem::exists(outputPath));
  EXPECT_FALSE(std::filesystem::exists(outputPath + ".tmp"));
  EXPECT_GT(std::filesystem::file_size(outputPath), 0u);
}

TEST(OutputPerfettoTest, FinalizeTraceCleansUpTempFileOnRenameFailure) {
  const auto tempDir =
      createTempTraceFile("OutputPerfettoTest.rename_fail_dir.", /*suffix=*/"");
  const std::string dirPath = tempDir.path();
  std::error_code ec;
  std::filesystem::remove(dirPath, ec);
  ASSERT_TRUE(std::filesystem::create_directory(dirPath, ec)) << ec.message();

  Config cfg;
  {
    PerfettoTraceLogger logger(dirPath, /*packet_compression_enabled=*/false);
    logger.handleTraceStart({}, "");
    logger.finalizeTrace(cfg, std::make_unique<ActivityBuffers>(), 0);

    EXPECT_TRUE(logger.writeError());
    EXPECT_FALSE(std::filesystem::exists(dirPath + ".tmp"))
        << "failed rename must clean up the temporary .tmp file";
  }

  std::filesystem::remove(dirPath, ec);
}

TEST(OutputPerfettoTest, DestructorCleansUpOrphanedTempFileWithoutFinalize) {
  const auto traceFile = createTempTraceFile(
      "OutputPerfettoTest.destructor_orphan.", /*suffix=*/".pftrace");
  const std::string& outputPath = traceFile.path();
  std::error_code ec;
  std::filesystem::remove(outputPath, ec);

  {
    PerfettoTraceLogger logger(
        outputPath, /*packet_compression_enabled=*/false);
    logger.handleTraceStart({}, "");
    ASSERT_TRUE(std::filesystem::exists(outputPath + ".tmp"));
    // Destroy without calling 3-arg finalizeTrace(config, ...).
  }

  EXPECT_FALSE(std::filesystem::exists(outputPath + ".tmp"))
      << "destructor must remove unfinished .tmp file";
  EXPECT_FALSE(std::filesystem::exists(outputPath))
      << "unfinalized trace must not be published to the final path";
}
