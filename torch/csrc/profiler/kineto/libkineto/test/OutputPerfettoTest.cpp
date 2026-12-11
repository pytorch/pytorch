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
#include "output_perfetto.h"

using namespace KINETO_NAMESPACE;
using namespace libkineto::test;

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

namespace {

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

// Returns the first repeated `length-delimited` field with id
// `fieldId` inside `blob`, or an empty ConstBytes if absent. Used to
// pull extension fields (e.g. GpuTrackEvent.gpu_correlation at field
// 3000) out of a TrackEvent blob since the typed Decoder caps its

} // namespace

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
  // BOOTTIME, REALTIME, and MONOTONIC are defined before any producer
  // (`CLOCK_REALTIME`) packet arrives.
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
    if (pkt.has_clock_snapshot()) {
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
  EXPECT_GT(clockReadings[BuiltinClock::BUILTIN_CLOCK_MONOTONIC], 0u);
  EXPECT_EQ(snapshotMachineId, producerMachineId)
      << "ClockSnapshot machine_id must match producer packets";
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
  const int32_t kPid = processId();
  {
    PerfettoTraceLogger logger(
        /*packet_compression_enabled=*/true,
        /*drain_every_n_events=*/8);
    ASSERT_TRUE(logger.initializeOutputStream(outputPath));
    for (int i = 0; i < 32; ++i) {
      libkineto::GenericTraceActivity op;
      op.startTime = 1000 + (static_cast<int64_t>(i) * 10);
      op.endTime = op.startTime + 5;
      op.activityType = libkineto::ActivityType::CPU_OP;
      op.activityName = "zstd_batch_op";
      op.device = kPid;
      op.resource = 100;
      op.threadId = 100;
      op.id = i;
      logger.handleActivity(op);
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
  forEachTracePacket(outputPath, [&](const protozero::ConstBytes& pktBytes) {
    perfetto::protos::pbzero::TracePacket_Decoder pkt(
        pktBytes.data, pktBytes.size);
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
      beginTimestamp = pkt.timestamp();
    } else if (
        te.type() == perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END) {
      foundEnd = true;
      endTimestamp = pkt.timestamp();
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
