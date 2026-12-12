/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "output_base.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace perfetto::protos::pbzero {
class TrackEvent;
} // namespace perfetto::protos::pbzero

// @lint-ignore CLANGTIDY facebook-modularize-issue-check
namespace KINETO_NAMESPACE {

// The reserved `GpuCounterDescriptor.GpuCounterGroup` ids a producer can name.
// Values match `perfetto::protos::pbzero::GpuCounterDescriptor` (verified via
// static_assert in output_perfetto.cpp so this header stays pbzero-free).
inline constexpr uint32_t kCounterGroupSystem = 1;
inline constexpr uint32_t kCounterGroupMemory = 5;
inline constexpr uint32_t kCounterGroupCompute = 6;
inline constexpr uint32_t kMaxReservedCounterGroupId = 7;

// Identity of a process within a distributed (multi-rank) run, resolved from
// the trace's `distributedInfo` metadata. Gates the per-rank render-stage
// event-id tag and the process `rank` track dimension. All fields default to a
// non-distributed trace, which leaves `encodeRankEventId` a no-op.
struct DistributedIdentity {
  bool isDistributed = false;
  // Global rank of this process; emitted as the `rank` track dimension.
  int64_t rank = 0;
  // Per-rank tag OR-ed into the low bits of render-stage event ids to keep
  // co-located ranks distinct in a merged trace.
  uint64_t localRank = 0;
  // Bit-width the tag occupies; the correlation id is shifted left by this much
  // so the tag fits in the freed low bits. 0 (the default, and a single-rank
  // host) makes the encoding a no-op.
  uint32_t rankBits = 0;
};

// PerfettoTraceLogger serializes Kineto trace data into a local `.pftrace`
// file via chunked `protozero::HeapBuffered<Trace>` batches.
//
// Per-instance lifecycle:
//   1. Construct (does not open a file).
//   2. Call `initializeOutputStream(filename)` to open `filename` and write
//      the trace preamble. Without this step, no events are captured.
//   3. Call the `handle*()` methods to emit events.
//   4. Call `finalizeTrace()` once after the last `handle*()` call
//      to flush remaining buffered packets and close `filename`.
//
// Thread safety: NOT internally synchronized per instance; the kineto
// profiler serialises calls per logger instance.
class PerfettoTraceLogger {
 public:
  // `packet_compression_enabled` controls whether flushed batches are wrapped
  // in `zstd_compressed_packets`.
  // Exposed as a ctor parameter (rather than read from a global) so tests
  // can pin the value per instance. Defaults to true; downstream consumers
  // that want a runtime toggle (e.g. via a feature flag) can pass an
  // explicit value.
  // `drain_every_n_events` controls how often buffered packets are flushed to
  // the output file (see maybeFlush / drainToFile).
  static constexpr size_t kDefaultDrainEveryNEvents = 2048;
  explicit PerfettoTraceLogger(
      bool packet_compression_enabled = true,
      size_t drain_every_n_events = kDefaultDrainEveryNEvents);
  virtual ~PerfettoTraceLogger();

  PerfettoTraceLogger(const PerfettoTraceLogger&) = delete;
  PerfettoTraceLogger& operator=(const PerfettoTraceLogger&) = delete;
  PerfettoTraceLogger(PerfettoTraceLogger&&) = delete;
  PerfettoTraceLogger& operator=(PerfettoTraceLogger&&) = delete;

  void handleTraceStart(
      const std::unordered_map<std::string, std::string>& metadata,
      const std::string& deviceProperties);

  void handleDeviceInfo(const libkineto::DeviceInfo& info);
  void handleResourceInfo(const libkineto::ResourceInfo& info);
  void handleOverheadInfo(
      const ActivityLogger::OverheadInfo& info,
      int64_t time);
  void handleTraceSpan(const TraceSpan& span);
  void handleActivity(const ITraceActivity& activity);

  // Open the output file and write the initial trace preamble. Must be called
  // before any `handle*()` method if you want a local file written. Returns
  // true on success.
  bool initializeOutputStream(const std::string& filename);

  // Resolve the final output filename from the Chrome JSON trace
  // filename: replaces a trailing `.json` with `.pftrace`, preserving
  // any suffix that follows. Sets the value returned by
  // `getOutputFileName()`; does not touch the open file (rename the
  // temp file to the final name externally).
  void setOutputFileName(const std::string& jsonFileName);

  // Get the output filename. Returns whatever was last set via
  // `initializeOutputStream` or `setOutputFileName`.
  std::string getOutputFileName() const {
    return outputFileName_;
  }

  // Complete the trace — flush any pending data and finalize the
  // output. Must be called once per trace, after the last
  // `handle*()` call.
  void finalizeTrace();

  // Finalize the output file: close the streaming session, then
  // rename the temp file to the final path derived from
  // `jsonTraceFileName`. Returns the final .pftrace filename on
  // success, or empty string on failure / when disabled.
  std::string finalizeOutputFile(const std::string& jsonTraceFileName);

  // Returns true when this build includes ZSTD packet compression support.
  static bool isPacketCompressionSupported();

 protected:
  using MetadataFieldFilter = std::function<bool(std::string_view)>;
  using TrackEventExtensionWriter =
      std::function<void(::perfetto::protos::pbzero::TrackEvent*)>;

  // Extension hook for accelerator-specific subclasses.
  // Called by `handleActivity()` after updating `activityCount_` and emitting
  // the process descriptor. Return true if the activity was handled (the base
  // class then calls `maybeFlush()` and returns).
  virtual bool handleCustomActivity(
      const ITraceActivity& activity,
      const std::string& category);
  // Extract counter group names attached to a counter activity.
  virtual std::vector<std::string> extractCounterGroupNames(
      const ITraceActivity& activity) const;
  // Return true when `deviceProperties` entries for `vendor` carry host-global
  // physical device ids (so single-visible devices still get `#N` suffixes).
  virtual bool deviceVendorReportsGlobalDeviceId(std::string_view vendor) const;
  // Resolve a custom process-scoped logical-queue API label from `vendor` when
  // the device is neither CUDA nor HIP.
  virtual std::string resolveCustomLogicalQueueApiName(
      std::string_view vendor) const;

  void handleCounterActivity(const ITraceActivity& activity);
  // Draw an activity as an ordinary slice on its device resource. Draws
  // nothing when the producer registered no resource for it.
  void emitResourceSlice(
      const ITraceActivity& activity,
      const std::string& category,
      const MetadataFieldFilter& skipField = {},
      const TrackEventExtensionWriter& writeExtension = {});

 private:
  enum class TrackEventKind {
    SliceBegin,
    Instant,
  };

  // OR this process's per-rank tag into a render-stage event id so co-located
  // ranks stay distinct in a merged trace. A no-op for a non-distributed trace,
  // a single-rank host (rankBits == 0) and correlation id 0 (no correlation).
  uint64_t encodeRankEventId(uint64_t correlationId) const;
  void emitProcessDescriptor(uint64_t timestamp);
  // Resolve and emit the SDK thread descriptor used as the parent for host
  // slices. resourceId is the fallback when the producer provides no threadId.
  uint64_t getOrCreateThreadTrackUuid(
      int64_t deviceId,
      int64_t resourceId,
      int32_t threadId,
      uint64_t timestamp);
  uint64_t getOrCreateHostTrackUuid(
      uint64_t threadTrackUuid,
      uint64_t timestamp,
      bool isAnnotation);
  template <typename MetadataVisitor>
  void emitBeginEvent(
      const ITraceActivity& activity,
      uint64_t trackUuid,
      const std::string& category,
      const MetadataFieldFilter& skipField = {},
      const TrackEventExtensionWriter& writeExtension = {});
  template <typename MetadataVisitor>
  void emitEvent(
      const ITraceActivity& activity,
      uint64_t trackUuid,
      const std::string& category,
      TrackEventKind kind,
      const MetadataFieldFilter& skipField = {},
      const TrackEventExtensionWriter& writeExtension = {});
  void emitEndEvent(const ITraceActivity& activity, uint64_t trackUuid) const;
  uint64_t getOrCreateGenericGpuTrackUuid(const std::string& identity);
  uint64_t getOrCreateGenericGpuRootUuid(int64_t deviceId);
  std::string genericGpuDisplayName(int64_t deviceId) const;
  uint64_t getOrAllocateOverheadTrackUuid(const std::string& name);
  struct TraceContext;
  uint64_t emitPhysicalGpuRootDescriptor(TraceContext& ctx, int64_t gpuId);
  uint64_t emitDeviceChainDescriptors(
      TraceContext& ctx,
      int64_t deviceId,
      bool emitUnregisteredRoot = false);
  uint64_t getOrAllocateResourceTrackUuid(int64_t deviceId, int64_t resourceId);
  int64_t rootDeviceId(int64_t deviceId) const;
  // Volume-driven buffer drain, called once per handleActivity call. Drains to
  // the output file every drainEveryNEvents_ emits (see drainToFile).
  void maybeFlush();
  // Serialize and flush `writer_->batch` to `outputFd_`.
  void drainToFile();
  // Latched true on the first `finalizeTrace()` call. Lets the
  // destructor short-circuit a redundant second call.
  bool finalized_{false};

  // Captured at construction from the ctor parameter. Drives the zstd
  // compression decision in `drainToFile` — immutable for the life
  // of the instance so the produced `.pftrace`'s compression shape is fixed
  // regardless of any later runtime state change.
  [[maybe_unused]] const bool packet_compression_enabled_;
  // Drain the batch to the output file every this many logical emits (see
  // ctor / maybeFlush).
  const size_t drainEveryNEvents_;

  // Per-instance UUID allocator + caches; per-sequence interning state lives
  // in `KinetoIncrementalState` on `WriterState`.
  // Each emitted `.pftrace` file is self-contained (raw byte concatenation of
  // trace files from multiple processes/ranks is not supported; multi-rank
  // traces are loaded as separate files or archive entries, where Trace
  // Processor isolates track UUIDs per trace). Track UUIDs therefore only need
  // to be unique within an individual trace, not globally across processes.
  uint64_t processUuid_{0};
  uint64_t profilerTrackUuid_{0};
  uint64_t nextUuid_{1};

  struct DeviceCounterRegistry {
    uint64_t iid{0};
    std::unordered_map<std::string, uint32_t> ids;
    uint32_t nextCounterId{1};
    struct CounterGroup {
      uint32_t groupId{0};
      std::vector<uint32_t> counterIds;
    };
    std::map<std::string, CounterGroup> counterGroups{
        {"compute", {kCounterGroupCompute, {}}},
        {"system", {kCounterGroupSystem, {}}},
        {"memory", {kCounterGroupMemory, {}}}};
    uint32_t nextGroupId{kMaxReservedCounterGroupId + 1};
  };
  std::unordered_map<int64_t, DeviceCounterRegistry> deviceCounters_;
  uint64_t nextGpuCounterDescriptorIid_{1};

  // Resolved once in `handleTraceStart`; default (non-distributed) until then.
  DistributedIdentity distributedIdentity_{};

  // One per host thread the producers named, keyed by the resource id of its
  // `ResourceInfo`.
  struct HostThread {
    std::string name;
    int64_t sortIndex{0};
  };
  std::string hostProcessName_;
  std::unordered_map<int64_t, HostThread> hostThreads_;

  // One resource of one device: `trackUuid` comes from `nextUuid_` and stays 0
  // until the first activity lands here, so a resource nothing draws on adds no
  // row.
  struct ResourceEntry {
    std::string name;
    int64_t sortIndex{0};
    uint64_t trackUuid{0};
    uint64_t hwQueueIid{0};
  };
  // The resources of one device, under a track that carries the device name.
  // Keyed by resource id, which is unique only inside its device.
  struct DeviceEntry {
    std::string name;
    uint64_t trackUuid{0};
    std::optional<int64_t> parentDeviceId;
    std::unordered_map<int64_t, ResourceEntry> resources;
  };
  std::unordered_map<int64_t, DeviceEntry> devices_;

  std::string logicalQueueApiName_;
  std::unordered_map<int64_t, std::string> gpuDisplayNames_;
  std::unordered_map<std::string, uint64_t> genericGpuUuidByIdentity_;
  std::unordered_map<uint64_t, std::string> genericGpuIdentityByUuid_;
  std::unordered_map<int64_t, uint64_t> genericGpuRootUuidByDevice_;

  size_t activityCount_{0};
  std::set<std::string> jsonFallbackFields_;
  // Counts logical emits enqueued — incremented per emit call. Drives the
  // periodic chunk flush in maybeFlush.
  size_t enqueuedCount_{0};
  // The part of enqueuedCount_ already drained to the output file.
  size_t drainedCount_{0};

  struct WriterState;
  template <typename Fn>
  void trace(const Fn& fn) const;

  std::string outputFileName_;
  std::string openedOutputFileName_;
  int outputFd_{-1};
  // Set once any drain write to `outputFd_` fails; further drains are
  // skipped so a partial write can't produce a silently truncated trace.
  bool outputWriteFailed_{false};
  std::unique_ptr<WriterState> writer_;

  std::unordered_set<int64_t> seenSourceFlowIds_;
  std::unordered_set<int64_t> seenTerminatingFlowIds_;

  struct HostTrackUuids {
    uint64_t calls{0};
    uint64_t annotations{0};
  };
  std::unordered_map<uint64_t, HostTrackUuids> hostTrackUuidsByThread_;
  std::unordered_map<std::string, uint64_t> overheadTrackUuidByName_;

  std::atomic<int> graphicsContextApi_{0};
};

} // namespace KINETO_NAMESPACE
