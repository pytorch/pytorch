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
#include <system_error>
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
// Highest enumerator (`RAY_TRACING`). Ids at or below it are perfetto's
// reserved groups; producer-named groups are numbered above it, so an id alone
// says which kind it is.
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
class PerfettoTraceLogger : public ActivityLogger {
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
  // Standalone ActivityLogger constructor: streams into `<traceFileName>.tmp`
  // on `handleTraceStart` and atomically renames to `traceFileName` in
  // `finalizeTrace(config, buffers, endTime)`.
  explicit PerfettoTraceLogger(
      const std::string& traceFileName,
      bool packet_compression_enabled = true,
      size_t drain_every_n_events = kDefaultDrainEveryNEvents);
  // Explicit `const char*` overload so string literals bind to the path
  // constructor rather than converting to `bool`.
  explicit PerfettoTraceLogger(
      const char* traceFileName,
      bool packet_compression_enabled = true,
      size_t drain_every_n_events = kDefaultDrainEveryNEvents);
  ~PerfettoTraceLogger() override;

  PerfettoTraceLogger(const PerfettoTraceLogger&) = delete;
  PerfettoTraceLogger& operator=(const PerfettoTraceLogger&) = delete;
  PerfettoTraceLogger(PerfettoTraceLogger&&) = delete;
  PerfettoTraceLogger& operator=(PerfettoTraceLogger&&) = delete;

  using ActivityLogger::handleTraceStart;
  void handleTraceStart(
      const std::unordered_map<std::string, std::string>& metadata,
      const std::string& deviceProperties) override;

  void handleDeviceInfo(const libkineto::DeviceInfo& info, int64_t time = 0)
      override;
  void handleResourceInfo(const libkineto::ResourceInfo& info, int64_t time = 0)
      override;
  void handleOverheadInfo(
      const ActivityLogger::OverheadInfo& info,
      int64_t time) override;
  void handleTraceSpan(const TraceSpan& span) override;
  void handleActivity(const ITraceActivity& activity) override;
  void handleGenericActivity(
      const libkineto::GenericTraceActivity& activity) override;
  void finalizeMemoryTrace(const std::string& fileName, const Config& config)
      override;
  void finalizeTrace(
      const Config& config,
      std::unique_ptr<ActivityBuffers> buffers,
      int64_t endTime) override;
  std::error_code writeError() const override {
    return writeError_;
  }

  // Open the output file and write the initial trace preamble. Must be called
  // before any
  // `handle*()` method if you want a local file written. Returns true
  // on success.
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

  // Complete the trace — flush any pending data, close the output fd,
  // and (for path-constructed loggers) atomically rename the `.tmp`
  // file into place. Must be called once per trace, after the last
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
  // Per-stage iids for `InternedGpuRenderStageSpecification`.
  // Iids 1-4 cover real hardware work (kernel, memcpy, memset, collective).
  // Iids 5 and 6 carve out the fallback "User Annotation" stage + HW queue
  // pair. `Other` sits at 7 so per-channel HW queue iids start at 8.
  static constexpr uint64_t kGpuKernelStageIid = 1;
  static constexpr uint64_t kGpuMemcpyStageIid = 2;
  static constexpr uint64_t kGpuMemsetStageIid = 3;
  static constexpr uint64_t kGpuCommunicationStageIid = 4;
  static constexpr uint64_t kGpuUserAnnotationStageIid = 5;
  static constexpr uint64_t kGpuUserAnnotationHwQueueIid = 6;
  static constexpr uint64_t kGpuOtherStageIid = 7;

  using MetadataFieldFilter = std::function<bool(std::string_view)>;
  using TrackEventExtensionWriter =
      std::function<void(::perfetto::protos::pbzero::TrackEvent*)>;

  // Extension hooks for accelerator-specific subclasses (e.g. MTIA).
  // Called by `handleActivity()` after updating `activityCount_` and emitting
  // the process descriptor. Return true if the activity was handled (the base
  // class then calls `maybeFlush()` and returns).
  virtual bool handleCustomActivity(
      const ITraceActivity& activity,
      const std::string& category);
  // Map a custom int64 launch metadata field to a hardware queue name.
  virtual std::optional<std::string> resolveCustomHwQueueName(
      std::string_view fieldName,
      int64_t value) const;
  // Drop a RawJson launch metadata field without adding it to fallback args.
  virtual bool shouldDropRawJsonMetadata(
      ActivityType activityType,
      std::string_view fieldName) const;
  // Suppress fallback-field diagnostics for known RawJson launch fields.
  virtual bool isKnownRawJsonMetadata(
      ActivityType activityType,
      std::string_view fieldName) const;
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
  // Return a non-empty logical-queue API name for custom render-stage activity
  // types handled by a subclass (empty for base activity types).
  virtual std::string_view customRenderStageLogicalApiName(
      ActivityType activityType) const;

  void handleCounterActivity(const ITraceActivity& activity);
  // Emit a structured `GpuRenderStageEvent` packet for a GPU activity
  // (CONCURRENT_KERNEL, GPU_MEMCPY, GPU_MEMSET, or an unresolved fallback
  // GPU_USER_ANNOTATION).
  // The event's sequence-local hw_queue_iid references a specification
  // with the GPU track's hw_queue_id.
  // `stageIid` selects which `InternedGpuRenderStageSpecification` the
  // event references. When `hwQueueIidOverride` is set the event lands on that
  // fixed HW queue spec instead of the channel-derived per-channel
  // queue (used for non-stream activities like user annotations).
  void emitGpuRenderStage(
      const ITraceActivity& activity,
      uint64_t stageIid,
      std::optional<uint64_t> hwQueueIidOverride = std::nullopt);
  // Draw an activity as an ordinary slice on its device resource. Draws
  // nothing when the producer registered no resource for it. Optional
  // `skipField` suppresses metadata fields already encoded via
  // `writeExtension`.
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

  struct GenericGpuHardwareTracks {
    uint64_t gpuUuid{0};
    uint64_t channelsUuid{0};
    uint64_t queueUuid{0};
    uint64_t hwQueueId{0};
  };
  struct GenericGpuLogicalTrack {
    uint64_t apiUuid{0};
    uint64_t deviceUuid{0};
    uint64_t queueUuid{0};
    uint64_t logicalQueueId{0};
    std::string apiName;
    int64_t deviceId{-1};
    int64_t resourceId{-1};
  };

  struct HwQueueKey {
    enum class Kind : uint8_t { Channel, HsaQueue, Stream };
    Kind kind{Kind::Stream};
    int64_t deviceId{0};
    uint64_t id{0};

    bool operator==(const HwQueueKey& other) const {
      return kind == other.kind && deviceId == other.deviceId && id == other.id;
    }
  };
  struct HwQueueKeyHash {
    size_t operator()(const HwQueueKey& k) const noexcept {
      size_t h = std::hash<uint8_t>{}(static_cast<uint8_t>(k.kind));
      h ^= std::hash<int64_t>{}(k.deviceId) + 0x9e3779b97f4a7c15ULL + (h << 6) +
          (h >> 2);
      h ^= std::hash<uint64_t>{}(k.id) + 0x9e3779b97f4a7c15ULL + (h << 6) +
          (h >> 2);
      return h;
    }
  };

  uint64_t getOrCreateGenericGpuTrackUuid(const std::string& identity);
  uint64_t getOrCreateGenericGpuRootUuid(int64_t deviceId);
  GenericGpuHardwareTracks getOrCreateGenericGpuHardwareTracks(
      int64_t rootDeviceId,
      int64_t queueDeviceId,
      uint64_t hwQueueIid,
      const HwQueueKey& hwQueueKey,
      std::string_view queueName);
  std::optional<GenericGpuLogicalTrack> getOrCreateGenericGpuLogicalTrack(
      int64_t deviceId,
      int64_t resourceId,
      std::string_view apiNameOverride = {});
  std::optional<GenericGpuLogicalTrack> findGenericGpuLogicalTrack(
      int64_t deviceId,
      int64_t resourceId) const;
  void emitGpuUserAnnotation(const ITraceActivity& activity);
  std::string genericGpuDisplayName(int64_t deviceId) const;
  // Look up (or allocate) the HW-queue iid for `key`. The tagged key keeps
  // CUPTI channels, ROCm `hsa_queue` handles, and stream fallbacks disjoint
  // across devices. The allocator hands out small sequential iids so the
  // `GpuRenderStageEvent.hw_queue_iid` varint stays compact regardless of how
  // wide `key.id` is.
  uint64_t getOrCreateHwQueueIid(const HwQueueKey& key);
  // The same allocator keyed on a producer-supplied queue name, for a device
  // that reports no queue id.
  uint64_t getOrCreateHwQueueIid(const std::string& queueName);
  // Emit a TYPE_SLICE_BEGIN TrackEvent (paired with emitEndEvent to form a
  // duration slice). `MetadataVisitor` reads the metadata of `activity`.
  template <typename MetadataVisitor>
  void emitBeginEvent(
      const ITraceActivity& activity,
      uint64_t trackUuid,
      const std::string& category,
      const MetadataFieldFilter& skipField = {},
      const TrackEventExtensionWriter& writeExtension = {});
  // Lower-level: emit one TrackEvent of the given `kind` for `activity` on
  // `trackUuid`. emitBeginEvent is the SliceBegin wrapper; call this
  // directly with Instant for point-like events that have no end.
  template <typename MetadataVisitor>
  void emitEvent(
      const ITraceActivity& activity,
      uint64_t trackUuid,
      const std::string& category,
      TrackEventKind kind,
      const MetadataFieldFilter& skipField = {},
      const TrackEventExtensionWriter& writeExtension = {});
  void emitEndEvent(const ITraceActivity& activity, uint64_t trackUuid) const;
  // Returns the UUID of a child track under `PyTorch Profiler`, one per unique
  // overhead-kind name ("Command Buffer Full", "Buffer Flush", etc.). CUPTI
  // overhead activities have HOST-side timestamps — they belong on a host
  // track under the main process, not on a GPU lane. The descriptor is emitted
  // lazily on first sight per sequence; subsequent calls for the same name
  // reuse the cached uuid. All per-kind source tracks share a sibling merge
  // key so they use one `Overhead` visual row.
  uint64_t getOrAllocateOverheadTrackUuid(const std::string& name);
  struct TraceContext;
  // Emit the top-level physical GPU TrackDescriptor (hardware display name,
  // `gpu_id`, EXPLICIT child ordering, and `rank` dimension on distributed
  // runs) if not yet emitted on this sequence. Returns the root track UUID.
  uint64_t emitPhysicalGpuRootDescriptor(TraceContext& ctx, int64_t gpuId);
  // Emit TrackDescriptors for `deviceId` and every enclosing parent device up
  // to the root device, outermost first. When `emitUnregisteredRoot` is true
  // (or the enclosing root was declared in `deviceProperties`), an enclosing
  // parent not yet registered via `handleDeviceInfo` is emitted as the GPU
  // root so `emitDeviceChainDescriptors` and `rootDeviceId` stay aligned.
  // Returns the leaf device's trackUuid, or 0 when `deviceId` was never
  // registered.
  uint64_t emitDeviceChainDescriptors(
      TraceContext& ctx,
      int64_t deviceId,
      bool emitUnregisteredRoot = false);
  // The track for one resource of one device, with every enclosing device
  // above it up to the root device. Returns 0 when the producer registered
  // no resource for it.
  uint64_t getOrAllocateResourceTrackUuid(int64_t deviceId, int64_t resourceId);
  // The device at the root of the `parentId` chain above `deviceId`. A parent
  // that was never registered, or a cycle, stops the walk there.
  int64_t rootDeviceId(int64_t deviceId) const;
  // Volume-driven buffer drain, called once per handleActivity call. Drains to
  // the output file every drainEveryNEvents_ emits (see drainToFile).
  void maybeFlush();
  // Serialize and flush `writer_->batch` to `outputFd_`.
  void drainToFile();
  // Drain buffered packets and close `outputFd_` without renaming `.tmp`.
  void flushAndCloseOutput();
  // Latched true on the first `finalizeTrace()` call. Lets the
  // destructor short-circuit a redundant second call.
  bool finalized_{false};

  // Captured at construction from the ctor parameter. Drives the zstd
  // compression decision in `drainToFile` — immutable for the life
  // of the instance so the produced `.pftrace`'s compression shape is fixed
  // regardless of any later runtime state change.
  const bool packet_compression_enabled_;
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

  // Per-device counter registry. Counter names within a device are assigned
  // monotonically increasing `counter_id`s as they are first encountered.
  // Because names are discovered incrementally, the descriptor grows over the
  // run; `iid` holds the current descriptor id and is re-minted (from
  // `nextGpuCounterDescriptorIid_`) whenever a new name extends the spec list,
  // since a descriptor iid cannot be redefined once presented to the reader
  // (see `handleCounterActivity`).
  struct DeviceCounterRegistry {
    uint64_t iid{0};
    std::unordered_map<std::string, uint32_t> ids;
    uint32_t nextCounterId{1};
    // Counter groups keyed by the name the producer used in `counter_groups`,
    // collecting each group's counters as they are first allocated. Starts
    // holding perfetto's reserved groups under the names producers refer to
    // them by, so a reserved name resolves to its reserved id through the same
    // lookup as any other group and needs no special case. A reserved group
    // nothing joins stays empty and emits nothing. Any other name is the
    // producer's own and takes the next id above the reserved range.
    //
    // `groupId` decides how the group is emitted:
    //   <= kMaxReservedCounterGroupId -- each member counter carries the id on
    //     its `GpuCounterSpec.groups`, the field trace_processor turns into the
    //     `gpu_counter_group` table that consumers query.
    //   >  kMaxReservedCounterGroupId -- one GpuCounterGroupSpec, which the UI
    //     renders as its own node under this name.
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

  std::string processName_;
  // Resolved once in `handleTraceStart`; default (non-distributed) until then.
  DistributedIdentity distributedIdentity_{};
  // A `DeviceInfo` whose id, or a `ResourceInfo` whose device id, is this
  // process describes the host; anything else describes a device. The two are
  // kept apart because only a device can sit inside another device, and only a
  // host thread takes its uuid from the SDK.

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
  // row. `hwQueueIid` caches the hardware-queue iid when a subdevice resource
  // is used as a render-stage queue lane.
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
    // The device this one is part of, when a `deviceProperties` entry named a
    // `parentId`. A device that names no parent is whole hardware and sits at
    // the root; one that names a parent is a piece of that hardware.
    std::optional<int64_t> parentDeviceId;
    std::unordered_map<int64_t, ResourceEntry> resources;
  };
  std::unordered_map<int64_t, DeviceEntry> devices_;

  // Producer-authored generic GPU hierarchy. UUID allocation is stable for
  // this logger's lifetime; descriptor packets are emitted per packet sequence
  // via KinetoIncrementalState.
  std::string logicalQueueApiName_;
  std::unordered_map<int64_t, std::string> gpuDisplayNames_;
  std::unordered_map<std::string, uint64_t> genericGpuUuidByIdentity_;
  std::unordered_map<uint64_t, std::string> genericGpuIdentityByUuid_;
  std::unordered_map<int64_t, uint64_t> genericGpuRootUuidByDevice_;
  std::unordered_map<int64_t, uint64_t> genericGpuChannelsUuidByDevice_;
  std::unordered_map<std::string, uint64_t> genericGpuApiUuidByName_;
  std::unordered_map<std::string, uint64_t> genericGpuLogicalDeviceUuidByKey_;
  std::unordered_map<std::string, uint64_t> genericGpuLogicalQueueUuidByKey_;
  std::unordered_map<std::string, uint64_t> genericGpuLogicalQueueIdByKey_;
  // Fast-path caches for the hot render-stage / annotation paths (avoids
  // per-event string allocations when tracks are already created). Logical
  // tracks are keyed by API name as well as (deviceId, resourceId) so mixed
  // captures never cross-wire events from different APIs.
  std::unordered_map<
      int64_t,
      std::unordered_map<uint64_t, GenericGpuHardwareTracks>>
      genericGpuHardwareTracksByQueue_;
  std::unordered_map<
      std::string,
      std::unordered_map<
          int64_t,
          std::unordered_map<int64_t, GenericGpuLogicalTrack>>>
      genericGpuLogicalTrackByStream_;
  std::unordered_set<uint64_t> usedGenericGpuLogicalQueueIds_;
  uint64_t nextOverflowGenericGpuLogicalQueueId_{1};

  size_t activityCount_{0};
  std::set<std::string> jsonFallbackFields_;
  // Counts logical emits enqueued — incremented per begin / counter /
  // render-stage call regardless of how many sessions actually
  // serialized the packet. Drives the periodic chunk flush in
  // maybeFlush and the trailing flush log.
  size_t enqueuedCount_{0};
  // The part of enqueuedCount_ already drained to the output file.
  size_t drainedCount_{0};

  struct WriterState;
  template <typename Fn>
  void trace(const Fn& fn) const;

  // Target final filename when constructed as a standalone ActivityLogger
  // via `PerfettoTraceLogger(traceFileName, ...)`. Empty when driven via
  // explicit `initializeOutputStream` / `finalizeOutputFile`.
  std::string traceFileName_;
  std::string outputFileName_;
  std::string openedOutputFileName_;
  int outputFd_{-1};
  // Set once any drain write to `outputFd_` fails; further drains are
  // skipped so a partial write can't produce a silently truncated trace.
  bool outputWriteFailed_{false};
  // First open/write/rename failure encountered while writing the trace.
  // Exposed via `writeError()` so `ActivityTrace::save` can throw.
  std::error_code writeError_;
  std::unique_ptr<WriterState> writer_;

  // Process-stable kernel iid allocator for `InternedComputeKernel` /
  // `GpuRenderStageEvent.kernel_iid`. Index-based (1, 2, 3, ...) so
  // the iids stay small and varint-cheap. Records deduplicate the demangled
  // name and process information. A name alone does not uniquely identify
  // a kernel. Keep attributes that can vary between same-named kernels on
  // each launch until producers supply a unique kernel identity. Every
  // sequence on this instance sees the same iids and
  // re-emits records per its `KinetoIncrementalState.emittedKernelIids`.
  std::unordered_map<std::string, uint64_t> kernelIidByName_;
  uint64_t nextKernelIid_{1};

  // Process-stable HW-queue iid allocator for
  // `InternedGpuRenderStageSpecification`. Maps an opaque uint64
  // channel key (CUPTI `channelID` for CUDA when available, falling
  // back to stream id; producers whose stream ids aren't globally
  // unique across devices may compose `(deviceId, streamId)` instead)
  // to a small sequential iid starting past the fixed-lane stage
  // descriptors. Sequential allocation (vs `channelKey + offset`)
  // keeps the iid varint-cheap even when the underlying channel key is
  // wide — matters most for composed keys but also wins for CUPTI
  // `channelID` values that don't start near zero. The initial value
  // (`8`) skips past the kernel / memcpy / memset / collective /
  // user-annotation / other stage iids (1-5, 7) and the user-annotation
  // HW queue iid (6).
  std::unordered_map<HwQueueKey, uint64_t, HwQueueKeyHash> hwQueueIidByChannel_;
  // The same allocation for a producer that supplies a queue name instead of a
  // queue id, such as custom accelerators. It shares `nextHwQueueIid_`, so a
  // named queue and a channel queue never take the same iid.
  std::unordered_map<std::string, uint64_t> hwQueueIidByName_;
  uint64_t nextHwQueueIid_{kGpuOtherStageIid + 1};

  // Remaps ROCm global hardware-queue handles (raw `hsa_queue` values) to
  // a small per-device ordinal for display, so a lane renders as
  // "Queue #1" instead of a giant handle. The lane is still keyed on the
  // raw handle via `hwQueueIidByChannel_`; this only affects the name.
  std::unordered_map<int64_t, std::unordered_map<uint64_t, uint64_t>>
      hsaQueueDisplayIndex_;
  // Look up (or allocate) the per-device display ordinal for an
  // `hsa_queue` handle. See `hsaQueueDisplayIndex_`.
  uint64_t getOrCreateHsaQueueDisplayIndex(int64_t deviceId, uint64_t hsaQueue);

  // Flow-id misuse detection for the inline (non-host-API) emit path.
  // Legacy `flow_ids` semantics in Perfetto's `flow_tracker` chain
  // rather than fan out: a second source or second terminator on the
  // same id inserts a single chained `flow_table` row instead of N
  // fan-out rows. Host-API launches sidestep this via
  // `gpu_correlation.render_stage_submission_event_ids`; everything
  // else is 1:1 by contract. Track first-seen sources / terminators
  // here and warn on the second occurrence so a misbehaving producer
  // is at least visible. Not cleared anywhere: the class-level lifecycle
  // contract above is one logger per trace session (construct →
  // initializeOutputStream → handle*() → finalizeTrace), and copy/move
  // are deleted, so flow ids from a prior session can't leak in.
  std::unordered_set<int64_t> seenSourceFlowIds_;
  std::unordered_set<int64_t> seenTerminatingFlowIds_;

  struct HostTrackUuids {
    uint64_t calls{0};
    uint64_t annotations{0};
  };
  std::unordered_map<uint64_t, HostTrackUuids> hostTrackUuidsByThread_;

  // Per-instance cache of host-side child-track uuids, one per
  // unique CUPTI overhead-kind name ("Command Buffer Full", "Buffer
  // Flush", "Driver Compiler", etc.). Allocated lazily by
  // `getOrAllocateOverheadTrackUuid`; the descriptor itself is
  // emitted on first sight per sequence so mid-trace consumers see
  // it. Parented to `profilerTrackUuid_`; sibling merging folds the sources
  // into one `Overhead` row.
  std::unordered_map<std::string, uint64_t> overheadTrackUuidByName_;

  // Resolved GPU API for this session, used to tag the one-shot
  // `InternedGraphicsContext::api` field and the per-host-event
  // `gpu_api` extension. Stored as the integer value of the
  // `InternedGraphicsContext::Api` / `GpuApi` enum (both enums share
  // the same numeric values per the upstream proto comment): `0`
  // (UNDEFINED, fallback), `4` (CUDA), `5` (HIP).
  //
  // Detection runs in `handleTraceStart` against the GPU device name
  // surfaced by `DeviceProperties.cpp::createDevicePropertiesJson`:
  // "NVIDIA*" → CUDA, "AMD*" → HIP, anything else → UNDEFINED.
  // Defaulting to CUDA on an AMD capture would mis-tag both
  // surfaces consistently, so we resolve the API once up front.
  //
  // TODO: name-substring matching is a stopgap — replace once
  // kineto surfaces an explicit GPU-vendor signal that doesn't
  // depend on string formatting.
  //
  std::atomic<int> graphicsContextApi_{0};
};

} // namespace KINETO_NAMESPACE
