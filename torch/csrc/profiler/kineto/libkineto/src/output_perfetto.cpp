/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// PerfettoTraceLogger: writes `.pftrace` files in Perfetto's native
// protobuf trace format via protozero.
//
// Pipeline:
//   handle*() calls
//       → `WriterState` (`protozero::HeapBuffered<Trace>` batch per instance)
//       → `drainToFile()` (raw or zstd-framed `TracePacket` batches)
//
// Activity dispatch (see `handleActivity`):
//   - CPU_OP / framework runtime calls / etc. → TrackEvent slice on the
//     CPU thread track, with the typed `KinetoActivity` extension carrying
//     correlation / external_id / flow metadata
//   - Host-API runtime / driver activities (CUDA_RUNTIME, CUDA_DRIVER,
//     XPU_RUNTIME, XPU_DRIVER, PRIVATEUSE1_RUNTIME, PRIVATEUSE1_DRIVER,
//     MTIA_RUNTIME) → as above, plus the `GpuTrackEvent.gpu_api`
//     extension unconditionally and `GpuTrackEvent.gpu_correlation` when
//     a non-zero correlation key (`correlationId` or `flow.id`) is
//     present, so the consumer can reconstruct the host↔device flow
//   - CONCURRENT_KERNEL / GPU_MEMCPY / GPU_MEMSET → structured
//     `gpu_render_stage_event` packets keyed by per-channel HW-queue iids
//     (see "Structured GPU render-stage emission" below)
//   - HARDWARE_COUNTERS → `gpu_counter_event` packets referencing an
//     `InternedGpuCounterDescriptor` keyed by device id, so the UI
//     lands the counter under the matching GPU surface
//   - OVERHEAD → standard slice path on a per-name child track parented
//     under the process (CUPTI overhead measurements are CPU-side
//     bookkeeping, so they belong on a host row, not a GPU lane)
//   - GPU_USER_ANNOTATION → TrackEvent range on its process-scoped logical
//     queue (with the synthetic "User Annotation" lane as unresolved fallback)
//
// Per-sequence state (interning tables, the once-per-sequence
// SEQ_INCREMENTAL_STATE_CLEARED / process-descriptor /
// trace_packet_defaults emission gates) lives on `WriterState`'s
// `KinetoIncrementalState`.

#include "output_perfetto.h"

#ifdef KINETO_PERFETTO_AMALGAMATED
// Amalgamated Perfetto SDK + pre-generated Kineto TrackEvent extension headers.
#include <perfetto.h>
#include "kineto_track_event.descriptor.h"
#include "kineto_track_event.pbzero.h"
#else
// FileDescriptorSet for the kineto TrackEvent extension. Embedded in
// the trace as an `extension_descriptor` packet so consumers can
// reflectively parse our extension fields.
#include "protos/kineto_track_event.descriptor.h"

#include <perfetto/protozero/scattered_heap_buffer.h>

// pbzero bindings for the perfetto trace protos we emit.
#include <protos/perfetto/common/builtin_clock.pbzero.h>
#include <protos/perfetto/common/gpu_counter_descriptor.pbzero.h>
#include <protos/perfetto/common/system_info.pbzero.h>
#include <protos/perfetto/common/trace_attributes.pbzero.h>
#include <protos/perfetto/trace/clock_snapshot.pbzero.h>
#include <protos/perfetto/trace/extension_descriptor.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_counter_event.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_interned_data.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_render_stage_event.pbzero.h>
#include <protos/perfetto/trace/gpu/gpu_track_event.pbzero.h>
#include <protos/perfetto/trace/interned_data/interned_data.pbzero.h>
#include <protos/perfetto/trace/profiling/profile_common.pbzero.h>
#include <protos/perfetto/trace/system_info/gpu_info.pbzero.h>
#include <protos/perfetto/trace/trace.pbzero.h>
#include <protos/perfetto/trace/trace_packet.pbzero.h>
#include <protos/perfetto/trace/trace_packet_defaults.pbzero.h>
#include <protos/perfetto/trace/trace_uuid.pbzero.h>
#include <protos/perfetto/trace/track_event/debug_annotation.pbzero.h>
#include <protos/perfetto/trace/track_event/process_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/thread_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/track_descriptor.pbzero.h>
#include <protos/perfetto/trace/track_event/track_dimension.pbzero.h>
#include <protos/perfetto/trace/track_event/track_event.pbzero.h>

// Must come after the upstream pbzero headers: the generated
// `KinetoTrackEvent` extends `perfetto::protos::pbzero::TrackEvent`
// (see https://perfetto.dev/docs/instrumentation/extensions), which
// `track_event.pbzero.h` defines.
#include "protos/kineto_track_event.pbzero.h"
#endif

#include "ActivityBuffers.h"
#include "Config.h"
#include "EnvMetadata.h"
#include "MetadataFieldCatalog.h"
#include "ThreadUtil.h"
#include "TypedMetadataJson.h"

#include <fcntl.h>
#if defined(_WIN32)
#ifndef NOGDI
#define NOGDI
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif
#include <unistd.h>
#endif

// Must come after <windows.h> (via wingdi.h) and <perfetto.h> — both can
// define LOG/ERROR macros that Kineto's Logger.h #undefs before defining its
// own logging macros.
#include "Logger.h"

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#if __has_include(<zstd.h>) && !defined(KINETO_DISABLE_ZSTD)
#define KINETO_HAS_PERFETTO_ZSTD 1
#include <zstd.h>
#else
#define KINETO_HAS_PERFETTO_ZSTD 0
#endif

#include <cerrno>
#include <climits>
#include <cstring>
#include <ctime>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace KINETO_NAMESPACE {

namespace {
// Per-(instance, sequence) incremental state stored on `WriterState`.
// Base iid for dynamically-interned compute-arg names — the fallback
// bucket for metadata keys that have no stable `ComputeArgIid`
// assignment (see `KernelLaunchInfo::remaining`). Unlike debug-annotation
// names (which have their own `InternedData` namespace and so start at 1),
// compute-arg names SHARE one iid namespace with the static
// `kGpuComputeArgNames` table, so dynamic iids must start above the stable
// range. 64 clears the current stable count (17) with ample headroom for
// the enum to grow, while staying < 128 so each dynamic `name_iid` still
// encodes as a single varint byte (the common case is a handful of
// fallback names).
constexpr uint64_t kFirstDynamicComputeArgNameIid = 64;

// @lint-ignore CLANGTIDY facebook-hte-ShadowingClass
struct KinetoIncrementalState {
  // True until the first TrackEvent on this sequence has been
  // emitted with SEQ_INCREMENTAL_STATE_CLEARED + trace_packet_defaults.
  bool firstPacket = true;
  // True after the process descriptor (and the typed-extension
  // FileDescriptorSet packet) have been emitted on this sequence.
  bool processDescriptorEmitted = false;
  // True after trace_packet_defaults have been written; subsequent
  // packets can omit timestamp_clock_id and the default track_uuid.
  bool defaultsEmitted = false;
  uint64_t defaultTrackUuid = 0;

  // String interning. The iid namespace is per-sequence; counters
  // start at 1 because Perfetto reserves 0 as "unset".
  std::unordered_map<std::string, uint64_t> internedEventNames;
  std::unordered_map<std::string, uint64_t> internedCategories;
  std::unordered_map<std::string, uint64_t> internedDebugAnnotationNames;
  std::unordered_map<std::string, uint64_t> internedDebugAnnotationStringValues;
  uint64_t nextEventNameIid = 1;
  uint64_t nextCategoryIid = 1;
  uint64_t nextDebugAnnotationNameIid = 1;
  uint64_t nextDebugAnnotationStringValueIid = 1;

  // Per-sequence tracking for `GpuRenderStageEvent` interned descriptors.
  // `InternedGraphicsContext`, `InternedGpuRenderStageSpecification` (the
  // stage iids and per-channel HW-queue iids), and `InternedComputeArgName`
  // entries get re-emitted from scratch on every incremental-state clear;
  // these maps gate that re-emission so we don't repeat already-emitted
  // descriptors mid-sequence. `gpuStaticInternedEmitted` tracks the
  // one-shot set emitted by `emitGpuStaticInternedData`: the single
  // `InternedGraphicsContext` for the host process, the fixed stage specs
  // (Kernel / MemoryTransfer / MemorySet / UserAnnotation) and the User
  // Annotation HW queue spec, plus every entry in `kGpuComputeArgNames`.
  // `gpuHwQueueInterned` tracks per-channel HW-queue specs registered
  // lazily on first kernel launch on that channel.
  bool gpuStaticInternedEmitted = false;
  std::unordered_set<uint64_t> gpuHwQueueInterned;

  // Dynamically-interned `InternedComputeArgName` entries for metadata
  // keys with no stable `ComputeArgIid` (e.g. peer-to-peer memcpy's
  // `fromDevice` / `toContext`, or any future CUPTI field kineto adds to
  // typed metadata). Mirrors the `internedDebugAnnotationNames` fallback on
  // the TrackEvent path: curated fields keep their stable
  // `kGpuComputeArgNames` iids, and everything left over flows here so
  // nothing is silently dropped. iids start at
  // `kFirstDynamicComputeArgNameIid` to stay clear of the stable enum
  // range; re-emitted from scratch on each incremental-state clear, same
  // as the other interned descriptors.
  std::unordered_map<std::string, uint64_t> internedComputeArgNames;
  uint64_t nextComputeArgNameIid = kFirstDynamicComputeArgNameIid;

  // Per-sequence tracking of `InternedComputeKernel` iids that have
  // already been emitted in this sequence. Same rationale as
  // `gpuHwQueueInterned`: the iid itself is process-stable (assigned
  // via `kernelIidByName_` on the PerfettoTraceLogger), but the
  // `InternedComputeKernel` record must be re-emitted on every
  // `SeqIncrementalStateCleared` so `GpuRenderStageEvent.kernel_iid`
  // references stay resolvable mid-sequence.
  std::unordered_set<uint64_t> emittedKernelIids;

  // Per-sequence tracking of which track descriptor UUIDs have been
  // emitted on this sequence. The process-wide caches on
  // `PerfettoTraceLogger` only allocate the UUID; the actual
  // `TrackDescriptor` packet is gated by this set so a session that
  // attaches mid-trace still gets every descriptor it references.
  std::unordered_set<uint64_t> emittedTrackDescriptors;
  // Subset of `emittedTrackDescriptors` already emitted with a non-zero
  // `parent_uuid`. Used so a subdevice first emitted without an unregistered
  // parent can be cleanly reparented if a later render stage emits that root.
  std::unordered_set<uint64_t> emittedTrackHasParent;

  // Per-sequence set of `InternedGpuCounterDescriptor` iids already
  // emitted on this sequence. An iid's descriptor is emitted on the first
  // `gpu_counter_event` packet that references it, then re-emitted after an
  // incremental-state clear (the set resets with the state) or when a new
  // counter name mints a fresh iid carrying the grown spec superset.
  std::unordered_set<uint64_t> emittedGpuCounterDescriptors;
};
} // namespace

struct PerfettoTraceLogger::WriterState {
  protozero::HeapBuffered<perfetto::protos::pbzero::Trace> batch;
  size_t bufferedPackets{0};
  uint32_t sequenceId{0};
  uint32_t machineId{0};
  uint64_t realtimeSampleNs{0};
  bool firstProducerPacket{true};
  bool traceUuidEmitted{false};
  KinetoIncrementalState state;

  perfetto::protos::pbzero::TracePacket* newProducerPacket() {
    auto* packet = batch->add_packet();
    packet->set_trusted_packet_sequence_id(sequenceId);
    if (machineId != 0) {
      packet->set_machine_id(machineId);
    }
    if (firstProducerPacket) {
      packet->set_first_packet_on_sequence(true);
      firstProducerPacket = false;
    }
    ++bufferedPackets;
    return packet;
  }
};

struct PerfettoTraceLogger::TraceContext {
  WriterState* writer;
  [[nodiscard]] KinetoIncrementalState* GetIncrementalState() const {
    return &writer->state;
  }
  [[nodiscard]] perfetto::protos::pbzero::TracePacket* NewTracePacket() const {
    return writer->newProducerPacket();
  }
};

template <typename Fn>
void PerfettoTraceLogger::trace(const Fn& fn) const {
  if (writer_ != nullptr && outputFd_ >= 0 && !outputWriteFailed_) {
    fn(TraceContext{writer_.get()});
  }
}

static_assert(
    kCounterGroupSystem ==
    perfetto::protos::pbzero::GpuCounterDescriptor::SYSTEM);
static_assert(
    kCounterGroupMemory ==
    perfetto::protos::pbzero::GpuCounterDescriptor::MEMORY);
static_assert(
    kCounterGroupCompute ==
    perfetto::protos::pbzero::GpuCounterDescriptor::COMPUTE);
static_assert(
    kMaxReservedCounterGroupId ==
    perfetto::protos::pbzero::GpuCounterDescriptor::RAY_TRACING);

namespace {

constexpr uint32_t kServicePacketSequenceId = 1;

// 64-bit FNV-1a hash matching perfetto::base::FnvHasher (so track UUIDs and
// machine ids stay identical without depending on perfetto/ext/base).
uint64_t fnv1a64(std::string_view input) {
  constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ULL;
  constexpr uint64_t kFnvPrime = 0x100000001b3ULL;
  uint64_t hash = kFnvOffsetBasis;
  for (unsigned char c : input) {
    hash ^= static_cast<uint64_t>(c);
    hash *= kFnvPrime;
  }
  return hash;
}
// Sequence IDs only need to be unique within a single `.pftrace` file: raw
// concatenation of traces from multiple processes/ranks is not supported
// (multi-rank traces are loaded as separate files or archive entries, where
// Trace Processor creates an independent packet reader per trace).
// @lint-ignore CLANGTIDY facebook-avoid-non-const-global-variables
std::atomic<uint64_t> nextProducerSequenceCounter{0};

uint32_t allocateProducerSequenceId() {
  const uint64_t n =
      nextProducerSequenceCounter.fetch_add(1, std::memory_order_relaxed);
  return 2U + static_cast<uint32_t>(n % 0x7ffffffdULL);
}

// Kineto timestamps are nanoseconds from system_clock (CLOCK_REALTIME).
// Per-sequence clock. `trace_packet_defaults.timestamp_clock_id` (set
// by `emitBeginEvent` the first time it runs) propagates this to
// every subsequent packet on the sequence. Every emit site guards the
// per-packet `set_timestamp_clock_id` with `!state->defaultsEmitted`:
// before defaults are pinned the clock id is written explicitly so the
// timestamp is unambiguous regardless of ordering; after defaults are
// pinned the field is omitted and inherited from
// `trace_packet_defaults`, saving ~2 bytes per packet on the hot path.
constexpr uint32_t kClockId = perfetto::protos::pbzero::BUILTIN_CLOCK_REALTIME;

void setGpuTrackDescriptor(
    perfetto::protos::pbzero::TrackDescriptor* descriptor,
    std::optional<int32_t> gpuId = std::nullopt,
    std::optional<uint64_t> hwQueueId = std::nullopt,
    std::optional<uint64_t> logicalQueueId = std::nullopt,
    std::optional<uint32_t> gpuDomainId = std::nullopt) {
  auto* gpu =
      static_cast<perfetto::protos::pbzero::GpuTrackDescriptorExtension*>(
          descriptor)
          ->set_gpu_track();
  if (gpuId) {
    gpu->set_gpu_id(*gpuId);
  }
  if (hwQueueId) {
    gpu->set_hw_queue_id(*hwQueueId);
  }
  if (logicalQueueId) {
    gpu->set_logical_queue_id(*logicalQueueId);
  }
  if (gpuDomainId) {
    gpu->set_gpu_domain_id(*gpuDomainId);
  }
}

void setExplicitChildOrdering(
    perfetto::protos::pbzero::TrackDescriptor* descriptor) {
  descriptor->set_child_ordering(
      perfetto::protos::pbzero::TrackDescriptor::EXPLICIT);
}

void setRankDimension(
    perfetto::protos::pbzero::TrackDescriptor* descriptor,
    int64_t rank) {
  auto* dim = descriptor->add_dimensions();
  dim->set_name("rank");
  dim->set_int_value(rank);
}

std::string makeGenericGpuQueueKey(
    uint8_t kind,
    int64_t deviceId,
    uint64_t queueId) {
  return std::to_string(kind) + "_" + std::to_string(deviceId) + "_" +
      std::to_string(queueId);
}

std::string makeGenericGpuLogicalKey(
    std::string_view apiName,
    int64_t deviceId,
    int64_t resourceId) {
  return std::string(apiName) + "_" + std::to_string(deviceId) + "_" +
      std::to_string(resourceId);
}

// Stable, process-scoped logical queue id for `(deviceId, streamId)`. Matches
// the RFC-0054 `(gpu_id << 32) | stream` convention so companion traces (e.g.
// in-kernel recorders) can derive the same id without out-of-band coordination.
constexpr uint64_t makeGenericGpuLogicalQueueId(
    int64_t deviceId,
    int64_t resourceId) {
  return (static_cast<uint64_t>(deviceId) << 32) |
      static_cast<uint32_t>(resourceId);
}

template <typename TraceCtx, typename Populate>
void emitTrackDescriptorIfNew(
    TraceCtx& ctx,
    KinetoIncrementalState& state,
    uint64_t uuid,
    Populate populate) {
  if (!state.emittedTrackDescriptors.insert(uuid).second) {
    return;
  }
  auto packet = ctx.NewTracePacket();
  auto* descriptor = packet->set_track_descriptor();
  descriptor->set_uuid(uuid);
  populate(descriptor);
}

template <typename TraceCtx>
void emitGenericGpuLogicalDescriptors(
    TraceCtx& ctx,
    KinetoIncrementalState& state,
    uint64_t processUuid,
    const std::string& apiName,
    int64_t deviceId,
    int64_t resourceId,
    uint64_t apiUuid,
    uint64_t deviceUuid,
    uint64_t queueUuid,
    uint64_t logicalQueueId) {
  emitTrackDescriptorIfNew(
      ctx,
      state,
      apiUuid,
      [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
        descriptor->set_parent_uuid(processUuid);
        descriptor->set_name(apiName);
        descriptor->set_sibling_order_rank(-100);
        setGpuTrackDescriptor(descriptor);
      });
  emitTrackDescriptorIfNew(
      ctx,
      state,
      deviceUuid,
      [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
        descriptor->set_parent_uuid(apiUuid);
        descriptor->set_name("Device #" + std::to_string(deviceId));
        setExplicitChildOrdering(descriptor);
        setGpuTrackDescriptor(descriptor, static_cast<int32_t>(deviceId));
      });
  emitTrackDescriptorIfNew(
      ctx,
      state,
      queueUuid,
      [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
        descriptor->set_parent_uuid(deviceUuid);
        descriptor->set_name("Stream #" + std::to_string(resourceId));
        setGpuTrackDescriptor(
            descriptor, std::nullopt, std::nullopt, logicalQueueId);
      });
}

// Clamp a signed int64 to `uint64_t` after pinning negatives to 0.
// Kineto's `ITraceActivity` exposes timestamps, durations, and
// correlation ids as `int64_t`. A raw `static_cast<uint64_t>(-1)`
// would wrap to 2^64-1 and render as a 584-year slice / a giant
// bogus event id; clamping at 0 collapses any negative sentinel
// ("missing", "no correlation", "clock skew") to a benign zero
// instead.
constexpr uint64_t toU64Clamped(int64_t v) {
  return v < 0 ? 0 : static_cast<uint64_t>(v);
}

// The correlation id of an activity with no host-device correlation.
constexpr uint64_t kNoCorrelationId = 0;

constexpr uint32_t toU32Clamped(int64_t v) {
  if (v < 0) {
    return 0;
  }
  constexpr int64_t kMax = std::numeric_limits<uint32_t>::max();
  if (v > kMax) {
    return std::numeric_limits<uint32_t>::max();
  }
  return static_cast<uint32_t>(v);
}

constexpr uint32_t toU32Clamped(uint64_t v) {
  constexpr uint64_t kMax = std::numeric_limits<uint32_t>::max();
  return v > kMax ? std::numeric_limits<uint32_t>::max()
                  : static_cast<uint32_t>(v);
}

using DebugAnnotation = perfetto::protos::pbzero::DebugAnnotation;

// String interning. Wraps the try_emplace + ++nextIid pattern so
// callers (`internEventName`, `internCategory`) don't have to
// re-implement it. `isNew` lets the caller decide whether to emit
// the corresponding InternedData record this packet.
struct InternedItem {
  uint64_t iid;
  bool isNew;
};

// One resolved fallback compute-arg: a metadata key with no stable
// `ComputeArgIid`, paired with its dynamically-interned name iid and a
// pointer to the JSON value (owned by the enclosing
// `KernelLaunchInfo::remaining`). `isNew` gates emitting the
// `InternedComputeArgName` record this packet.
struct FallbackComputeArg {
  uint64_t iid;
  bool isNew;
  std::string_view name;
  const nlohmann::json* value;
};

InternedItem intern(
    std::unordered_map<std::string, uint64_t>& map,
    uint64_t& nextIid,
    const std::string& key) {
  auto [it, isNew] = map.try_emplace(key, nextIid);
  if (isNew) {
    ++nextIid;
  }
  return {.iid = it->second, .isNew = isNew};
}

// Named one-liners over the templated `intern` so call sites read
// intent ("intern this event name") rather than (map, counter, key).
InternedItem internEventName(
    KinetoIncrementalState& state,
    const std::string& name) {
  return intern(state.internedEventNames, state.nextEventNameIid, name);
}
InternedItem internCategory(
    KinetoIncrementalState& state,
    const std::string& name) {
  return intern(state.internedCategories, state.nextCategoryIid, name);
}
// Intern a dynamic compute-arg name (the fallback bucket for metadata
// keys without a stable `ComputeArgIid`). `isNew` tells the caller to emit
// the matching `InternedComputeArgName` record this packet.
InternedItem internComputeArgName(
    KinetoIncrementalState& state,
    const std::string& name) {
  return intern(
      state.internedComputeArgNames, state.nextComputeArgNameIid, name);
}

// InternedData record writers. Caller has already opened the
// `interned_data` container (via `packet->set_interned_data()`) and
// is writing one record per new iid into it. Each writer is a
// 1-statement wrapper over the typed `InternedData::add_*` setter
// + the typed `set_iid` / `set_name` on the entry — kept named for
// call-site readability.
void writeInternedEventName(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    const std::string& name) {
  auto* en = interned.add_event_names();
  en->set_iid(iid);
  en->set_name(name);
}

void writeInternedCategory(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    const std::string& name) {
  auto* ec = interned.add_event_categories();
  ec->set_iid(iid);
  ec->set_name(name);
}

void writeInternedDebugAnnotationName(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    const std::string& name) {
  auto* dn = interned.add_debug_annotation_names();
  dn->set_iid(iid);
  dn->set_name(name);
}

void writeInternedDebugAnnotationStringValue(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    const std::string& value) {
  auto* sv = interned.add_debug_annotation_string_values();
  sv->set_iid(iid);
  sv->set_str(value);
}

// Emit one dynamically-interned `InternedComputeArgName` (the fallback
// bucket for metadata keys without a stable `ComputeArgIid`). Routed
// through the `GpuInternedData::add_compute_arg_names()` extension setter,
// same as the static names in `emitGpuStaticInternedData`.
void writeInternedComputeArgName(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    std::string_view name) {
  auto& gpuInterned =
      static_cast<perfetto::protos::pbzero::GpuInternedData&>(interned);
  auto* argName = gpuInterned.add_compute_arg_names();
  argName->set_iid(iid);
  argName->set_name(name.data(), name.size());
}

#if defined(_WIN32)
int openOutputFd(const char* path) {
  return ::_open(
      path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
}
int closeOutputFd(int fd) {
  return ::_close(fd);
}
#else
int openOutputFd(const char* path) {
  return ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
}
int closeOutputFd(int fd) {
  return ::close(fd);
}
#endif

// Write the whole [data, size) region to fd, retrying short writes and EINTR.
// Returns false if the region could not be fully written.
bool writeAll(int fd, const char* data, size_t size) {
  if (data == nullptr || size == 0) {
    return true;
  }
  size_t offset = 0;
  while (offset < size) {
#if defined(_WIN32)
    const size_t chunk = std::min<size_t>(
        size - offset, static_cast<size_t>(std::numeric_limits<int>::max()));
    const int written =
        ::_write(fd, data + offset, static_cast<unsigned int>(chunk));
#else
    ssize_t written = ::write(fd, data + offset, size - offset);
#endif
    if (written < 0) {
      const int savedErrno = errno;
      if (savedErrno == EINTR) {
        continue;
      }
      LOG(ERROR) << "PerfettoTraceLogger: failed writing trace to fd: "
                 // @lint-ignore CLANGTIDY facebook-hte-BadCall-strerror
                 << std::strerror(savedErrno);
      errno = savedErrno;
      return false;
    }
    if (written == 0) {
      // A 0-byte write on a non-zero request would spin forever; bail.
      LOG(ERROR) << "PerfettoTraceLogger: write returned 0, aborting drain";
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return true;
}

// Sequence-flag helper. The first packet emitted on a sequence sets
// SEQ_INCREMENTAL_STATE_CLEARED so the consumer drops any prior interning
// state; every packet (first or not) sets SEQ_NEEDS_INCREMENTAL_STATE
// since we lean on interning throughout. Mutates state.firstPacket.
template <typename PacketHandle>
void setSequenceFlags(PacketHandle& packet, KinetoIncrementalState& state) {
  if (state.firstPacket) {
    packet->set_sequence_flags(
        perfetto::protos::pbzero::TracePacket::SEQ_INCREMENTAL_STATE_CLEARED |
        perfetto::protos::pbzero::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
    state.firstPacket = false;
  } else {
    packet->set_sequence_flags(
        perfetto::protos::pbzero::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
  }
}

using ScalarType = ::kineto::protos::pbzero::ScalarType;

struct DtypeNames {
  std::string_view scalarType;
  std::string_view typeMeta;
  ScalarType value;
};

// PyTorch emits both stable ScalarType names and compiler-generated TypeMeta
// names. Keep the string compatibility layer local to the writer, but map it
// to named proto values so raw integer assignments cannot silently drift from
// the schema contract.
const std::unordered_map<std::string, ScalarType>& dtypeMap() {
  static const std::unordered_map<std::string, ScalarType> kMap = [] {
    constexpr DtypeNames kDtypes[] = {
        {.scalarType = "Byte",
         .typeMeta = "unsigned char",
         .value = ScalarType::SCALAR_TYPE_BYTE},
        {.scalarType = "Char",
         .typeMeta = "signed char",
         .value = ScalarType::SCALAR_TYPE_CHAR},
        {.scalarType = "Short",
         .typeMeta = "short",
         .value = ScalarType::SCALAR_TYPE_SHORT},
        {.scalarType = "Int",
         .typeMeta = "int",
         .value = ScalarType::SCALAR_TYPE_INT},
        {.scalarType = "Long",
         .typeMeta = "long",
         .value = ScalarType::SCALAR_TYPE_LONG},
        {.scalarType = "Half",
         .typeMeta = "c10::Half",
         .value = ScalarType::SCALAR_TYPE_HALF},
        {.scalarType = "Float",
         .typeMeta = "float",
         .value = ScalarType::SCALAR_TYPE_FLOAT},
        {.scalarType = "Double",
         .typeMeta = "double",
         .value = ScalarType::SCALAR_TYPE_DOUBLE},
        {.scalarType = "ComplexHalf",
         .typeMeta = "c10::complex<Half>",
         .value = ScalarType::SCALAR_TYPE_COMPLEX_HALF},
        {.scalarType = "ComplexFloat",
         .typeMeta = "c10::complex<float>",
         .value = ScalarType::SCALAR_TYPE_COMPLEX_FLOAT},
        {.scalarType = "ComplexDouble",
         .typeMeta = "c10::complex<double>",
         .value = ScalarType::SCALAR_TYPE_COMPLEX_DOUBLE},
        {.scalarType = "Bool",
         .typeMeta = "bool",
         .value = ScalarType::SCALAR_TYPE_BOOL},
        {.scalarType = "QInt8",
         .typeMeta = "c10::qint8",
         .value = ScalarType::SCALAR_TYPE_QINT8},
        {.scalarType = "QUInt8",
         .typeMeta = "c10::quint8",
         .value = ScalarType::SCALAR_TYPE_QUINT8},
        {.scalarType = "QInt32",
         .typeMeta = "c10::qint32",
         .value = ScalarType::SCALAR_TYPE_QINT32},
        {.scalarType = "BFloat16",
         .typeMeta = "c10::BFloat16",
         .value = ScalarType::SCALAR_TYPE_BFLOAT16},
        {.scalarType = "QUInt4x2",
         .typeMeta = "c10::quint4x2",
         .value = ScalarType::SCALAR_TYPE_QUINT4X2},
        {.scalarType = "QUInt2x4",
         .typeMeta = "c10::quint2x4",
         .value = ScalarType::SCALAR_TYPE_QUINT2X4},
        {.scalarType = "Bits1x8",
         .typeMeta = "c10::bits1x8",
         .value = ScalarType::SCALAR_TYPE_BITS1X8},
        {.scalarType = "Bits2x4",
         .typeMeta = "c10::bits2x4",
         .value = ScalarType::SCALAR_TYPE_BITS2X4},
        {.scalarType = "Bits4x2",
         .typeMeta = "c10::bits4x2",
         .value = ScalarType::SCALAR_TYPE_BITS4X2},
        {.scalarType = "Bits8",
         .typeMeta = "c10::bits8",
         .value = ScalarType::SCALAR_TYPE_BITS8},
        {.scalarType = "Bits16",
         .typeMeta = "c10::bits16",
         .value = ScalarType::SCALAR_TYPE_BITS16},
        {.scalarType = "Float8_e5m2",
         .typeMeta = "c10::Float8_e5m2",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E5M2},
        {.scalarType = "Float8_e4m3fn",
         .typeMeta = "c10::Float8_e4m3fn",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E4M3FN},
        {.scalarType = "Float8_e5m2fnuz",
         .typeMeta = "c10::Float8_e5m2fnuz",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E5M2FNUZ},
        {.scalarType = "Float8_e4m3fnuz",
         .typeMeta = "c10::Float8_e4m3fnuz",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E4M3FNUZ},
        {.scalarType = "UInt16",
         .typeMeta = "unsigned short",
         .value = ScalarType::SCALAR_TYPE_UINT16},
        {.scalarType = "UInt32",
         .typeMeta = "unsigned int",
         .value = ScalarType::SCALAR_TYPE_UINT32},
        {.scalarType = "UInt64",
         .typeMeta = "unsigned long",
         .value = ScalarType::SCALAR_TYPE_UINT64},
        {.scalarType = "UInt1",
         .typeMeta = "c10::dummy_uint1_7_t<1>",
         .value = ScalarType::SCALAR_TYPE_UINT1},
        {.scalarType = "UInt2",
         .typeMeta = "c10::dummy_uint1_7_t<2>",
         .value = ScalarType::SCALAR_TYPE_UINT2},
        {.scalarType = "UInt3",
         .typeMeta = "c10::dummy_uint1_7_t<3>",
         .value = ScalarType::SCALAR_TYPE_UINT3},
        {.scalarType = "UInt4",
         .typeMeta = "c10::dummy_uint1_7_t<4>",
         .value = ScalarType::SCALAR_TYPE_UINT4},
        {.scalarType = "UInt5",
         .typeMeta = "c10::dummy_uint1_7_t<5>",
         .value = ScalarType::SCALAR_TYPE_UINT5},
        {.scalarType = "UInt6",
         .typeMeta = "c10::dummy_uint1_7_t<6>",
         .value = ScalarType::SCALAR_TYPE_UINT6},
        {.scalarType = "UInt7",
         .typeMeta = "c10::dummy_uint1_7_t<7>",
         .value = ScalarType::SCALAR_TYPE_UINT7},
        {.scalarType = "Int1",
         .typeMeta = "c10::dummy_int1_7_t<1>",
         .value = ScalarType::SCALAR_TYPE_INT1},
        {.scalarType = "Int2",
         .typeMeta = "c10::dummy_int1_7_t<2>",
         .value = ScalarType::SCALAR_TYPE_INT2},
        {.scalarType = "Int3",
         .typeMeta = "c10::dummy_int1_7_t<3>",
         .value = ScalarType::SCALAR_TYPE_INT3},
        {.scalarType = "Int4",
         .typeMeta = "c10::dummy_int1_7_t<4>",
         .value = ScalarType::SCALAR_TYPE_INT4},
        {.scalarType = "Int5",
         .typeMeta = "c10::dummy_int1_7_t<5>",
         .value = ScalarType::SCALAR_TYPE_INT5},
        {.scalarType = "Int6",
         .typeMeta = "c10::dummy_int1_7_t<6>",
         .value = ScalarType::SCALAR_TYPE_INT6},
        {.scalarType = "Int7",
         .typeMeta = "c10::dummy_int1_7_t<7>",
         .value = ScalarType::SCALAR_TYPE_INT7},
        {.scalarType = "Float8_e8m0fnu",
         .typeMeta = "c10::Float8_e8m0fnu",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E8M0FNU},
        {.scalarType = "Float4_e2m1fn_x2",
         .typeMeta = "c10::Float4_e2m1fn_x2",
         .value = ScalarType::SCALAR_TYPE_FLOAT4_E2M1FN_X2},
        {.scalarType = "BComplex32",
         .typeMeta = "c10::complex<BFloat16>",
         .value = ScalarType::SCALAR_TYPE_BCOMPLEX32},
        {.scalarType = "Float8_e5m3fnu",
         .typeMeta = "c10::Float8_e5m3fnu",
         .value = ScalarType::SCALAR_TYPE_FLOAT8_E5M3FNU},
        {.scalarType = "Float6_e2m3fn_x4",
         .typeMeta = "c10::Float6_e2m3fn_x4",
         .value = ScalarType::SCALAR_TYPE_FLOAT6_E2M3FN_X4},
    };
    constexpr std::pair<std::string_view, ScalarType> kTypeMetaAliases[] = {
        {"c10::complex<c10::Half>", ScalarType::SCALAR_TYPE_COMPLEX_HALF},
        {"c10::complex<c10::BFloat16>", ScalarType::SCALAR_TYPE_BCOMPLEX32},
        // GCC spells several fundamental aliases differently from Clang.
        {"short int", ScalarType::SCALAR_TYPE_SHORT},
        {"long int", ScalarType::SCALAR_TYPE_LONG},
        {"short unsigned int", ScalarType::SCALAR_TYPE_UINT16},
        {"long unsigned int", ScalarType::SCALAR_TYPE_UINT64},
    };

    std::unordered_map<std::string, ScalarType> result;
    result.reserve((std::size(kDtypes) * 3) + std::size(kTypeMetaAliases));
    for (const auto& [scalarType, typeMeta, value] : kDtypes) {
      result.emplace(scalarType, value);
      std::string lowercase{scalarType};
      std::ranges::transform(lowercase, lowercase.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
      });
      result.emplace(std::move(lowercase), value);
      result.emplace(typeMeta, value);
    }
    for (const auto& [name, value] : kTypeMetaAliases) {
      result.emplace(name, value);
    }
    return result;
  }();
  return kMap;
}

// Append a tensor's (already typed) dims or strides to a packed-varint
// payload. `PackedVarInt` is non-copyable/movable, so the caller owns it and
// passes it by reference.
void appendInts(
    protozero::PackedVarInt& packed,
    const std::vector<int64_t>& values) {
  for (int64_t v : values) {
    packed.Append(static_cast<uint64_t>(v));
  }
}

// Try to parse `s` as a stringified int list (e.g. "[2, 2]", "[10, 8192]",
// "[]"). Returns true and fills `out` on success; returns false for
// non-int-list strings ("[True, False]", "mean", "[1, 2.5]").
bool tryParseIntList(const std::string& s, std::vector<int64_t>& out) {
  if (s.size() < 2 || s.front() != '[' || s.back() != ']') {
    return false;
  }
  auto parsed = nlohmann::json::parse(s, nullptr, /*allow_exceptions=*/false);
  if (!parsed.is_array()) {
    return false;
  }
  out.clear();
  out.reserve(parsed.size());
  for (const auto& v : parsed) {
    if (!v.is_number_integer()) {
      return false;
    }
    out.push_back(v.get<int64_t>());
  }
  return true;
}

// Write a ScalarValue message for a JSON value. Empty strings are skipped:
// PyTorch uses "" as a placeholder for tensor-positioned scalar slots, and
// emitting them as zero-length string fields wastes ~2 bytes apiece.
//
// PyTorch's ivalueListToStr stringifies every concrete input — even pure
// numbers, booleans, and int lists get rendered as JSON strings ("1",
// "-100", "True", "[2, 2]"). Sniff the string content here to recover the
// original type and route it to the typed oneof variant (sint64 / double /
// bool / IntList). Falls back to string for anything that doesn't parse
// cleanly (layer names, reduction modes, bool lists, mixed lists).
void writeScalarValue(
    ::kineto::protos::pbzero::ScalarValue& msg,
    const std::string& s) {
  if (s.empty()) {
    return;
  }
  if (s == "True" || s == "true") {
    msg.set_bool_value(true);
    return;
  }
  if (s == "False" || s == "false") {
    msg.set_bool_value(false);
    return;
  }
  // Try int first so "1" routes to int_value rather than double_value.
  // `from_chars` requires the whole string to be consumed (`ptr` reaches
  // the end) so partial matches like "1abc" fall through to double / list.
  const char* first = s.c_str();
  const char* last = s.c_str() + s.size();
  int64_t iv = 0;
  if (auto r = std::from_chars(first, last, iv);
      r.ec == std::errc{} && r.ptr == last) {
    msg.set_int_value(iv);
    return;
  }
  // Use std::strtod to be compatible with older platforms that does not support
  // std::from_chars(..., double &)
  errno = 0;
  char* end = nullptr;
  double dv = std::strtod(first, &end);
  if (errno != ERANGE && end == last) {
    msg.set_double_value(dv);
    return;
  }
  // Stringified int lists like "[2, 2]" → packed int64 IntList submessage.
  // (See IntList in kineto_track_event.proto for why int64 not sint64.)
  std::vector<int64_t> intList;
  if (tryParseIntList(s, intList)) {
    auto* il = msg.set_int_list_value();
    protozero::PackedVarInt packed;
    for (int64_t v : intList) {
      packed.Append(static_cast<uint64_t>(v));
    }
    il->set_values(packed);
    return;
  }
  msg.set_string_value(s);
}

// Walk a JSON value and intern any strings that will be emitted as
// DebugAnnotation.name_iid (annotation keys) or
// DebugAnnotation.string_value_iid (string values).
// A TrackEventMetadataVisitor supplies only scalars and flat vectors.
//
// For each newly assigned iid, an entry is appended to the corresponding
// `new*` vector so the caller can write them into InternedData before the
// TrackEvent. Existing strings already in the maps don't get re-emitted.
//
// Mirror of the type dispatch in populateDebugAnnotation — keep them in sync.
void scanDebugAnnotationForInterning(
    const std::string& key,
    const nlohmann::json& value,
    KinetoIncrementalState& state,
    std::vector<std::pair<std::string, uint64_t>>& newNames,
    std::vector<std::pair<std::string, uint64_t>>& newStrVals) {
  if (!key.empty()) {
    auto [it, inserted] = state.internedDebugAnnotationNames.try_emplace(
        key, state.nextDebugAnnotationNameIid);
    if (inserted) {
      ++state.nextDebugAnnotationNameIid;
      newNames.emplace_back(key, it->second);
    }
  }
  if (value.is_string()) {
    const std::string& s = value.get_ref<const std::string&>();
    auto [it, inserted] = state.internedDebugAnnotationStringValues.try_emplace(
        s, state.nextDebugAnnotationStringValueIid);
    if (inserted) {
      ++state.nextDebugAnnotationStringValueIid;
      newStrVals.emplace_back(s, it->second);
    }
  } else if (value.is_array()) {
    for (const auto& elem : value) {
      scanDebugAnnotationForInterning("", elem, state, newNames, newStrVals);
    }
  }
}

// Populate a DebugAnnotation using interned ids for both the key (name_iid)
// and string values (string_value_iid). The maps must already contain every
// string that scanDebugAnnotationForInterning would produce — call it first
// during the same handleActivity invocation.
void populateDebugAnnotation(
    DebugAnnotation& annotation,
    const std::string& key,
    const nlohmann::json& value,
    const KinetoIncrementalState& state) {
  if (!key.empty()) {
    annotation.set_name_iid(state.internedDebugAnnotationNames.at(key));
  }
  if (value.is_boolean()) {
    annotation.set_bool_value(value.get<bool>());
    // nlohmann's is_number_integer() also matches unsigned values, so check
    // unsigned first.
  } else if (value.is_number_unsigned()) {
    annotation.set_uint_value(value.get<uint64_t>());
  } else if (value.is_number_integer()) {
    annotation.set_int_value(value.get<int64_t>());
  } else if (value.is_number_float()) {
    annotation.set_double_value(value.get<double>());
  } else if (value.is_string()) {
    annotation.set_string_value_iid(
        state.internedDebugAnnotationStringValues.at(
            value.get_ref<const std::string&>()));
  } else if (value.is_array()) {
    for (const auto& elem : value) {
      populateDebugAnnotation(*annotation.add_array_values(), "", elem, state);
    }
  }
}

// Typed CPU-op fields extracted from Kineto's metadata. Anything that
// stays in `remaining` after extraction falls through to debug_annotations.
struct KinetoMetadata {
  std::optional<int64_t> evIdx;
  std::optional<int64_t> sequenceNumber;
  std::optional<int64_t> fwdThreadId;
  std::optional<int64_t> recordFunctionId;
  // CUPTI callback id for CUDA_RUNTIME / CUDA_DRIVER activities.
  // Promoted to the typed `KinetoActivity.cbid` field; the companion
  // `correlation` annotation is dropped entirely because
  // `KinetoActivity.correlation_id` already carries the same value.
  std::optional<int64_t> cbid;
  // Per-argument tensor shapes. Each entry is a flat tensor shape or, for a
  // TensorList argument, a list of per-tensor shapes. `emitInput` dispatches
  // on the variant.
  InputShapes inputDims;
  InputShapes inputStrides;
  std::vector<std::string> inputDtypes;
  // Concrete scalar inputs, PyTorch-stringified per slot ("" = tensor slot).
  // `writeScalarValue` sniffs each string back to its typed ScalarValue.
  std::vector<std::string> concreteInputs;
  nlohmann::json remaining;
};

// Write one TensorInput submessage on the KinetoActivity extension.
// Always emits a TensorInput at the caller's index `i`, even if the
// position is empty (no dims / strides / dtype / scalar). The 2-byte
// zero-length submessage cost is the price for preserving positional
// information in the typed extension — without it, a CPU op like
// `aten::foo(t0, scalar, t1)` would lose the gap and round-trip as
// `aten::foo(t0, t1, scalar)`.
void emitInput(
    ::kineto::protos::pbzero::KinetoActivity& kineto,
    size_t i,
    const InputShapes& inputDims,
    const InputShapes& inputStrides,
    const std::vector<std::string>& inputDtypes,
    const std::vector<std::string>& concreteInputs) {
  using Arg = InputShapes::value_type; // variant: flat tensor or TensorList
  auto argAt = [](const InputShapes& s, size_t idx) -> const Arg* {
    return idx < s.size() ? &s[idx] : nullptr;
  };
  auto asList = [](const Arg* a) -> const TensorListShapes* {
    return a != nullptr ? std::get_if<TensorListShapes>(a) : nullptr;
  };
  auto asFlat = [](const Arg* a) -> const std::vector<int64_t>* {
    return a != nullptr ? std::get_if<std::vector<int64_t>>(a) : nullptr;
  };
  const Arg* dimsArg = argAt(inputDims, i);
  const Arg* stridesArg = argAt(inputStrides, i);

  std::optional<ScalarType> dtype;
  std::string_view typeName;
  if (i < inputDtypes.size()) {
    const auto& dtypes = dtypeMap();
    auto dtypeIt = dtypes.find(inputDtypes[i]);
    if (dtypeIt != dtypes.end()) {
      dtype = dtypeIt->second;
    } else {
      typeName = inputDtypes[i];
    }
  }

  // PyTorch uses "" as a placeholder for tensor positions in concreteInputs;
  // treat those as absent.
  const bool hasScalar =
      i < concreteInputs.size() && !concreteInputs[i].empty();

  auto* input = kineto.add_inputs();
  // Marker for empty positional slots so consumers can distinguish
  // "input was present with no fields set" from "input absent". Costs
  // 2 bytes per TensorInput; the alternative is dropping positional
  // alignment for inputs whose other fields are all unset.
  input->set_present(true);

  const TensorListShapes* dimsList = asList(dimsArg);
  const TensorListShapes* stridesList = asList(stridesArg);
  if (dimsList != nullptr || stridesList != nullptr) {
    // TensorList input (e.g. aten::cat's first arg): one nested
    // TensorInput per tensor in the list, preserving the per-tensor
    // `Input Dims[i][j][k]` / `Input Strides[i][j][k]` shape that a flat
    // dims/strides list cannot. The outer flat dims/strides stay empty.
    auto* list = input->set_tensor_list();
    const size_t n = std::max(
        dimsList != nullptr ? dimsList->size() : size_t{0},
        stridesList != nullptr ? stridesList->size() : size_t{0});
    for (size_t j = 0; j < n; ++j) {
      auto* tensor = list->add_tensors();
      if (dimsList != nullptr && j < dimsList->size() &&
          !(*dimsList)[j].empty()) {
        protozero::PackedVarInt packed;
        appendInts(packed, (*dimsList)[j]);
        tensor->set_dims(packed);
      }
      if (stridesList != nullptr && j < stridesList->size() &&
          !(*stridesList)[j].empty()) {
        protozero::PackedVarInt packed;
        appendInts(packed, (*stridesList)[j]);
        tensor->set_strides(packed);
      }
    }
  } else {
    // Plain tensor input: flat dims / strides.
    const std::vector<int64_t>* dims = asFlat(dimsArg);
    const std::vector<int64_t>* strides = asFlat(stridesArg);
    if (dims != nullptr && !dims->empty()) {
      protozero::PackedVarInt packed;
      appendInts(packed, *dims);
      input->set_dims(packed);
    }
    if (strides != nullptr && !strides->empty()) {
      protozero::PackedVarInt packed;
      appendInts(packed, *strides);
      input->set_strides(packed);
    }
  }
  if (dtype.has_value()) {
    input->set_dtype(*dtype);
  } else if (!typeName.empty()) {
    input->set_type_name(typeName.data(), typeName.size());
  }
  if (hasScalar) {
    writeScalarValue(*input->set_scalar_value(), concreteInputs[i]);
  }
}

// Reads the metadata of a track event. Every field goes to `remaining`, the
// debug-annotation fallback; a subclass takes or drops fields first.
class TrackEventMetadataVisitor : public ITypedMetadataVisitor {
 public:
  using FieldFilter = std::function<bool(std::string_view)>;

  TrackEventMetadataVisitor(
      KinetoMetadata& info,
      std::set<std::string>& jsonFallbackFields,
      const FieldFilter* skipField = nullptr)
      : info_(info),
        jsonFallbackFields_(jsonFallbackFields),
        skipField_(skipField) {}

  [[nodiscard]] bool sawJsonFallbackField() const {
    return sawJsonFallbackField_;
  }

 protected:
  bool shouldSkip(std::string_view name) const {
    return skipField_ != nullptr && *skipField_ && (*skipField_)(name);
  }

  void visitValue(const MetadataField<int64_t>& field, int64_t value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(const MetadataField<uint64_t>& field, uint64_t value)
      override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(
      const MetadataField<InputShapes>& field,
      const InputShapes& value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    std::string shapes;
    internal::JsonTypedMetadataVisitor::appendArray(shapes, value);
    addRemaining(field.name, shapes);
    recordJsonFallbackField(field.name);
  }
  void visitValue(
      const MetadataField<std::vector<std::string>>& field,
      const std::vector<std::string>& value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(const MetadataField<double>& field, double value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(const MetadataField<bool>& field, bool value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(
      const MetadataField<std::string>& field,
      std::string_view value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, std::string{value});
  }
  void visitValue(
      const MetadataField<std::vector<int64_t>>& field,
      const std::vector<int64_t>& value) override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value);
  }
  void visitValue(const MetadataField<RawJson>& field, const RawJson& value)
      override {
    if (shouldSkip(field.name)) {
      return;
    }
    addRemaining(field.name, value.value);
    recordJsonFallbackField(field.name);
  }
  void visitUnsupported(std::string_view name) override {
    if (shouldSkip(name)) {
      return;
    }
    recordJsonFallbackField(name);
  }
  // Track event metadata is flat; there are no nested dicts to flatten.
  void beginDict(std::string_view /*name*/) override {}
  void endDict() override {}

  void recordJsonFallbackField(std::string_view name) {
    if (jsonFallbackFields_.insert(std::string{name}).second) {
      sawJsonFallbackField_ = true;
    }
  }

  void addRemaining(std::string_view name, int64_t value) {
    if (value >= 0) {
      info_.remaining[std::string{name}] = static_cast<uint64_t>(value);
    } else {
      info_.remaining[std::string{name}] = value;
    }
  }
  template <typename T>
  void addRemaining(std::string_view name, const T& value) {
    info_.remaining[std::string{name}] = value;
  }

  KinetoMetadata& info_;

 private:
  std::set<std::string>& jsonFallbackFields_;
  const FieldFilter* skipField_ = nullptr;
  bool sawJsonFallbackField_ = false;
};

// The PyTorch and CUPTI fields of a CPU op, a runtime or driver call, or a
// CUPTI overhead record go to `KinetoActivity`.
class CpuOpMetadataVisitor final : public TrackEventMetadataVisitor {
 public:
  using TrackEventMetadataVisitor::TrackEventMetadataVisitor;

 protected:
  void visitValue(const MetadataField<int64_t>& field, int64_t value) override {
    if (field.name == GenericMetadataFields::kEvIdx.name) {
      info_.evIdx = value;
    } else if (field.name == GenericMetadataFields::kSequenceNumber.name) {
      info_.sequenceNumber = value;
    } else {
      TrackEventMetadataVisitor::visitValue(field, value);
    }
  }

  void visitValue(const MetadataField<uint64_t>& field, uint64_t value)
      override {
    if (field.name == GenericMetadataFields::kFwdThreadId.name) {
      info_.fwdThreadId = static_cast<int64_t>(value);
    } else if (field.name == GenericMetadataFields::kRecordFunctionId.name) {
      info_.recordFunctionId = static_cast<int64_t>(value);
    } else if (field.name == CudaMetadataFields::kCbid.name) {
      info_.cbid = static_cast<int64_t>(value);
    } else if (field.name == CudaMetadataFields::kCorrelation.name) {
      // Dropped: duplicates KinetoActivity.correlation_id (set from the
      // activity directly).
    } else {
      TrackEventMetadataVisitor::visitValue(field, value);
    }
  }

  void visitValue(
      const MetadataField<InputShapes>& field,
      const InputShapes& value) override {
    if (field.name == GenericMetadataFields::kInputDims.name) {
      info_.inputDims = value;
    } else if (field.name == GenericMetadataFields::kInputStrides.name) {
      info_.inputStrides = value;
    } else {
      TrackEventMetadataVisitor::visitValue(field, value);
    }
  }

  void visitValue(
      const MetadataField<std::vector<std::string>>& field,
      const std::vector<std::string>& value) override {
    if (field.name == GenericMetadataFields::kInputType.name) {
      info_.inputDtypes = value;
    } else if (field.name == GenericMetadataFields::kConcreteInputs.name) {
      info_.concreteInputs = value;
    } else {
      TrackEventMetadataVisitor::visitValue(field, value);
    }
  }

  using TrackEventMetadataVisitor::visitValue;
};

// The metadata of device work on a device resource track (e.g. CUDA/XPU sync
// or event records, or accelerator-specific device activities).
class DeviceEventMetadataVisitor final : public TrackEventMetadataVisitor {
 public:
  using TrackEventMetadataVisitor::TrackEventMetadataVisitor;

 protected:
  void visitValue(const MetadataField<uint64_t>& field, uint64_t value)
      override {
    if (field.name == CudaMetadataFields::kCorrelation.name) {
      // Dropped: duplicates KinetoActivity.correlation_id (set from the
      // activity directly).
      return;
    }
    TrackEventMetadataVisitor::visitValue(field, value);
  }

  using TrackEventMetadataVisitor::visitValue;
};

// Build-time-baked `FileDescriptorSet` covering kineto_track_event.proto
// (plus its `perfetto.protos.TrackEvent` stub dependency, via protoc
// `--include_imports`). The bytes live in
// `kineto::kKinetoTrackEventDescriptor`, generated from the proto by the
// build system — adding / renaming a field rebuilds the descriptor with
// no runtime cost.
std::string_view kinetoExtensionDescriptorBytes() {
  return {
      reinterpret_cast<const char*>(
          ::kineto::kKinetoTrackEventDescriptor.data()),
      ::kineto::kKinetoTrackEventDescriptor.size()};
}

// User-visible process label used when no per-pid name has been
// registered via handleDeviceInfo. Reads `/proc/self/comm` (kernel-set
// process name, capped at TASK_COMM_LEN-1 = 15 chars). Falls back to
// a generic label if the read fails.
std::string getProcessName() {
  std::ifstream comm("/proc/self/comm");
  std::string name;
  if (comm && std::getline(comm, name) && !name.empty()) {
    return name;
  }
  return "Process";
}

// Extract `rank` and `world_size` from the `distributedInfo` trace-metadata
// entry — a JSON blob PyTorch populates from `torch.distributed`. Returns false
// when the entry is absent or unparsable.
bool parseDistributedInfo(
    const std::unordered_map<std::string, std::string>& metadata,
    int64_t& rank,
    int64_t& worldSize) {
  auto it = metadata.find("distributedInfo");
  if (it == metadata.end()) {
    return false;
  }
  try {
    auto json = nlohmann::json::parse(it->second);
    // Tolerate a double-encoded value (a JSON string wrapping the object).
    if (json.is_string()) {
      json = nlohmann::json::parse(json.get<std::string>());
    }
    auto rankIt = json.find("rank");
    auto wsIt = json.find("world_size");
    if (!json.is_object() || rankIt == json.end() ||
        !rankIt->is_number_integer() || wsIt == json.end() ||
        !wsIt->is_number_integer()) {
      return false;
    }
    rank = rankIt->get<int64_t>();
    worldSize = wsIt->get<int64_t>();
    return true;
  } catch (const nlohmann::json::exception&) {
    return false;
  }
}

// Resolve the distributed identity from the trace's `distributedInfo`: `rank`
// and `world_size` are authoritative, and it's a distributed run when
// `world_size > 1`. The event-tag width is sized to `LOCAL_WORLD_SIZE` when
// set, else the global `world_size` (wider than strictly needed, but still
// gives co-located ranks distinct tags).
DistributedIdentity resolveDistributedIdentity(
    const std::unordered_map<std::string, std::string>& metadata) {
  DistributedIdentity id;
  int64_t rank = 0;
  int64_t worldSize = 0;
  if (!parseDistributedInfo(metadata, rank, worldSize) || worldSize <= 1) {
    return id;
  }

  // LOCAL_WORLD_SIZE if it's a clean integer, else fall back to world_size.
  int64_t localWorldSize = worldSize;
  if (const char* env = getenv("LOCAL_WORLD_SIZE"); env != nullptr) {
    int64_t parsed = 0;
    const char* last = env + std::strlen(env);
    const auto [ptr, ec] = std::from_chars(env, last, parsed);
    if (ec == std::errc{} && ptr == last && parsed > 0) {
      localWorldSize = parsed;
    } else {
      LOG(WARNING) << "PerfettoTraceLogger: LOCAL_WORLD_SIZE is set but not a "
                      "positive integer ('"
                   << env << "'); using world_size " << worldSize
                   << " instead.";
    }
  }

  id.isDistributed = true;
  id.rank = rank;
  id.localRank = static_cast<uint64_t>(rank % localWorldSize);
  // Tag width: smallest number of bits that holds [0, localWorldSize).
  while ((uint64_t{1} << id.rankBits) < static_cast<uint64_t>(localWorldSize)) {
    ++id.rankBits;
  }
  return id;
}

// The Perfetto machine id this process's trace data is attributed to.
//
// Set unconditionally (not gated on whether this is a distributed run): we
// can't know that until the distributedInfo metadata arrives at
// handleTraceStart, which is after the SDK is initialized and machine_id is
// fixed. The id is a hash of the kernel boot id, shared by every process on a
// host (including across containers, since they share the kernel) and globally
// stable -- so all traces from one host combine as one machine, and distinct
// hosts are distinct machines. The rank-specific behavior that only matters
// for a distributed run (event-id tagging, the process-name suffix) is gated
// separately on `isDistributed`.
//
// If the boot id can't be read we fall back to the host machine (id 0), i.e. a
// plain single-machine trace.
std::string readKernelBootId() {
#if defined(__linux__)
  std::ifstream bootFile("/proc/sys/kernel/random/boot_id");
  std::string bootId;
  if (bootFile && std::getline(bootFile, bootId)) {
    while (!bootId.empty() &&
           (bootId.back() == '\n' || bootId.back() == '\r')) {
      bootId.pop_back();
    }
    return bootId;
  }
#elif defined(__APPLE__)
  char buf[64]{};
  size_t len = sizeof(buf);
  if (::sysctlbyname("kern.bootsessionuuid", buf, &len, nullptr, 0) == 0 &&
      len > 1) {
    std::string bootId(buf);
    while (!bootId.empty() &&
           (bootId.back() == '\n' || bootId.back() == '\r')) {
      bootId.pop_back();
    }
    return bootId;
  }
#endif
  return {};
}

uint32_t perfettoMachineId() {
  // Fixed for the life of the process, so compute it once.
  static const uint32_t kMachineId = [] {
    const std::string bootId = readKernelBootId();
    if (bootId.empty()) {
#if defined(__linux__)
      LOG(WARNING)
          << "PerfettoTraceLogger: could not read /proc/sys/kernel/random/"
             "boot_id; recording this rank as the host machine without "
             "multi-machine attribution.";
#endif
      return uint32_t{0};
    }
    // perfetto's machine id (`base::MachineID`) is 32 bits, so we truncate the
    // 64-bit FNV digest. Two hosts colliding in this 32-bit domain (birthday
    // ~50% near 65k hosts) would merge into one machine; acceptable for the job
    // sizes we trace, and bounded by perfetto's field width regardless. Id 0 is
    // reserved for the host machine, so a digest of 0 maps to 1.
    const auto digest = static_cast<uint32_t>(fnv1a64(bootId));
    return digest == 0 ? uint32_t{1} : digest;
  }();
  return kMachineId;
}

uint64_t computeProcessTrackUuid(uint32_t machineId, int32_t pid) {
  return (1ULL << 63) |
      fnv1a64(fmt::format("kineto.proc:{}:{}", machineId, pid));
}

uint64_t computeThreadTrackUuid(uint64_t processUuid, int32_t tid) {
  return (1ULL << 63) |
      fnv1a64(fmt::format("kineto.thread:{}:{}", processUuid, tid));
}

uint64_t sampleMonotonicBootTimeNs() {
#if defined(__linux__) && defined(CLOCK_BOOTTIME)
  timespec ts{};
  if (::clock_gettime(CLOCK_BOOTTIME, &ts) == 0 && ts.tv_sec >= 0 &&
      ts.tv_nsec >= 0) {
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
        static_cast<uint64_t>(ts.tv_nsec);
  }
#endif
  const auto count = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  return count > 0 ? static_cast<uint64_t>(count) : uint64_t{0};
}

void stampAdminPacketHeader(
    perfetto::protos::pbzero::TracePacket* packet,
    uint32_t machineId) {
  packet->set_trusted_packet_sequence_id(kServicePacketSequenceId);
  if (machineId != 0) {
    packet->set_machine_id(machineId);
  }
}

void emitSystemInfoPacket(
    perfetto::protos::pbzero::Trace& trace,
    uint32_t machineId) {
  auto* packet = trace.add_packet();
  stampAdminPacketHeader(packet, machineId);
  auto* info = packet->set_system_info();

#if defined(__unix__) || defined(__APPLE__)
  struct utsname uts{};
  if (::uname(&uts) == 0) {
    auto* u = info->set_utsname();
    u->set_sysname(uts.sysname);
    u->set_version(uts.version);
    u->set_release(uts.release);
    u->set_machine(uts.machine);
  }
  const long pageSize = ::sysconf(_SC_PAGESIZE);
  if (pageSize > 0) {
    info->set_page_size(static_cast<uint32_t>(pageSize));
#if defined(_SC_PHYS_PAGES)
    const long physPages = ::sysconf(_SC_PHYS_PAGES);
    if (physPages > 0) {
      info->set_system_ram_bytes(
          static_cast<uint64_t>(physPages) * static_cast<uint64_t>(pageSize));
    }
#elif defined(__APPLE__)
    uint64_t memBytes = 0;
    size_t memLen = sizeof(memBytes);
    if (::sysctlbyname("hw.memsize", &memBytes, &memLen, nullptr, 0) == 0 &&
        memBytes > 0) {
      info->set_system_ram_bytes(memBytes);
    }
#endif
  }
  const long numCpus = ::sysconf(_SC_NPROCESSORS_CONF);
  if (numCpus > 0) {
    info->set_num_cpus(static_cast<uint32_t>(numCpus));
  }
#elif defined(_WIN32)
  SYSTEM_INFO sysInfo{};
  ::GetSystemInfo(&sysInfo);
  if (sysInfo.dwPageSize > 0) {
    info->set_page_size(static_cast<uint32_t>(sysInfo.dwPageSize));
  }
  if (sysInfo.dwNumberOfProcessors > 0) {
    info->set_num_cpus(static_cast<uint32_t>(sysInfo.dwNumberOfProcessors));
  }
  MEMORYSTATUSEX memStatus{};
  memStatus.dwLength = sizeof(memStatus);
  if (::GlobalMemoryStatusEx(&memStatus) != 0 && memStatus.ullTotalPhys > 0) {
    info->set_system_ram_bytes(memStatus.ullTotalPhys);
  }
#endif

  const std::time_t nowSec = std::time(nullptr);
  std::tm localTm{};
#if defined(_WIN32)
  if (::localtime_s(&localTm, &nowSec) == 0) {
    long tzSec = 0;
    if (::_get_timezone(&tzSec) == 0) {
      long dstSec = 0;
      if (localTm.tm_isdst > 0 && ::_get_dstbias(&dstSec) != 0) {
        dstSec = 0;
      }
      info->set_timezone_off_mins(static_cast<int32_t>(-(tzSec + dstSec) / 60));
    }
  }
#else
  if (::localtime_r(&nowSec, &localTm) != nullptr) {
    info->set_timezone_off_mins(static_cast<int32_t>(localTm.tm_gmtoff / 60));
  }
#endif
}

void emitDefaultTraceUuidPacket(
    perfetto::protos::pbzero::Trace& trace,
    uint32_t machineId,
    uint32_t producerSequenceId,
    uint64_t realtimeSampleNs) {
  auto* packet = trace.add_packet();
  stampAdminPacketHeader(packet, machineId);
  const std::string seed = fmt::format(
      "kineto.uuid:{}:{}:{}:{}",
      machineId,
      libkineto::processId(),
      producerSequenceId,
      realtimeSampleNs);
  const uint64_t msb = fnv1a64(seed);
  const uint64_t lsb = fnv1a64(seed + ":lsb");
  auto* uuid = packet->set_trace_uuid();
  uuid->set_msb(static_cast<int64_t>(msb));
  uuid->set_lsb(static_cast<int64_t>(lsb));
}

std::vector<uint8_t> buildTracePreamble(
    uint32_t machineId,
    uint64_t* outRealtimeSampleNs) {
  using BuiltinClock = perfetto::protos::pbzero::BuiltinClock;
  protozero::HeapBuffered<perfetto::protos::pbzero::Trace> trace;

  uint64_t realtimeSampleNs = 0;
  {
    auto* packet = trace->add_packet();
    stampAdminPacketHeader(packet, machineId);
    packet->set_timestamp_clock_id(BuiltinClock::BUILTIN_CLOCK_BOOTTIME);

    auto* snapshot = packet->set_clock_snapshot();
    snapshot->set_primary_trace_clock(BuiltinClock::BUILTIN_CLOCK_BOOTTIME);
    const auto addClock = [&](BuiltinClock clockId, uint64_t timestampNs) {
      auto* clk = snapshot->add_clocks();
      clk->set_clock_id(clockId);
      clk->set_timestamp(timestampNs);
    };

    bool emittedPosixSnapshot = false;
#if defined(__linux__)
    struct ClockSpec {
      clockid_t posixId{};
      BuiltinClock protoId{};
      timespec ts{};
      bool ok{false};
    };
    std::array<ClockSpec, 6> clocks = {{
        {.posixId = CLOCK_BOOTTIME,
         .protoId = BuiltinClock::BUILTIN_CLOCK_BOOTTIME},
        {.posixId = CLOCK_REALTIME_COARSE,
         .protoId = BuiltinClock::BUILTIN_CLOCK_REALTIME_COARSE},
        {.posixId = CLOCK_MONOTONIC_COARSE,
         .protoId = BuiltinClock::BUILTIN_CLOCK_MONOTONIC_COARSE},
        {.posixId = CLOCK_REALTIME,
         .protoId = BuiltinClock::BUILTIN_CLOCK_REALTIME},
        {.posixId = CLOCK_MONOTONIC,
         .protoId = BuiltinClock::BUILTIN_CLOCK_MONOTONIC},
        {.posixId = CLOCK_MONOTONIC_RAW,
         .protoId = BuiltinClock::BUILTIN_CLOCK_MONOTONIC_RAW},
    }};
    for (auto& clock : clocks) {
      clock.ok = (::clock_gettime(clock.posixId, &clock.ts) == 0) &&
          clock.ts.tv_sec >= 0 && clock.ts.tv_nsec >= 0;
    }
    if (clocks[0].ok && clocks[3].ok) {
      for (const auto& clock : clocks) {
        if (!clock.ok) {
          continue;
        }
        const uint64_t ns =
            static_cast<uint64_t>(clock.ts.tv_sec) * 1'000'000'000ULL +
            static_cast<uint64_t>(clock.ts.tv_nsec);
        if (clock.protoId == BuiltinClock::BUILTIN_CLOCK_REALTIME) {
          realtimeSampleNs = ns;
        }
        addClock(clock.protoId, ns);
      }
      emittedPosixSnapshot = true;
    }
#endif
    if (!emittedPosixSnapshot) {
      const uint64_t boot0 = sampleMonotonicBootTimeNs();
      const auto wall = std::chrono::system_clock::now();
      const uint64_t boot1 = sampleMonotonicBootTimeNs();
      const uint64_t bootNs = boot0 + ((boot1 - boot0) / 2);
      const auto wallCount =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              wall.time_since_epoch())
              .count();
      realtimeSampleNs =
          wallCount > 0 ? static_cast<uint64_t>(wallCount) : uint64_t{0};

      // Emit only BOOTTIME (primary trace clock) and REALTIME (Kineto event
      // clock). Do not alias the same sample onto BUILTIN_CLOCK_MONOTONIC,
      // which diverges from BOOTTIME after system suspend.
      addClock(BuiltinClock::BUILTIN_CLOCK_BOOTTIME, bootNs);
      addClock(BuiltinClock::BUILTIN_CLOCK_REALTIME, realtimeSampleNs);
    }
  }

  if (outRealtimeSampleNs != nullptr) {
    *outRealtimeSampleNs = realtimeSampleNs;
  }

  emitSystemInfoPacket(*trace.get(), machineId);
  return trace.SerializeAsArray();
}

// ---------------------------------------------------------------------
// Structured GPU render-stage emission
// ---------------------------------------------------------------------

// Per-stage iids for `InternedGpuRenderStageSpecification`.
// Iids 1-4 cover the stage categories that describe real hardware work
// (kernel, memcpy, memset, collective). Iids 5 and 6 carve out a
// dedicated "User Annotation" stage + HW queue pair (see
// `kGpuUserAnnotationStageIid` / `kGpuUserAnnotationHwQueueIid`).
// `Other` sits last so it can be removed without renumbering anything
// above it, once generic GPU track events give the records that use it a
// place of their own. Per-channel HW queue iids start at offset 8 (see
// `nextHwQueueIid_` in the header) so they never collide with the
// fixed-lane stage descriptors above.
constexpr uint64_t kGpuKernelStageIid = 1;
constexpr uint64_t kGpuMemcpyStageIid = 2;
constexpr uint64_t kGpuMemsetStageIid = 3;
constexpr uint64_t kGpuCommunicationStageIid = 4;
constexpr uint64_t kGpuUserAnnotationStageIid = 5;
constexpr uint64_t kGpuUserAnnotationHwQueueIid = 6;
constexpr uint64_t kGpuOtherStageIid = 7;
// `InternedGraphicsContext` has its own iid namespace independent of
// the stage-spec iids above — both start at 1.
constexpr uint64_t kGpuGraphicsContextIid = 1;

// Stable `InternedComputeArgName` iids for the curated launch args.
//
// Stability criterion: an arg gets a stable iid ONLY when a known
// consumer special-cases its name:
//   - GPU compute / occupancy panels — read grid/workgroup/thread counts,
//     registers/shared-mem, the `occupancy_limit_*` set, the two
//     `sm__maximum_warps_*` theoretical-occupancy values, and
//     process_name/process_id by name.
//   - `dev.perfetto.GpuByProcess` — reads `device`, `stream`, and
//     `context` to build the per-process → device → context → stream
//     track tree.
// Everything else flows through the dynamic compute-arg fallback (see
// `KernelLaunchInfo::remaining`): trace_processor turns every
// `ExtraComputeArg` into an identically-keyed slice arg regardless of
// iid, so a stable iid buys nothing for args no consumer reads — it only
// burns a per-sequence static-emission.
//
// iids are NOT a wire contract: consumers always resolve an arg by its
// interned name (never by the raw iid number), so this enum can be
// renumbered freely — relying on a specific iid value would be a bug.
// Keep it gap-free; the companion `kGpuComputeArgNames` table is the
// single source of truth for (iid → wire name) and must stay in sync.
// Underlying type matches the wire type (`set_iid(uint64_t)`).
// @lint-ignore CLANGTIDY performance-enum-size
enum class ComputeArgIid : uint64_t {
  WorkgroupSize = 1,
  GridSize = 2,
  ThreadCount = 3,
  SharedMemDynamic = 4,
  RegistersPerThread = 5,
  OccupancyLimitBlocks = 6,
  OccupancyLimitRegisters = 7,
  OccupancyLimitSharedMem = 8,
  OccupancyLimitWarps = 9,
  OccupancyLimitBarriers = 10,
  SmMaximumWarpsPerActiveCyclePct = 11,
  SmMaximumWarpsAvgPerActiveCycle = 12,
  ProcessName = 13,
  ProcessId = 14,
  Device = 15,
  Stream = 16,
  Context = 17,
  // TODO: add stable iids for `waves_per_multiprocessor`,
  // `shared_mem_static`, and `shared_mem_config_size` once kineto surfaces
  // them — they meet the stability criterion above.
};

struct GpuComputeArgName {
  ComputeArgIid iid;
  const char* name;
};
constexpr GpuComputeArgName kGpuComputeArgNames[] = {
    {.iid = ComputeArgIid::WorkgroupSize, .name = "workgroup_size"},
    {.iid = ComputeArgIid::GridSize, .name = "grid_size"},
    {.iid = ComputeArgIid::ThreadCount, .name = "thread_count"},
    {.iid = ComputeArgIid::SharedMemDynamic, .name = "shared_mem_dynamic"},
    {.iid = ComputeArgIid::RegistersPerThread, .name = "registers_per_thread"},
    {.iid = ComputeArgIid::OccupancyLimitBlocks,
     .name = "occupancy_limit_blocks"},
    {.iid = ComputeArgIid::OccupancyLimitRegisters,
     .name = "occupancy_limit_registers"},
    {.iid = ComputeArgIid::OccupancyLimitSharedMem,
     .name = "occupancy_limit_shared_mem"},
    {.iid = ComputeArgIid::OccupancyLimitWarps,
     .name = "occupancy_limit_warps"},
    {.iid = ComputeArgIid::OccupancyLimitBarriers,
     .name = "occupancy_limit_barriers"},
    {.iid = ComputeArgIid::SmMaximumWarpsPerActiveCyclePct,
     .name = "sm__maximum_warps_per_active_cycle_pct"},
    {.iid = ComputeArgIid::SmMaximumWarpsAvgPerActiveCycle,
     .name = "sm__maximum_warps_avg_per_active_cycle"},
    {.iid = ComputeArgIid::ProcessName, .name = "process_name"},
    {.iid = ComputeArgIid::ProcessId, .name = "process_id"},
    {.iid = ComputeArgIid::Device, .name = "device"},
    {.iid = ComputeArgIid::Stream, .name = "stream"},
    {.iid = ComputeArgIid::Context, .name = "context"},
};

// Append one `ExtraComputeArg` to `parent`, naming it via the
// `ComputeArgIid` enum + carrying a uint / double value. Templated
// on the parent message type so the same helper serves both
// per-launch `launch.args` (parent =
// `GpuRenderStageEvent_ComputeKernelLaunch`) and per-record
// `InternedComputeKernel.extra` (parent =
// `InternedComputeKernel`); both expose an `add_args()` returning
// `GpuRenderStageEvent_ExtraComputeArg*`.
template <typename Parent>
void addComputeArgUint(Parent* parent, ComputeArgIid iid, uint64_t value) {
  auto* arg = parent->add_args();
  arg->set_name_iid(static_cast<uint64_t>(iid));
  arg->set_uint_value(value);
}
template <typename Parent>
void addComputeArgDouble(Parent* parent, ComputeArgIid iid, double value) {
  auto* arg = parent->add_args();
  arg->set_name_iid(static_cast<uint64_t>(iid));
  arg->set_double_value(value);
}
template <typename Parent>
void addComputeArgString(
    Parent* parent,
    ComputeArgIid iid,
    const std::string& value) {
  auto* arg = parent->add_args();
  arg->set_name_iid(static_cast<uint64_t>(iid));
  arg->set_string_value(value);
}

// Append one `ExtraComputeArg` for a fallback metadata key, naming it
// via a dynamically-interned `name_iid` (not a `ComputeArgIid`) and
// picking the `ExtraComputeArg` value type from the JSON value.
// `ExtraComputeArg` only carries uint / double / string, so signed
// integers widen to double (avoids the unsigned wrap a `uint_value` would
// produce) and anything non-scalar (array / object) is serialized back to
// a JSON string — the same lossy-but-lossless-of-information fallback the
// debug-annotation path uses for nested values.
template <typename Parent>
void addFallbackComputeArg(
    Parent* parent,
    uint64_t nameIid,
    const nlohmann::json& value) {
  auto* arg = parent->add_args();
  arg->set_name_iid(nameIid);
  if (value.is_number_unsigned()) {
    arg->set_uint_value(value.get<uint64_t>());
  } else if (value.is_number_integer()) {
    arg->set_double_value(static_cast<double>(value.get<int64_t>()));
  } else if (value.is_number_float()) {
    arg->set_double_value(value.get<double>());
  } else if (value.is_boolean()) {
    arg->set_uint_value(value.get<bool>() ? 1u : 0u);
  } else if (value.is_string()) {
    arg->set_string_value(value.get<std::string>());
  } else {
    arg->set_string_value(value.dump());
  }
}

// Emit the static GPU interned descriptors (graphics context + the
// three stage specs) into an `InternedData` block. Idempotent within a
// sequence: gated by `state.gpuStaticInternedEmitted`. Callers must
// invoke this before emitting any `GpuRenderStageEvent` referencing
// `kGpuGraphicsContextIid` or any of the stage iids.
void emitGpuStaticInternedData(
    perfetto::protos::pbzero::InternedData& interned,
    KinetoIncrementalState& state,
    perfetto::protos::pbzero::InternedGraphicsContext_Api graphicsContextApi) {
  if (state.gpuStaticInternedEmitted) {
    return;
  }
  state.gpuStaticInternedEmitted = true;

  auto* ctx = interned.add_graphics_contexts();
  ctx->set_iid(kGpuGraphicsContextIid);
  ctx->set_pid(libkineto::processId());
  // `graphicsContextApi` is resolved once in `handleTraceStart` from
  // the GPU device name (see `PerfettoTraceLogger::graphicsContextApi_`).
  // `UNDEFINED` is the default when detection can't tell — emitting
  // it explicitly is equivalent to leaving the field unset.
  ctx->set_api(graphicsContextApi);

  using Cat = perfetto::protos::pbzero::
      InternedGpuRenderStageSpecification_RenderStageCategory;
  auto* kernel = interned.add_gpu_specifications();
  kernel->set_iid(kGpuKernelStageIid);
  kernel->set_name("Kernel");
  kernel->set_category(Cat::COMPUTE);

  auto* memcpy = interned.add_gpu_specifications();
  memcpy->set_iid(kGpuMemcpyStageIid);
  memcpy->set_name("MemoryTransfer");
  memcpy->set_category(Cat::OTHER);

  auto* memset = interned.add_gpu_specifications();
  memset->set_iid(kGpuMemsetStageIid);
  memset->set_name("MemorySet");
  memset->set_category(Cat::OTHER);

  auto* communication = interned.add_gpu_specifications();
  communication->set_iid(kGpuCommunicationStageIid);
  communication->set_name("Collective");
  communication->set_category(Cat::OTHER);

  auto* other = interned.add_gpu_specifications();
  other->set_iid(kGpuOtherStageIid);
  other->set_name("Other");
  other->set_category(Cat::OTHER);

  // GPU annotations with a valid device/resource pair are emitted as native
  // TrackEvent ranges on process-scoped logical queues. Keep this fixed stage
  // and queue only as a fallback for annotations whose queue cannot be
  // resolved.
  auto* userAnnotationStage = interned.add_gpu_specifications();
  userAnnotationStage->set_iid(kGpuUserAnnotationStageIid);
  userAnnotationStage->set_name("UserAnnotation");
  userAnnotationStage->set_category(Cat::OTHER);

  auto* userAnnotationQueue = interned.add_gpu_specifications();
  userAnnotationQueue->set_iid(kGpuUserAnnotationHwQueueIid);
  userAnnotationQueue->set_name("User Annotation");
  userAnnotationQueue->set_category(Cat::OTHER);

  // Emit `InternedComputeArgName` entries via the typed
  // `GpuInternedData::add_compute_arg_names()` extension setter. Each
  // launch.args entry on a `GpuRenderStageEvent` references one of these
  // via `name_iid`. Inline `set_name(string)` on `ExtraComputeArg` is
  // not honored — arg names must be resolved through this interning
  // table.
  auto& gpuInterned =
      static_cast<perfetto::protos::pbzero::GpuInternedData&>(interned);
  for (const auto& arg : kGpuComputeArgNames) {
    auto* argName = gpuInterned.add_compute_arg_names();
    argName->set_iid(static_cast<uint64_t>(arg.iid));
    argName->set_name(arg.name);
  }
}

// Typed launch metadata from kineto.
// Keys mirror the metadata kineto exposes for CUDA / HIP launches; each field
// is emitted as a stable `ComputeArgIid` arg (see `kGpuComputeArgNames`).
struct KernelLaunchInfo {
  std::optional<std::array<uint32_t, 3>> gridDim; // from "grid"
  std::optional<std::array<uint32_t, 3>> blockDim; // from "block"
  std::optional<uint64_t> device;
  std::optional<uint64_t> stream;
  // Non-negative logical stream id from `"stream"` metadata. Kept separate from
  // `stream` so negative sentinels (e.g. `-1`) don't clamp to logical Stream
  // #0.
  std::optional<int64_t> logicalStream;
  std::optional<uint64_t> registersPerThread;
  std::optional<uint64_t> sharedMemDynamic; // kineto "shared memory"
  std::optional<uint64_t> occupancyLimitBlocks;
  std::optional<uint64_t> occupancyLimitRegisters;
  std::optional<uint64_t> occupancyLimitSharedMem;
  std::optional<uint64_t> occupancyLimitWarps;
  std::optional<uint64_t> occupancyLimitBarriers;
  // Set when kineto reports a negative `est. achieved occupancy %` sentinel
  // (e.g. -100 on invalid device id or cudaOcc failure), indicating that the
  // zeroed `blockLimit*` fields are failure sentinels rather than measurements.
  bool occupancyFailed{false};
  std::optional<double>
      maxWarpsPerCyclePct; // kineto "est. achieved occupancy %"
  std::optional<double> maxWarpsAvgPerCycle; // kineto "warps per SM"
  std::optional<uint32_t> channel;
  // The hardware queue name a producer supplied outright, for a device that
  // reports no queue id. Both the display name and the key the queue interns
  // under.
  std::optional<std::string> hwQueueName;
  // Process-local ROCm queue ID (kineto "hsa_queue"). Drives the
  // `hw_queue_iid`; also left in `remaining` for the dynamic fallback.
  std::optional<uint64_t> hsaQueue;
  // CUDA context id (kineto "context") — distinct from the per-process
  // graphics-context interning ref set on `GpuRenderStageEvent.context`.
  std::optional<uint64_t> context;
  // Top-level metadata keys with no stable `ComputeArgIid` mapping —
  // the dynamic-fallback bucket. This is both the safety net for
  // unmodeled keys (e.g. peer-to-peer memcpy's `fromDevice` / `inDevice` /
  // `toDevice` and `fromContext` / `inContext` / `toContext`) AND where
  // the deliberately-demoted fields land: `channel` / `channel_type`,
  // `queued`, `graph id` / `graph node id`, `bytes`, and the
  // `allocated*PerBlock` occupancy values (hoisted out of the nested
  // `occupancy` dict). Emitted as dynamically-interned `ExtraComputeArg`s,
  // the same way the op/slice path routes unmodeled keys to
  // `debug_annotations`.
  nlohmann::json remaining;
};

struct GpuLaunchMetadataHooks {
  std::function<std::optional<std::string>(std::string_view, int64_t)>
      resolveHwQueueName;
  std::function<bool(ActivityType, std::string_view)> shouldDropRawJson;
  std::function<bool(ActivityType, std::string_view)> isKnownRawJson;
};

class GpuLaunchMetadataVisitor final : public ITypedMetadataVisitor {
 public:
  GpuLaunchMetadataVisitor(
      KernelLaunchInfo& info,
      ActivityType activityType,
      std::set<std::string>& jsonFallbackFields,
      const GpuLaunchMetadataHooks& hooks)
      : info_(info),
        activityType_(activityType),
        jsonFallbackFields_(jsonFallbackFields),
        hooks_(hooks) {}

  [[nodiscard]] bool sawJsonFallbackField() const {
    return sawJsonFallbackField_;
  }

 protected:
  void visitValue(const MetadataField<int64_t>& field, int64_t value) override {
    if (field.name == CudaMetadataFields::kDevice.name) {
      info_.device = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kStream.name) {
      info_.stream = toU64Clamped(value);
      if (value >= 0) {
        info_.logicalStream = value;
      }
    } else if (field.name == CudaMetadataFields::kSharedMemory.name) {
      info_.sharedMemDynamic = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kBlockLimitBlocks.name) {
      info_.occupancyLimitBlocks = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kBlockLimitRegs.name) {
      info_.occupancyLimitRegisters = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kBlockLimitSharedMem.name) {
      info_.occupancyLimitSharedMem = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kBlockLimitWarps.name) {
      info_.occupancyLimitWarps = toU64Clamped(value);
    } else if (field.name == CudaMetadataFields::kBlockLimitBarriers.name) {
      info_.occupancyLimitBarriers = toU64Clamped(value);
    } else if (
        field.name == CudaMetadataFields::kEstAchievedOccupancyPercent.name) {
      if (value < 0) {
        info_.occupancyFailed = true;
      } else {
        info_.maxWarpsPerCyclePct = static_cast<double>(value);
      }
    } else if (
        field.name == CudaMetadataFields::kActiveBlocksPerMultiprocessor.name) {
      // Derived; consumers can recompute it from the occupancy limits.
    } else if (auto customQueue = hooks_.resolveHwQueueName
                   ? hooks_.resolveHwQueueName(field.name, value)
                   : std::nullopt;
               customQueue.has_value()) {
      info_.hwQueueName = std::move(*customQueue);
      // Drives `hw_queue_iid` and is not promoted to a stable arg, so it is
      // also left in `remaining` to stay readable on the slice.
      addRemaining(field.name, value);
    } else {
      addRemaining(field.name, value);
    }
  }

  void visitValue(const MetadataField<double>& field, double value) override {
    if (field.name == CudaMetadataFields::kWarpsPerSm.name) {
      // `warpsPerSm` is +inf when smCount == 0 (e.g. missing device props);
      // skip non-finite / negative sentinels rather than emitting garbage or
      // hitting UB.
      if (std::isfinite(value) && value >= 0.0) {
        info_.maxWarpsAvgPerCycle = value;
      }
    } else {
      addRemaining(field.name, value);
    }
  }

  void visitValue(const MetadataField<uint64_t>& field, uint64_t value)
      override {
    if (field.name == CudaMetadataFields::kCorrelation.name) {
      // Correlation id rides `GpuRenderStageEvent.event_id`.
      return;
    }
    if (field.name == CudaMetadataFields::kContext.name) {
      info_.context = value;
    } else if (field.name == CudaMetadataFields::kRegistersPerThread.name) {
      info_.registersPerThread = value;
    } else if (field.name == CudaMetadataFields::kChannel.name) {
      info_.channel = toU32Clamped(value);
      addRemaining(field.name, value);
    } else if (field.name == RocmMetadataFields::kSharedMemory.name) {
      info_.sharedMemDynamic = value;
    } else if (field.name == RocmMetadataFields::kHsaQueue.name) {
      // Kineto encodes "no HSA queue" (e.g. ROCm SDMA memcpys) as 0; leave
      // `hsaQueue` unset so those copies stay keyed per HIP stream instead of
      // colliding on a single queue-0 lane.
      if (value != 0) {
        info_.hsaQueue = value;
        addRemaining(field.name, value);
      }
    } else {
      addRemaining(field.name, value);
    }
  }

  void visitValue(const MetadataField<bool>& field, bool value) override {
    addRemaining(field.name, value);
  }

  void visitValue(
      const MetadataField<std::string>& field,
      std::string_view value) override {
    if (field.name == CudaMetadataFields::kLimitingFactors.name) {
      return; // Derived; consumers can recompute it from the occupancy limits.
    }
    addRemaining(field.name, std::string{value});
  }

  void visitValue(
      const MetadataField<std::vector<int64_t>>& field,
      const std::vector<int64_t>& value) override {
    if (field.name == CudaMetadataFields::kGrid.name) {
      info_.gridDim = toDim3(value);
    } else if (field.name == CudaMetadataFields::kBlock.name) {
      info_.blockDim = toDim3(value);
    } else {
      // Unmodeled vector: serialize into the fallback bucket like any
      // non-scalar (the emit path dumps it to a string arg).
      addRemaining(field.name, value);
    }
  }

  void visitValue(
      const MetadataField<std::vector<std::string>>& field,
      const std::vector<std::string>& value) override {
    addRemaining(field.name, value);
  }
  void visitValue(const MetadataField<RawJson>& field, const RawJson& value)
      override {
    if (hooks_.shouldDropRawJson &&
        hooks_.shouldDropRawJson(activityType_, field.name)) {
      return;
    }
    addRemaining(field.name, value.value);
    if (!hooks_.isKnownRawJson ||
        !hooks_.isKnownRawJson(activityType_, field.name)) {
      recordJsonFallbackField(field.name);
    }
  }
  void visitValue(
      const MetadataField<InputShapes>& field,
      const InputShapes& value) override {
    std::string shapes;
    internal::JsonTypedMetadataVisitor::appendArray(shapes, value);
    addRemaining(field.name, shapes);
    recordJsonFallbackField(field.name);
  }
  void visitUnsupported(std::string_view name) override {
    recordJsonFallbackField(name);
  }
  // Nested dicts (e.g. `occupancy`) are flattened: children flow as ordinary
  // fields.
  void beginDict(std::string_view /*name*/) override {}
  void endDict() override {}

 private:
  void recordJsonFallbackField(std::string_view name) {
    if (jsonFallbackFields_.insert(std::string{name}).second) {
      sawJsonFallbackField_ = true;
    }
  }

  void addRemaining(std::string_view name, int64_t value) {
    if (value >= 0) {
      info_.remaining[std::string{name}] = static_cast<uint64_t>(value);
    } else {
      info_.remaining[std::string{name}] = value;
    }
  }
  template <typename T>
  void addRemaining(std::string_view name, const T& value) {
    info_.remaining[std::string{name}] = value;
  }

  // First three components, trailing dims default 1.
  static std::array<uint32_t, 3> toDim3(const std::vector<int64_t>& v) {
    std::array<uint32_t, 3> out = {1, 1, 1};
    for (size_t i = 0; i < v.size() && i < 3; ++i) {
      out[i] = toU32Clamped(v[i]);
    }
    return out;
  }

  KernelLaunchInfo& info_;
  ActivityType activityType_;
  std::set<std::string>& jsonFallbackFields_;
  const GpuLaunchMetadataHooks& hooks_;
  bool sawJsonFallbackField_ = false;
};

// Emit a per-channel HW-queue spec into `interned`. The iid is
// pre-resolved by the caller (via `getOrCreateHwQueueIid`) so the
// underlying channel-key shape stays opaque here. `name` is the UI
// label (e.g. `"Channel #5"` when a globally-unique channel id is
// available, `"Stream #1"` when falling back to per-(device, stream)
// keying). Returns true if a new spec was emitted (caller may chain
// additional per-queue interned setup); false if the iid was already
// in the per-sequence emitted set.
bool emitGpuHwQueueSpecIfNew(
    perfetto::protos::pbzero::InternedData& interned,
    KinetoIncrementalState& state,
    uint64_t hwQueueIid,
    std::optional<uint64_t> hwQueueId,
    const std::string& name) {
  if (!state.gpuHwQueueInterned.insert(hwQueueIid).second) {
    return false;
  }
  using Cat = perfetto::protos::pbzero::
      InternedGpuRenderStageSpecification_RenderStageCategory;
  auto* spec = interned.add_gpu_specifications();
  spec->set_iid(hwQueueIid);
  if (hwQueueId) {
    spec->set_hw_queue_id(*hwQueueId);
  }
  spec->set_name(name);
  spec->set_category(Cat::COMPUTE);
  return true;
}

// The drain interval must be >= 1 or the maybeFlush modulo is undefined.
constexpr size_t clampDrainInterval(size_t drainEveryNEvents) {
  return drainEveryNEvents == 0 ? size_t{1} : drainEveryNEvents;
}

// Add one custom named UI group (`GpuCounterGroupSpec`) to a descriptor,
// listing the counter ids that belong to it. No-op for an empty id list. Flat,
// single-level grouping (perfetto has no nested counter groups).
void emitGpuCounterGroupSpec(
    perfetto::protos::pbzero::GpuCounterDescriptor* counterDesc,
    uint32_t groupId,
    const std::string& name,
    const std::vector<uint32_t>& counterIds) {
  if (counterIds.empty()) {
    return;
  }
  auto* group = counterDesc->add_counter_groups();
  group->set_group_id(groupId);
  group->set_name(name);
  for (uint32_t id : counterIds) {
    group->add_counter_ids(id);
  }
}

} // namespace

bool PerfettoTraceLogger::isPacketCompressionSupported() {
  return KINETO_HAS_PERFETTO_ZSTD != 0;
}

PerfettoTraceLogger::PerfettoTraceLogger(
    bool packet_compression_enabled,
    size_t drain_every_n_events)
    : packet_compression_enabled_(packet_compression_enabled),
      drainEveryNEvents_(clampDrainInterval(drain_every_n_events)) {
  if (drain_every_n_events == 0) {
    LOG(WARNING) << "PerfettoTraceLogger: drain_every_n_events was 0; clamped "
                    "to 1 to keep the drain interval valid.";
  }
  processUuid_ =
      computeProcessTrackUuid(perfettoMachineId(), libkineto::processId());
  profilerTrackUuid_ = nextUuid_++;
}

PerfettoTraceLogger::PerfettoTraceLogger(
    const std::string& traceFileName,
    bool packet_compression_enabled,
    size_t drain_every_n_events)
    : PerfettoTraceLogger(packet_compression_enabled, drain_every_n_events) {
  traceFileName_ = traceFileName;
  if (traceFileName_.empty()) {
    outputWriteFailed_ = true;
    writeError_ = std::make_error_code(std::errc::invalid_argument);
    LOG(ERROR) << "PerfettoTraceLogger: empty trace output filename";
  }
}

PerfettoTraceLogger::PerfettoTraceLogger(
    const char* traceFileName,
    bool packet_compression_enabled,
    size_t drain_every_n_events)
    : PerfettoTraceLogger(
          traceFileName ? std::string(traceFileName) : std::string(),
          packet_compression_enabled,
          drain_every_n_events) {}

uint64_t PerfettoTraceLogger::encodeRankEventId(uint64_t correlationId) const {
  if (correlationId == kNoCorrelationId) {
    return kNoCorrelationId;
  }
  return (correlationId << distributedIdentity_.rankBits) |
      distributedIdentity_.localRank;
}

bool PerfettoTraceLogger::initializeOutputStream(const std::string& filename) {
  if (outputFd_ >= 0) {
    closeOutputFd(outputFd_);
    outputFd_ = -1;
  }
  writer_.reset();
  openedOutputFileName_.clear();
  outputWriteFailed_ = false;
  writeError_.clear();
  finalized_ = false;

  errno = 0;
  outputFd_ = openOutputFd(filename.c_str());
  if (outputFd_ < 0) {
    outputWriteFailed_ = true;
    const int err = errno != 0 ? errno : EIO;
    writeError_ = std::error_code(err, std::generic_category());
    LOG(ERROR) << "PerfettoTraceLogger: failed to open output file "
               << filename
               // @lint-ignore CLANGTIDY facebook-hte-BadCall-strerror
               << ": " << std::strerror(err);
    return false;
  }
  outputFileName_ = filename;
  openedOutputFileName_ = filename;

  auto writer = std::make_unique<WriterState>();
  writer->sequenceId = allocateProducerSequenceId();
  writer->machineId = perfettoMachineId();

  const std::vector<uint8_t> preamble =
      buildTracePreamble(writer->machineId, &writer->realtimeSampleNs);
  errno = 0;
  if (!writeAll(
          outputFd_,
          reinterpret_cast<const char*>(preamble.data()),
          preamble.size())) {
    outputWriteFailed_ = true;
    writeError_ =
        std::error_code(errno != 0 ? errno : EIO, std::generic_category());
    closeOutputFd(outputFd_);
    outputFd_ = -1;
    std::error_code ec;
    std::filesystem::remove(openedOutputFileName_, ec);
    openedOutputFileName_.clear();
    outputFileName_.clear();
    return false;
  }

  writer_ = std::move(writer);
  return true;
}

void PerfettoTraceLogger::setOutputFileName(const std::string& jsonFileName) {
  // Replace a trailing `.json` with `.pftrace`, preserving any suffix
  // that follows.
  size_t pos = jsonFileName.rfind(".json");
  if (pos != std::string::npos) {
    std::string suffix = jsonFileName.substr(pos + 5);
    outputFileName_ = jsonFileName.substr(0, pos) + ".pftrace" + suffix;
  } else {
    outputFileName_ = jsonFileName + ".pftrace";
  }
}

std::string PerfettoTraceLogger::finalizeOutputFile(
    const std::string& jsonTraceFileName) {
  std::string tempFileName = openedOutputFileName_;
  // Derive the final .pftrace filename from the JSON trace filename.
  setOutputFileName(jsonTraceFileName);
  std::string finalFileName = getOutputFileName();
  flushAndCloseOutput();
  openedOutputFileName_.clear();
  if (outputWriteFailed_ || tempFileName.empty()) {
    if (!tempFileName.empty()) {
      std::error_code ec;
      std::filesystem::remove(tempFileName, ec);
    }
    LOG(WARNING) << "PerfettoTraceLogger: discarding incomplete Perfetto trace "
                 << finalFileName;
    return "";
  }
  if (tempFileName == finalFileName) {
    LOG(INFO) << "Wrote Perfetto trace to " << finalFileName;
    return finalFileName;
  }
  try {
    std::filesystem::rename(tempFileName, finalFileName);
    LOG(INFO) << "Wrote Perfetto trace to " << finalFileName;
  } catch (const std::filesystem::filesystem_error& e) {
    LOG(WARNING) << "Failed to rename Perfetto trace from " << tempFileName
                 << " to " << finalFileName << ": " << e.what();
    return "";
  }
  return finalFileName;
}

PerfettoTraceLogger::~PerfettoTraceLogger() {
  // Destructors must not let exceptions escape — flushing touches the
  // perfetto writer which can throw on internal errors.
  try {
    flushAndCloseOutput();
  } catch (const std::exception& e) {
    LOG(ERROR) << "PerfettoTraceLogger::~PerfettoTraceLogger: flush threw: "
               << e.what();
  } catch (...) {
    LOG(ERROR) << "PerfettoTraceLogger::~PerfettoTraceLogger: flush threw "
                  "unknown exception";
  }
  // If destroyed after `handleTraceStart` without finalizing, remove the
  // unfinished `.tmp` file so it is not left orphaned on disk.
  if (!traceFileName_.empty() && !openedOutputFileName_.empty()) {
    std::error_code removeEc;
    std::filesystem::remove(openedOutputFileName_, removeEc);
    openedOutputFileName_.clear();
  }
}

uint64_t PerfettoTraceLogger::getOrCreateThreadTrackUuid(
    int64_t deviceId,
    int64_t resourceId,
    int32_t threadId,
    uint64_t timestamp) {
  int32_t tid = threadId != 0 ? threadId : static_cast<int32_t>(resourceId);
  if (tid == INT_MIN) {
    tid = 0;
  } else if (tid < 0) {
    tid = std::abs(tid);
  }

  // A derived tid=0 means the thread id couldn't be resolved for this activity.
  // tid=0 can't back a Perfetto ThreadTrack (`tid ^ process_uuid` would collide
  // with the process track, and `MakeThreadTrack` DCHECKs tid != 0), and
  // dropping the activity would lose it entirely. Folding it onto the process's
  // main thread (tid == pid == deviceId, which is never zero) is the least-bad
  // option: the frame is preserved and attributed to a real track. (Earlier
  // dispatch already routes the other derived-tid-0 types, CUPTI OVERHEAD and
  // GPU_USER_ANNOTATION, to a GPU lane.)
  if (tid == 0) {
    tid = static_cast<int32_t>(deviceId);
  }

  // Keep the SDK thread identity for both custom tracks. A ThreadDescriptor
  // on the custom tracks would disable sibling merging.
  const uint64_t uuid = computeThreadTrackUuid(processUuid_, tid);

  auto pid = static_cast<int32_t>(deviceId);

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    if (!state->emittedTrackDescriptors.insert(uuid).second) {
      return;
    }
    auto packet = ctx.NewTracePacket();
    packet->set_timestamp(timestamp);
    if (!state->defaultsEmitted) {
      packet->set_timestamp_clock_id(kClockId);
    }
    auto* td = packet->set_track_descriptor();
    td->set_uuid(uuid);
    td->set_parent_uuid(processUuid_);
    auto* thread = td->set_thread();
    thread->set_pid(pid);
    thread->set_tid(tid);
    const auto nameIt = hostThreads_.find(resourceId);
    if (nameIt != hostThreads_.end()) {
      const auto& name = nameIt->second.name;
      if (!name.empty()) {
        thread->set_thread_name("Thread (" + name + ")");
      }
      // Propagate the libkineto-supplied sort hint (e.g. GPU streams
      // get pushed below CPU threads via the kExceedMaxPid offset).
      thread->set_legacy_sort_index(
          static_cast<int32_t>(nameIt->second.sortIndex));
    }
  });

  return uuid;
}

uint64_t PerfettoTraceLogger::getOrCreateHostTrackUuid(
    uint64_t threadTrackUuid,
    uint64_t timestamp,
    bool isAnnotation) {
  auto& tracks = hostTrackUuidsByThread_[threadTrackUuid];
  auto& uuid = isAnnotation ? tracks.annotations : tracks.calls;
  if (uuid == 0) {
    uuid = nextUuid_++;
  }
  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    if (!state->emittedTrackDescriptors.insert(uuid).second) {
      return;
    }
    auto packet = ctx.NewTracePacket();
    packet->set_timestamp(timestamp);
    if (!state->defaultsEmitted) {
      packet->set_timestamp_clock_id(kClockId);
    }
    auto* td = packet->set_track_descriptor();
    td->set_uuid(uuid);
    td->set_parent_uuid(threadTrackUuid);
    // Use Perfetto's unnamed-track label so the UI uses the thread name and
    // TID. An omitted name can instead take the name of the first slice.
    td->set_name("[NULL]");
    td->set_sibling_merge_behavior(
        perfetto::protos::pbzero::TrackDescriptor::
            SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
    td->set_sibling_merge_key("kineto.cpu");
  });
  return uuid;
}

uint64_t PerfettoTraceLogger::getOrAllocateOverheadTrackUuid(
    const std::string& name) {
  auto [it, inserted] = overheadTrackUuidByName_.try_emplace(name, 0);
  if (inserted) {
    it->second = nextUuid_++;
  }
  uint64_t trackUuid = it->second;
  trace([this, trackUuid](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    if (state->emittedTrackDescriptors.insert(profilerTrackUuid_).second) {
      auto packet = ctx.NewTracePacket();
      auto* td = packet->set_track_descriptor();
      td->set_uuid(profilerTrackUuid_);
      td->set_parent_uuid(processUuid_);
      td->set_name("PyTorch Profiler");
    }
    if (!state->emittedTrackDescriptors.insert(trackUuid).second) {
      return;
    }
    auto packet = ctx.NewTracePacket();
    auto* td = packet->set_track_descriptor();
    td->set_uuid(trackUuid);
    td->set_parent_uuid(profilerTrackUuid_);
    td->set_name("Overhead");
    td->set_sibling_merge_behavior(
        perfetto::protos::pbzero::TrackDescriptor::
            SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
    td->set_sibling_merge_key("kineto.overhead");
  });
  return trackUuid;
}

uint64_t PerfettoTraceLogger::emitPhysicalGpuRootDescriptor(
    TraceContext& ctx,
    int64_t gpuId) {
  const uint64_t gpuUuid = getOrCreateGenericGpuRootUuid(gpuId);
  auto* state = ctx.GetIncrementalState();
  emitTrackDescriptorIfNew(
      ctx,
      *state,
      gpuUuid,
      [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
        descriptor->set_name(genericGpuDisplayName(gpuId));
        setExplicitChildOrdering(descriptor);
        setGpuTrackDescriptor(descriptor, static_cast<int32_t>(gpuId));
        if (distributedIdentity_.isDistributed) {
          setRankDimension(descriptor, distributedIdentity_.rank);
        }
      });
  return gpuUuid;
}

uint64_t PerfettoTraceLogger::emitDeviceChainDescriptors(
    TraceContext& ctx,
    int64_t deviceId,
    bool emitUnregisteredRoot) {
  const auto deviceIt = devices_.find(deviceId);
  if (deviceIt == devices_.end()) {
    return 0;
  }
  auto* state = ctx.GetIncrementalState();

  // Collect the chain from this device up to the one that names no parent. A
  // producer that names a parent it never registered, or that forms a cycle,
  // stops the walk there. When `emitUnregisteredRoot` is true (or the missing
  // parent was declared in `deviceProperties`), record that root id so the
  // emitted hierarchy matches `rootDeviceId()`.
  std::vector<std::pair<int64_t, DeviceEntry*>> deviceChain;
  std::unordered_set<int64_t> visited;
  std::optional<int64_t> unregisteredRootId;
  int64_t cursorId = deviceId;
  DeviceEntry* cursor = &deviceIt->second;
  while (cursor != nullptr && visited.insert(cursorId).second) {
    deviceChain.emplace_back(cursorId, cursor);
    if (!cursor->parentDeviceId) {
      break;
    }
    cursorId = *cursor->parentDeviceId;
    const auto parentIt = devices_.find(cursorId);
    if (parentIt == devices_.end()) {
      if (cursorId >= 0 && cursorId <= std::numeric_limits<int32_t>::max() &&
          (emitUnregisteredRoot || gpuDisplayNames_.contains(cursorId))) {
        unregisteredRootId = cursorId;
      }
      break;
    }
    cursor = &parentIt->second;
  }

  // Outermost first, so a descriptor never names a parent the reader has not
  // seen, and so an enclosing uuid is allocated before the row below asks for
  // it. Each track is allocated on the first activity that needs a row
  // beneath it, so a device nothing draws on adds none.
  uint64_t parentUuid = 0;
  if (unregisteredRootId) {
    parentUuid = emitPhysicalGpuRootDescriptor(ctx, *unregisteredRootId);
  }
  std::reverse(deviceChain.begin(), deviceChain.end());
  for (const auto& [nodeId, node] : deviceChain) {
    if (parentUuid == 0 && !node->parentDeviceId.has_value() && nodeId >= 0 &&
        nodeId <= std::numeric_limits<int32_t>::max()) {
      node->trackUuid = emitPhysicalGpuRootDescriptor(ctx, nodeId);
      parentUuid = node->trackUuid;
      continue;
    }
    if (node->trackUuid == 0) {
      node->trackUuid = nextUuid_++;
    }
    const bool firstEmit =
        state->emittedTrackDescriptors.insert(node->trackUuid).second;
    const bool needsReparent = parentUuid != 0 &&
        !state->emittedTrackHasParent.contains(node->trackUuid);
    if (firstEmit || needsReparent) {
      auto packet = ctx.NewTracePacket();
      auto* td = packet->set_track_descriptor();
      td->set_uuid(node->trackUuid);
      if (parentUuid != 0) {
        td->set_parent_uuid(parentUuid);
        state->emittedTrackHasParent.insert(node->trackUuid);
      }
      td->set_name(
          node->name.empty() ? fmt::format("Device {}", nodeId) : node->name);
      // A reader orders the resource rows by rank only under an `EXPLICIT`
      // parent.
      setExplicitChildOrdering(td);
    }
    parentUuid = node->trackUuid;
  }
  return parentUuid;
}

uint64_t PerfettoTraceLogger::getOrAllocateResourceTrackUuid(
    int64_t deviceId,
    int64_t resourceId) {
  const auto deviceIt = devices_.find(deviceId);
  if (deviceIt == devices_.end()) {
    return 0;
  }
  DeviceEntry& device = deviceIt->second;
  const auto resourceIt = device.resources.find(resourceId);
  if (resourceIt == device.resources.end()) {
    return 0;
  }
  ResourceEntry& resource = resourceIt->second;
  if (resource.trackUuid == 0) {
    resource.trackUuid = nextUuid_++;
  }

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    // A resource is only ever described together with every device enclosing
    // it, so its own uuid being present means the whole chain is. A session
    // that attaches mid-trace has none of them and walks below.
    if (state->emittedTrackDescriptors.contains(resource.trackUuid)) {
      return;
    }

    const uint64_t deviceTrackUuid = emitDeviceChainDescriptors(ctx, deviceId);

    if (state->emittedTrackDescriptors.insert(resource.trackUuid).second) {
      auto packet = ctx.NewTracePacket();
      auto* td = packet->set_track_descriptor();
      td->set_uuid(resource.trackUuid);
      td->set_parent_uuid(deviceTrackUuid);
      td->set_name(resource.name);
      td->set_sibling_order_rank(static_cast<int32_t>(resource.sortIndex));
    }
  });

  return resource.trackUuid;
}

int64_t PerfettoTraceLogger::rootDeviceId(int64_t deviceId) const {
  std::unordered_set<int64_t> visited;
  while (visited.insert(deviceId).second) {
    const auto it = devices_.find(deviceId);
    if (it == devices_.end()) {
      break;
    }
    const auto& parentDeviceId = it->second.parentDeviceId;
    if (!parentDeviceId.has_value()) {
      break;
    }
    deviceId = *parentDeviceId;
  }
  return deviceId;
}

void PerfettoTraceLogger::emitResourceSlice(
    const ITraceActivity& activity,
    const std::string& category,
    const MetadataFieldFilter& skipField,
    const TrackEventExtensionWriter& writeExtension) {
  const uint64_t trackUuid = getOrAllocateResourceTrackUuid(
      activity.deviceId(), activity.resourceId());
  if (trackUuid == 0) {
    LOG_FIRST_N(WARNING, 5)
        << "PerfettoTraceLogger: dropping device activity with no registered "
        << "resource: deviceId=" << activity.deviceId()
        << ", resourceId=" << activity.resourceId()
        << ", name=" << activity.name();
    return;
  }
  emitBeginEvent<DeviceEventMetadataVisitor>(
      activity, trackUuid, category, skipField, writeExtension);
  emitEndEvent(activity, trackUuid);
}

// Map NVIDIA's `(computeMajor, computeMinor)` to a marketing
// architecture name, mirroring what consumers like NVIDIA's own
// nvprof / Nsight UI display. Returns an empty string for unknown
// pairs so the writer can drop the `architecture` field rather than
// guess.
//
// Covers Maxwell (5.x) through Blackwell (10.x). Pre-Maxwell
// architectures (Fermi 2.x, Kepler 3.x — there is no 4.x) are
// excluded intentionally; CUDA 11+ dropped support for those, and
// no current device producing kineto traces falls in that range.
namespace {

const char* nvidiaArchitectureForComputeCapability(int major, int minor) {
  switch (major) {
    case 5:
      return "Maxwell";
    case 6:
      return "Pascal";
    case 7:
      return minor >= 5 ? "Turing" : "Volta";
    case 8:
      return minor >= 9 ? "Ada Lovelace" : "Ampere";
    case 9:
      return "Hopper";
    case 10:
      return "Blackwell";
    default:
      return "";
  }
}

// The identity fields of one GPU. An empty field is left unset in the
// trace, so a consumer can tell "the producer didn't say" from a real
// value.
struct GpuIdentity {
  std::string name;
  std::string vendor;
  std::string architecture;
};

// Infer the Perfetto graphics context API for a single `deviceProperties`
// entry. Explicit non-NVIDIA/AMD `vendor` fields stay `UNDEFINED` so plugin
// accelerators are never misclassified. When `name` carries neither "NVIDIA"
// nor "AMD", ROCm-only `maxSharedMemoryPerMultiProcessor` resolves to `HIP`,
// and `computeMajor` resolves to `CUDA` only when paired with a CUDA-only
// property (`regsPerMultiprocessor`, `sharedMemPerBlockOptin`, or
// `sharedMemPerMultiprocessor`) so ROCm devices are never mislabelled NVIDIA.
perfetto::protos::pbzero::InternedGraphicsContext_Api resolveDeviceContextApi(
    const nlohmann::json& dev) {
  using ContextApi = perfetto::protos::pbzero::InternedGraphicsContext_Api;
  if (const auto vendorIt = dev.find("vendor");
      vendorIt != dev.end() && vendorIt->is_string()) {
    const auto& vendor = vendorIt->get_ref<const std::string&>();
    if (!vendor.empty()) {
      if (vendor.find("NVIDIA") != std::string::npos) {
        return ContextApi::CUDA;
      }
      if (vendor.find("AMD") != std::string::npos) {
        return ContextApi::HIP;
      }
      return ContextApi::UNDEFINED;
    }
  }
  if (const auto nameIt = dev.find("name");
      nameIt != dev.end() && nameIt->is_string()) {
    const auto& name = nameIt->get_ref<const std::string&>();
    if (name.find("NVIDIA") != std::string::npos) {
      return ContextApi::CUDA;
    }
    if (name.find("AMD") != std::string::npos) {
      return ContextApi::HIP;
    }
  }
  if (dev.contains("maxSharedMemoryPerMultiProcessor")) {
    return ContextApi::HIP;
  }
  if (const auto majorIt = dev.find("computeMajor"); majorIt != dev.end() &&
      majorIt->is_number_integer() &&
      (dev.contains("regsPerMultiprocessor") ||
       dev.contains("sharedMemPerBlockOptin") ||
       dev.contains("sharedMemPerMultiprocessor"))) {
    return ContextApi::CUDA;
  }
  return ContextApi::UNDEFINED;
}

// Resolve one device's identity from its `deviceProperties` entry using that
// entry's own resolved graphics API. Entries whose API is `UNDEFINED` preserve
// their explicit `vendor` and `architecture` fields verbatim.
GpuIdentity resolveGpuIdentity(
    const nlohmann::json& dev,
    perfetto::protos::pbzero::InternedGraphicsContext_Api api) {
  using ContextApi = perfetto::protos::pbzero::InternedGraphicsContext_Api;
  const auto getStringValue = [&dev](const char* key) -> std::string {
    const auto it = dev.find(key);
    if (it == dev.end() || !it->is_string()) {
      return {};
    }
    return it->get<std::string>();
  };

  GpuIdentity id{
      .name = getStringValue("name"),
      .vendor = {},
      .architecture = {},
  };

  switch (api) {
    case ContextApi::CUDA: {
      id.vendor = "NVIDIA";
      const auto major = dev.find("computeMajor");
      const auto minor = dev.find("computeMinor");
      if (major != dev.end() && major->is_number_integer() &&
          minor != dev.end() && minor->is_number_integer()) {
        // Empty for a compute capability this build does not name.
        id.architecture = nvidiaArchitectureForComputeCapability(
            major->get<int>(), minor->get<int>());
      }
      break;
    }
    case ContextApi::HIP:
      id.vendor = "AMD";
      break;
    case ContextApi::UNDEFINED:
    case ContextApi::OPEN_GL:
    case ContextApi::VULKAN:
    case ContextApi::OPEN_CL:
      id.vendor = getStringValue("vendor");
      id.architecture = getStringValue("architecture");
      break;
  }
  return id;
}

// The `deviceProperties` key naming the device this one is a part of. An entry
// that carries it describes a piece of hardware inside another device rather
// than a device of its own.
constexpr const char* kParentDeviceIdKey = "parentId";

// Read one integer field of a `deviceProperties` entry.
std::optional<int64_t> deviceIntField(
    const nlohmann::json& dev,
    const char* key) {
  const auto it = dev.find(key);
  if (it == dev.end() || !it->is_number_integer()) {
    return std::nullopt;
  }
  return it->get<int64_t>();
}

// The `deviceProperties` entries of the top-level devices, each at the position
// of its `id`, with null for an id no entry claims. Perfetto reads
// `GpuInfo.gpus` by position as the `gpu_id` that device tracks carry, and
// those tracks use the device's own id, which need not be its position in the
// listing: a process that sees only device 3 lists it first. Entries without an
// `id` take the positions no `id` claims, in listing order.
std::vector<const nlohmann::json*> gpuInfoEntriesById(
    const nlohmann::json& deviceProps) {
  // Guards against a bogus id only. Positions below the highest id must exist
  // for Perfetto to resolve that id, so a sparse listing pays one empty entry
  // (about 2 bytes) per unclaimed position; the list never grows past the
  // highest id present.
  constexpr int64_t kMaxGpuId = 1024;
  std::vector<const nlohmann::json*> entries;
  std::vector<const nlohmann::json*> entriesWithoutId;
  for (const auto& dev : deviceProps) {
    // A device that is part of another one is not a GPU in its own right;
    // it exists to group the work of the device above it.
    if (!dev.is_object() || deviceIntField(dev, kParentDeviceIdKey)) {
      continue;
    }
    const std::optional<int64_t> id = deviceIntField(dev, "id");
    if (!id) {
      entriesWithoutId.push_back(&dev);
      continue;
    }
    if (*id < 0 || *id > kMaxGpuId) {
      LOG(WARNING) << "PerfettoTraceLogger: skipping GpuInfo for device id "
                   << *id;
      continue;
    }
    const auto index = static_cast<size_t>(*id);
    if (entries.size() <= index) {
      entries.resize(index + 1, nullptr);
    }
    auto& slot = entries.at(index);
    if (slot == nullptr) {
      slot = &dev;
    } else {
      LOG(WARNING) << "PerfettoTraceLogger: duplicate GpuInfo for device id "
                   << *id << "; keeping the first";
    }
  }

  size_t index = 0;
  for (const nlohmann::json* dev : entriesWithoutId) {
    while (index < entries.size() && entries.at(index) != nullptr) {
      ++index;
    }
    if (index == entries.size()) {
      entries.push_back(dev);
    } else {
      entries.at(index) = dev;
    }
    ++index;
  }
  return entries;
}

// Host-side compute API activity types — the set that uses
// `gpu_correlation.render_stage_submission_event_ids` for host→device
// correlation (so they suppress legacy `flow_ids` to avoid double-emit)
// and that carries the `GpuTrackEvent.gpu_api` / `.gpu_correlation`
// extension fields. Two `emitBeginEvent` sites gate on this; keeping the
// disjunction here ensures they can't drift apart.
bool isHostApiActivityType(libkineto::ActivityType t) {
  return t == libkineto::ActivityType::CUDA_RUNTIME ||
      t == libkineto::ActivityType::CUDA_DRIVER ||
      t == libkineto::ActivityType::XPU_RUNTIME ||
      t == libkineto::ActivityType::XPU_DRIVER ||
      t == libkineto::ActivityType::PRIVATEUSE1_RUNTIME ||
      t == libkineto::ActivityType::PRIVATEUSE1_DRIVER ||
      t == libkineto::ActivityType::MTIA_RUNTIME;
}

} // namespace

void PerfettoTraceLogger::handleTraceStart(
    const std::unordered_map<std::string, std::string>& metadata,
    const std::string& deviceProperties) {
  if (!traceFileName_.empty() && outputFd_ < 0 && !writeError_) {
    if (!initializeOutputStream(traceFileName_ + ".tmp")) {
      return;
    }
  }

  // Resolve the distributed identity from the trace's `distributedInfo`
  // metadata. This is the earliest point the metadata is available; it gates
  // the rank-specific event behavior (event-id tagging, process `rank`
  // dimension).
  distributedIdentity_ = resolveDistributedIdentity(metadata);

  // Merge env-var metadata (host_name, PT_PROFILER_*); caller
  // metadata takes precedence on collision.
  auto combinedMetadata = libkineto::getEnvMetadata();
  for (const auto& [k, v] : metadata) {
    combinedMetadata[k] = v;
  }

  if (combinedMetadata.empty() && deviceProperties.empty()) {
    return;
  }

  // ===================================================================
  // BEGIN: deviceProperties JSON parsing (TEMPORARY)
  //
  // Kineto currently exposes device properties as a JSON-array-of-objects
  // string. Once kineto gives us a typed `DeviceProperties` struct
  // per device, this parse + the per-key lookups below collapse to
  // direct field access. Until then, parse once here.
  //
  // The string we receive is the *inner* content of the JSON array
  // (no wrapping `[...]`) — `ChromeTraceLogger::handleTraceStart`
  // interpolates it into a `"deviceProperties": [{}]` field, so
  // upstream callers hand us comma-separated `Gpu` object literals.
  // Wrap before parsing. Failures are non-fatal: a malformed payload
  // skips GpuInfo emission but still lets the trace_metadata events
  // through.
  // ===================================================================
  nlohmann::json parsedDeviceProps;
  if (!deviceProperties.empty()) {
    const std::string wrapped = "[" + deviceProperties + "]";
    try {
      parsedDeviceProps = nlohmann::json::parse(wrapped);
    } catch (const nlohmann::json::parse_error& e) {
      LOG(WARNING)
          << "PerfettoTraceLogger: deviceProperties JSON parse failed: "
          << e.what();
    }
  }

  // Record the device tree the producers declared. This is the only place a
  // device learns that it is part of another one, and it runs before the first
  // `handleDeviceInfo`, so the whole tree is known before any row exists.
  if (parsedDeviceProps.is_array()) {
    for (const auto& dev : parsedDeviceProps) {
      if (!dev.is_object()) {
        continue;
      }
      const auto id = deviceIntField(dev, "id");
      const auto parentId = deviceIntField(dev, kParentDeviceIdKey);
      if (id && parentId) {
        auto& entry = devices_[*id];
        entry.parentDeviceId = parentId;
        if (entry.name.empty()) {
          if (const auto nameIt = dev.find("name");
              nameIt != dev.end() && nameIt->is_string()) {
            entry.name = nameIt->get<std::string>();
          }
        }
      }
    }
  }

  // Retain display names for producer-authored GPU placement anchors. GpuInfo
  // identifies GPUs by their array index (via `gpuInfoEntriesById`, excluding
  // subdevices), so key display names by that same `gpu_id`.
  // TODO: Resolve process-visible CUDA/HIP ordinals through GPU UUID or PCI BDF
  // to a unique machine-local GPU index so traces from ranks with different
  // device visibility merge onto the correct physical GPU.
  using ContextApi = perfetto::protos::pbzero::InternedGraphicsContext_Api;
  gpuDisplayNames_.clear();
  logicalQueueApiName_.clear();
  graphicsContextApi_.store(ContextApi::UNDEFINED, std::memory_order_relaxed);
  const std::vector<const nlohmann::json*> gpuEntries =
      parsedDeviceProps.is_array() ? gpuInfoEntriesById(parsedDeviceProps)
                                   : std::vector<const nlohmann::json*>{};
  if (!gpuEntries.empty()) {
    size_t gpuCount = 0;
    for (const nlohmann::json* dev : gpuEntries) {
      if (dev != nullptr) {
        ++gpuCount;
      }
    }
    const bool multipleGpus = gpuCount > 1;
    for (size_t gpuId = 0; gpuId < gpuEntries.size(); ++gpuId) {
      const nlohmann::json* dev = gpuEntries[gpuId];
      if (dev == nullptr) {
        continue;
      }
      std::string name = "GPU";
      auto nameIt = dev->find("name");
      if (nameIt != dev->end() && nameIt->is_string() &&
          !nameIt->get_ref<const std::string&>().empty()) {
        name = nameIt->get<std::string>();
      }
      const auto vendorIt = dev->find("vendor");
      const std::string_view vendor =
          (vendorIt != dev->end() && vendorIt->is_string())
          ? std::string_view{vendorIt->get_ref<const std::string&>()}
          : std::string_view{};
      // Append 1-based `#N` whenever multiple GPUs are present or the entry
      // carries a known host-global physical device id (either via a vendor
      // hook or a non-zero explicit `id`).
      const bool hasGlobalDeviceId =
          (deviceVendorReportsGlobalDeviceId(vendor) &&
           deviceIntField(*dev, "id").has_value()) ||
          gpuId > 0;
      if (multipleGpus || hasGlobalDeviceId) {
        name += " #" + std::to_string(gpuId + 1);
      }
      gpuDisplayNames_[static_cast<int64_t>(gpuId)] = std::move(name);
    }
  }

  // Resolve the session-level GPU API from the parsed device properties using
  // `resolveDeviceContextApi` (structural `computeMajor` for CUDA plus
  // `vendor`/`name` matching). Anything else stays at `UNDEFINED` on the
  // graphics context so consumers are never handed a mislabelled API, while
  // subclasses can still resolve a custom logical-queue API label from
  // `vendor`.
  if (parsedDeviceProps.is_array()) {
    for (const auto& dev : parsedDeviceProps) {
      if (!dev.is_object()) {
        continue;
      }
      const ContextApi devApi = resolveDeviceContextApi(dev);
      if (devApi == ContextApi::CUDA) {
        graphicsContextApi_.store(ContextApi::CUDA, std::memory_order_relaxed);
        logicalQueueApiName_ = "CUDA";
        break;
      }
      if (devApi == ContextApi::HIP) {
        graphicsContextApi_.store(ContextApi::HIP, std::memory_order_relaxed);
        logicalQueueApiName_ = "HIP";
        break;
      }
      if (logicalQueueApiName_.empty() && dev.contains("vendor") &&
          dev["vendor"].is_string()) {
        logicalQueueApiName_ = resolveCustomLogicalQueueApiName(
            dev["vendor"].get_ref<const std::string&>());
      }
    }
  }

  trace([&](TraceContext ctx) {
    // Route the kineto `metadata` map to two timestamp-less Perfetto
    // packets:
    //
    //   * `trace_id` (a 32-hex-char UUID) → `TraceUuid` (msb / lsb
    //     int64 pair). The packet's UUID is authoritative over
    //     `TraceConfig.trace_uuid_msb/lsb`.
    //
    //   * Every other kv pair → one `TraceAttributes` packet with
    //     one `Attribute` per entry.
    //
    // Both packet types are valid without a `timestamp`, unlike the
    // prior `TYPE_INSTANT` `TrackEvent` route — that produced
    // `track_event_missing_timestamp` violations and dropped every
    // value at the parser layer. The new path is lossless.
    auto traceIdIt = combinedMetadata.find("trace_id");
    if (traceIdIt != combinedMetadata.end()) {
      std::string_view raw = traceIdIt->second;
      // EnvMetadata / GenericActivityProfiler hand us already-quoted
      // JSON strings; strip a single matched pair of outer quotes.
      if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        raw.remove_prefix(1);
        raw.remove_suffix(1);
      }
      if (raw.size() == 32) {
        // Parse two 16-hex-char halves into uint64_t. The static_cast
        // to int64_t below preserves the bit pattern through the
        // proto's signed-int64 wire format.
        auto parseHalf = [](std::string_view half, uint64_t* out) -> bool {
          uint64_t v = 0;
          // `from_chars` is range-based ([first, last)) — null termination
          // is irrelevant here, contrary to what the linter assumes.
          // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage)
          auto r = std::from_chars(half.data(), half.data() + 16, v, 16);
          if (r.ec != std::errc{} || r.ptr != half.data() + 16) {
            return false;
          }
          *out = v;
          return true;
        };
        uint64_t msb = 0;
        uint64_t lsb = 0;
        if (parseHalf(raw.substr(0, 16), &msb) &&
            parseHalf(raw.substr(16, 16), &lsb)) {
          auto packet = ctx.NewTracePacket();
          auto* uuid = packet->set_trace_uuid();
          uuid->set_msb(static_cast<int64_t>(msb));
          uuid->set_lsb(static_cast<int64_t>(lsb));
          ctx.writer->traceUuidEmitted = true;
        } else {
          LOG(WARNING) << "PerfettoTraceLogger: trace_id hex parse failed: "
                       << raw;
        }
      } else {
        LOG(WARNING)
            << "PerfettoTraceLogger: trace_id is not 32 hex chars (got "
            << raw.size() << "): " << raw;
      }
    }

    // Build the TraceAttributes packet for every metadata entry
    // EXCEPT `trace_id` (handled above as TraceUuid).
    bool hasOther = std::ranges::any_of(combinedMetadata, [](const auto& kv) {
      return kv.first != "trace_id";
    });
    if (hasOther) {
      auto packet = ctx.NewTracePacket();
      auto* attrs = packet->set_trace_attributes();
      for (const auto& [key, value] : combinedMetadata) {
        if (key == "trace_id") {
          continue;
        }
        std::string_view stripped = value;
        if (stripped.size() >= 2 && stripped.front() == '"' &&
            stripped.back() == '"') {
          stripped.remove_prefix(1);
          stripped.remove_suffix(1);
        }
        auto* attr = attrs->add_attribute();
        attr->set_key(key);
        // Try to surface numeric values as `long_value` so SQL
        // queries can compare/aggregate without per-row string
        // parsing. Falls through to `string_value` for anything
        // that isn't a clean integer (versions like "7.0", names,
        // pre-stringified JSON blobs, …).
        int64_t parsed = 0;
        const auto [ptr, ec] = std::from_chars(
            stripped.data(), stripped.data() + stripped.size(), parsed);
        const bool isInt =
            ec == std::errc{} && ptr == stripped.data() + stripped.size();
        if (isInt) {
          attr->set_long_value(parsed);
        } else {
          attr->set_string_value(std::string(stripped));
        }
      }
    }

    // Emit a single `gpu_info` packet describing every GPU in the
    // trace. Typed fields take known values; everything else
    // (totalGlobalMem, computeMajor/Minor, sharedMem*, regsPer*,
    // numSms, warpSize, max threads*) lands in `extra_info` as
    // string kv pairs to keep the schema future-proof.
    if (!gpuEntries.empty()) {
      auto packet = ctx.NewTracePacket();
      // GpuInfo is independent of the trace timeline; the timestamp
      // here exists only to keep the packet sequence chronologically
      // valid. Use a real wallclock value so it sorts alongside the
      // trace's other in-window data.
      const uint64_t ts =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::system_clock::now().time_since_epoch())
              .count();
      packet->set_timestamp(ts);
      packet->set_timestamp_clock_id(kClockId);
      auto* gpuInfo = packet->set_gpu_info();
      for (const nlohmann::json* entry : gpuEntries) {
        auto* gpu = gpuInfo->add_gpus();
        if (entry == nullptr) {
          continue;
        }
        const nlohmann::json& dev = *entry;
        const GpuIdentity identity =
            resolveGpuIdentity(dev, resolveDeviceContextApi(dev));
        if (!identity.name.empty()) {
          gpu->set_name(identity.name);
        }
        if (!identity.vendor.empty()) {
          gpu->set_vendor(identity.vendor);
        }
        if (!identity.architecture.empty()) {
          gpu->set_architecture(identity.architecture);
        }
        if (const auto bdf = dev.find("pciBdf"); bdf != dev.end() &&
            bdf->is_string() && !bdf->get_ref<const std::string&>().empty()) {
          gpu->set_pci_bdf(bdf->get<std::string>());
        }

        // Everything else flattens to `extra_info` kv pairs. Keys are
        // snake_case for SQL-friendliness on the consumer side.
        static constexpr std::pair<const char*, const char*> kExtraKeys[] = {
            {"totalGlobalMem", "total_global_mem"},
            {"computeMajor", "compute_major"},
            {"computeMinor", "compute_minor"},
            {"maxThreadsPerBlock", "max_threads_per_block"},
            {"maxThreadsPerMultiprocessor", "max_threads_per_multiprocessor"},
            {"regsPerBlock", "regs_per_block"},
            {"regsPerMultiprocessor", "regs_per_multiprocessor"},
            {"warpSize", "warp_size"},
            {"sharedMemPerBlock", "shared_mem_per_block"},
            {"sharedMemPerBlockOptin", "shared_mem_per_block_optin"},
            {"sharedMemPerMultiprocessor", "shared_mem_per_multiprocessor"},
            {"numSms", "num_sms"},
            {"peClockMhz", "pe_clock_mhz"},
        };
        for (const auto& [jsonKey, extraKey] : kExtraKeys) {
          auto it = dev.find(jsonKey);
          if (it == dev.end() || it->is_null()) {
            continue;
          }
          std::string value;
          if (it->is_number_unsigned()) {
            value = std::to_string(it->get<uint64_t>());
          } else if (it->is_number_integer()) {
            value = std::to_string(it->get<int64_t>());
          } else if (it->is_number_float()) {
            value = std::to_string(it->get<double>());
          } else if (it->is_string()) {
            value = it->get<std::string>();
          } else {
            // Composite types (objects/arrays) are unexpected for
            // these scalar properties; fall back to JSON dump so we
            // don't silently drop them.
            value = it->dump();
          }
          auto* kv = gpu->add_extra_info();
          kv->set_key(extraKey);
          kv->set_value(value);
        }
      }
    }
    // END: deviceProperties JSON parsing (TEMPORARY)
    // =================================================================
  });
  maybeFlush();
}

// Note: this and handleResourceInfo only buffer their inputs; the
// matching descriptor packets are emitted later by
// emitProcessDescriptor / getOrCreateThreadTrackUuid /
// getOrAllocateResourceTrackUuid the first time they're needed, and a
// descriptor already emitted is not updated. `MemoryTraceLogger::log` replays
// every DeviceInfo / ResourceInfo before the first handleActivity. A logger
// that `GenericActivityProfiler` drives directly gets them in `finalizeTrace`,
// after the activities, so there a host thread track has no name and device
// work finds no resource.
void PerfettoTraceLogger::handleDeviceInfo(
    const libkineto::DeviceInfo& info,
    int64_t /*time*/) {
  if (info.id == static_cast<int64_t>(libkineto::processId())) {
    hostProcessName_ = info.name;
  } else {
    // The label names the hardware. The default GPU rows of
    // `GenericActivityProfiler` carry the host process name as their name.
    devices_[info.id].name = info.label.empty() ? info.name : info.label;
  }
  // No descriptor emission here. GPU devices don't get represented as
  // processes; GPU activity rides structured `GpuRenderStageEvent`
  // packets on hardware queues, which don't depend on per-device
  // process rows. We only remember the name so other code paths can
  // look it up by id.
}

void PerfettoTraceLogger::handleResourceInfo(
    const libkineto::ResourceInfo& info,
    int64_t /*time*/) {
  if (info.deviceId == static_cast<int64_t>(libkineto::processId())) {
    auto& thread = hostThreads_[info.id];
    thread.name = info.name;
    thread.sortIndex = info.sortIndex;
  } else {
    auto& resource = devices_[info.deviceId].resources[info.id];
    if (resource.name != info.name) {
      resource.name = info.name;
      resource.hwQueueIid = 0;
    }
    resource.sortIndex = info.sortIndex;
  }
  // No eager thread-descriptor emission either, for the same reason as
  // `handleDeviceInfo` above. The lazy path in `getOrCreateThreadTrackUuid`
  // still materialises a thread descriptor on the first activity that
  // references this resource; we just skip the up-front registration
  // that would otherwise produce phantom rows for resources that no
  // activity ever touches.
}

void PerfettoTraceLogger::handleOverheadInfo(
    const ActivityLogger::OverheadInfo& info,
    int64_t time) {
  // Emit one TYPE_INSTANT TrackEvent on the process track, named
  // "Overhead: X" where X is the overhead source. The event name is
  // interned so repeated overhead categories don't bloat the trace.
  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    auto packet = ctx.NewTracePacket();
    packet->set_timestamp(toU64Clamped(time));
    if (!state->defaultsEmitted) {
      packet->set_timestamp_clock_id(kClockId);
    }
    setSequenceFlags(packet, *state);

    const std::string eventName = "Overhead: " + info.name;
    auto name = internEventName(*state, eventName);
    if (name.isNew) {
      writeInternedEventName(*packet->set_interned_data(), name.iid, eventName);
    }

    auto* te = packet->set_track_event();
    te->set_type(perfetto::protos::pbzero::TrackEvent::TYPE_INSTANT);
    te->AppendVarInt(
        perfetto::protos::pbzero::TrackEvent::kNameIidFieldNumber, name.iid);
    te->set_track_uuid(processUuid_);
  });
  maybeFlush();
}

void PerfettoTraceLogger::handleTraceSpan(const TraceSpan& span) {
  uint64_t trackUuid = nextUuid_++;
  std::string label =
      span.prefix + span.name + " (" + std::to_string(span.iteration) + ")";

  // If the producer didn't populate `endTime` (default-constructed
  // `TraceSpan{0, 0, ...}`) we end up with `endTime < startTime`.
  // Emit a single TYPE_INSTANT at `startTime` instead so the span
  // still surfaces in the trace without a bogus end timestamp.
  const bool degenerate = span.endTime < span.startTime;

  // Ensure the main process descriptor exists before we emit a child
  // track parented to `processUuid_`. Idempotent — a no-op if the
  // session already saw a `handleActivity`.
  emitProcessDescriptor(toU64Clamped(span.startTime));

  trace([this, trackUuid, &label, &span, degenerate](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();

    // Group profiler-owned tracks under one process child. Span source tracks
    // share a merge key; the slice label below retains the span name, prefix,
    // and iteration.
    if (state->emittedTrackDescriptors.insert(profilerTrackUuid_).second) {
      auto packet = ctx.NewTracePacket();
      auto* td = packet->set_track_descriptor();
      td->set_uuid(profilerTrackUuid_);
      td->set_parent_uuid(processUuid_);
      td->set_name("PyTorch Profiler");
    }
    {
      auto packet = ctx.NewTracePacket();
      auto* td = packet->set_track_descriptor();
      td->set_uuid(trackUuid);
      td->set_parent_uuid(profilerTrackUuid_);
      td->set_name("Spans");
      td->set_sibling_merge_behavior(
          perfetto::protos::pbzero::TrackDescriptor::
              SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
      td->set_sibling_merge_key("kineto.spans");
    }

    // Intern the slice label so repeated iterations of the same
    // span name share an iid.
    auto name = internEventName(*state, label);

    if (degenerate) {
      auto packet = ctx.NewTracePacket();
      packet->set_timestamp(toU64Clamped(span.startTime));
      if (!state->defaultsEmitted) {
        packet->set_timestamp_clock_id(kClockId);
      }
      setSequenceFlags(packet, *state);

      if (name.isNew) {
        writeInternedEventName(*packet->set_interned_data(), name.iid, label);
      }

      auto* te = packet->set_track_event();
      te->set_type(perfetto::protos::pbzero::TrackEvent::TYPE_INSTANT);
      te->AppendVarInt(
          perfetto::protos::pbzero::TrackEvent::kNameIidFieldNumber, name.iid);
      te->set_track_uuid(trackUuid);
      return;
    }

    // SLICE_BEGIN at the span's start.
    {
      auto packet = ctx.NewTracePacket();
      packet->set_timestamp(toU64Clamped(span.startTime));
      if (!state->defaultsEmitted) {
        packet->set_timestamp_clock_id(kClockId);
      }
      setSequenceFlags(packet, *state);

      if (name.isNew) {
        writeInternedEventName(*packet->set_interned_data(), name.iid, label);
      }

      auto* te = packet->set_track_event();
      te->set_type(perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN);
      te->AppendVarInt(
          perfetto::protos::pbzero::TrackEvent::kNameIidFieldNumber, name.iid);
      te->set_track_uuid(trackUuid);
    }

    // SLICE_END at the span's end. Track UUID alone identifies the
    // matching BEGIN; no name needed.
    {
      auto packet = ctx.NewTracePacket();
      packet->set_timestamp(toU64Clamped(span.endTime));
      if (!state->defaultsEmitted) {
        packet->set_timestamp_clock_id(kClockId);
      }
      packet->set_sequence_flags(
          perfetto::protos::pbzero::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
      auto* te = packet->set_track_event();
      te->set_type(perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END);
      te->set_track_uuid(trackUuid);
    }
  });
  maybeFlush();
}

void PerfettoTraceLogger::emitProcessDescriptor(uint64_t timestamp) {
  auto pid = libkineto::processId();

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    if (state->processDescriptorEmitted) {
      return;
    }
    state->processDescriptorEmitted = true;

    {
      auto packet = ctx.NewTracePacket();
      packet->set_timestamp(timestamp);
      if (!state->defaultsEmitted) {
        packet->set_timestamp_clock_id(kClockId);
      }
      auto* td = packet->set_track_descriptor();
      td->set_uuid(processUuid_);
      setExplicitChildOrdering(td);
      auto* proc = td->set_process();
      proc->set_pid(pid);
      // Prefer a name registered via handleDeviceInfo for our pid; fall back
      // to a generic label so the main process descriptor is never anonymous.
      proc->set_process_name(
          hostProcessName_.empty() ? getProcessName() : hostProcessName_);
      if (distributedIdentity_.isDistributed) {
        setRankDimension(td, distributedIdentity_.rank);
      }
    }

    // Emit the extension descriptor so consumers can reflectively
    // parse our KinetoActivity extension fields on TrackEvent. We
    // append the serialized FileDescriptorSet as raw bytes since the
    // typed `set_extension_set()` accessor expects to begin a fresh
    // nested message rather than receive pre-serialized bytes.
    {
      auto packet = ctx.NewTracePacket();
      auto* ext = packet->set_extension_descriptor();
      const std::string_view descriptor = kinetoExtensionDescriptorBytes();
      ext->AppendBytes(
          perfetto::protos::pbzero::ExtensionDescriptor::
              kExtensionSetFieldNumber,
          reinterpret_cast<const uint8_t*>(descriptor.data()),
          descriptor.size());
    }
  });
}

bool PerfettoTraceLogger::handleCustomActivity(
    const ITraceActivity& /*activity*/,
    const std::string& /*category*/) {
  return false;
}

std::optional<std::string> PerfettoTraceLogger::resolveCustomHwQueueName(
    std::string_view /*fieldName*/,
    int64_t /*value*/) const {
  return std::nullopt;
}

bool PerfettoTraceLogger::shouldDropRawJsonMetadata(
    ActivityType /*activityType*/,
    std::string_view /*fieldName*/) const {
  return false;
}

bool PerfettoTraceLogger::isKnownRawJsonMetadata(
    ActivityType /*activityType*/,
    std::string_view /*fieldName*/) const {
  return false;
}

std::vector<std::string> PerfettoTraceLogger::extractCounterGroupNames(
    const ITraceActivity& /*activity*/) const {
  return {};
}

bool PerfettoTraceLogger::deviceVendorReportsGlobalDeviceId(
    std::string_view /*vendor*/) const {
  return false;
}

std::string PerfettoTraceLogger::resolveCustomLogicalQueueApiName(
    std::string_view /*vendor*/) const {
  return {};
}

std::string_view PerfettoTraceLogger::customRenderStageLogicalApiName(
    ActivityType /*activityType*/) const {
  return {};
}

void PerfettoTraceLogger::handleActivity(const ITraceActivity& activity) {
  activityCount_++;

  std::string category = toString(activity.type());

  // Category filtering happens per-instance inside each Trace lambda
  // (see emitBeginEvent / emitEndEvent / handleCounterActivity).
  // Different sessions may have different filters, so a global
  // pre-filter would be incorrect.

  emitProcessDescriptor(toU64Clamped(activity.timestamp()));

  if (handleCustomActivity(activity, category)) {
    maybeFlush();
    return;
  }

  if (activity.type() == ActivityType::HARDWARE_COUNTERS) {
    handleCounterActivity(activity);
    maybeFlush();
    return;
  }

  if (activity.type() == ActivityType::CONCURRENT_KERNEL ||
      activity.type() == ActivityType::GPU_MEMCPY ||
      activity.type() == ActivityType::GPU_MEMSET) {
    uint64_t stageIid = kGpuKernelStageIid;
    if (activity.type() == ActivityType::GPU_MEMCPY) {
      stageIid = kGpuMemcpyStageIid;
    } else if (activity.type() == ActivityType::GPU_MEMSET) {
      stageIid = kGpuMemsetStageIid;
    }
    emitGpuRenderStage(activity, stageIid);
    maybeFlush();
    return;
  }

  if (activity.type() == ActivityType::GPU_USER_ANNOTATION) {
    // Kineto's synthesized GPU annotations retain the device/resource pair of
    // the GPU work they enclose. Emit them as native TrackEvent ranges on the
    // matching logical queue; unresolved annotations keep the legacy lane.
    emitGpuUserAnnotation(activity);
    maybeFlush();
    return;
  }

  if (activity.type() == ActivityType::OVERHEAD) {
    // CUPTI overhead measurements ("Command Buffer Full", "Driver
    // Compiler", "Buffer Flush", etc.) report HOST timestamps —
    // they're CPU-side bookkeeping done by the CUPTI library
    // itself, not GPU work. Each kind gets its own labelled child
    // track merged into the `Overhead` row under `PyTorch Profiler`, separate
    // from
    // per-thread CPU op tracks and from GPU lanes.
    // Per-name child track allocated lazily; reuse the
    // emitBeginEvent / emitEndEvent slice path so OVERHEAD slices
    // get the same typed-extension treatment as other host
    // activities.
    uint64_t overheadTrackUuid =
        getOrAllocateOverheadTrackUuid(activity.name());
    emitBeginEvent<CpuOpMetadataVisitor>(activity, overheadTrackUuid, category);
    emitEndEvent(activity, overheadTrackUuid);
    maybeFlush();
    return;
  }

  // Device work no render stage claimed. It draws on the resource its producer
  // named, under that device and every device enclosing it. It is device work,
  // so it never belongs on a host thread.
  if (activity.deviceId() != static_cast<int64_t>(libkineto::processId())) {
    emitResourceSlice(activity, category);
    maybeFlush();
    return;
  }

  const auto timestamp = toU64Clamped(activity.timestamp());
  const auto threadTrackUuid = getOrCreateThreadTrackUuid(
      activity.deviceId(),
      activity.resourceId(),
      activity.getThreadId(),
      timestamp);
  // Keep annotation endpoints independent of the call stack. Perfetto lays
  // out both source tracks on one visual row without pairing their endpoints.
  const auto trackUuid = getOrCreateHostTrackUuid(
      threadTrackUuid,
      timestamp,
      activity.type() == ActivityType::USER_ANNOTATION);

  if (activity.type() == ActivityType::CPU_INSTANT_EVENT) {
    // Host-side point-like event (e.g. the "[memory]" allocation records):
    // it has no meaningful duration, so emit a single TYPE_INSTANT TrackEvent
    // with no matching end. A begin/end pair would give it a spurious
    // duration.
    emitEvent<CpuOpMetadataVisitor>(
        activity, trackUuid, category, TrackEventKind::Instant);
  } else {
    emitBeginEvent<CpuOpMetadataVisitor>(activity, trackUuid, category);
    emitEndEvent(activity, trackUuid);
  }
  maybeFlush();
}

uint64_t PerfettoTraceLogger::getOrCreateHwQueueIid(const HwQueueKey& key) {
  auto [it, inserted] = hwQueueIidByChannel_.try_emplace(key, nextHwQueueIid_);
  if (inserted) {
    ++nextHwQueueIid_;
  }
  return it->second;
}

uint64_t PerfettoTraceLogger::getOrCreateHwQueueIid(
    const std::string& queueName) {
  // Shares `nextHwQueueIid_` with the numeric key, so a named lane and a
  // channel lane can never take the same iid.
  auto [it, inserted] =
      hwQueueIidByName_.try_emplace(queueName, nextHwQueueIid_);
  if (inserted) {
    ++nextHwQueueIid_;
  }
  return it->second;
}

uint64_t PerfettoTraceLogger::getOrCreateGenericGpuTrackUuid(
    const std::string& identity) {
  auto existing = genericGpuUuidByIdentity_.find(identity);
  if (existing != genericGpuUuidByIdentity_.end()) {
    return existing->second;
  }

  // Track UUIDs are trace-global. Namespace the semantic identity by machine
  // and process so co-located ranks and traces merged across hosts cannot
  // collapse unrelated GPU trees.
  for (uint32_t salt = 0;; ++salt) {
    const uint64_t uuid = fnv1a64(
        "kineto.generic_gpu.track.v1_" + std::to_string(perfettoMachineId()) +
        "_" + std::to_string(processUuid_) + "_" + identity + "_" +
        std::to_string(salt));
    auto collision = genericGpuIdentityByUuid_.find(uuid);
    if (uuid == 0 || uuid == processUuid_ ||
        (collision != genericGpuIdentityByUuid_.end() &&
         collision->second != identity)) {
      continue;
    }
    genericGpuUuidByIdentity_[identity] = uuid;
    genericGpuIdentityByUuid_[uuid] = identity;
    return uuid;
  }
}

uint64_t PerfettoTraceLogger::getOrCreateGenericGpuRootUuid(int64_t deviceId) {
  auto [it, inserted] = genericGpuRootUuidByDevice_.try_emplace(deviceId, 0);
  if (inserted) {
    it->second = getOrCreateGenericGpuTrackUuid(
        "hardware_gpu_" + std::to_string(deviceId));
  }
  return it->second;
}

PerfettoTraceLogger::GenericGpuHardwareTracks PerfettoTraceLogger::
    getOrCreateGenericGpuHardwareTracks(
        int64_t rootDeviceId,
        int64_t queueDeviceId,
        uint64_t hwQueueIid,
        const HwQueueKey& hwQueueKey,
        std::string_view queueName) {
  auto& byQueue = genericGpuHardwareTracksByQueue_[queueDeviceId];
  if (auto cached = byQueue.find(hwQueueIid); cached != byQueue.end()) {
    return cached->second;
  }

  GenericGpuHardwareTracks tracks;
  tracks.gpuUuid = getOrCreateGenericGpuRootUuid(rootDeviceId);

  if (queueDeviceId == rootDeviceId) {
    auto [channelsIt, channelsInserted] =
        genericGpuChannelsUuidByDevice_.try_emplace(rootDeviceId, 0);
    if (channelsInserted) {
      channelsIt->second = getOrCreateGenericGpuTrackUuid(
          "hardware_channels_" + std::to_string(rootDeviceId));
    }
    tracks.channelsUuid = channelsIt->second;
  }

  const std::string descriptorKey = queueName.empty()
      ? makeGenericGpuQueueKey(
            static_cast<uint8_t>(hwQueueKey.kind),
            hwQueueKey.deviceId,
            hwQueueKey.id)
      : fmt::format("named_{}_{}", queueDeviceId, queueName);
  tracks.queueUuid =
      getOrCreateGenericGpuTrackUuid("hardware_queue_" + descriptorKey);

  // Preserve GPU-scoped CUPTI channel IDs. Keep derived IDs above the
  // 32-bit channel range and independent of sequence-local interning order.
  constexpr uint64_t kDerivedId = uint64_t{1} << 63;
  if (!queueName.empty()) {
    tracks.hwQueueId = fnv1a64(descriptorKey) | kDerivedId;
  } else if (hwQueueKey.kind == HwQueueKey::Kind::Channel) {
    tracks.hwQueueId = hwQueueKey.id;
  } else {
    // HSA queue IDs and stream fallbacks are process-local. The key already
    // includes the kind, device and raw ID. For HSA it deliberately excludes
    // the HIP stream: multiple streams may share one queue.
    const auto hash =
        fnv1a64(fmt::format("{}_{}", processUuid_, descriptorKey));
    tracks.hwQueueId = hash | kDerivedId;
  }
  byQueue.emplace(hwQueueIid, tracks);
  return tracks;
}

std::optional<PerfettoTraceLogger::GenericGpuLogicalTrack> PerfettoTraceLogger::
    getOrCreateGenericGpuLogicalTrack(
        int64_t deviceId,
        int64_t resourceId,
        std::string_view apiNameOverride) {
  const std::string_view apiName = !apiNameOverride.empty()
      ? apiNameOverride
      : std::string_view{logicalQueueApiName_};
  if (deviceId < 0 || deviceId > std::numeric_limits<int32_t>::max() ||
      resourceId < 0 || apiName.empty()) {
    return std::nullopt;
  }

  for (const auto& [cachedApi, byDevice] : genericGpuLogicalTrackByStream_) {
    if (cachedApi != apiName) {
      continue;
    }
    if (const auto devIt = byDevice.find(deviceId); devIt != byDevice.end()) {
      if (const auto cached = devIt->second.find(resourceId);
          cached != devIt->second.end()) {
        return cached->second;
      }
    }
    break;
  }

  GenericGpuLogicalTrack track;
  track.apiName = std::string{apiName};
  track.deviceId = deviceId;
  track.resourceId = resourceId;

  auto [apiIt, apiInserted] =
      genericGpuApiUuidByName_.try_emplace(track.apiName, 0);
  if (apiInserted) {
    apiIt->second =
        getOrCreateGenericGpuTrackUuid("logical_api_" + track.apiName);
  }
  track.apiUuid = apiIt->second;

  const std::string deviceKey = track.apiName + "_" + std::to_string(deviceId);
  auto [deviceIt, deviceInserted] =
      genericGpuLogicalDeviceUuidByKey_.try_emplace(deviceKey, 0);
  if (deviceInserted) {
    deviceIt->second =
        getOrCreateGenericGpuTrackUuid("logical_device_" + deviceKey);
  }
  track.deviceUuid = deviceIt->second;

  const std::string queueKey =
      makeGenericGpuLogicalKey(track.apiName, deviceId, resourceId);
  auto [queueIt, queueInserted] =
      genericGpuLogicalQueueUuidByKey_.try_emplace(queueKey, 0);
  if (queueInserted) {
    queueIt->second =
        getOrCreateGenericGpuTrackUuid("logical_queue_" + queueKey);
  }
  track.queueUuid = queueIt->second;

  auto [logicalIdIt, logicalIdInserted] =
      genericGpuLogicalQueueIdByKey_.try_emplace(queueKey, 0);
  if (logicalIdInserted) {
    uint64_t candidate = makeGenericGpuLogicalQueueId(deviceId, resourceId);
    if (!usedGenericGpuLogicalQueueIds_.insert(candidate).second) {
      // Another API already claimed `(deviceId, resourceId)` in a mixed
      // capture; allocate a non-colliding id in the high-bit range.
      do {
        candidate =
            (uint64_t{1} << 63) | nextOverflowGenericGpuLogicalQueueId_++;
      } while (!usedGenericGpuLogicalQueueIds_.insert(candidate).second);
    }
    logicalIdIt->second = candidate;
  }
  track.logicalQueueId = logicalIdIt->second;
  genericGpuLogicalTrackByStream_[track.apiName][deviceId].emplace(
      resourceId, track);
  return track;
}

std::optional<PerfettoTraceLogger::GenericGpuLogicalTrack> PerfettoTraceLogger::
    findGenericGpuLogicalTrack(int64_t deviceId, int64_t resourceId) const {
  if (deviceId < 0 || resourceId < 0) {
    return std::nullopt;
  }
  if (!logicalQueueApiName_.empty()) {
    if (const auto apiIt =
            genericGpuLogicalTrackByStream_.find(logicalQueueApiName_);
        apiIt != genericGpuLogicalTrackByStream_.end()) {
      if (const auto devIt = apiIt->second.find(deviceId);
          devIt != apiIt->second.end()) {
        if (const auto streamIt = devIt->second.find(resourceId);
            streamIt != devIt->second.end()) {
          return streamIt->second;
        }
      }
    }
  }
  const GenericGpuLogicalTrack* match = nullptr;
  for (const auto& [api, byDevice] : genericGpuLogicalTrackByStream_) {
    if (api == logicalQueueApiName_) {
      continue;
    }
    const auto devIt = byDevice.find(deviceId);
    if (devIt == byDevice.end()) {
      continue;
    }
    const auto streamIt = devIt->second.find(resourceId);
    if (streamIt == devIt->second.end()) {
      continue;
    }
    if (match != nullptr) {
      return std::nullopt;
    }
    match = &streamIt->second;
  }
  if (match == nullptr) {
    return std::nullopt;
  }
  return *match;
}

std::string PerfettoTraceLogger::genericGpuDisplayName(int64_t deviceId) const {
  const auto propIt = gpuDisplayNames_.find(deviceId);
  if (propIt != gpuDisplayNames_.end() && !propIt->second.empty()) {
    return propIt->second;
  }
  const auto devIt = devices_.find(deviceId);
  if (devIt != devices_.end() && !devIt->second.name.empty()) {
    return devIt->second.name;
  }
  return "GPU #" + std::to_string(deviceId + 1);
}

void PerfettoTraceLogger::emitGpuUserAnnotation(
    const ITraceActivity& activity) {
  const int64_t gpuId = rootDeviceId(activity.deviceId());
  int64_t streamId = activity.resourceId();
  class StreamMetadataVisitor final : public ITypedMetadataVisitor {
   public:
    std::optional<int64_t> stream;

   protected:
    void beginDict(std::string_view /*name*/) override {}
    void endDict() override {}
    void visitUnsupported(std::string_view /*name*/) override {}
    void visitValue(const MetadataField<int64_t>& field, int64_t value)
        override {
      if (field.name == CudaMetadataFields::kStream.name && value >= 0) {
        stream = value;
      }
    }
    void visitValue(const MetadataField<double>& /*field*/, double /*value*/)
        override {}
    void visitValue(const MetadataField<bool>& /*field*/, bool /*value*/)
        override {}
    void visitValue(
        const MetadataField<std::string>& /*field*/,
        std::string_view /*value*/) override {}
    void visitValue(
        const MetadataField<std::vector<int64_t>>& /*field*/,
        const std::vector<int64_t>& /*value*/) override {}
    void visitValue(
        const MetadataField<std::vector<std::string>>& /*field*/,
        const std::vector<std::string>& /*value*/) override {}
    void visitValue(
        const MetadataField<RawJson>& /*field*/,
        const RawJson& /*value*/) override {}
    void visitValue(
        const MetadataField<uint64_t>& /*field*/,
        uint64_t /*value*/) override {}
    void visitValue(
        const MetadataField<InputShapes>& /*field*/,
        const InputShapes& /*value*/) override {}
  };
  StreamMetadataVisitor streamVisitor;
  activity.visitTypedMetadata(streamVisitor);
  if (streamVisitor.stream.has_value()) {
    streamId = *streamVisitor.stream;
  }
  // Only attach annotations to queues established by an eligible render
  // stage (CUDA, HIP, or custom logical-queue backends). This avoids
  // misclassifying annotations from another backend in mixed-device captures.
  const auto logicalTrack = findGenericGpuLogicalTrack(gpuId, streamId);
  if (!logicalTrack) {
    // If a registered per-resource track exists (e.g., XPU or subdevice
    // streams without a logical queue), keep concurrent streams separated on
    // their resource tracks instead of collapsing them onto one fallback lane.
    if (const auto devIt = devices_.find(activity.deviceId());
        devIt != devices_.end() &&
        devIt->second.resources.contains(activity.resourceId())) {
      emitResourceSlice(activity, toString(activity.type()));
      return;
    }
    // Otherwise fall back to the synthetic render-stage annotation lane (e.g.
    // annotations with resource == -1).
    emitGpuRenderStage(
        activity, kGpuUserAnnotationStageIid, kGpuUserAnnotationHwQueueIid);
    return;
  }

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    emitGenericGpuLogicalDescriptors(
        ctx,
        *state,
        processUuid_,
        logicalTrack->apiName,
        logicalTrack->deviceId,
        logicalTrack->resourceId,
        logicalTrack->apiUuid,
        logicalTrack->deviceUuid,
        logicalTrack->queueUuid,
        logicalTrack->logicalQueueId);
  });

  const std::string category = toString(activity.type());
  emitBeginEvent<DeviceEventMetadataVisitor>(
      activity, logicalTrack->queueUuid, category);
  emitEndEvent(activity, logicalTrack->queueUuid);
}

uint64_t PerfettoTraceLogger::getOrCreateHsaQueueDisplayIndex(
    int64_t deviceId,
    uint64_t hsaQueue) {
  // Per-device map so ordinals restart at 1 on each device.
  auto& perDevice = hsaQueueDisplayIndex_[deviceId];
  auto [it, inserted] = perDevice.try_emplace(hsaQueue, perDevice.size() + 1);
  return it->second;
}

void PerfettoTraceLogger::handleCounterActivity(
    const ITraceActivity& activity) {
  // Counter names are discovered incrementally as activities arrive, so the
  // descriptor's spec list grows over the run. A descriptor iid cannot be
  // reused once the spec list grows: the Perfetto SDK reader only recognizes
  // the first descriptor presented under a given iid, so a later re-emit with
  // more specs is ignored and events referencing the new counter_ids are
  // dropped. So a new iid carrying the accumulated superset is minted whenever
  // the name set grows, and later events reference it; tracks are keyed by
  // name, so the iid change preserves counter continuity. The descriptor is
  // re-emitted once per incremental-state window.
  const int64_t deviceId = activity.deviceId();
  const int64_t gpuId = rootDeviceId(deviceId);
  int64_t startTime = activity.timestamp();
  int64_t endTime = startTime + activity.duration();
  const auto& counterValues = activity.counterValues();
  if (counterValues.empty()) {
    return;
  }
  auto& registry = deviceCounters_[deviceId];
  // The groups these counters belong to (empty == ungrouped). One field, two
  // destinations: a name matching a reserved perfetto group becomes a
  // `GpuCounterSpec.groups` enum, which is what consumers filter on; any other
  // name becomes a named group, displayed verbatim under its own freshly
  // assigned id. A counter can have one of each.
  auto groupNames = extractCounterGroupNames(activity);
  std::erase_if(
      groupNames, [](const std::string& name) { return name.empty(); });
  for (const auto& nameValue : counterValues) {
    auto [idIt, isNewCounter] =
        registry.ids.try_emplace(nameValue.first, registry.nextCounterId);
    if (isNewCounter) {
      registry.nextCounterId++;
      // Force a fresh descriptor iid below: the accumulated superset must be
      // reinterned so events referencing the new counter_id are recognized.
      registry.iid = 0;
      for (const auto& groupName : groupNames) {
        auto [groupIt, groupInserted] =
            registry.counterGroups.try_emplace(groupName);
        if (groupInserted) {
          groupIt->second.groupId = registry.nextGroupId++;
        }
        groupIt->second.counterIds.push_back(idIt->second);
      }
    }
    enqueuedCount_++;
  }
  if (registry.iid == 0) {
    registry.iid = nextGpuCounterDescriptorIid_++;
  }
  const uint64_t descriptorIid = registry.iid;
  const bool hasConcreteGpu =
      gpuId >= 0 && gpuId <= std::numeric_limits<int32_t>::max();

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();

    if (hasConcreteGpu) {
      emitPhysicalGpuRootDescriptor(ctx, gpuId);
    }

    auto emitCounterPacket = [&](int64_t timestamp, bool fillZero) {
      auto packet = ctx.NewTracePacket();
      packet->set_timestamp(toU64Clamped(timestamp));
      if (!state->defaultsEmitted) {
        packet->set_timestamp_clock_id(kClockId);
      }
      setSequenceFlags(packet, *state);

      // Emit the current (latest superset) descriptor once per window.
      // A new iid on growth, or a fresh window after a clear, both land
      // here because `emittedGpuCounterDescriptors` doesn't yet contain it.
      if (!state->emittedGpuCounterDescriptors.contains(descriptorIid)) {
        auto* interned = packet->set_interned_data();
        auto* desc = interned->add_gpu_counter_descriptors();
        desc->set_iid(descriptorIid);
        if (hasConcreteGpu) {
          desc->set_gpu_id(static_cast<int32_t>(gpuId));
        }
        if (deviceId != gpuId && deviceId >= 0 &&
            deviceId <= std::numeric_limits<uint32_t>::max()) {
          desc->set_gpu_domain_id(static_cast<uint32_t>(deviceId));
        }
        auto* counterDesc = desc->set_counter_descriptor();
        for (const auto& [specName, specId] : registry.ids) {
          auto* spec = counterDesc->add_specs();
          spec->set_counter_id(specId);
          spec->set_name(specName);
          spec->set_value_direction(
              perfetto::protos::pbzero::GpuCounterDescriptor::GpuCounterSpec::
                  VALUE_DIRECTION_FORWARDS_LOOKING);
          // Reserved-group membership, which is what consumers filter on. A
          // reserved group has no GpuCounterGroupSpec of its own, so it is
          // recorded on each member counter instead.
          for (const auto& [groupName, group] : registry.counterGroups) {
            if (group.groupId > kMaxReservedCounterGroupId ||
                std::ranges::find(group.counterIds, specId) ==
                    group.counterIds.end()) {
              continue;
            }
            spec->add_groups(
                static_cast<perfetto::protos::pbzero::GpuCounterDescriptor::
                                GpuCounterGroup>(group.groupId));
          }
        }
        // Producer-named groups, each a separate node in the UI. Reserved ones
        // were recorded on their member specs above.
        for (const auto& [groupName, group] : registry.counterGroups) {
          if (group.groupId <= kMaxReservedCounterGroupId) {
            continue;
          }
          emitGpuCounterGroupSpec(
              counterDesc, group.groupId, groupName, group.counterIds);
        }
        state->emittedGpuCounterDescriptors.insert(descriptorIid);
      }

      auto* event = packet->set_gpu_counter_event();
      event->set_counter_descriptor_iid(descriptorIid);
      for (const auto& [name, value] : counterValues) {
        auto* c = event->add_counters();
        c->set_counter_id(registry.ids.at(name));
        c->set_double_value(fillZero ? 0.0 : value);
      }
    };

    // FORWARDS_LOOKING: value@start + 0@end confines positive intervals to
    // [startTime, endTime); skip the trailing zero for zero-width samples.
    emitCounterPacket(startTime, /*fillZero=*/false);
    if (endTime > startTime) {
      emitCounterPacket(endTime, /*fillZero=*/true);
    }
  });
}

void PerfettoTraceLogger::emitGpuRenderStage(
    const ITraceActivity& activity,
    uint64_t stageIid,
    std::optional<uint64_t> hwQueueIidOverride) {
  // Capture activity fields up-front; the lambda runs once per active
  // session and the activity reference must outlive each invocation.
  // A subdevice is part of a physical GPU, so `gpu_id` on the render-stage
  // event always keys on the root device while the hardware queue track hangs
  // directly under the subdevice track (inheriting `gpu_id` from the root
  // TrackDescriptor) instead of creating a `Channels`/`Queues` group.
  const int64_t rawDeviceId = activity.deviceId();
  const int64_t deviceId = rootDeviceId(rawDeviceId);
  const bool hasSubdevice = (rawDeviceId != deviceId);
  int64_t streamId = activity.resourceId();
  ResourceEntry* subdeviceResource = nullptr;
  if (hasSubdevice) {
    if (const auto devIt = devices_.find(rawDeviceId);
        devIt != devices_.end()) {
      if (const auto resIt = devIt->second.resources.find(streamId);
          resIt != devIt->second.resources.end()) {
        subdeviceResource = &resIt->second;
      }
    }
  }
  uint64_t correlationId = toU64Clamped(activity.correlationId());
  uint64_t startNs = toU64Clamped(activity.timestamp());
  uint64_t durationNs = toU64Clamped(activity.duration());
  std::string name = activity.name();

  // For kernel stages, look up (or assign) a per-instance `kernel_iid`
  // that references an `InternedComputeKernel` record. Index-based
  // allocation keeps the iid varint-cheap; the record itself carries
  // the demangled name and process information that would otherwise
  // repeat on every launch. This deduplicates descriptions; it does not
  // uniquely identify kernels, since distinct kernels can share a name.
  // Non-kernel stages (memcpy /
  // memset / user annotation) take the raw `set_name(string)` path —
  // those names are short and don't repeat enough to be worth
  // interning.
  const bool isKernel = (stageIid == kGpuKernelStageIid);
  uint64_t kernelIid = 0;
  if (isKernel) {
    auto [it, inserted] = kernelIidByName_.try_emplace(name, nextKernelIid_);
    if (inserted) {
      ++nextKernelIid_;
    }
    kernelIid = it->second;
  }
  // One logical emit per render-stage event (kernel / memcpy /
  // memset / user-annotation). Outside the Trace lambda so it
  // doesn't multi-count once per active session.
  enqueuedCount_++;

  // Resolve the activity's launch metadata once, outside the lambda (the SDK
  // invokes the lambda once per active session).
  KernelLaunchInfo launchInfo;
  GpuLaunchMetadataHooks launchHooks{
      .resolveHwQueueName =
          [this](std::string_view fieldName, int64_t value) {
            return resolveCustomHwQueueName(fieldName, value);
          },
      .shouldDropRawJson =
          [this](ActivityType type, std::string_view fieldName) {
            return shouldDropRawJsonMetadata(type, fieldName);
          },
      .isKnownRawJson =
          [this](ActivityType type, std::string_view fieldName) {
            return isKnownRawJsonMetadata(type, fieldName);
          },
  };
  GpuLaunchMetadataVisitor metadataVisitor{
      launchInfo, activity.type(), jsonFallbackFields_, launchHooks};
  activity.visitTypedMetadata(metadataVisitor);
  if (metadataVisitor.sawJsonFallbackField()) {
    LOGGER_OBSERVER_ADD_METADATA(
        "perfetto_json_fallback_fields",
        nlohmann::json(jsonFallbackFields_).dump());
  }

  // Resolve queue identity once per logical activity. The values are reused by
  // the interned queue specification, generic TrackDescriptors, and the
  // canonical render-stage event.
  //
  // Precedence for both `hw_queue_iid` and the queue display name:
  //   1. `hwQueueIidOverride` (fixed lane, e.g. fallback GPU_USER_ANNOTATION)
  //   2. `launchInfo.hwQueueName` (producer-supplied queue name, e.g. MTIA)
  //   3. `launchInfo.channel` (CUPTI HW `channelID`)
  //   4. `launchInfo.hsaQueue` (process-local ROCm `hsa_queue` ID)
  //   5. registered subdevice resource name (cached on `ResourceEntry`)
  //   6. stream id fallback
  HwQueueKey hwQueueKey{};
  if (launchInfo.channel) {
    hwQueueKey = {
        .kind = HwQueueKey::Kind::Channel,
        .deviceId = rawDeviceId,
        .id = static_cast<uint64_t>(*launchInfo.channel)};
  } else if (launchInfo.hsaQueue) {
    hwQueueKey = {
        .kind = HwQueueKey::Kind::HsaQueue,
        .deviceId = rawDeviceId,
        .id = *launchInfo.hsaQueue};
  } else {
    hwQueueKey = {
        .kind = HwQueueKey::Kind::Stream,
        .deviceId = rawDeviceId,
        .id = static_cast<uint64_t>(streamId)};
  }
  const bool hasLaunchHwQueueName =
      launchInfo.hwQueueName && !launchInfo.hwQueueName->empty();
  const bool hasSubdeviceResourceName =
      subdeviceResource != nullptr && !subdeviceResource->name.empty();
  uint64_t hwQueueIid{};
  std::string_view queueName;
  if (hwQueueIidOverride) {
    hwQueueIid = *hwQueueIidOverride;
  } else if (hasLaunchHwQueueName) {
    queueName = *launchInfo.hwQueueName;
    if (hasSubdeviceResourceName &&
        subdeviceResource->name == *launchInfo.hwQueueName) {
      if (subdeviceResource->hwQueueIid == 0) {
        subdeviceResource->hwQueueIid = getOrCreateHwQueueIid(
            std::to_string(rawDeviceId) + ":" + subdeviceResource->name);
      }
      hwQueueIid = subdeviceResource->hwQueueIid;
    } else {
      hwQueueIid = getOrCreateHwQueueIid(
          std::to_string(rawDeviceId) + ":" + *launchInfo.hwQueueName);
    }
  } else if (
      hasSubdeviceResourceName && !launchInfo.channel && !launchInfo.hsaQueue) {
    queueName = subdeviceResource->name;
    if (subdeviceResource->hwQueueIid == 0) {
      subdeviceResource->hwQueueIid = getOrCreateHwQueueIid(
          std::to_string(rawDeviceId) + ":" + subdeviceResource->name);
    }
    hwQueueIid = subdeviceResource->hwQueueIid;
  } else {
    hwQueueIid = getOrCreateHwQueueIid(hwQueueKey);
  }

  using ContextApi = perfetto::protos::pbzero::InternedGraphicsContext_Api;
  const bool isHip =
      graphicsContextApi_.load(std::memory_order_relaxed) == ContextApi::HIP;
  const char* const hardwareQueuesGroupName = isHip ? "Queues" : "Channels";
  std::optional<std::string> cachedQueueName;
  auto resolveQueueName = [&]() -> const std::string& {
    if (!cachedQueueName) {
      if (hasLaunchHwQueueName) {
        cachedQueueName = *launchInfo.hwQueueName;
      } else if (launchInfo.channel) {
        cachedQueueName = std::string(isHip ? "Queue #" : "Channel #") +
            std::to_string(*launchInfo.channel);
      } else if (launchInfo.hsaQueue) {
        // Display a small per-device ordinal rather than the raw HSA queue ID.
        const uint64_t displayIndex =
            getOrCreateHsaQueueDisplayIndex(deviceId, *launchInfo.hsaQueue);
        cachedQueueName = "Queue #" + std::to_string(displayIndex);
      } else if (hasSubdeviceResourceName) {
        cachedQueueName = subdeviceResource->name;
      } else {
        cachedQueueName = "Stream #" + std::to_string(streamId);
      }
    }
    return *cachedQueueName;
  };

  const bool hasConcreteGpu =
      deviceId >= 0 && deviceId <= std::numeric_limits<int32_t>::max();
  const std::optional<GenericGpuHardwareTracks> hardwareTracks =
      hasConcreteGpu && !hwQueueIidOverride
      ? std::make_optional(getOrCreateGenericGpuHardwareTracks(
            deviceId, rawDeviceId, hwQueueIid, hwQueueKey, queueName))
      : std::nullopt;
  const std::optional<uint64_t> hwQueueId = hardwareTracks
      ? std::make_optional(hardwareTracks->hwQueueId)
      : std::nullopt;
  const std::string_view customLogicalApiName =
      customRenderStageLogicalApiName(activity.type());
  const bool isCustomRenderStage = !customLogicalApiName.empty();
  const bool supportsLogicalQueue =
      activity.type() == ActivityType::CONCURRENT_KERNEL ||
      activity.type() == ActivityType::GPU_MEMCPY ||
      activity.type() == ActivityType::GPU_MEMSET || isCustomRenderStage;
  // Subdevice / custom render stages store their hardware resource/lane in
  // `activity.resourceId()` and carry their logical stream in `"stream"`
  // metadata; omit `logical_queue_id` when streamless.
  std::optional<int64_t> logicalStreamId = launchInfo.logicalStream;
  if (!logicalStreamId && !isCustomRenderStage && !hasSubdevice &&
      streamId >= 0) {
    logicalStreamId = streamId;
  }
  const std::optional<GenericGpuLogicalTrack> logicalTrack =
      !hwQueueIidOverride && supportsLogicalQueue && logicalStreamId
      ? getOrCreateGenericGpuLogicalTrack(
            deviceId, *logicalStreamId, customLogicalApiName)
      : std::nullopt;

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();

    if (hardwareTracks &&
        !state->emittedTrackDescriptors.contains(hardwareTracks->queueUuid)) {
      if (hasSubdevice) {
        const uint64_t subdeviceTrackUuid = emitDeviceChainDescriptors(
            ctx, rawDeviceId, /*emitUnregisteredRoot=*/true);
        emitTrackDescriptorIfNew(
            ctx,
            *state,
            hardwareTracks->queueUuid,
            [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
              descriptor->set_parent_uuid(subdeviceTrackUuid);
              descriptor->set_name(resolveQueueName());
              if (subdeviceResource != nullptr) {
                descriptor->set_sibling_order_rank(
                    static_cast<int32_t>(subdeviceResource->sortIndex));
              }
              setGpuTrackDescriptor(descriptor, std::nullopt, hwQueueId);
            });
      } else {
        emitPhysicalGpuRootDescriptor(ctx, deviceId);
        emitTrackDescriptorIfNew(
            ctx,
            *state,
            hardwareTracks->channelsUuid,
            [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
              descriptor->set_parent_uuid(hardwareTracks->gpuUuid);
              descriptor->set_name(hardwareQueuesGroupName);
              descriptor->set_sibling_order_rank(100);
              setGpuTrackDescriptor(descriptor);
            });
        emitTrackDescriptorIfNew(
            ctx,
            *state,
            hardwareTracks->queueUuid,
            [&](perfetto::protos::pbzero::TrackDescriptor* descriptor) {
              descriptor->set_parent_uuid(hardwareTracks->channelsUuid);
              descriptor->set_name(resolveQueueName());
              setGpuTrackDescriptor(descriptor, std::nullopt, hwQueueId);
            });
      }
    }

    if (logicalTrack) {
      emitGenericGpuLogicalDescriptors(
          ctx,
          *state,
          processUuid_,
          logicalTrack->apiName,
          logicalTrack->deviceId,
          logicalTrack->resourceId,
          logicalTrack->apiUuid,
          logicalTrack->deviceUuid,
          logicalTrack->queueUuid,
          logicalTrack->logicalQueueId);
    }

    auto packet = ctx.NewTracePacket();

    packet->set_timestamp(startNs);
    if (!state->defaultsEmitted) {
      packet->set_timestamp_clock_id(kClockId);
    }
    setSequenceFlags(packet, *state);

    bool needStaticInterned = !state->gpuStaticInternedEmitted;
    // Per-channel queue specs are emitted lazily via
    // `emitGpuHwQueueSpecIfNew`. Fixed-lane queue specs (User
    // Annotation, future additions) ship inside
    // `emitGpuStaticInternedData` so we don't re-check them.
    bool needHwQueueSpec = !hwQueueIidOverride.has_value() &&
        !state->gpuHwQueueInterned.contains(hwQueueIid);

    // For kernel stages, intern the event name and the
    // `InternedComputeKernel` record on first sight in this sequence.
    // Both go into the same `InternedData` block opened below.
    InternedItem nameItem{.iid = 0, .isNew = false};
    bool needKernelInterned = false;
    if (isKernel) {
      nameItem = internEventName(*state, name);
      needKernelInterned = !state->emittedKernelIids.contains(kernelIid);
    }

    // Resolve dynamic compute-arg names for any metadata keys without a
    // stable `ComputeArgIid` (the fallback bucket — see
    // `KernelLaunchInfo::remaining`). Names first seen this sequence get an
    // `InternedComputeArgName` record in the block below, mirroring how new
    // event names are interned. Object iteration is key-sorted, so the
    // emitted arg order is deterministic.
    std::vector<FallbackComputeArg> fallbackArgs;
    bool needFallbackArgNames = false;
    if (launchInfo.remaining.is_object()) {
      fallbackArgs.reserve(launchInfo.remaining.size());
      for (const auto& kv : launchInfo.remaining.items()) {
        InternedItem argName = internComputeArgName(*state, kv.key());
        needFallbackArgNames |= argName.isNew;
        fallbackArgs.push_back(
            {.iid = argName.iid,
             .isNew = argName.isNew,
             .name = kv.key(),
             .value = &kv.value()});
      }
    }

    if (needStaticInterned || needHwQueueSpec || nameItem.isNew ||
        needKernelInterned || needFallbackArgNames) {
      auto* interned = packet->set_interned_data();
      // `graphicsContextApi_` is resolved once in `handleTraceStart`
      // from the GPU device name (see the comment on the member in
      // the header). Defaults to `UNDEFINED` when no matching device
      // name is available.
      using Api = perfetto::protos::pbzero::InternedGraphicsContext_Api;
      Api api =
          static_cast<Api>(graphicsContextApi_.load(std::memory_order_relaxed));
      emitGpuStaticInternedData(*interned, *state, api);
      if (needHwQueueSpec) {
        emitGpuHwQueueSpecIfNew(
            *interned, *state, hwQueueIid, hwQueueId, resolveQueueName());
      }
      if (nameItem.isNew) {
        writeInternedEventName(*interned, nameItem.iid, name);
      }
      if (needKernelInterned) {
        state->emittedKernelIids.insert(kernelIid);
        // Emit an `InternedComputeKernel` via the typed
        // `GpuInternedData::add_compute_kernels()` extension setter.
        // Field layout:
        //   1 iid
        //   2 mangled_name (skipped — kineto only exposes the demangled
        //     form today)
        //   3 demangled_name
        //   4 arch (intentionally skipped — it should describe what the
        //     kernel was compiled for, not the device running it; kineto
        //     only has the latter)
        //   5 repeated `ExtraComputeArg` (name_iid + value)
        auto* gpuInterned =
            static_cast<perfetto::protos::pbzero::GpuInternedData*>(interned);
        auto* kernelMsg = gpuInterned->add_compute_kernels();
        kernelMsg->set_iid(kernelIid);
        kernelMsg->set_demangled_name(name);
        // Only name and process information are safe to share across
        // same-named kernels. Attributes that can vary between those kernels
        // belong on the launch until Kineto exposes a unique kernel identity
        // (e.g. binary, mangled name, and compiled architecture).
        // process_name: use the label kineto registered for our pid
        // via `handleDeviceInfo` (falls back to a generic string when
        // none is registered) and truncate to the same 15-char cap
        // the Linux kernel applies to `/proc/<pid>/comm`
        // (`TASK_COMM_LEN - 1`).
        constexpr size_t kProcessNameMaxLen = 15;
        const auto pid = static_cast<int64_t>(libkineto::processId());
        std::string procName =
            hostProcessName_.empty() ? getProcessName() : hostProcessName_;
        if (procName.size() > kProcessNameMaxLen) {
          procName.resize(kProcessNameMaxLen);
        }
        addComputeArgString(kernelMsg, ComputeArgIid::ProcessName, procName);
        addComputeArgUint(
            kernelMsg, ComputeArgIid::ProcessId, static_cast<uint64_t>(pid));
      }
      // Emit `InternedComputeArgName` records for fallback arg names first
      // seen this sequence, so the per-launch args below resolve.
      for (const auto& fa : fallbackArgs) {
        if (fa.isNew) {
          writeInternedComputeArgName(*interned, fa.iid, fa.name);
        }
      }
    }

    auto* event = packet->set_gpu_render_stage_event();
    // GPU user annotations carry CPU-op correlation ids rather than host
    // runtime launch ids; omit `event_id` so they never collide with
    // `render_stage_submission_event_ids` on real kernel/memcpy launches.
    if (stageIid != kGpuUserAnnotationStageIid) {
      event->set_event_id(encodeRankEventId(correlationId));
    }
    event->set_duration(durationNs);
    // gpu_id is an int32 device index. Skip when the source activity has no
    // concrete GPU (kineto encodes "no GPU" as deviceId=-1 for OVERHEAD /
    // GPU_USER_ANNOTATION, or ids above INT32_MAX).
    if (hasConcreteGpu) {
      event->set_gpu_id(static_cast<int32_t>(deviceId));
    }
    event->set_hw_queue_iid(hwQueueIid);
    event->set_stage_iid(stageIid);
    event->set_context(kGpuGraphicsContextIid);
    if (logicalTrack) {
      event->set_logical_queue_id(logicalTrack->logicalQueueId);
    }
    if (isKernel) {
      // Kernel events: reference the interned event name and the
      // `InternedComputeKernel` record. Consumers join the record's
      // fields (process name/id) via the kernel_iid
      // reference.
      event->set_name_iid(nameItem.iid);
      event->set_kernel_iid(kernelIid);
    } else {
      event->set_name(name);
    }

    // Populate the `launch` sub-message with typed launch metadata.
    // Kernels carry `grid_size` / `workgroup_size` (Dim3) plus
    // per-launch `args` (occupancy, shared mem, etc.); memcpy /
    // memset get a smaller args set (just device + stream). Each
    // `args` entry uses a `name_iid` from the `kGpuComputeArgNames`
    // table — inline `set_name(string)` is not honored, only the
    // interned-iid path is valid.
    {
      auto* launch = event->set_launch();
      auto setDim3 = [](auto* dim, const std::array<uint32_t, 3>& v) {
        dim->set_x(v[0]);
        dim->set_y(v[1]);
        dim->set_z(v[2]);
      };

      if (stageIid == kGpuKernelStageIid) {
        // Grid / workgroup shape is emitted only when the producer supplies it.
        // Kernels with no launch shape (e.g. SPMD MTIA insight layers, which
        // have no grid/block) emit none, so they are not misread as a
        // single-thread launch and the CUDA launch-statistics section does not
        // render for them.
        if (launchInfo.gridDim && launchInfo.blockDim) {
          const auto& gridDim = *launchInfo.gridDim;
          const auto& blockDim = *launchInfo.blockDim;
          setDim3(launch->set_grid_size(), gridDim);
          setDim3(launch->set_workgroup_size(), blockDim);
          const uint64_t workgroupScalar =
              static_cast<uint64_t>(blockDim[0]) * blockDim[1] * blockDim[2];
          const uint64_t gridScalar =
              static_cast<uint64_t>(gridDim[0]) * gridDim[1] * gridDim[2];
          addComputeArgUint(
              launch, ComputeArgIid::WorkgroupSize, workgroupScalar);
          addComputeArgUint(launch, ComputeArgIid::GridSize, gridScalar);
          addComputeArgUint(
              launch, ComputeArgIid::ThreadCount, gridScalar * workgroupScalar);
        }
        // Kernel names need not be unique. Preserve attributes that can vary
        // between same-named kernels on each launch until the producer
        // supplies a unique kernel identity.
        // TODO: Use unique kernel IDs and move RegistersPerThread back to
        // kernel args.
        if (launchInfo.registersPerThread) {
          addComputeArgUint(
              launch,
              ComputeArgIid::RegistersPerThread,
              *launchInfo.registersPerThread);
        }
        if (launchInfo.sharedMemDynamic) {
          addComputeArgUint(
              launch,
              ComputeArgIid::SharedMemDynamic,
              *launchInfo.sharedMemDynamic);
        }
        if (!launchInfo.occupancyFailed) {
          if (launchInfo.occupancyLimitBlocks) {
            addComputeArgUint(
                launch,
                ComputeArgIid::OccupancyLimitBlocks,
                *launchInfo.occupancyLimitBlocks);
          }
          if (launchInfo.occupancyLimitRegisters) {
            addComputeArgUint(
                launch,
                ComputeArgIid::OccupancyLimitRegisters,
                *launchInfo.occupancyLimitRegisters);
          }
          if (launchInfo.occupancyLimitSharedMem) {
            addComputeArgUint(
                launch,
                ComputeArgIid::OccupancyLimitSharedMem,
                *launchInfo.occupancyLimitSharedMem);
          }
          if (launchInfo.occupancyLimitWarps) {
            addComputeArgUint(
                launch,
                ComputeArgIid::OccupancyLimitWarps,
                *launchInfo.occupancyLimitWarps);
          }
          if (launchInfo.occupancyLimitBarriers) {
            addComputeArgUint(
                launch,
                ComputeArgIid::OccupancyLimitBarriers,
                *launchInfo.occupancyLimitBarriers);
          }
        }
        if (launchInfo.maxWarpsPerCyclePct) {
          addComputeArgDouble(
              launch,
              ComputeArgIid::SmMaximumWarpsPerActiveCyclePct,
              *launchInfo.maxWarpsPerCyclePct);
        }
        if (launchInfo.maxWarpsAvgPerCycle) {
          addComputeArgDouble(
              launch,
              ComputeArgIid::SmMaximumWarpsAvgPerActiveCycle,
              *launchInfo.maxWarpsAvgPerCycle);
        }
      }
      // device / stream / context get stable iids (see the stability
      // criterion). Everything else (channel, channel_type, queued,
      // graph_id/graph_node_id, num_bytes, ...) rides the dynamic fallback
      // below.
      if (launchInfo.device) {
        addComputeArgUint(launch, ComputeArgIid::Device, *launchInfo.device);
      }
      if (launchInfo.stream) {
        addComputeArgUint(launch, ComputeArgIid::Stream, *launchInfo.stream);
      }
      if (launchInfo.context) {
        addComputeArgUint(launch, ComputeArgIid::Context, *launchInfo.context);
      }
      // Fallback: every metadata key without a stable `ComputeArgIid`,
      // emitted via its dynamically-interned name so nothing is dropped —
      // both unmodeled keys (e.g. peer-to-peer memcpy's src/dst device +
      // context) and the deliberately-demoted fields above.
      for (const auto& fa : fallbackArgs) {
        addFallbackComputeArg(launch, fa.iid, *fa.value);
      }
    }
  });
}

template <typename MetadataVisitor>
void PerfettoTraceLogger::emitBeginEvent(
    const ITraceActivity& activity,
    uint64_t trackUuid,
    const std::string& category,
    const MetadataFieldFilter& skipField,
    const TrackEventExtensionWriter& writeExtension) {
  emitEvent<MetadataVisitor>(
      activity,
      trackUuid,
      category,
      TrackEventKind::SliceBegin,
      skipField,
      writeExtension);
}

template <typename MetadataVisitor>
void PerfettoTraceLogger::emitEvent(
    const ITraceActivity& activity,
    uint64_t trackUuid,
    const std::string& category,
    TrackEventKind kind,
    const MetadataFieldFilter& skipField,
    const TrackEventExtensionWriter& writeExtension) {
  // One logical emit per event, outside the Trace lambda so it
  // doesn't multi-count once per active session.
  enqueuedCount_++;
  // Resolve the activity's metadata once, outside the lambda (the SDK invokes
  // the lambda once per active session).
  KinetoMetadata md;
  MetadataVisitor metadataVisitor{
      md, jsonFallbackFields_, skipField ? &skipField : nullptr};
  activity.visitTypedMetadata(metadataVisitor);
  if (metadataVisitor.sawJsonFallbackField()) {
    LOGGER_OBSERVER_ADD_METADATA(
        "perfetto_json_fallback_fields",
        nlohmann::json(jsonFallbackFields_).dump());
  }

  const bool isHostApi = isHostApiActivityType(activity.type());
  const bool suppressLegacyFlows = isHostApi ||
      activity.type() == libkineto::ActivityType::CONCURRENT_KERNEL ||
      activity.type() == libkineto::ActivityType::GPU_MEMCPY ||
      activity.type() == libkineto::ActivityType::GPU_MEMSET ||
      activity.type() == libkineto::ActivityType::CUDA_SYNC ||
      activity.type() == libkineto::ActivityType::CUDA_EVENT;

  // Detect duplicate flow sources / terminators once per logical emit
  // (outside the Trace lambda, which would otherwise re-fire the
  // warning once per active session). Only applies to the inline
  // non-host-API path: host-API launches sidestep `flow_ids` via
  // `gpu_correlation.render_stage_submission_event_ids`, which fans
  // out 1->N natively. Legacy `flow_ids` chain rather than fan out,
  // so a second source or terminator on the same id silently collapses
  // into a single chained `flow_table` row — warn so a misbehaving
  // producer is visible.
  if (activity.flowId() != 0) {
    if (!suppressLegacyFlows) {
      // Keyed on `flowId` alone, not `(flowId, flowType)`: `flowType` is
      // surfaced separately as a `__flow_type__` debug annotation and does
      // not participate in `flow_tracker` chaining — two distinct flows
      // sharing the same `flowId` collapse into a single chained
      // `flow_table` row regardless of `flowType`. So `flowId` is the
      // right dedup key for catching the actual hazard.
      const int64_t flowId = activity.flowId();
      const bool isSource = activity.flowStart();
      auto& seen = isSource ? seenSourceFlowIds_ : seenTerminatingFlowIds_;
      if (!seen.insert(flowId).second) {
        LOG_FIRST_N(WARNING, 5)
            << "PerfettoTraceLogger: duplicate flow "
            << (isSource ? "source" : "terminator") << " for flow_id=" << flowId
            << " on activity '" << activity.name()
            << "' (type=" << static_cast<int>(activity.type())
            << "); 1->N / N->1 flows are only supported for "
            << "host->device correlation via `gpu_correlation."
            << "render_stage_submission_event_ids`. Legacy `flow_ids` "
            << "will chain rather than fan out.";
      }
    }
  }

  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    auto packet = ctx.NewTracePacket();

    packet->set_timestamp(toU64Clamped(activity.timestamp()));
    setSequenceFlags(packet, *state);

    if (!state->defaultsEmitted) {
      // Per-sequence defaults: pin the clock and the most-frequently-used
      // track (assumed to be this event's track, which for CPU-op
      // workloads is usually the main training thread). Subsequent packets
      // can omit timestamp_clock_id entirely and set_track_uuid only when
      // the track differs from the default.
      //
      // Decoupled from `firstPacket` so we still emit defaults even when
      // some other path (e.g. `handleTraceSpan`, `emitGpuRenderStage`)
      // already emitted the first packet on this sequence — those paths
      // don't benefit from a TrackEvent-shaped default, so we wait until
      // the first `emitBeginEvent` to plant them.
      state->defaultTrackUuid = trackUuid;
      state->defaultsEmitted = true;
      auto* defaults = packet->set_trace_packet_defaults();
      defaults->set_timestamp_clock_id(kClockId);
      auto* teDefaults = defaults->set_track_event_defaults();
      teDefaults->set_track_uuid(state->defaultTrackUuid);
    }
    // No `timestamp_clock_id` here — the `trace_packet_defaults`
    // emitted above (or by a prior emitBeginEvent on this sequence)
    // already pins it for the rest of the sequence.

    // Intern event name and category to avoid repeating strings.
    // `category` is captured from the enclosing scope; reuse it instead of
    // recomputing.
    const std::string& eventName = activity.name();
    auto name = internEventName(*state, eventName);
    auto cat = internCategory(*state, category);

    // Scan the remainder of `md` for debug_annotation interning
    // BEFORE the track_event is opened — once `set_track_event()`
    // runs, we can no longer write back into `interned_data`.
    std::vector<std::pair<std::string, uint64_t>> newAnnotationNames;
    std::vector<std::pair<std::string, uint64_t>> newAnnotationStringValues;
    for (auto it = md.remaining.begin(); it != md.remaining.end(); ++it) {
      scanDebugAnnotationForInterning(
          it.key(),
          it.value(),
          *state,
          newAnnotationNames,
          newAnnotationStringValues);
    }

    // External id mirrors output_json's ChromeTraceLogger derivation:
    // prefer linkedActivity's correlationId, fall back to own
    // correlationId except for runtime/kernel/memcpy types where a
    // self-link would be spurious. Surfaced as a typed extension field
    // (kExternalId) below — no debug annotation needed for the
    // standard CPU-op path.
    int64_t externalId = 0;
    const auto* linked = activity.linkedActivity();
    if (linked != nullptr) {
      externalId = linked->correlationId();
    } else {
      // The listed types are the runtime/kernel/memcpy categories whose
      // own correlationId would self-link spuriously; every other type
      // gets its own correlationId via the default branch.
      // @lint-ignore CLANGTIDY clang-diagnostic-switch-enum
      switch (activity.type()) {
        case libkineto::ActivityType::GPU_MEMCPY:
        case libkineto::ActivityType::GPU_MEMSET:
        case libkineto::ActivityType::CONCURRENT_KERNEL:
        case libkineto::ActivityType::CUDA_RUNTIME:
        case libkineto::ActivityType::CUDA_DRIVER:
        case libkineto::ActivityType::XPU_RUNTIME:
        case libkineto::ActivityType::XPU_DRIVER:
        case libkineto::ActivityType::PRIVATEUSE1_RUNTIME:
        case libkineto::ActivityType::PRIVATEUSE1_DRIVER:
          break;
        default:
          externalId = activity.correlationId();
          break;
      }
    }

    if (name.isNew || cat.isNew || !newAnnotationNames.empty() ||
        !newAnnotationStringValues.empty()) {
      auto* interned = packet->set_interned_data();
      if (name.isNew) {
        writeInternedEventName(*interned, name.iid, eventName);
      }
      if (cat.isNew) {
        writeInternedCategory(*interned, cat.iid, category);
      }
      for (const auto& [annName, iid] : newAnnotationNames) {
        writeInternedDebugAnnotationName(*interned, iid, annName);
      }
      for (const auto& [val, iid] : newAnnotationStringValues) {
        writeInternedDebugAnnotationStringValue(*interned, iid, val);
      }
    }

    auto* te = packet->set_track_event();
    te->set_type(
        kind == TrackEventKind::Instant
            ? perfetto::protos::pbzero::TrackEvent::TYPE_INSTANT
            : perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_BEGIN);
    te->AppendVarInt(
        perfetto::protos::pbzero::TrackEvent::kNameIidFieldNumber, name.iid);
    if (trackUuid != state->defaultTrackUuid) {
      te->set_track_uuid(trackUuid);
    }
    te->AppendVarInt(
        perfetto::protos::pbzero::TrackEvent::kCategoryIidsFieldNumber,
        cat.iid);

    // Write the typed `KinetoActivity` extension on `TrackEvent`.
    // Carries every Kineto-specific datum we know how to type:
    // correlation/external IDs, sequence/fwd-thread/record-function ids,
    // input tensor metadata, and flow type. Anything we can't promote
    // (GPU kernel block size, occupancy, queue/wait stats, etc.) still
    // surfaces through `md.remaining` as a plain debug_annotation
    // below. For standard CPU ops every field lives on the extension,
    // so the activity has no debug_annotations at all.
    const int ft = activity.flowType();
    size_t numInputs = std::max(
        {md.inputDims.size(),
         md.inputStrides.size(),
         md.inputDtypes.size(),
         md.concreteInputs.size()});
    bool hasKinetoExtensionData = activity.correlationId() != 0 ||
        externalId != 0 || md.evIdx.has_value() ||
        md.sequenceNumber.has_value() || md.fwdThreadId.has_value() ||
        md.recordFunctionId.has_value() || md.cbid.has_value() ||
        numInputs > 0 || (ft > 0 && ft <= 2);

    if (hasKinetoExtensionData) {
      using KinetoActivityPbz = ::kineto::protos::pbzero::KinetoActivity;
      using KinetoTrackEventPbz = ::kineto::protos::pbzero::KinetoTrackEvent;
      // Open the typed `KinetoTrackEvent.kineto` extension.
      // BeginNestedMessage with the typed return type gives us a
      // `pbzero::KinetoActivity*` for typed setter writes; the field
      // number constant comes from the generated `KinetoTrackEvent`
      // pbzero class. The accessor is non-null by API contract; the
      // `kineto != nullptr` check is a safety net to satisfy the static
      // analyzer and is never expected to fail at runtime.
      if (auto* kineto = te->BeginNestedMessage<KinetoActivityPbz>(
              KinetoTrackEventPbz::kKinetoFieldNumber);
          kineto != nullptr) {
        if (activity.correlationId() != 0) {
          kineto->set_correlation_id(toU64Clamped(activity.correlationId()));
        }
        if (md.sequenceNumber) {
          kineto->set_sequence_number(toU64Clamped(*md.sequenceNumber));
        }
        if (md.fwdThreadId) {
          kineto->set_fwd_thread_id(toU64Clamped(*md.fwdThreadId));
        }
        if (md.recordFunctionId) {
          kineto->set_record_function_id(toU64Clamped(*md.recordFunctionId));
        }

        for (size_t i = 0; i < numInputs; i++) {
          emitInput(
              *kineto,
              i,
              md.inputDims,
              md.inputStrides,
              md.inputDtypes,
              md.concreteInputs);
        }

        if (ft > 0 && ft <= 2) {
          kineto->set_flow_type(ft);
        }
        if (externalId != 0) {
          kineto->set_external_id(toU64Clamped(externalId));
        }
        if (md.evIdx) {
          kineto->set_ev_idx(toU64Clamped(*md.evIdx));
        }
        if (md.cbid) {
          // cbid is a CUPTI enum id (uint32 in the proto); negatives are
          // impossible in practice but clamp anyway so the conversion is
          // well-defined for any int64 input.
          kineto->set_cbid(static_cast<uint32_t>(toU64Clamped(*md.cbid)));
        }
      }
    }

    if (writeExtension) {
      writeExtension(te);
    }

    // Host-side runtime / driver activities carry the `gpu_api`
    // extension plus the submission-event-id back-pointer to the
    // matching `GpuRenderStageEvent`. kineto's HIP backend reports
    // HIP runtime calls under `CUDA_RUNTIME` / `CUDA_DRIVER` (see
    // `RocprofActivity.h::type()`), so the kineto ActivityType alone
    // doesn't distinguish CUDA from HIP. The resolved API comes from
    // `graphicsContextApi_` (set in `handleTraceStart` from the GPU device
    // name); we reuse the same value here so the per-event tag matches the
    // one-shot `InternedGraphicsContext::api`. `UNDEFINED` is
    // emitted as-is when the producer's device family doesn't map
    // to any upstream `GpuApi` value; correlation still works
    // because the join is on `event_id == submission_event_id`,
    // not on `gpu_api`.
    // Emit upstream `GpuTrackEvent` extension fields (`gpu_api`,
    // `gpu_correlation`) on host-side CUDA / HIP API calls via the
    // typed pbzero extension setters from `gpu_track_event.pbzero.h`.
    // `gpu_correlation.render_stage_submission_event_ids` carries the
    // join key from host launch TrackEvents to GPU-side
    // `GpuRenderStageEvent` packets (`event_id == correlation_id` —
    // the GPU side already sets `event_id = correlation_id` via
    // `emitGpuRenderStage`). Bare non-launch API calls (cudaSetDevice
    // etc.) still get `gpu_api` for categorisation; they have a
    // non-zero correlation_id but no matching GPU event.
    if (isHostApi) {
      using GpuTrackEvent = perfetto::protos::pbzero::GpuTrackEvent;
      using GpuApi = perfetto::protos::pbzero::GpuApi;
      auto gpuApi = static_cast<GpuApi>(
          graphicsContextApi_.load(std::memory_order_relaxed));
      auto* gpuTe = static_cast<GpuTrackEvent*>(te);
      gpuTe->set_gpu_api(gpuApi);
      uint64_t key = encodeRankEventId(toU64Clamped(activity.correlationId()));
      if (key != kNoCorrelationId) {
        gpuTe->set_gpu_correlation()->add_render_stage_submission_event_ids(
            key);
      }
    }

    // Remaining metadata keys that weren't promoted to typed extension
    // fields go to debug_annotations as fallback.
    for (auto it = md.remaining.begin(); it != md.remaining.end(); ++it) {
      populateDebugAnnotation(
          *te->add_debug_annotations(), it.key(), it.value(), *state);
    }

    // Emit `flow_ids` / `terminating_flow_ids` inline for non-host-API
    // activities (e.g. device-side sync primitives) where the flow is
    // 1:1. Host-API launches are handled above by
    // `gpu_correlation.render_stage_submission_event_ids`, which fans
    // out 1->N natively for graph launches; emitting matching
    // `flow_ids` there would also encode the relationship but legacy
    // `flow_ids` semantics in Perfetto's `flow_tracker` chain multiple
    // ends with the same id into a single chained `flow_table` row —
    // wrong for fan-out. The GPU side never emits `flow_ids`, so
    // suppressing them here drops the pair entirely and the join
    // rides on `gpu_correlation` instead.
    if (!suppressLegacyFlows && activity.flowId() != 0) {
      if (activity.flowStart()) {
        te->add_flow_ids(activity.flowId());
      } else {
        te->add_terminating_flow_ids(activity.flowId());
      }
    }
  });
}

void PerfettoTraceLogger::emitEndEvent(
    const ITraceActivity& activity,
    uint64_t trackUuid) const {
  int64_t endTime = activity.timestamp() + activity.duration();
  trace([&](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();
    auto packet = ctx.NewTracePacket();

    packet->set_timestamp(toU64Clamped(endTime));
    if (!state->defaultsEmitted) {
      packet->set_timestamp_clock_id(kClockId);
    }
    // Route through setSequenceFlags so an end-event-first sequence
    // still carries the SEQ_INCREMENTAL_STATE_CLEARED anchor (the
    // begin event lives on its own sequence in the per-instance case,
    // and a mid-trace consumer attaching here must see the reset to
    // know its interning slate is empty).
    setSequenceFlags(packet, *state);

    auto* te = packet->set_track_event();
    te->set_type(perfetto::protos::pbzero::TrackEvent::TYPE_SLICE_END);
    if (trackUuid != state->defaultTrackUuid) {
      te->set_track_uuid(trackUuid);
    }
  });
}

void PerfettoTraceLogger::maybeFlush() {
  if ((enqueuedCount_ - drainedCount_ >= drainEveryNEvents_) ||
      (writer_ != nullptr && writer_->bufferedPackets >= drainEveryNEvents_)) {
    drainToFile();
  }
}

void PerfettoTraceLogger::drainToFile() {
  if (!writer_ || outputFd_ < 0 || outputWriteFailed_ ||
      writer_->bufferedPackets == 0) {
    return;
  }
  const std::vector<uint8_t> rawBatch = writer_->batch.SerializeAsArray();
  writer_->batch.Reset();
  writer_->bufferedPackets = 0;

  if (rawBatch.empty()) {
    drainedCount_ = enqueuedCount_;
    return;
  }
#if KINETO_HAS_PERFETTO_ZSTD
  if (packet_compression_enabled_) {
    const size_t bound = ZSTD_compressBound(rawBatch.size());
    std::vector<uint8_t> compressed(bound);
    const size_t compressedSize = ZSTD_compress(
        compressed.data(),
        compressed.size(),
        rawBatch.data(),
        rawBatch.size(),
        /*compressionLevel=*/1);
    if (!ZSTD_isError(compressedSize)) {
      protozero::HeapBuffered<perfetto::protos::pbzero::Trace> wrapper;
      wrapper->add_packet()->set_zstd_compressed_packets(
          compressed.data(), compressedSize);
      const std::vector<uint8_t> framed = wrapper.SerializeAsArray();
      errno = 0;
      if (!writeAll(
              outputFd_,
              reinterpret_cast<const char*>(framed.data()),
              framed.size())) {
        outputWriteFailed_ = true;
        if (!writeError_) {
          writeError_ = std::error_code(
              errno != 0 ? errno : EIO, std::generic_category());
        }
        return;
      }
      drainedCount_ = enqueuedCount_;
      return;
    }
    LOG(WARNING) << "PerfettoTraceLogger: ZSTD_compress failed ("
                 << ZSTD_getErrorName(compressedSize)
                 << "); writing batch uncompressed.";
  }
#else
  (void)packet_compression_enabled_;
#endif

  errno = 0;
  if (!writeAll(
          outputFd_,
          reinterpret_cast<const char*>(rawBatch.data()),
          rawBatch.size())) {
    outputWriteFailed_ = true;
    if (!writeError_) {
      writeError_ =
          std::error_code(errno != 0 ? errno : EIO, std::generic_category());
    }
    return;
  }
  drainedCount_ = enqueuedCount_;
}

void PerfettoTraceLogger::handleGenericActivity(
    const libkineto::GenericTraceActivity& activity) {
  handleActivity(activity);
}

void PerfettoTraceLogger::finalizeMemoryTrace(
    const std::string& /*fileName*/,
    const Config& /*config*/) {
  LOG(INFO) << "finalizeMemoryTrace not implemented for PerfettoTraceLogger";
}

void PerfettoTraceLogger::finalizeTrace(
    const Config& /*config*/,
    std::unique_ptr<ActivityBuffers> /*buffers*/,
    int64_t /*endTime*/) {
  finalizeTrace();
}

void PerfettoTraceLogger::flushAndCloseOutput() {
  if (finalized_) {
    return;
  }
  finalized_ = true;

  if (writer_) {
    if (outputFd_ >= 0 && !outputWriteFailed_ && !writer_->traceUuidEmitted) {
      emitDefaultTraceUuidPacket(
          *writer_->batch.get(),
          writer_->machineId,
          writer_->sequenceId,
          writer_->realtimeSampleNs);
      ++writer_->bufferedPackets;
      writer_->traceUuidEmitted = true;
    }
    drainToFile();
    writer_.reset();
  }
  if (outputFd_ >= 0) {
    errno = 0;
    if (closeOutputFd(outputFd_) != 0) {
      outputWriteFailed_ = true;
      if (!writeError_) {
        writeError_ =
            std::error_code(errno != 0 ? errno : EIO, std::generic_category());
      }
    }
    outputFd_ = -1;
    if (outputWriteFailed_) {
      if (!writeError_) {
        writeError_ = std::error_code(EIO, std::generic_category());
      }
      LOG(ERROR) << "PerfettoTraceLogger: failed writing Perfetto trace to "
                 << outputFileName_;
    } else if (traceFileName_.empty()) {
      LOG(INFO) << "PerfettoTraceLogger: wrote Perfetto trace to "
                << outputFileName_;
    }
  }
}

void PerfettoTraceLogger::finalizeTrace() {
  flushAndCloseOutput();
  if (traceFileName_.empty() || openedOutputFileName_.empty()) {
    return;
  }
  const std::string tempFileName = std::move(openedOutputFileName_);
  openedOutputFileName_.clear();
  if (writeError_ || outputWriteFailed_) {
    std::error_code removeEc;
    std::filesystem::remove(tempFileName, removeEc);
    return;
  }
  std::error_code renameEc;
  std::filesystem::rename(tempFileName, traceFileName_, renameEc);
  if (renameEc) {
    writeError_ = renameEc;
    std::error_code removeEc;
    std::filesystem::remove(tempFileName, removeEc);
    LOG(ERROR) << "PerfettoTraceLogger: failed to rename " << tempFileName
               << " to " << traceFileName_ << ": " << renameEc.message();
    return;
  }
  outputFileName_ = traceFileName_;
  LOG(INFO) << "PerfettoTraceLogger: wrote Perfetto trace to "
            << traceFileName_;
}

} // namespace KINETO_NAMESPACE
