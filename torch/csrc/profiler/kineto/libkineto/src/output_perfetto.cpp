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
#include <protos/perfetto/common/system_info.pbzero.h>
#include <protos/perfetto/common/trace_attributes.pbzero.h>
#include <protos/perfetto/trace/clock_snapshot.pbzero.h>
#include <protos/perfetto/trace/extension_descriptor.pbzero.h>
#include <protos/perfetto/trace/interned_data/interned_data.pbzero.h>
#include <protos/perfetto/trace/trace.pbzero.h>
#include <protos/perfetto/trace/trace_packet.pbzero.h>
#include <protos/perfetto/trace/trace_uuid.pbzero.h>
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

#include "EnvMetadata.h"
#include "ThreadUtil.h"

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
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace KINETO_NAMESPACE {

namespace {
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
  uint64_t nextEventNameIid = 1;

  // Per-sequence tracking of which track descriptor UUIDs have been
  // emitted on this sequence. The process-wide caches on
  // `PerfettoTraceLogger` only allocate the UUID; the actual
  // `TrackDescriptor` packet is gated by this set so a session that
  // attaches mid-trace still gets every descriptor it references.
  std::unordered_set<uint64_t> emittedTrackDescriptors;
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
constexpr uint32_t kClockId = perfetto::protos::pbzero::BUILTIN_CLOCK_REALTIME;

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

// Clamp a signed int64 to `uint64_t` after pinning negatives to 0.
constexpr uint64_t toU64Clamped(int64_t v) {
  return v < 0 ? 0 : static_cast<uint64_t>(v);
}

struct InternedItem {
  uint64_t iid;
  bool isNew;
};

InternedItem intern(
    std::unordered_map<std::string, uint64_t>& map,
    uint64_t& nextIid,
    const std::string& key) {
  auto [it, isNew] = map.try_emplace(key, nextIid);
  if (isNew) {
    ++nextIid;
  }
  return {it->second, isNew};
}

InternedItem internEventName(
    KinetoIncrementalState& state,
    const std::string& name) {
  return intern(state.internedEventNames, state.nextEventNameIid, name);
}

void writeInternedEventName(
    perfetto::protos::pbzero::InternedData& interned,
    uint64_t iid,
    const std::string& name) {
  auto* en = interned.add_event_names();
  en->set_iid(iid);
  en->set_name(name);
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
      if (errno == EINTR) {
        continue;
      }
      LOG(ERROR) << "PerfettoTraceLogger: failed writing trace to fd: "
                 // @lint-ignore CLANGTIDY facebook-hte-BadCall-strerror
                 << std::strerror(errno);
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

// Build-time-baked `FileDescriptorSet` covering kineto_track_event.proto
// (plus its `perfetto.protos.TrackEvent` stub dependency, via protoc
// `--include_imports`).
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
// set, else the global `world_size`.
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
    const auto digest = static_cast<uint32_t>(fnv1a64(bootId));
    return digest == 0 ? uint32_t{1} : digest;
  }();
  return kMachineId;
}

uint64_t computeProcessTrackUuid(uint32_t machineId, int32_t pid) {
  return (1ULL << 63) |
      fnv1a64(fmt::format("kineto.proc:{}:{}", machineId, pid));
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
        {CLOCK_BOOTTIME, BuiltinClock::BUILTIN_CLOCK_BOOTTIME},
        {CLOCK_REALTIME_COARSE, BuiltinClock::BUILTIN_CLOCK_REALTIME_COARSE},
        {CLOCK_MONOTONIC_COARSE, BuiltinClock::BUILTIN_CLOCK_MONOTONIC_COARSE},
        {CLOCK_REALTIME, BuiltinClock::BUILTIN_CLOCK_REALTIME},
        {CLOCK_MONOTONIC, BuiltinClock::BUILTIN_CLOCK_MONOTONIC},
        {CLOCK_MONOTONIC_RAW, BuiltinClock::BUILTIN_CLOCK_MONOTONIC_RAW},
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

// The drain interval must be >= 1 or the maybeFlush modulo is undefined.
constexpr size_t clampDrainInterval(size_t drainEveryNEvents) {
  return drainEveryNEvents == 0 ? size_t{1} : drainEveryNEvents;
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

bool PerfettoTraceLogger::initializeOutputStream(const std::string& filename) {
  if (outputFd_ >= 0) {
    closeOutputFd(outputFd_);
    outputFd_ = -1;
  }
  writer_.reset();
  openedOutputFileName_.clear();
  outputWriteFailed_ = false;
  finalized_ = false;

  outputFd_ = openOutputFd(filename.c_str());
  if (outputFd_ < 0) {
    outputWriteFailed_ = true;
    LOG(ERROR) << "PerfettoTraceLogger: failed to open output file "
               << filename
               // @lint-ignore CLANGTIDY facebook-hte-BadCall-strerror
               << ": " << std::strerror(errno);
    return false;
  }
  outputFileName_ = filename;
  openedOutputFileName_ = filename;

  auto writer = std::make_unique<WriterState>();
  writer->sequenceId = allocateProducerSequenceId();
  writer->machineId = perfettoMachineId();

  const std::vector<uint8_t> preamble =
      buildTracePreamble(writer->machineId, &writer->realtimeSampleNs);
  if (!writeAll(
          outputFd_,
          reinterpret_cast<const char*>(preamble.data()),
          preamble.size())) {
    outputWriteFailed_ = true;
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
  finalizeTrace();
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
  // Destructors must not let exceptions escape.
  try {
    finalizeTrace();
  } catch (const std::exception& e) {
    LOG(ERROR) << "PerfettoTraceLogger::~PerfettoTraceLogger: finalizeTrace "
                  "threw: "
               << e.what();
  } catch (...) {
    LOG(ERROR) << "PerfettoTraceLogger::~PerfettoTraceLogger: finalizeTrace "
                  "threw unknown exception";
  }
}

void PerfettoTraceLogger::handleTraceStart(
    const std::unordered_map<std::string, std::string>& metadata,
    const std::string& /*deviceProperties*/) {
  distributedIdentity_ = resolveDistributedIdentity(metadata);

  // Merge env-var metadata (host_name, PT_PROFILER_*); caller
  // metadata takes precedence on collision.
  auto combinedMetadata = libkineto::getEnvMetadata();
  for (const auto& [k, v] : metadata) {
    combinedMetadata[k] = v;
  }

  if (combinedMetadata.empty()) {
    return;
  }

  trace([&](TraceContext ctx) {
    auto traceIdIt = combinedMetadata.find("trace_id");
    if (traceIdIt != combinedMetadata.end()) {
      std::string_view raw = traceIdIt->second;
      if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        raw.remove_prefix(1);
        raw.remove_suffix(1);
      }
      if (raw.size() == 32) {
        auto parseHalf = [](std::string_view half, uint64_t* out) -> bool {
          uint64_t v = 0;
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

    bool hasOther = std::any_of(
        combinedMetadata.begin(), combinedMetadata.end(), [](const auto& kv) {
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
  });
  maybeFlush();
}

void PerfettoTraceLogger::handleDeviceInfo(const libkineto::DeviceInfo& info) {
  if (info.id == static_cast<int64_t>(libkineto::processId())) {
    hostProcessName_ = info.name;
  } else {
    devices_[info.id].name = info.label.empty() ? info.name : info.label;
  }
}

void PerfettoTraceLogger::handleResourceInfo(
    const libkineto::ResourceInfo& info) {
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
}

void PerfettoTraceLogger::handleOverheadInfo(
    const ActivityLogger::OverheadInfo& info,
    int64_t time) {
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

  const bool degenerate = span.endTime < span.startTime;

  emitProcessDescriptor(toU64Clamped(span.startTime));

  trace([this, trackUuid, &label, &span, degenerate](TraceContext ctx) {
    auto* state = ctx.GetIncrementalState();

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
      proc->set_process_name(
          hostProcessName_.empty() ? getProcessName() : hostProcessName_);
      if (distributedIdentity_.isDistributed) {
        setRankDimension(td, distributedIdentity_.rank);
      }
    }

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

void PerfettoTraceLogger::handleActivity(const ITraceActivity& activity) {
  activityCount_++;
  emitProcessDescriptor(toU64Clamped(activity.timestamp()));
  maybeFlush();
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
      if (!writeAll(
              outputFd_,
              reinterpret_cast<const char*>(framed.data()),
              framed.size())) {
        outputWriteFailed_ = true;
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

  if (!writeAll(
          outputFd_,
          reinterpret_cast<const char*>(rawBatch.data()),
          rawBatch.size())) {
    outputWriteFailed_ = true;
    return;
  }
  drainedCount_ = enqueuedCount_;
}

void PerfettoTraceLogger::finalizeTrace() {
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
    if (closeOutputFd(outputFd_) != 0) {
      outputWriteFailed_ = true;
    }
    outputFd_ = -1;
    if (outputWriteFailed_) {
      LOG(ERROR) << "PerfettoTraceLogger: failed writing Perfetto trace to "
                 << outputFileName_;
    } else {
      LOG(INFO) << "PerfettoTraceLogger: wrote Perfetto trace to "
                << outputFileName_;
    }
  }
}

} // namespace KINETO_NAMESPACE
