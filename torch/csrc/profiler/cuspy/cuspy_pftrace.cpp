#include <torch/csrc/profiler/cuspy/cuspy_pftrace.h>

// TORCH_CUPTI_PFTRACE is defined (see caffe2/CMakeLists.txt) only when the
// CUPTI stubs were generated at build time, which is what pulls in perfetto. In
// that case the real protozero encoder is compiled; otherwise this TU is a
// dependency-free stub (no perfetto) whose encoder raises -- Cuspy
// is unavailable at runtime without the stubs anyway.
#ifdef TORCH_CUPTI_PFTRACE

#include <perfetto.h>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_map>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// miniz is included last: its zlib-compatible macros (deflate, compress, ...)
// must not shadow identifiers in the perfetto/nlohmann/std headers above. We
// use only the mz_-prefixed API below, so the macros are harmless here.
#include <miniz.h>

namespace torch::profiler::impl {

namespace {
namespace pbz = perfetto::protos::pbzero;

// gzip-compress at the given level (0-9; 1 = fast, the default) so the result
// is a ready-to-write .pftrace.gz. Done here, not in Python, so the
// uncompressed trace (tens of MB) never crosses the pybind boundary. miniz (the
// in-tree deflate) has no gzip-header mode, so we deflate raw (windowBits -15)
// and wrap it in a minimal gzip frame: a 10-byte header + the raw stream + an
// 8-byte trailer (CRC32 then uncompressed size mod 2^32, both little-endian).
// Falls back to the uncompressed bytes if deflate init fails (e.g. an
// out-of-range level).
std::string gzipCompress(const std::string& data, int level) {
  mz_stream zs{};
  if (mz_deflateInit2(&zs, level, MZ_DEFLATED, -15, 8, MZ_DEFAULT_STRATEGY) !=
      MZ_OK) {
    return data;
  }
  // deflate does not modify the input; the const_cast satisfies miniz's
  // non-const next_in.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  zs.next_in = reinterpret_cast<unsigned char*>(const_cast<char*>(data.data()));
  zs.avail_in = static_cast<unsigned int>(data.size());
  std::string out;
  out.reserve(data.size() / 3 + 64);
  // gzip header: magic (1f 8b), deflate method (08), no flags, zero mtime, no
  // extra flags, unknown OS (ff).
  static constexpr std::array<char, 10> kHeader = {
      '\x1f', '\x8b', '\x08', 0, 0, 0, 0, 0, 0, '\xff'};
  out.append(kHeader.data(), kHeader.size());
  std::array<char, 1 << 16> buf{};
  int ret = MZ_OK;
  do {
    zs.next_out = reinterpret_cast<unsigned char*>(buf.data());
    zs.avail_out = static_cast<unsigned int>(buf.size());
    ret = mz_deflate(&zs, MZ_FINISH);
    out.append(buf.data(), buf.size() - zs.avail_out);
  } while (ret == MZ_OK);
  mz_deflateEnd(&zs);
  const auto crc = static_cast<uint32_t>(mz_crc32(
      MZ_CRC32_INIT,
      reinterpret_cast<const unsigned char*>(data.data()),
      data.size()));
  for (uint32_t trailer : {crc, static_cast<uint32_t>(data.size())}) {
    for (int i = 0; i < 4; ++i) {
      out.push_back(static_cast<char>((trailer >> (8 * i)) & 0xff));
    }
  }
  return out;
}

// Emit a parsed JSON value into a DebugAnnotation (recursing for object/array),
// mirroring the chrome path's typed args.
void emitJsonValue(pbz::DebugAnnotation* a, const nlohmann::json& v) {
  if (v.is_object()) {
    for (auto it = v.begin(); it != v.end(); ++it) {
      auto* d = a->add_dict_entries();
      d->set_name(it.key());
      emitJsonValue(d, it.value());
    }
  } else if (v.is_array()) {
    for (const auto& e : v) {
      emitJsonValue(a->add_array_values(), e);
    }
  } else if (v.is_boolean()) {
    a->set_bool_value(v.get<bool>());
  } else if (v.is_number_float()) {
    a->set_double_value(v.get<double>());
  } else if (v.is_number()) {
    a->set_int_value(v.get<int64_t>());
  } else if (v.is_string()) {
    a->set_string_value(v.get<std::string>());
  } else { // null
    a->set_string_value("null");
  }
}

// Spread one JSON blob onto a TrackEvent like _annotation_to_args: object ->
// top-level keys each an annotation; list -> a single "annotation" string
// (json.dumps); scalar -> a single typed "annotation"; parse failure -> the raw
// blob as "annotation".
void emitJsonBlob(pbz::TrackEvent* te, const char* data, size_t len) {
  auto parsed = nlohmann::json::parse(data, data + len, nullptr, false);
  if (parsed.is_discarded()) {
    auto* a = te->add_debug_annotations();
    a->set_name("annotation");
    a->set_string_value(data, len);
  } else if (parsed.is_object()) {
    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
      auto* a = te->add_debug_annotations();
      a->set_name(it.key());
      emitJsonValue(a, it.value());
    }
  } else if (parsed.is_array()) {
    auto* a = te->add_debug_annotations();
    a->set_name("annotation");
    a->set_string_value(parsed.dump());
  } else {
    auto* a = te->add_debug_annotations();
    a->set_name("annotation");
    emitJsonValue(a, parsed);
  }
}

// Spread one JSON blob onto a GpuRenderStageEvent as extra_data (name/value
// string pairs), the extra_data analogue of emitJsonBlob: object -> one entry
// per top-level key (value = the raw string for a JSON string, else the compact
// dump()); array / scalar / parse failure -> a single "metadata" entry.
// extra_data has no typed values, so everything is stringified.
void emitJsonExtraData(
    pbz::GpuRenderStageEvent* gse,
    const char* data,
    size_t len) {
  auto parsed = nlohmann::json::parse(data, data + len, nullptr, false);
  if (parsed.is_object()) {
    for (auto it = parsed.begin(); it != parsed.end(); ++it) {
      auto* ed = gse->add_extra_data();
      ed->set_name(it.key());
      const auto& v = it.value();
      ed->set_value(v.is_string() ? v.get<std::string>() : v.dump());
    }
  } else {
    auto* ed = gse->add_extra_data();
    ed->set_name("metadata");
    ed->set_value(
        parsed.is_discarded() ? std::string(data, len) : parsed.dump());
  }
}
// Packet sequence ids: admin preamble packets (ClockSnapshot, trace metadata)
// live on the service sequence, while event packets and their
// TracePacketDefaults / InternedData live on the producer sequence, matching
// Kineto's PerfettoTraceLogger.
constexpr uint32_t kServicePacketSequenceId = 1;
constexpr uint32_t kProducerPacketSequenceId = 2;
constexpr uint32_t kTimestampClockId = pbz::BUILTIN_CLOCK_REALTIME;

uint64_t fnv1a64(std::string_view input) {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : input) {
    hash ^= static_cast<uint64_t>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

struct DistributedIdentity {
  bool isDistributed{false};
  int64_t rank{0};
  uint64_t localRank{0};
  uint32_t rankBits{0};
};

// Extract `rank` and `world_size` from the `distributedInfo` metadata entry.
// Tolerates a double-encoded JSON string wrapping the object, matching Kineto.
bool parseDistributedInfo(
    const std::vector<std::pair<std::string, std::string>>& metadata,
    int64_t& rank,
    int64_t& worldSize) {
  for (const auto& [name, raw] : metadata) {
    if (name != "distributedInfo") {
      continue;
    }
    auto parsed = nlohmann::json::parse(raw, nullptr, false);
    if (parsed.is_string()) {
      parsed = nlohmann::json::parse(parsed.get<std::string>(), nullptr, false);
    }
    if (!parsed.is_object()) {
      return false;
    }
    auto rankIt = parsed.find("rank");
    auto wsIt = parsed.find("world_size");
    if (rankIt == parsed.end() || !rankIt->is_number_integer() ||
        wsIt == parsed.end() || !wsIt->is_number_integer()) {
      return false;
    }
    rank = rankIt->get<int64_t>();
    worldSize = wsIt->get<int64_t>();
    return rank >= 0;
  }
  return false;
}

// Resolve distributed identity from `distributedInfo` + optional
// `LOCAL_WORLD_SIZE` env var, matching Kineto's PerfettoTraceLogger.
DistributedIdentity resolveDistributedIdentity(
    const std::vector<std::pair<std::string, std::string>>& metadata) {
  DistributedIdentity id;
  int64_t rank = 0;
  int64_t worldSize = 0;
  if (!parseDistributedInfo(metadata, rank, worldSize) || worldSize <= 1) {
    return id;
  }
  int64_t localWorldSize = worldSize;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LOCAL_WORLD_SIZE"); env != nullptr) {
    int64_t parsed = 0;
    const char* last = env + std::strlen(env);
    const auto [ptr, ec] = std::from_chars(env, last, parsed);
    if (ec == std::errc{} && ptr == last && parsed > 0) {
      localWorldSize = parsed;
    }
  }
  id.isDistributed = true;
  id.rank = rank;
  id.localRank = static_cast<uint64_t>(rank % localWorldSize);
  while ((uint64_t{1} << id.rankBits) < static_cast<uint64_t>(localWorldSize)) {
    ++id.rankBits;
  }
  return id;
}

// Tag event / correlation / flow ids with the rank's local rank bits when
// world_size > 1 so co-located ranks on the same host never collide in
// trace_processor, matching Kineto's PerfettoTraceLogger::encodeRankEventId.
uint64_t encodeRankEventId(uint64_t id, const DistributedIdentity& dist) {
  if (!dist.isDistributed || id == 0) {
    return id;
  }
  return (id << dist.rankBits) | dist.localRank;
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

// Stable per-host 32-bit Perfetto machine id derived from the kernel boot id,
// matching Kineto's perfettoMachineId(). Returns 0 when unavailable (host
// machine, machine_id omitted).
uint32_t perfettoMachineId() {
  static const uint32_t kMachineId = [] {
    const std::string bootId = readKernelBootId();
    if (bootId.empty()) {
      return uint32_t{0};
    }
    const auto digest = static_cast<uint32_t>(fnv1a64(bootId));
    return digest == 0 ? uint32_t{1} : digest;
  }();
  return kMachineId;
}

pbz::TracePacket* addPacket(
    pbz::Trace& trace,
    uint32_t sequenceId,
    uint32_t machineId) {
  auto* pkt = trace.add_packet();
  pkt->set_trusted_packet_sequence_id(sequenceId);
  if (machineId != 0) {
    pkt->set_machine_id(machineId);
  }
  return pkt;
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

uint64_t emitClockSnapshotPacket(pbz::Trace& trace, uint32_t machineId) {
  auto* pkt = addPacket(trace, kServicePacketSequenceId, machineId);
  pkt->set_timestamp_clock_id(pbz::BUILTIN_CLOCK_BOOTTIME);

  auto* snapshot = pkt->set_clock_snapshot();
  snapshot->set_primary_trace_clock(pbz::BUILTIN_CLOCK_BOOTTIME);
  const auto addClock = [&](pbz::BuiltinClock clockId, uint64_t timestampNs) {
    auto* clk = snapshot->add_clocks();
    clk->set_clock_id(clockId);
    clk->set_timestamp(timestampNs);
  };

  uint64_t realtimeSampleNs = 0;
  bool emittedPosixSnapshot = false;
#if defined(__linux__)
  struct ClockSpec {
    clockid_t posixId{};
    pbz::BuiltinClock protoId{};
    timespec ts{};
    bool ok{false};
  };
  std::array<ClockSpec, 6> clocks = {{
      {CLOCK_BOOTTIME, pbz::BUILTIN_CLOCK_BOOTTIME},
      {CLOCK_REALTIME_COARSE, pbz::BUILTIN_CLOCK_REALTIME_COARSE},
      {CLOCK_MONOTONIC_COARSE, pbz::BUILTIN_CLOCK_MONOTONIC_COARSE},
      {CLOCK_REALTIME, pbz::BUILTIN_CLOCK_REALTIME},
      {CLOCK_MONOTONIC, pbz::BUILTIN_CLOCK_MONOTONIC},
      {CLOCK_MONOTONIC_RAW, pbz::BUILTIN_CLOCK_MONOTONIC_RAW},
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
      if (clock.protoId == pbz::BUILTIN_CLOCK_REALTIME) {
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
    const auto wallCount = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               wall.time_since_epoch())
                               .count();
    realtimeSampleNs =
        wallCount > 0 ? static_cast<uint64_t>(wallCount) : uint64_t{0};
    addClock(pbz::BUILTIN_CLOCK_BOOTTIME, bootNs);
    addClock(pbz::BUILTIN_CLOCK_REALTIME, realtimeSampleNs);
  }
  return realtimeSampleNs;
}

// Map NVIDIA (computeMajor, computeMinor) to marketing architecture name,
// matching Kineto's PerfettoTraceLogger.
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

struct GpuIdentity {
  std::string name;
  std::string vendor;
  std::string architecture;
};

GpuIdentity resolveGpuIdentity(const nlohmann::json& dev) {
  const auto getStringValue = [&dev](const char* key) -> std::string {
    const auto it = dev.find(key);
    if (it == dev.end() || !it->is_string()) {
      return {};
    }
    return it->get<std::string>();
  };

  GpuIdentity id{
      getStringValue("name"),
      getStringValue("vendor"),
      getStringValue("architecture"),
  };
  const auto major = dev.find("computeMajor");
  const auto minor = dev.find("computeMinor");
  const bool isNvidia =
      (!id.vendor.empty() && id.vendor.find("NVIDIA") != std::string::npos) ||
      (id.vendor.empty() &&
       (id.name.find("NVIDIA") != std::string::npos ||
        (major != dev.end() && major->is_number_integer())));
  if (isNvidia) {
    id.vendor = "NVIDIA";
    if (id.architecture.empty() && major != dev.end() &&
        major->is_number_integer() && minor != dev.end() &&
        minor->is_number_integer()) {
      id.architecture = nvidiaArchitectureForComputeCapability(
          major->get<int>(), minor->get<int>());
    }
  }
  return id;
}

std::optional<int64_t> deviceIntField(
    const nlohmann::json& dev,
    const char* key) {
  const auto it = dev.find(key);
  if (it == dev.end() || !it->is_number_integer()) {
    return std::nullopt;
  }
  return it->get<int64_t>();
}

// Position top-level deviceProperties entries by their `id` (with nullptr for
// unclaimed slots) because Perfetto indexes GpuInfo.gpus by position == gpu_id.
// Entries with `parentId` describe sub-devices and are skipped.
std::vector<const nlohmann::json*> gpuInfoEntriesById(
    const nlohmann::json& deviceProps) {
  constexpr int64_t kMaxGpuId = 1024;
  std::vector<const nlohmann::json*> entries;
  std::vector<const nlohmann::json*> entriesWithoutId;
  for (const auto& dev : deviceProps) {
    if (!dev.is_object() || deviceIntField(dev, "parentId")) {
      continue;
    }
    const std::optional<int64_t> id = deviceIntField(dev, "id");
    if (!id) {
      entriesWithoutId.push_back(&dev);
      continue;
    }
    if (*id < 0 || *id > kMaxGpuId) {
      continue;
    }
    const auto index = static_cast<size_t>(*id);
    if (entries.size() <= index) {
      entries.resize(index + 1, nullptr);
    }
    if (entries[index] == nullptr) {
      entries[index] = &dev;
    }
  }
  size_t nextFree = 0;
  for (const nlohmann::json* dev : entriesWithoutId) {
    while (nextFree < entries.size() && entries[nextFree] != nullptr) {
      ++nextFree;
    }
    if (nextFree == entries.size()) {
      entries.push_back(dev);
    } else {
      entries[nextFree] = dev;
    }
    ++nextFree;
  }
  return entries;
}

void emitTraceAttributesAndGpuInfo(
    pbz::Trace& trace,
    uint32_t machineId,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    uint64_t realtimeSampleNs) {
  nlohmann::json devicePropsJson;
  bool hasDeviceProps = false;
  bool hasOtherAttrs = false;
  for (const auto& [name, raw] : metadata) {
    if (name == "deviceProperties") {
      auto parsed = nlohmann::json::parse(raw, nullptr, false);
      if (parsed.is_string()) {
        parsed =
            nlohmann::json::parse(parsed.get<std::string>(), nullptr, false);
      }
      if (parsed.is_array()) {
        devicePropsJson = std::move(parsed);
        hasDeviceProps = true;
        continue;
      }
    }
    hasOtherAttrs = true;
  }

  // Emit native TraceAttributes (matching Kineto) for every metadata entry
  // except `deviceProperties` (emitted as structured GpuInfo below).
  if (hasOtherAttrs) {
    auto* pkt = addPacket(trace, kServicePacketSequenceId, machineId);
    auto* attrs = pkt->set_trace_attributes();
    for (const auto& [key, raw] : metadata) {
      if (key == "deviceProperties" && hasDeviceProps) {
        continue;
      }
      std::string text = raw;
      auto parsed = nlohmann::json::parse(raw, nullptr, false);
      if (parsed.is_string()) {
        text = parsed.get<std::string>();
      }
      auto* attr = attrs->add_attribute();
      attr->set_key(key);
      int64_t intVal = 0;
      const auto [ptr, ec] =
          std::from_chars(text.data(), text.data() + text.size(), intVal);
      if (ec == std::errc{} && ptr == text.data() + text.size()) {
        attr->set_long_value(intVal);
      } else {
        attr->set_string_value(text);
      }
    }
  }

  if (hasDeviceProps) {
    const std::vector<const nlohmann::json*> gpuEntries =
        gpuInfoEntriesById(devicePropsJson);
    if (!gpuEntries.empty()) {
      auto* pkt = addPacket(trace, kServicePacketSequenceId, machineId);
      pkt->set_timestamp(realtimeSampleNs);
      pkt->set_timestamp_clock_id(kTimestampClockId);
      auto* gpuInfo = pkt->set_gpu_info();
      for (const nlohmann::json* entry : gpuEntries) {
        auto* gpu = gpuInfo->add_gpus();
        if (entry == nullptr) {
          continue;
        }
        const nlohmann::json& dev = *entry;
        const GpuIdentity identity = resolveGpuIdentity(dev);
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
            value = it->dump();
          }
          auto* kv = gpu->add_extra_info();
          kv->set_key(extraKey);
          kv->set_value(value);
        }
      }
    }
  }
}

} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage): called from cuspy_python.cpp.
std::string cuspyEncodePftrace(
    int64_t /*base_ns*/,
    const std::vector<PftraceTrack>& tracks,
    const std::vector<std::string>& name_table,
    const std::vector<std::string>& category_table,
    const std::vector<PftraceGroup>& groups,
    const std::vector<PftraceGpuSpec>& gpu_specs,
    const std::vector<PftraceGfxContext>& gfx_contexts,
    const PftraceRenderStages& stages,
    const PftraceGpuCounter& counters,
    int compression_level,
    const std::vector<std::pair<std::string, std::string>>& metadata) {
  protozero::HeapBuffered<pbz::Trace> trace;
  const uint32_t machineId = perfettoMachineId();
  const DistributedIdentity distId = resolveDistributedIdentity(metadata);

  // Preamble: real POSIX ClockSnapshot (primary clock = BOOTTIME),
  // TraceAttributes, and GpuInfo, matching Kineto's PerfettoTraceLogger.
  // Event packets on the producer sequence inherit BUILTIN_CLOCK_REALTIME via
  // TracePacketDefaults below so trace_processor converts Cuspy's Unix-epoch
  // timestamps to BOOTTIME accurately.
  const uint64_t realtimeSampleNs =
      emitClockSnapshotPacket(*trace.get(), machineId);

  if (!metadata.empty()) {
    emitTraceAttributesAndGpuInfo(
        *trace.get(), machineId, metadata, realtimeSampleNs);
  }

  // Per-gpu InternedGpuCounterDescriptor iid (its own interned-id space). The
  // descriptor is interned (in interned_data) and the samples reference it by
  // counter_descriptor_iid -- inline descriptors on the event don't link.
  std::map<int32_t, uint64_t> gpu_counter_iid;
  for (size_t i = 0; i < counters.n; ++i) {
    int32_t g = counters.gpu_id[i];
    if (gpu_counter_iid.find(g) == gpu_counter_iid.end()) {
      gpu_counter_iid[g] = gpu_counter_iid.size() + 1;
    }
  }

  // Remap sequential per-trace track UUIDs (1, 2, ...) to collision-free
  // 64-bit UUIDs scoped by machineId, pid/tid/name, and distributed rank so
  // co-located ranks loaded into one Perfetto trace_processor never merge
  // tracks. Resolve parents on demand to support multi-level named track
  // hierarchies (e.g. process -> "PyTorch Profiler" -> "Spans"/"Overhead").
  std::unordered_map<uint64_t, const PftraceTrack*> trackByRawUuid;
  trackByRawUuid.reserve(tracks.size());
  for (const auto& tr : tracks) {
    trackByRawUuid.emplace(tr.uuid, &tr);
  }
  std::unordered_map<uint64_t, uint64_t> trackUuidMap;
  trackUuidMap.reserve(tracks.size());
  const int64_t rankKey = distId.isDistributed ? distId.rank : -1;
  std::function<uint64_t(uint64_t, int)> resolveTrackUuid =
      [&](uint64_t rawUuid, int depth) -> uint64_t {
    if (auto it = trackUuidMap.find(rawUuid); it != trackUuidMap.end()) {
      return it->second;
    }
    auto trIt = trackByRawUuid.find(rawUuid);
    if (trIt == trackByRawUuid.end() || depth > 16) {
      return rawUuid;
    }
    const PftraceTrack& tr = *trIt->second;
    uint64_t mapped = 0;
    if (tr.is_process) {
      mapped = (1ULL << 63) |
          fnv1a64(fmt::format(
              "cuspy.proc:{}:{}:{}:{}", machineId, tr.pid, rankKey, tr.uuid));
    } else {
      const uint64_t parentUuid =
          tr.parent ? resolveTrackUuid(tr.parent, depth + 1) : 0;
      if (tr.is_named) {
        mapped = (1ULL << 63) |
            fnv1a64(fmt::format(
                "cuspy.named:{}:{}:{}:{}",
                parentUuid,
                tr.name,
                rankKey,
                tr.uuid));
      } else {
        mapped = (1ULL << 63) |
            fnv1a64(fmt::format(
                "cuspy.thread:{}:{}:{}:{}",
                parentUuid,
                tr.tid,
                rankKey,
                tr.uuid));
      }
    }
    trackUuidMap[rawUuid] = mapped;
    return mapped;
  };
  for (const auto& tr : tracks) {
    resolveTrackUuid(tr.uuid, 0);
  }
  const auto mapTrackUuid = [&](uint64_t rawUuid) -> uint64_t {
    auto it = trackUuidMap.find(rawUuid);
    return it != trackUuidMap.end() ? it->second : rawUuid;
  };

  for (const auto& tr : tracks) {
    auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
    auto* td = pkt->set_track_descriptor();
    td->set_uuid(mapTrackUuid(tr.uuid));
    if (tr.parent) {
      td->set_parent_uuid(mapTrackUuid(tr.parent));
    }
    if (tr.is_process) {
      auto* p = td->set_process();
      p->set_pid(tr.pid);
      p->set_process_name(tr.name);
      if (distId.isDistributed) {
        auto* dim = td->add_dimensions();
        dim->set_name("rank");
        dim->set_int_value(distId.rank);
      }
    } else if (tr.is_named) {
      td->set_name(tr.name);
      if (!tr.sibling_merge_key.empty()) {
        td->set_sibling_merge_behavior(
            pbz::TrackDescriptor::SIBLING_MERGE_BEHAVIOR_BY_SIBLING_MERGE_KEY);
        td->set_sibling_merge_key(tr.sibling_merge_key);
      }
    } else {
      auto* th = td->set_thread();
      th->set_pid(tr.pid);
      th->set_tid(tr.tid);
      th->set_thread_name(tr.name);
    }
  }

  // Always establish incremental state and TracePacketDefaults on the producer
  // sequence so every subsequent event packet inherits BUILTIN_CLOCK_REALTIME.
  {
    auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
    pkt->set_sequence_flags(pbz::TracePacket::SEQ_INCREMENTAL_STATE_CLEARED);
    auto* defaults = pkt->set_trace_packet_defaults();
    defaults->set_timestamp_clock_id(kTimestampClockId);
    if (!name_table.empty() || !category_table.empty() || !gpu_specs.empty() ||
        !gfx_contexts.empty() || !stages.compute_kernels.empty() ||
        !stages.compute_arg_names.empty() || !gpu_counter_iid.empty()) {
      auto* interned = pkt->set_interned_data();
      // InternedGpuCounterDescriptor per gpu (iid + gpu_id + counter_descriptor
      // specs); the gpu_counter_events reference it by counter_descriptor_iid.
      for (const auto& [gpu, diid] : gpu_counter_iid) {
        auto* desc = interned->add_gpu_counter_descriptors();
        desc->set_iid(diid);
        desc->set_gpu_id(gpu);
        auto* cd = desc->set_counter_descriptor();
        for (const auto& spec : counters.specs) {
          auto* sp = cd->add_specs();
          sp->set_counter_id(spec.first);
          sp->set_name(spec.second);
        }
        // COMPUTE group: the GPU Compute panel joins only group_id=6 counters
        // to kernels (Cycles / SM Frequency from gpc__cycles_elapsed).
        if (!counters.compute_group.empty()) {
          auto* grp = cd->add_counter_groups();
          grp->set_group_id(pbz::GpuCounterDescriptor::COMPUTE);
          for (uint32_t cid : counters.compute_group) {
            grp->add_counter_ids(cid);
          }
        }
      }
      uint64_t iid = 1;
      for (const auto& nm : name_table) {
        auto* en = interned->add_event_names();
        en->set_iid(iid++);
        en->set_name(nm);
      }
      // EventCategory table (iid == index + 1): TrackEvent.category_iids
      // references these to tag each CPU slice's kind (cpu_op / cuda_runtime /
      // ...).
      uint64_t cat_iid = 1;
      for (const auto& ct : category_table) {
        auto* ec = interned->add_event_categories();
        ec->set_iid(cat_iid++);
        ec->set_name(ct);
      }
      for (const auto& s : gpu_specs) {
        auto* sp = interned->add_gpu_specifications();
        sp->set_iid(s.iid);
        sp->set_name(s.name);
        sp->set_category(
            static_cast<
                pbz::InternedGpuRenderStageSpecification::RenderStageCategory>(
                s.category));
      }
      for (const auto& c : gfx_contexts) {
        auto* gc = interned->add_graphics_contexts();
        gc->set_iid(c.iid);
        gc->set_pid(c.pid);
      }
      // InternedComputeKernel (field 1000) + InternedComputeArgName (field
      // 1001): the amalgamation defines the message types but not the
      // InternedData accessors (they belong to the GpuInternedData view), so
      // write them by field id via protozero. The viewer joins
      // GpuRenderStageEvent.kernel_iid and ExtraComputeArg.name_iid against
      // these.
      for (const auto& k : stages.compute_kernels) {
        auto* ck =
            interned->BeginNestedMessage<pbz::InternedComputeKernel>(1000);
        ck->set_iid(k.iid);
        // CUPTI gives an already-demangled name, and the viewer labels the lane
        // slice (and groups Launch Statistics) from demangled_name (kernel_iid
        // -> InternedComputeKernel.demangled_name); without it the slice falls
        // back to the stage name ("Kernel"). The reference traces set only
        // demangled_name (no separate mangled `name`), so we match -- emitting
        // both would just duplicate the same string as a redundant kernel_name.
        ck->set_demangled_name(k.name);
      }
      for (const auto& a : stages.compute_arg_names) {
        auto* an =
            interned->BeginNestedMessage<pbz::InternedComputeArgName>(1001);
        an->set_iid(a.iid);
        an->set_name(a.name);
      }
    }
  }

  for (const auto& g : groups) {
    for (size_t i = 0; i < g.n; ++i) {
      auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
      pkt->set_timestamp(static_cast<uint64_t>(g.ts[i]));
      pkt->set_sequence_flags(pbz::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
      auto* te = pkt->set_track_event();
      te->set_type(pbz::TrackEvent::TYPE_SLICE_BEGIN);
      te->set_track_uuid(mapTrackUuid(g.track_uuid[i]));
      te->set_name_iid(g.name_iid[i]);
      if (g.cat_iid && g.cat_iid[i]) {
        te->add_category_iids(g.cat_iid[i]);
      }
      if (g.flow && g.flow[i]) {
        te->add_flow_ids(
            encodeRankEventId(static_cast<uint64_t>(g.flow[i]), distId));
      }
      // GpuTrackEvent.gpu_correlation (field 3000): a GpuCorrelation message
      // whose render_stage_submission_event_ids (field 1) lists the
      // render-stage event_ids this slice launched; the viewer links it to
      // those render stages. The extension type is absent from the
      // amalgamation, so emit by field id.
      if (g.gpu_corr_offsets) {
        const int64_t off = g.gpu_corr_offsets[i];
        const int64_t end = g.gpu_corr_offsets[i + 1];
        if (end > off) {
          auto* gc = te->BeginNestedMessage<protozero::Message>(3000);
          for (int64_t j = off; j < end; ++j) {
            gc->AppendVarInt(
                1,
                encodeRankEventId(
                    static_cast<uint64_t>(g.gpu_corr_ids[j]), distId));
          }
        }
      }
      for (const auto& a : g.int_annos) {
        if (a.skip_zero && a.vals[i] == 0) {
          continue;
        }
        if (a.present && !a.present[i]) {
          continue;
        }
        auto* da = te->add_debug_annotations();
        da->set_name(a.key);
        da->set_int_value(a.vals[i]);
      }
      for (const auto& a : g.str_annos) {
        if (a.idx[i] < 0) {
          continue;
        }
        auto* da = te->add_debug_annotations();
        da->set_name(a.key);
        da->set_string_value(a.table[static_cast<size_t>(a.idx[i])]);
      }
      for (const auto& a : g.arr_annos) {
        auto* da = te->add_debug_annotations();
        da->set_name(a.key);
        for (const auto* col : a.cols) {
          da->add_array_values()->set_int_value(col[i]);
        }
      }
      for (const auto& a : g.json_annos) {
        const int64_t off = a.offsets[i];
        const int64_t len = a.offsets[i + 1] - off;
        if (len > 0) {
          emitJsonBlob(te, a.buffer + off, static_cast<size_t>(len));
        }
      }
    }
    for (size_t i = 0; i < g.n; ++i) {
      auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
      pkt->set_timestamp(static_cast<uint64_t>(g.end[i]));
      pkt->set_sequence_flags(pbz::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
      auto* te = pkt->set_track_event();
      te->set_type(pbz::TrackEvent::TYPE_SLICE_END);
      te->set_track_uuid(mapTrackUuid(g.track_uuid[i]));
    }
  }

  // GPU Render Stages: one packet per GPU op, on its (gpu_id, hw_queue) lane.
  const int64_t* memcpy_bytes = nullptr;
  if (stages.memcpy_count) {
    for (const auto& e : stages.extra) {
      if (e.key == "bytes") {
        memcpy_bytes = e.vals;
        break;
      }
    }
  }
  fmt::memory_buffer bw_buf;
  for (size_t i = 0; i < stages.n; ++i) {
    auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
    pkt->set_timestamp(static_cast<uint64_t>(stages.ts[i]));
    pkt->set_sequence_flags(pbz::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
    auto* gse = pkt->set_gpu_render_stage_event();
    gse->set_event_id(encodeRankEventId(stages.event_id[i], distId));
    gse->set_duration(static_cast<uint64_t>(stages.dur[i]));
    gse->set_gpu_id(static_cast<int32_t>(stages.gpu_id[i]));
    gse->set_hw_queue_iid(stages.hw_queue_iid[i]);
    gse->set_stage_iid(stages.stage_iid[i]);
    gse->set_context(stages.context[i]);
    // The slice's timeline label: the viewer uses the event's name_iid
    // (EventName), falling back to the stage name ("Kernel") when absent.
    if (stages.name_iid && stages.name_iid[i]) {
      gse->set_name_iid(stages.name_iid[i]);
    }
    // event_wait_ids (field 18): the event_ids this stage depends on; the
    // viewer draws them as flow arrows (the CUDA-graph node->node dependency
    // DAG).
    if (stages.event_wait_offsets) {
      const int64_t off = stages.event_wait_offsets[i];
      const int64_t end = stages.event_wait_offsets[i + 1];
      for (int64_t j = off; j < end; ++j) {
        gse->add_event_wait_ids(
            encodeRankEventId(stages.event_wait_ids[j], distId));
      }
    }
    // Compute kernels: kernel_iid -> InternedComputeKernel (names the slice)
    // and a structured ComputeKernelLaunch (grid/workgroup Dim3 + args) -> the
    // viewer's GPU Compute "Launch Statistics" panel. Each arg names itself via
    // name_iid -> InternedComputeArgName (the join the viewer reads).
    if (stages.grid_x && stages.grid_x[i] > 0) {
      if (stages.kernel_iid && stages.kernel_iid[i]) {
        gse->set_kernel_iid(stages.kernel_iid[i]);
      }
      auto* launch = gse->set_launch();
      auto* grid = launch->set_grid_size();
      grid->set_x(static_cast<uint32_t>(stages.grid_x[i]));
      grid->set_y(static_cast<uint32_t>(stages.grid_y[i]));
      grid->set_z(static_cast<uint32_t>(stages.grid_z[i]));
      auto* wg = launch->set_workgroup_size();
      wg->set_x(static_cast<uint32_t>(stages.block_x[i]));
      wg->set_y(static_cast<uint32_t>(stages.block_y[i]));
      wg->set_z(static_cast<uint32_t>(stages.block_z[i]));
      for (const auto& a : stages.launch_args) {
        if (a.skip_zero && a.vals[i] == 0) {
          continue;
        }
        auto* arg = launch->add_args();
        arg->set_name_iid(a.name_iid);
        arg->set_uint_value(static_cast<uint64_t>(a.vals[i]));
      }
    }
    for (const auto& e : stages.extra) {
      if (e.skip_zero && e.vals[i] == 0) {
        continue;
      }
      auto* ed = gse->add_extra_data();
      ed->set_name(e.key);
      ed->set_value(std::to_string(e.vals[i]));
    }
    // Trace-wide string args (arch / process_id / process_name) the GPU Compute
    // panel reads per-slice; emitted on every event with a constant value.
    for (const auto& ce : stages.const_extra) {
      auto* ed = gse->add_extra_data();
      ed->set_name(ce.key);
      ed->set_value(ce.value);
    }
    // Per-row collective-descriptor JSON, spread as extra_data (mirrors the
    // chrome path spreading metadata into the GPU op's args).
    if (stages.meta_offsets) {
      const int64_t off = stages.meta_offsets[i];
      const int64_t len = stages.meta_offsets[i + 1] - off;
      if (len > 0) {
        emitJsonExtraData(
            gse, stages.meta_buffer + off, static_cast<size_t>(len));
      }
    }
    for (const auto& e : stages.enum_extra) {
      if (i < e.offset || i - e.offset >= e.count) {
        continue;
      }
      const auto value = e.vals[i - e.offset];
      auto* ed = gse->add_extra_data();
      ed->set_name(e.key);
      if (value >= 0 && static_cast<size_t>(value) < e.dense_names.size() &&
          !e.dense_names[static_cast<size_t>(value)].empty()) {
        ed->set_value(e.dense_names[static_cast<size_t>(value)]);
      } else if (!e.sparse_names.empty()) {
        const auto name = e.sparse_names.find(value);
        if (name != e.sparse_names.end()) {
          ed->set_value(name->second);
        } else {
          ed->set_value(std::to_string(value));
        }
      } else {
        ed->set_value(std::to_string(value));
      }
    }
    if (memcpy_bytes && i >= stages.memcpy_offset &&
        i - stages.memcpy_offset < stages.memcpy_count) {
      if (memcpy_bytes[i] == 0) {
        auto* ed = gse->add_extra_data();
        ed->set_name("bytes");
        ed->set_value("0");
      }
      if (stages.dur[i] > 0) {
        auto* ed = gse->add_extra_data();
        ed->set_name("memory bandwidth (GB/s)");
        if (memcpy_bytes[i] == 0) {
          ed->set_value("0.0");
        } else {
          const auto bandwidth = static_cast<double>(memcpy_bytes[i]) /
              static_cast<double>(stages.dur[i]);
          bw_buf.clear();
          fmt::format_to(std::back_inserter(bw_buf), "{}", bandwidth);
          ed->set_value(bw_buf.data(), bw_buf.size());
        }
      }
    }
  }

  // GPU counters (power / temperature / clocks from sampled environment
  // records): one GpuCounterEvent per sample, referencing the per-gpu
  // InternedGpuCounterDescriptor (interned above) by counter_descriptor_iid.
  // The viewer renders these under "GPU / Counters / <gpu>", a sibling of the
  // render-stage "GPU / Hardware Queues".
  const std::set<uint32_t> int_ids(
      counters.int_value_ids.begin(), counters.int_value_ids.end());
  for (size_t i = 0; i < counters.n; ++i) {
    auto* pkt = addPacket(*trace.get(), kProducerPacketSequenceId, machineId);
    pkt->set_timestamp(static_cast<uint64_t>(counters.ts[i]));
    // Reference the interned descriptor (incremental state) emitted on the
    // SEQ_INCREMENTAL_STATE_CLEARED packet above.
    pkt->set_sequence_flags(pbz::TracePacket::SEQ_NEEDS_INCREMENTAL_STATE);
    auto* gce = pkt->set_gpu_counter_event();
    gce->set_counter_descriptor_iid(gpu_counter_iid[counters.gpu_id[i]]);
    auto* c = gce->add_counters();
    auto cid = static_cast<uint32_t>(counters.counter_id[i]);
    c->set_counter_id(cid);
    if (int_ids.count(cid)) {
      c->set_int_value(static_cast<int64_t>(std::llround(counters.value[i])));
    } else {
      c->set_double_value(counters.value[i]);
    }
  }

  return gzipCompress(trace.SerializeAsString(), compression_level);
}

} // namespace torch::profiler::impl

#else // TORCH_CUPTI_PFTRACE

#include <c10/util/Exception.h>

namespace torch::profiler::impl {

std::string cuspyEncodePftrace(
    int64_t /*base_ns*/,
    const std::vector<PftraceTrack>& /*tracks*/,
    const std::vector<std::string>& /*name_table*/,
    const std::vector<std::string>& /*category_table*/,
    const std::vector<PftraceGroup>& /*groups*/,
    const std::vector<PftraceGpuSpec>& /*gpu_specs*/,
    const std::vector<PftraceGfxContext>& /*gfx_contexts*/,
    const PftraceRenderStages& /*stages*/,
    const PftraceGpuCounter& /*counters*/,
    int /*compression_level*/,
    const std::vector<std::pair<std::string, std::string>>& /*metadata*/) {
  TORCH_CHECK(
      false,
      "PyTorch was built without native .pftrace support: the CUPTI stubs were "
      "not generated at build time. Export a Chrome trace instead.");
}

} // namespace torch::profiler::impl

#endif // TORCH_CUPTI_PFTRACE
