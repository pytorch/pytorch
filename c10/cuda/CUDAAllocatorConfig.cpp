#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <cmath>
#include <locale>
#include <sstream>

#if !defined(USE_ROCM) && defined(PYTORCH_C10_DRIVER_API_SUPPORTED)
#include <c10/cuda/driver_api.h>
#endif

#include <bit>

namespace c10::cuda::CUDACachingAllocator {

bool CUDAAllocatorConfig::expandable_segments() {
  bool enabled = c10::CachingAllocator::AcceleratorAllocatorConfig::
      use_expandable_segments();
#if !defined(PYTORCH_C10_DRIVER_API_SUPPORTED) && \
    (!defined(USE_ROCM) || (ROCM_VERSION < 70000))
  if (enabled) {
    TORCH_WARN_ONCE("expandable_segments not supported on this platform")
  }
  return false;
#else
  return enabled;
#endif
}

bool CUDAAllocatorConfig::parseAllocatorConfig(const ConfigEntry& entry) {
  // Ease burden on ROCm users by allowing either cuda or hip tokens.
  // cuda token is broken up to prevent hipify matching it.
#define PYTORCH_TOKEN1 \
  "cud"                \
  "aMallocAsync"
#define PYTORCH_TOKEN2 "hipMallocAsync"
  const auto& value = entry.value;
#ifdef USE_ROCM
  TORCH_CHECK_VALUE(
      ((value == "native") || (value == PYTORCH_TOKEN1) ||
       (value == PYTORCH_TOKEN2)),
      "Unknown allocator backend, "
      "options are native, " PYTORCH_TOKEN1 ", and " PYTORCH_TOKEN2);
  TORCH_INTERNAL_ASSERT(
      value == get()->name() ||
          (value == PYTORCH_TOKEN1 && get()->name() == PYTORCH_TOKEN2),
      "Allocator backend parsed at runtime != "
      "allocator backend parsed at load time, ",
      value,
      " != ",
      get()->name());
  return value == PYTORCH_TOKEN1 || value == PYTORCH_TOKEN2;
#else // USE_ROCM
  TORCH_CHECK_VALUE(
      ((value == "native") || (value == PYTORCH_TOKEN1)),
      "Unknown allocator backend, "
      "options are native and " PYTORCH_TOKEN1);
  TORCH_INTERNAL_ASSERT(
      value == get()->name(),
      "Allocator backend parsed at runtime != "
      "allocator backend parsed at load time, ",
      value,
      " != ",
      get()->name());
  return value == PYTORCH_TOKEN1;
#endif // USE_ROCM
}

const std::unordered_map<std::string, CUDAAllocatorConfig::EntryParser>&
CUDAAllocatorConfig::entryParsers() {
  using Self = CUDAAllocatorConfig;
  // ROCm build's hipify step will change "cuda" to "hip", but for ease of use,
  // accept both. We must break up the string to prevent hipify here.
  static const std::unordered_map<std::string, EntryParser> parsers{
      {"release_lock_on_c"
       "udamalloc",
       &Self::parseReleaseLockOnCudaMalloc},
      {"release_lock_on_hipmalloc", &Self::parseReleaseLockOnCudaMalloc},
      {"pinned_use_c"
       "uda_host_register",
       &Self::parsePinnedUseCudaHostRegister},
      {"pinned_use_hip_host_register", &Self::parsePinnedUseCudaHostRegister},
      {"pinned_num_register_threads", &Self::parsePinnedNumRegisterThreads},
      {"pinned_reserve_segment_size_mb", &Self::parsePinnedReserveSegmentSize},
      {"graph_capture_record_stream_reuse",
       &Self::parseGraphCaptureRecordStreamReuse},
      {"per_process_memory_fraction", &Self::parsePerProcessMemoryFraction},
      {"pinned_free_catch_all", &Self::parsePinnedFreeCatchAll},
      {"throw_on_cudamalloc_oom", &Self::parseThrowOnCudaMallocOom},
      {"expandable_segments_reserve", &Self::parseExpandableSegmentsReserve},
      {"expandable_segments_reserve_by_class",
       &Self::parseExpandableSegmentsReserveByClass}};
  return parsers;
}

const std::unordered_set<std::string>& CUDAAllocatorConfig::getKeys() {
  static const std::unordered_set<std::string> keys = [] {
    std::unordered_set<std::string> keys{"backend"};
    for (const auto& [key, parser] : entryParsers()) {
      keys.insert(key);
    }
    return keys;
  }();
  return keys;
}

void CUDAAllocatorConfig::parseArgs(const std::string& env) {
  parseArgs(c10::CachingAllocator::parseConfigEntries(env));
}

void CUDAAllocatorConfig::parseArgs(const std::vector<ConfigEntry>& entries) {
  bool used_cudaMallocAsync = false;
  bool used_native_specific_option = false;

  const auto& parsers = entryParsers();
  for (const auto& entry : entries) {
    const auto& key = entry.key;
    if (key == "backend") {
      used_cudaMallocAsync = parseAllocatorConfig(entry);
    } else if (auto it = parsers.find(key); it != parsers.end()) {
      (this->*it->second)(entry);
      used_native_specific_option = true;
    } else {
      const auto& keys =
          c10::CachingAllocator::AcceleratorAllocatorConfig::getKeys();
      TORCH_CHECK_VALUE(
          keys.find(key) != keys.end(),
          "Unrecognized key '",
          key,
          "' in CUDA allocator config.");
    }
  }

  if (used_cudaMallocAsync && used_native_specific_option) {
    TORCH_WARN(
        "backend:cudaMallocAsync ignores max_split_size_mb,"
        "roundup_power2_divisions, and garbage_collect_threshold.");
  }
}

void CUDAAllocatorConfig::parseReleaseLockOnCudaMalloc(
    const ConfigEntry& entry) {
  m_release_lock_on_cudamalloc = entry.toBool();
}

void CUDAAllocatorConfig::parsePinnedUseCudaHostRegister(
    const ConfigEntry& entry) {
  m_pinned_use_cuda_host_register = entry.toBool();
}

void CUDAAllocatorConfig::parseGraphCaptureRecordStreamReuse(
    const ConfigEntry& entry) {
  m_graph_capture_record_stream_reuse = entry.toBool();
}

void CUDAAllocatorConfig::parsePerProcessMemoryFraction(
    const ConfigEntry& entry) {
  double val_env = entry.toDouble();
  TORCH_CHECK_VALUE(
      val_env >= 0.0 && val_env <= 1.0,
      "per_process_memory_fraction is invalid, set it in [0.0, 1.0]");
  m_per_process_memory_fraction = val_env;
}

void CUDAAllocatorConfig::parsePinnedNumRegisterThreads(
    const ConfigEntry& entry) {
  size_t val2 = entry.toSizeT();
  TORCH_CHECK_VALUE(
      std::has_single_bit(val2),
      "Number of register threads has to be power of 2, got ",
      val2);
  auto maxThreads = CUDAAllocatorConfig::pinned_max_register_threads();
  TORCH_CHECK_VALUE(
      val2 <= maxThreads,
      "Number of register threads should be less than or equal to ",
      maxThreads,
      ", got ",
      val2);
  m_pinned_num_register_threads = val2;
}

void CUDAAllocatorConfig::parsePinnedReserveSegmentSize(
    const ConfigEntry& entry) {
  size_t val2 = entry.toSizeT();
  TORCH_CHECK_VALUE(
      val2 > 0, "Pinned reserve segment size has to be greater than 0");
  m_pinned_reserve_segment_size_mb = val2;
}

void CUDAAllocatorConfig::parsePinnedFreeCatchAll(const ConfigEntry& entry) {
  m_pinned_free_catch_all = entry.toBool();
}

void CUDAAllocatorConfig::parseThrowOnCudaMallocOom(const ConfigEntry& entry) {
  // Format: throw_on_cudamalloc_oom:True or throw_on_cudamalloc_oom:False
  // When enabled, throws OOM error before calling cudaMalloc if the allocation
  // would likely fail due to insufficient memory.
  m_throw_on_cudamalloc_oom = entry.toBool();
}

std::optional<ExpandableSegmentReserveSpec> CUDAAllocatorConfig::
    parseReserveSpec(const std::string& token) {
  // A trailing 'G' means the value is absolute GiB; otherwise it is a fraction
  // of total GPU memory. Malformed or non-positive values are intentionally
  // non-fatal: we log and return nullopt so the caller keeps its default rather
  // than aborting the process over a bad PYTORCH_CUDA_ALLOC_CONF entry.
  bool is_gib = !token.empty() && (token.back() == 'G' || token.back() == 'g');
  const std::string num = is_gib ? token.substr(0, token.size() - 1) : token;
  // Parse in the classic (C) locale so a non-C process locale cannot change how
  // the decimal separator is interpreted, and reject non-finite values (inf/nan
  // would otherwise slip past the range check and poison resolveBytes).
  double value = 0.0;
  std::istringstream iss(num);
  iss.imbue(std::locale::classic());
  iss >> value;
  const bool ok = !num.empty() && !iss.fail() && iss.eof() &&
      std::isfinite(value) && value > 0.0;
  if (!ok) {
    TORCH_WARN(
        "Ignoring invalid expandable-segment reserve value '",
        token,
        "' in PYTORCH_CUDA_ALLOC_CONF (expected a positive, finite fraction "
        "like 0.5 or an absolute size like 40G); using default.");
    return std::nullopt;
  }
  return ExpandableSegmentReserveSpec{/*is_fraction=*/!is_gib, value};
}

void CUDAAllocatorConfig::parseExpandableSegmentsReserve(
    const ConfigEntry& entry) {
  // Bad value -> keep the default (leave m_expandable_segments_reserve_set
  // false so untagged streams stay on the historical reserve).
  auto spec = parseReserveSpec(entry.value);
  if (spec) {
    std::lock_guard<std::mutex> lock(m_reserve_mutex);
    m_expandable_segments_reserve = *spec;
    m_expandable_segments_reserve_set = true;
  }
}

void CUDAAllocatorConfig::parseExpandableSegmentsReserveByClass(
    const ConfigEntry& entry) {
  // Format: expandable_segments_reserve_by_class:[name:val,name:val,...]
  TORCH_CHECK_VALUE(
      entry.items,
      "Expected a list for allocator option '",
      entry.key,
      "' but got '",
      entry.value,
      "'");
  // Build into a local map, then publish under the lock so readers on the
  // segment-creation path never observe a partially-updated map.
  ska::flat_hash_map<std::string, ExpandableSegmentReserveSpec> parsed;
  for (const auto& [name, value] : *entry.items) {
    // A malformed entry is skipped (logged); other entries still apply.
    if (auto spec = parseReserveSpec(value)) {
      parsed[name] = *spec;
    }
  }
  {
    std::lock_guard<std::mutex> lock(m_reserve_mutex);
    m_expandable_segments_reserve_by_class = std::move(parsed);
  }
}

REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(CUDAAllocatorConfig)

} // namespace c10::cuda::CUDACachingAllocator
