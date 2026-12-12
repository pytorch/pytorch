#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <charconv>
#include <cmath>
#include <locale>
#include <sstream>

#if !defined(USE_ROCM) && defined(PYTORCH_C10_DRIVER_API_SUPPORTED)
#include <c10/cuda/driver_api.h>
#endif

#include <bit>

namespace c10::cuda::CUDACachingAllocator {

namespace {

using c10::CachingAllocator::SettingDict;
using c10::CachingAllocator::Settings;
using c10::CachingAllocator::SettingScalar;
using c10::CachingAllocator::SettingUpdate;
using c10::CachingAllocator::SettingValue;

// A reserve ("<fraction>" or "<n>G") or nullopt if malformed or not positive.
std::optional<ExpandableSegmentReserveSpec> reserveSpec(
    const std::string& token) {
  // A trailing 'G' means the value is absolute GiB; otherwise it is a fraction
  // of total GPU memory.
  bool is_gib = !token.empty() && (token.back() == 'G' || token.back() == 'g');
  const std::string num = is_gib ? token.substr(0, token.size() - 1) : token;
  // Parse in the classic (C) locale so a non-C process locale cannot change how
  // the decimal separator is interpreted, and reject non-finite values (inf/nan
  // would otherwise slip past the range check and poison resolveBytes).
  double value = 0.0;
  std::istringstream iss(num);
  iss.imbue(std::locale::classic());
  iss >> std::noskipws >> value;
  if (num.empty() || iss.fail() || !iss.eof() || !std::isfinite(value) ||
      value <= 0.0) {
    return std::nullopt;
  }
  return ExpandableSegmentReserveSpec{/*is_fraction=*/!is_gib, value};
}

// A reserve from a dict: a fraction of device memory, or "<n>G" for GiB.
template <typename Value>
ExpandableSegmentReserveSpec typedReserveSpec(
    const std::string& key,
    const Value& value) {
  std::optional<ExpandableSegmentReserveSpec> spec;
  if (const auto* text = std::get_if<std::string>(&value)) {
    spec = reserveSpec(*text);
  } else if (const double fraction =
                 c10::CachingAllocator::settingDouble(key, value);
             fraction > 0) {
    spec = ExpandableSegmentReserveSpec{/*is_fraction=*/true, fraction};
  }
  TORCH_CHECK_VALUE(
      spec,
      "Allocator option '",
      key,
      "' must be a positive fraction or a size like \"40G\"");
  return *spec;
}

template <typename Value>
Value reserveSetting(const ExpandableSegmentReserveSpec& spec) {
  if (spec.is_fraction) {
    return spec.value;
  }
  std::array<char, 32> buffer{};
  const auto [end, ec] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), spec.value);
  TORCH_INTERNAL_ASSERT(ec == std::errc());
  return std::string(buffer.data(), end) + "G";
}

} // namespace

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

const c10::CachingAllocator::ConfigOptions<CUDAAllocatorConfig>&
CUDAAllocatorConfig::options() {
  using Self = CUDAAllocatorConfig;
  using c10::CachingAllocator::boolOption;
  using c10::CachingAllocator::sizeOption;
  const auto alias = [](c10::CachingAllocator::ConfigOption<Self> option) {
    option.get = nullptr;
    return option;
  };
  // ROCm build's hipify step will change "cuda" to "hip", but for ease of use,
  // accept both. We must break up the string to prevent hipify here.
  static const c10::CachingAllocator::ConfigOptions<Self> options{
      {"release_lock_on_c"
       "udamalloc",
       boolOption(
           &Self::parseReleaseLockOnCudaMalloc,
           &Self::m_release_lock_on_cudamalloc)},
      {"release_lock_on_hipmalloc",
       alias(boolOption(
           &Self::parseReleaseLockOnCudaMalloc,
           &Self::m_release_lock_on_cudamalloc))},
      {"pinned_use_c"
       "uda_host_register",
       boolOption(
           &Self::parsePinnedUseCudaHostRegister,
           &Self::m_pinned_use_cuda_host_register)},
      {"pinned_use_hip_host_register",
       alias(boolOption(
           &Self::parsePinnedUseCudaHostRegister,
           &Self::m_pinned_use_cuda_host_register))},
      {"pinned_num_register_threads",
       sizeOption(
           &Self::parsePinnedNumRegisterThreads,
           &Self::m_pinned_num_register_threads,
           1,
           false,
           [](size_t threads) {
             TORCH_CHECK_VALUE(
                 std::has_single_bit(threads) &&
                     threads <= pinned_max_register_threads(),
                 "Allocator option 'pinned_num_register_threads' must be a power of 2 <= ",
                 pinned_max_register_threads());
           })},
      // 0, the default, reserves nothing.
      {"pinned_reserve_segment_size_mb",
       sizeOption(
           &Self::parsePinnedReserveSegmentSize,
           &Self::m_pinned_reserve_segment_size_mb,
           1,
           false)},
      {"graph_capture_record_stream_reuse",
       boolOption(
           &Self::parseGraphCaptureRecordStreamReuse,
           &Self::m_graph_capture_record_stream_reuse)},
      {"per_process_memory_fraction",
       {&Self::parsePerProcessMemoryFraction,
        [](const Self& config) -> SettingValue {
          return config.m_per_process_memory_fraction.load();
        },
        [](Self& config, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          const double fraction =
              c10::CachingAllocator::settingDouble(key, value);
          TORCH_CHECK_VALUE(
              fraction >= 0 && fraction <= 1,
              "Allocator option '",
              key,
              "' must be in [0, 1]");
          return [&config, fraction] {
            config.m_per_process_memory_fraction = fraction;
          };
        }}},
      {"pinned_free_catch_all",
       boolOption(
           &Self::parsePinnedFreeCatchAll, &Self::m_pinned_free_catch_all)},
      {"throw_on_cudamalloc_oom",
       boolOption(
           &Self::parseThrowOnCudaMallocOom, &Self::m_throw_on_cudamalloc_oom)},
      // None means no reserve, as when the option is absent.
      {"expandable_segments_reserve",
       {&Self::parseExpandableSegmentsReserve,
        [](const Self& config) -> SettingValue {
          std::lock_guard<std::mutex> lock(config.m_reserve_mutex);
          if (!config.m_expandable_segments_reserve_set) {
            return std::monostate{};
          }
          return reserveSetting<SettingValue>(
              config.m_expandable_segments_reserve);
        },
        [](Self& config, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          std::optional<ExpandableSegmentReserveSpec> spec;
          if (!std::holds_alternative<std::monostate>(value)) {
            spec = typedReserveSpec(key, value);
          }
          return [&config, spec] {
            std::lock_guard<std::mutex> lock(config.m_reserve_mutex);
            config.m_expandable_segments_reserve_set = spec.has_value();
            if (spec) {
              config.m_expandable_segments_reserve = *spec;
            }
          };
        }}},
      {"expandable_segments_reserve_by_class",
       {&Self::parseExpandableSegmentsReserveByClass,
        [](const Self& config) -> SettingValue {
          std::lock_guard<std::mutex> lock(config.m_reserve_mutex);
          SettingDict reserves;
          for (const auto& [name, spec] :
               config.m_expandable_segments_reserve_by_class) {
            reserves.emplace(name, reserveSetting<SettingScalar>(spec));
          }
          return reserves;
        },
        [](Self& config, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          const auto& reserves = c10::CachingAllocator::settingAs<SettingDict>(
              key, value, "a dict of reserves by class name");
          ska::flat_hash_map<std::string, ExpandableSegmentReserveSpec> parsed;
          for (const auto& [name, reserve] : reserves) {
            parsed.emplace(
                c10::CachingAllocator::settingAs<std::string>(
                    key, name, "a dict with class names as keys"),
                typedReserveSpec(key, reserve));
          }
          return [&config, parsed]() mutable {
            std::lock_guard<std::mutex> lock(config.m_reserve_mutex);
            config.m_expandable_segments_reserve_by_class.swap(parsed);
          };
        }}},
      {"backend",
       {nullptr,
        [](const Self&) -> SettingValue { return get()->name(); },
        [](Self&, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          TORCH_CHECK_VALUE(
              c10::CachingAllocator::settingAs<std::string>(
                  key, value, "a string") == get()->name(),
              "The allocator backend cannot be changed at runtime");
          return [] {};
        }}}};
  return options;
}

const std::unordered_set<std::string>& CUDAAllocatorConfig::getKeys() {
  static const std::unordered_set<std::string> keys = [] {
    std::unordered_set<std::string> keys;
    for (const auto& [key, option] : options()) {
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

  const auto& parsers = options();
  for (const auto& entry : entries) {
    const auto& key = entry.key;
    if (key == "backend") {
      used_cudaMallocAsync = parseAllocatorConfig(entry);
    } else if (auto it = parsers.find(key); it != parsers.end()) {
      (this->*it->second.parse)(entry);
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
  // Malformed or non-positive values are intentionally non-fatal: we log and
  // return nullopt so the caller keeps its default rather than aborting the
  // process over a bad PYTORCH_CUDA_ALLOC_CONF entry.
  auto spec = reserveSpec(token);
  if (!spec) {
    TORCH_WARN(
        "Ignoring invalid expandable-segment reserve value '",
        token,
        "' in PYTORCH_CUDA_ALLOC_CONF (expected a positive, finite fraction "
        "like 0.5 or an absolute size like 40G); using default.");
  }
  return spec;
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

void CUDAAllocatorConfig::getSettings(
    c10::CachingAllocator::Settings& settings) const {
  c10::CachingAllocator::getOptionSettings(*this, options(), settings);
}

void CUDAAllocatorConfig::prepareSettings(
    c10::CachingAllocator::Settings& settings,
    std::vector<c10::CachingAllocator::SettingUpdate>& updates) {
  c10::CachingAllocator::prepareOptionSettings(
      *this, options(), settings, updates);
}

REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(CUDAAllocatorConfig)

} // namespace c10::cuda::CUDACachingAllocator
