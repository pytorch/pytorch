#include <c10/core/AllocatorConfig.h>
#include <c10/util/Exception.h>
#include <c10/util/env.h>
#include <c10/util/irange.h>
#include <algorithm>
#include <array>
#include <bit>
#include <limits>

namespace c10::CachingAllocator {

namespace {
constexpr size_t kRoundUpPowerOfTwoIntervals = 16;
constexpr size_t kMB = 1024 * 1024ul;
// uint64_t so these hold their true byte values (up to 64GB) even where
// size_t is 32 bits; a size_t here would silently wrap the 64GB bound to 0.
constexpr uint64_t kRoundUpPowerOfTwoStart = 1ull * kMB; // 1MB
constexpr uint64_t kRoundUpPowerOfTwoEnd = 64ull * 1024 * kMB; // 64GB

std::mutex& settingsMutex() {
  static std::mutex mutex;
  return mutex;
}

// roundup_power2_divisions list items: (boundary in MiB, divisions), with no
// boundary for ">".
using RoundupItems = std::vector<std::pair<std::optional<size_t>, size_t>>;

size_t checkRoundupDivisions(uint64_t divisions) {
  TORCH_CHECK_VALUE(
      divisions == 0 || std::has_single_bit(divisions),
      "For roundups, the divisions has to be power of 2 or 0 to disable roundup ");
  return divisions;
}

size_t checkRoundupBoundary(uint64_t boundary) {
  TORCH_CHECK_VALUE(
      std::has_single_bit(boundary),
      "For roundups, the intervals have to be power of 2 ");
  return boundary;
}

void applyRoundupItems(const RoundupItems& items, std::vector<size_t>& out) {
  size_t last_index = 0;
  bool first_value = true;
  for (const auto& [boundary, value] : items) {
    if (!boundary) {
      std::fill(
          std::next(out.begin(), static_cast<std::ptrdiff_t>(last_index + 1)),
          out.end(),
          value);
      continue;
    }
    const size_t index =
        std::min<size_t>(std::bit_width(*boundary) - 1, out.size() - 1);
    if (first_value) {
      std::fill(
          out.begin(),
          std::next(out.begin(), static_cast<std::ptrdiff_t>(index)),
          value);
      first_value = false;
    }
    out[index] = value;
    last_index = index;
  }
}
} // anonymous namespace

std::vector<ConfigEntry> parseConfigEntries(const std::string& env) {
  ConfigTokenizer tokenizer(env);
  const auto is_separator = [&tokenizer](size_t i) {
    const auto& token = tokenizer[i];
    return token == "," || token == ":" || token == "[" || token == "]";
  };
  std::vector<ConfigEntry> entries;
  for (size_t i = 0; i < tokenizer.size(); ++i) {
    ConfigEntry& entry = entries.emplace_back();
    entry.key = tokenizer[i];
    i += 2;
    TORCH_CHECK_VALUE(
        i < tokenizer.size() && (tokenizer[i] == "[" || !is_separator(i)),
        "Expected a value for allocator option '",
        entry.key,
        "'");
    if (tokenizer[i] != "[") {
      entry.value = tokenizer[i];
    } else {
      auto& items = entry.items.emplace();
      for (++i; i < tokenizer.size() && tokenizer[i] != "]"; ++i) {
        TORCH_CHECK_VALUE(
            !is_separator(i),
            "Expected a list item for allocator option '",
            entry.key,
            "' but got '",
            tokenizer[i],
            "'");
        auto& item = items.emplace_back(tokenizer[i], "");
        if (i + 2 < tokenizer.size() && tokenizer[i + 1] == ":" &&
            !is_separator(i + 2)) {
          item.second = tokenizer[i + 2];
          i += 2;
        }
        if (i + 1 < tokenizer.size() && tokenizer[i + 1] == ",") {
          ++i;
        }
      }
      TORCH_CHECK_VALUE(
          i < tokenizer.size(),
          "Expected ']' to close the list for allocator option '",
          entry.key,
          "'");
    }
    if (i + 1 < tokenizer.size()) {
      ++i; // ','
    }
  }
  return entries;
}

const ConfigOptions<AcceleratorAllocatorConfig>& AcceleratorAllocatorConfig::
    options() {
  using Self = AcceleratorAllocatorConfig;
  static const ConfigOptions<Self> options{
      {"large_segment_size_mb",
       sizeOption(
           &Self::parseLargeSegmentSize,
           &Self::large_segment_size_,
           kMB,
           false,
           [](size_t bytes) {
             TORCH_CHECK_VALUE(
                 bytes > kMinLargeAlloc,
                 "Allocator option 'large_segment_size_mb' must be > ",
                 kMinLargeAlloc / kMB);
           })},
      {"max_split_size_mb",
       sizeOption(&Self::parseMaxSplitSize, &Self::max_split_size_, kMB, true)},
      {"max_non_split_rounding_mb",
       sizeOption(
           &Self::parseMaxNonSplitRoundingSize,
           &Self::max_non_split_rounding_size_,
           kMB,
           false)},
      {"garbage_collection_threshold",
       {&Self::parseGarbageCollectionThreshold,
        [](const Self& config) -> SettingValue {
          return config.garbage_collection_threshold_.load();
        },
        [](Self& config, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          const double threshold = settingDouble(key, value);
          TORCH_CHECK_VALUE(
              threshold >= 0 && threshold < 1,
              "Allocator option '",
              key,
              "' must be in [0, 1), where 0 disables it");
          return [&config, threshold] {
            config.garbage_collection_threshold_ = threshold;
          };
        }}},
      {"roundup_power2_divisions",
       {&Self::parseRoundUpPower2Divisions,
        [](const Self& config) -> SettingValue {
          SettingDict divisions;
          for (const auto i : c10::irange(kRoundUpPowerOfTwoIntervals)) {
            divisions.emplace(
                uint64_t{1} << i,
                uint64_t{config.roundup_power2_divisions_[i]});
          }
          return divisions;
        },
        [](Self& config, const std::string& key, const SettingValue& value)
            -> SettingUpdate {
          std::vector<size_t> divisions(kRoundUpPowerOfTwoIntervals, 0);
          if (const auto* dict = std::get_if<SettingDict>(&value)) {
            RoundupItems items;
            for (const auto& [boundary, count] : *dict) {
              const auto* mb = std::get_if<uint64_t>(&boundary);
              TORCH_CHECK_VALUE(
                  mb || std::get<std::string>(boundary) == ">",
                  "Allocator option '",
                  key,
                  "' keys must be sizes in MiB or '>'");
              const size_t factor = checkRoundupDivisions(settingAs<uint64_t>(
                  key, count, "a dict of non-negative integers"));
              items.emplace_back(
                  mb ? std::optional<size_t>(checkRoundupBoundary(*mb))
                     : std::nullopt,
                  factor);
            }
            applyRoundupItems(items, divisions);
          } else {
            std::fill(
                divisions.begin(),
                divisions.end(),
                checkRoundupDivisions(settingAs<uint64_t>(
                    key, value, "a non-negative integer or a dict")));
          }
          return [&config, divisions = std::move(divisions)] {
            std::copy(
                divisions.begin(),
                divisions.end(),
                config.roundup_power2_divisions_.begin());
          };
        }}},
      {"expandable_segments",
       boolOption(
           &Self::parseExpandableSegments, &Self::use_expandable_segments_)},
      {"pinned_use_background_threads",
       boolOption(
           &Self::parsePinnedUseBackgroundThreads,
           &Self::pinned_use_background_threads_)},
      {"pinned_max_round_threshold_mb",
       sizeOption(
           &Self::parsePinnedMaxRoundThreshold,
           &Self::pinned_max_round_threshold_,
           kMB,
           true)},
      {"pinned_max_cached_size_mb",
       sizeOption(
           &Self::parsePinnedMaxCachedSize,
           &Self::pinned_max_cached_size_,
           kMB,
           true)}};
  return options;
}

std::unordered_set<std::string>& AcceleratorAllocatorConfig::getMutableKeys() {
  static std::unordered_set<std::string> keys = [] {
    std::unordered_set<std::string> keys;
    for (const auto& [key, option] : options()) {
      keys.insert(key);
    }
    return keys;
  }();
  return keys;
}

const std::unordered_set<std::string>& AcceleratorAllocatorConfig::getKeys() {
  return getMutableKeys();
}

AcceleratorAllocatorConfig::ConfigParserHook& AcceleratorAllocatorConfig::
    getConfigEntryParserHook() {
  static ConfigParserHook hook{nullptr};
  return hook;
}

AcceleratorAllocatorConfig::DeviceSettingsHooks& AcceleratorAllocatorConfig::
    getDeviceSettingsHooks() {
  static DeviceSettingsHooks hooks;
  return hooks;
}

AcceleratorAllocatorConfig& AcceleratorAllocatorConfig::instance() {
  static AcceleratorAllocatorConfig instance;
  static bool env_flag [[maybe_unused]] = []() {
    // Parse allocator configuration from environment variables.
    // The first two entries are kept for backward compatibility with legacy
    // CUDA and HIP environment variable names. The new unified variable
    // (PYTORCH_ALLOC_CONF) should be used going forward.
    // Note: keep the parsing order and logic stable to avoid potential
    // performance regressions in internal tests.
    constexpr std::array<const char*, 3> vars{
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_HIP_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF"};
    for (const char* var : vars) {
      if (std::optional<std::string> name = c10::utils::get_env(var)) {
        instance.parseArgs(*name);
        return true;
      }
    }
    return false;
  }();
  return instance;
}

AcceleratorAllocatorConfig::AcceleratorAllocatorConfig() {
  max_non_split_rounding_size_ = large_segment_size_.load();
  roundup_power2_divisions_.assign(kRoundUpPowerOfTwoIntervals, 0);
}

size_t AcceleratorAllocatorConfig::roundup_power2_divisions(size_t size) {
  size_t log_size = std::bit_width(size) - 1;

  // Our intervals start at 1MB and end at 64GB
  constexpr size_t interval_start = std::bit_width(kRoundUpPowerOfTwoStart) - 1;
  constexpr size_t interval_end = std::bit_width(kRoundUpPowerOfTwoEnd) - 1;
  static_assert(
      interval_end - interval_start == kRoundUpPowerOfTwoIntervals,
      "kRoundUpPowerOfTwoIntervals mismatch");

  size_t index =
      (log_size > interval_start) ? (log_size - interval_start) : 0ul;
  index = std::min(index, kRoundUpPowerOfTwoIntervals - 1);
  return instance().roundup_power2_divisions_[index];
}

void AcceleratorAllocatorConfig::parseLargeSegmentSize(
    const ConfigEntry& entry) {
  constexpr size_t min_allowed_segment_size_mb = kMinLargeAlloc / kMB;
  constexpr size_t max_allowed_segment_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = entry.toSizeT();
  TORCH_CHECK_VALUE(
      val_env > min_allowed_segment_size_mb,
      "CachingAllocator option large_segment_size_mb must be > ",
      min_allowed_segment_size_mb,
      " MB");
  val_env = std::min(val_env, max_allowed_segment_size_mb);
  large_segment_size_ = val_env * kMB;
}

void AcceleratorAllocatorConfig::parseMaxSplitSize(const ConfigEntry& entry) {
  size_t min_allowed_split_size_mb = large_segment_size_ / kMB;
  constexpr size_t max_allowed_split_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = entry.toSizeT();
  TORCH_CHECK_VALUE(
      val_env >= min_allowed_split_size_mb,
      "CachingAllocator option max_split_size_mb too small, must be >= ",
      min_allowed_split_size_mb);
  val_env = std::min(val_env, max_allowed_split_size_mb);
  max_split_size_ = val_env * kMB;
}

void AcceleratorAllocatorConfig::parseMaxNonSplitRoundingSize(
    const ConfigEntry& entry) {
  size_t min_allowed_split_size_mb = large_segment_size_ / kMB;
  constexpr size_t max_allowed_split_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = entry.toSizeT();
  TORCH_CHECK_VALUE(
      val_env >= min_allowed_split_size_mb,
      "CachingAllocator option max_non_split_rounding_mb too small, must be >= ",
      min_allowed_split_size_mb);
  val_env = std::min(val_env, max_allowed_split_size_mb);
  max_non_split_rounding_size_ = val_env * kMB;
}

void AcceleratorAllocatorConfig::parseGarbageCollectionThreshold(
    const ConfigEntry& entry) {
  double val_env = entry.toDouble();
  TORCH_CHECK_VALUE(
      val_env > 0 && val_env < 1.0,
      "garbage_collect_threshold is invalid, set it in (0.0, 1.0)");
  garbage_collection_threshold_ = val_env;
}

void AcceleratorAllocatorConfig::parseRoundUpPower2Divisions(
    const ConfigEntry& entry) {
  if (!entry.items) { // Keep this for backwards compatibility
    size_t value = entry.toSizeT();
    TORCH_CHECK_VALUE(
        std::has_single_bit(value),
        "For roundups, the divisions has to be power of 2 ");
    std::fill(
        roundup_power2_divisions_.begin(),
        roundup_power2_divisions_.end(),
        value);
    return;
  }
  RoundupItems items;
  for (const auto& [boundary, value] : *entry.items) {
    TORCH_CHECK_VALUE(
        !value.empty(),
        "For roundups, expected <boundary>:<divisions> list items but got '",
        boundary,
        "'");
    const size_t divisions = checkRoundupDivisions(std::stoull(value));
    items.emplace_back(
        boundary == ">" ? std::nullopt
                        : std::optional<size_t>(
                              checkRoundupBoundary(std::stoull(boundary))),
        divisions);
  }
  applyRoundupItems(items, roundup_power2_divisions_);
}

void AcceleratorAllocatorConfig::parseExpandableSegments(
    const ConfigEntry& entry) {
  use_expandable_segments_ = entry.toBool();
}

void AcceleratorAllocatorConfig::parsePinnedUseBackgroundThreads(
    const ConfigEntry& entry) {
  pinned_use_background_threads_ = entry.toBool();
}

void AcceleratorAllocatorConfig::parsePinnedMaxRoundThreshold(
    const ConfigEntry& entry) {
  constexpr size_t max_allowed_mb = std::numeric_limits<size_t>::max() / kMB;
  size_t val = std::min(entry.toSizeT(), max_allowed_mb);
  pinned_max_round_threshold_ = val * kMB;
}

void AcceleratorAllocatorConfig::parsePinnedMaxCachedSize(
    const ConfigEntry& entry) {
  constexpr size_t max_allowed_mb = std::numeric_limits<size_t>::max() / kMB;
  size_t val = std::min(entry.toSizeT(), max_allowed_mb);
  pinned_max_cached_size_ = val * kMB;
}

void AcceleratorAllocatorConfig::parseArgs(const std::string& env) {
  parseArgs(parseConfigEntries(env), env);
}

void AcceleratorAllocatorConfig::parseArgs(
    const std::vector<ConfigEntry>& entries,
    const std::string& settings) {
  // The following option will be reset to its default value if not explicitly
  // set each time.
  max_split_size_ = std::numeric_limits<size_t>::max();
  roundup_power2_divisions_.assign(kRoundUpPowerOfTwoIntervals, 0);
  garbage_collection_threshold_ = 0;

  {
    std::lock_guard<std::mutex> lock(last_allocator_settings_mutex_);
    last_allocator_settings_ = settings;
  }

  const auto& parsers = options();

  // large_segment_size_mb should be read first because
  // max_non_split_rounding_size_ must be >= large_segment_size_.
  for (const auto& entry : entries) {
    if (entry.key == "large_segment_size_mb") {
      parseLargeSegmentSize(entry);
    }
  }
  max_non_split_rounding_size_ = large_segment_size_.load();

  bool max_round_threshold_set{false}, max_cached_size_set{false};
  for (const auto& entry : entries) {
    const auto& key = entry.key;
    max_round_threshold_set |= key == "pinned_max_round_threshold_mb";
    max_cached_size_set |= key == "pinned_max_cached_size_mb";
    if (key == "large_segment_size_mb") {
      continue; // handled previously
    }
    if (auto it = parsers.find(key); it != parsers.end()) {
      (this->*it->second.parse)(entry);
    } else if (getConfigEntryParserHook()) {
      // If a device-specific configuration parser hook is registered, it will
      // check if the key is unrecognized.
      TORCH_CHECK_VALUE(
          getKeys().find(key) != getKeys().end(),
          "Unrecognized key '",
          key,
          "' in Accelerator allocator config.");
    }
  }

  if (max_round_threshold_set && max_cached_size_set &&
      pinned_max_round_threshold_ > pinned_max_cached_size_) {
    TORCH_WARN_ONCE(
        "pinned_max_round_threshold_mb (",
        pinned_max_round_threshold_ >> 20,
        ") > pinned_max_cached_size_mb (",
        pinned_max_cached_size_ >> 20,
        "). The cache size limit takes precedence: allocations above pinned_max_cached_size_mb are never rounded up.");
  }
}

void AcceleratorAllocatorConfig::getSettings(Settings& settings) const {
  getOptionSettings(*this, options(), settings);
}

void AcceleratorAllocatorConfig::prepareSettings(
    Settings& settings,
    std::vector<SettingUpdate>& updates) {
  Settings merged;
  getSettings(merged);
  for (const auto& [key, value] : settings) {
    if (auto it = merged.find(key); it != merged.end()) {
      it->second = value;
    }
  }
  prepareOptionSettings(*this, options(), settings, updates);
  // As in a config string, the split limits must be >= large_segment_size_mb.
  const auto large_mb = std::get<uint64_t>(merged.at("large_segment_size_mb"));
  for (const char* key : {"max_split_size_mb", "max_non_split_rounding_mb"}) {
    const auto* mb = std::get_if<uint64_t>(&merged.at(key));
    TORCH_CHECK_VALUE(
        !mb || *mb >= large_mb,
        "Allocator option '",
        key,
        "' must be >= large_segment_size_mb (",
        large_mb,
        ")");
  }
}

void setAllocatorSettings(const std::string& env) {
  std::lock_guard<std::mutex> lock(settingsMutex());
  const auto entries = parseConfigEntries(env);
  AcceleratorAllocatorConfig::instance().parseArgs(entries, env);
  AcceleratorAllocatorConfig::callDeviceConfigParserHook(env, entries);
}

Settings getAllocatorSettingsDict() {
  std::lock_guard<std::mutex> lock(settingsMutex());
  Settings settings;
  AcceleratorAllocatorConfig::instance().getSettings(settings);
  if (const auto& get =
          AcceleratorAllocatorConfig::getDeviceSettingsHooks().get) {
    get(settings);
  }
  return settings;
}

void setAllocatorSettingsDict(Settings settings) {
  std::lock_guard<std::mutex> lock(settingsMutex());
  std::vector<SettingUpdate> updates;
  AcceleratorAllocatorConfig::instance().prepareSettings(settings, updates);
  if (const auto& prepare =
          AcceleratorAllocatorConfig::getDeviceSettingsHooks().prepare) {
    prepare(settings, updates);
  }
  if (!settings.empty()) {
    const auto& key = settings.begin()->first;
    const auto& keys = AcceleratorAllocatorConfig::getKeys();
    TORCH_CHECK_VALUE(
        keys.find(key) == keys.end(),
        "Allocator option '",
        key,
        "' cannot be set from a dict");
    TORCH_CHECK_VALUE(false, "Unrecognized allocator option '", key, "'");
  }
  for (const auto& update : updates) {
    update();
  }
}

} // namespace c10::CachingAllocator
