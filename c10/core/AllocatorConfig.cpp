#include <c10/core/AllocatorConfig.h>
#include <c10/util/Exception.h>
#include <c10/util/env.h>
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

using SettingsRegistration = std::function<void(AllocatorSettingsRegistry&)>;

std::vector<SettingsRegistration>& settingsRegistrations() {
  static std::vector<SettingsRegistration> registrations;
  return registrations;
}

AllocatorSettingsRegistry makeSettingsRegistry() {
  AllocatorSettingsRegistry registry;
  AcceleratorAllocatorConfig::instance().registerSettings(registry);
  for (const auto& registration : settingsRegistrations()) {
    registration(registry);
  }
  return registry;
}
} // anonymous namespace

void settingTypeError(const std::string& name, const char* expected) {
  TORCH_CHECK_TYPE(false, name, " must be ", expected);
}

int64_t settingInteger(const SettingValue& value, const std::string& name) {
  const auto* integer = std::get_if<int64_t>(&value);
  if (integer == nullptr) {
    settingTypeError(name, "a non-negative integer");
  }
  TORCH_CHECK_VALUE(*integer >= 0, name, " must be non-negative");
  return *integer;
}

double settingDouble(const SettingValue& value, const std::string& name) {
  double result;
  if (const auto* number = std::get_if<double>(&value)) {
    result = *number;
  } else if (const auto* integer = std::get_if<int64_t>(&value)) {
    result = static_cast<double>(*integer);
  } else {
    settingTypeError(name, "a number");
  }
  TORCH_CHECK_VALUE(std::isfinite(result), name, " must be finite");
  return result;
}

const SettingDict& settingDict(
    const SettingValue& value,
    const std::string& name) {
  const auto* dictionary = std::get_if<SettingDict>(&value);
  if (dictionary == nullptr) {
    settingTypeError(name, "a dictionary");
  }
  return *dictionary;
}

std::recursive_mutex& allocatorSettingsMutex() {
  static std::recursive_mutex mutex;
  return mutex;
}

void AllocatorSettingsRegistry::add(
    std::string name,
    Getter getter,
    Prepare prepare) {
  const bool inserted =
      entries_.emplace(name, Entry{std::move(getter), std::move(prepare)})
          .second;
  TORCH_CHECK_VALUE(inserted, "Duplicated allocator setting: ", name);
}

void AllocatorSettingsRegistry::addValidator(
    std::function<void(const Settings&)> validator) {
  validators_.push_back(std::move(validator));
}

Settings AllocatorSettingsRegistry::snapshot() const {
  Settings settings;
  for (const auto& [name, entry] : entries_) {
    settings.emplace(name, entry.getter());
  }
  return settings;
}

std::vector<AllocatorSettingsRegistry::Update> AllocatorSettingsRegistry::
    prepare(const Settings& settings) const {
  auto merged = snapshot();
  std::vector<Update> updates;
  updates.reserve(settings.size());
  for (const auto& [name, value] : settings) {
    const auto entry = entries_.find(name);
    TORCH_CHECK_VALUE(
        entry != entries_.end(), "Unrecognized allocator setting: ", name);
    updates.push_back(entry->second.prepare(value));
    merged[name] = value;
  }
  for (const auto& validator : validators_) {
    validator(merged);
  }
  return updates;
}

void registerAllocatorSettings(SettingsRegistration registration) {
  std::lock_guard<std::recursive_mutex> lock(allocatorSettingsMutex());
  settingsRegistrations().push_back(std::move(registration));
}

Settings getAllocatorSettingsDict() {
  std::lock_guard<std::recursive_mutex> lock(allocatorSettingsMutex());
  return makeSettingsRegistry().snapshot();
}

void setAllocatorSettingsDict(const Settings& settings) {
  std::lock_guard<std::recursive_mutex> lock(allocatorSettingsMutex());
  const auto registry = makeSettingsRegistry();
  auto updates = registry.prepare(settings);
  for (const auto& update : updates) {
    update();
  }
}

std::unordered_set<std::string>& AcceleratorAllocatorConfig::getMutableKeys() {
  static std::unordered_set<std::string> keys{
      "large_segment_size_mb",
      "max_split_size_mb",
      "max_non_split_rounding_mb",
      "garbage_collection_threshold",
      "roundup_power2_divisions",
      "expandable_segments",
      "pinned_use_background_threads",
      "pinned_max_round_threshold_mb",
      "pinned_max_cached_size_mb"};
  return keys;
}

const std::unordered_set<std::string>& AcceleratorAllocatorConfig::getKeys() {
  return getMutableKeys();
}

std::function<void(const std::string&)>& AcceleratorAllocatorConfig::
    getConfigParserHook() {
  static std::function<void(const std::string&)> hook{nullptr};
  return hook;
}

bool& AcceleratorAllocatorConfig::validateDeviceConfigEnvKeys() {
  static bool validate = true;
  return validate;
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
        // The static initialization guard serializes this parse. Taking the
        // runtime settings lock here would invert its order with that guard.
        instance.parseArgsImpl(*name, /*from_env=*/true);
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

size_t AcceleratorAllocatorConfig::parseLargeSegmentSize(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");

  constexpr size_t min_allowed_segment_size_mb = kMinLargeAlloc / kMB;
  constexpr size_t max_allowed_segment_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = tokenizer.toSizeT(++i);
  TORCH_CHECK_VALUE(
      val_env > min_allowed_segment_size_mb,
      "CachingAllocator option large_segment_size_mb must be > ",
      min_allowed_segment_size_mb,
      " MB");
  val_env = std::min(val_env, max_allowed_segment_size_mb);
  large_segment_size_ = val_env * kMB;

  return i;
}

size_t AcceleratorAllocatorConfig::parseMaxSplitSize(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  size_t min_allowed_split_size_mb = large_segment_size_ / kMB;
  constexpr size_t max_allowed_split_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = tokenizer.toSizeT(++i);
  TORCH_CHECK_VALUE(
      val_env >= min_allowed_split_size_mb,
      "CachingAllocator option max_split_size_mb too small, must be >= ",
      min_allowed_split_size_mb);
  val_env = std::min(val_env, max_allowed_split_size_mb);
  max_split_size_ = val_env * kMB;

  return i;
}

size_t AcceleratorAllocatorConfig::parseMaxNonSplitRoundingSize(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  size_t min_allowed_split_size_mb = large_segment_size_ / kMB;
  constexpr size_t max_allowed_split_size_mb =
      std::numeric_limits<size_t>::max() / kMB;

  size_t val_env = tokenizer.toSizeT(++i);
  TORCH_CHECK_VALUE(
      val_env >= min_allowed_split_size_mb,
      "CachingAllocator option max_non_split_rounding_mb too small, must be >= ",
      min_allowed_split_size_mb);
  val_env = std::min(val_env, max_allowed_split_size_mb);
  max_non_split_rounding_size_ = val_env * kMB;

  return i;
}

size_t AcceleratorAllocatorConfig::parseGarbageCollectionThreshold(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  double val_env = tokenizer.toDouble(++i);
  TORCH_CHECK_VALUE(
      val_env > 0 && val_env < 1.0,
      "garbage_collect_threshold is invalid, set it in (0.0, 1.0)");
  garbage_collection_threshold_ = val_env;

  return i;
}

size_t AcceleratorAllocatorConfig::parseRoundUpPower2Divisions(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  bool first_value = true;

  if (tokenizer[++i] == "[") {
    size_t last_index = 0;
    // NOLINTNEXTLINE(bugprone-inc-dec-in-conditions)
    while (++i < tokenizer.size() && tokenizer[i] != "]") {
      size_t value_index = i;
      tokenizer.checkToken(++i, ":");
      size_t value = tokenizer.toSizeT(++i);
      TORCH_CHECK_VALUE(
          value == 0 || std::has_single_bit(value),
          "For roundups, the divisions has to be power of 2 or 0 to disable roundup ");

      if (tokenizer[value_index] == ">") {
        std::fill(
            std::next(
                roundup_power2_divisions_.begin(),
                static_cast<std::vector<size_t>::difference_type>(
                    last_index + 1)),
            roundup_power2_divisions_.end(),
            value);
      } else {
        size_t boundary = tokenizer.toSizeT(value_index);
        TORCH_CHECK_VALUE(
            std::has_single_bit(boundary),
            "For roundups, the intervals have to be power of 2 ");

        size_t index = std::bit_width(boundary) - 1;
        index =
            std::clamp(index, size_t{0}, roundup_power2_divisions_.size() - 1);

        if (first_value) {
          std::fill(
              roundup_power2_divisions_.begin(),
              std::next(
                  roundup_power2_divisions_.begin(),
                  static_cast<std::vector<size_t>::difference_type>(index)),
              value);
          first_value = false;
        }
        roundup_power2_divisions_[index] = value;
        last_index = index;
      }

      if (tokenizer[i + 1] != "]") {
        tokenizer.checkToken(++i, ",");
      }
    }
    TORCH_INTERNAL_ASSERT(
        i < tokenizer.size(),
        "Expected closing bracket ']' in ConfigTokenizer but reached end of config");
  } else { // Keep this for backwards compatibility
    size_t value = tokenizer.toSizeT(i);
    TORCH_CHECK_VALUE(
        std::has_single_bit(value),
        "For roundups, the divisions has to be power of 2 ");
    std::fill(
        roundup_power2_divisions_.begin(),
        roundup_power2_divisions_.end(),
        value);
  }
  return i;
}

size_t AcceleratorAllocatorConfig::parseExpandableSegments(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  use_expandable_segments_ = tokenizer.toBool(++i);

  return i;
}

size_t AcceleratorAllocatorConfig::parsePinnedUseBackgroundThreads(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  pinned_use_background_threads_ = tokenizer.toBool(++i);

  return i;
}

size_t AcceleratorAllocatorConfig::parsePinnedMaxRoundThreshold(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  constexpr size_t max_allowed_mb = std::numeric_limits<size_t>::max() / kMB;
  size_t val = std::min(tokenizer.toSizeT(++i), max_allowed_mb);
  pinned_max_round_threshold_ = val * kMB;
  return i;
}

size_t AcceleratorAllocatorConfig::parsePinnedMaxCachedSize(
    const ConfigTokenizer& tokenizer,
    size_t i) {
  tokenizer.checkToken(++i, ":");
  constexpr size_t max_allowed_mb = std::numeric_limits<size_t>::max() / kMB;
  size_t val = std::min(tokenizer.toSizeT(++i), max_allowed_mb);
  pinned_max_cached_size_ = val * kMB;
  return i;
}

void AcceleratorAllocatorConfig::parseArgs(const std::string& env) {
  std::lock_guard<std::recursive_mutex> lock(allocatorSettingsMutex());
  parseArgsImpl(env, /*from_env=*/false);
}

void AcceleratorAllocatorConfig::parseArgsImpl(
    const std::string& env,
    bool from_env) {
  // The following option will be reset to its default value if not explicitly
  // set each time.
  max_split_size_ = std::numeric_limits<size_t>::max();
  roundup_power2_divisions_.assign(kRoundUpPowerOfTwoIntervals, 0);
  garbage_collection_threshold_ = 0;

  {
    std::lock_guard<std::mutex> lock(last_allocator_settings_mutex_);
    last_allocator_settings_ = env;
  }

  ConfigTokenizer tokenizer(env);

  // large_segment_size_mb should be read first because
  // max_non_split_rounding_size_ must be >= large_segment_size_.
  for (size_t i = 0; i < tokenizer.size(); ++i) {
    const auto& key = tokenizer[i];
    if (key == "large_segment_size_mb") {
      i = parseLargeSegmentSize(tokenizer, i);
    }
  }
  max_non_split_rounding_size_ = large_segment_size_.load();

  bool max_round_threshold_set{false}, max_cached_size_set{false};
  for (size_t i = 0; i < tokenizer.size(); i++) {
    const auto& key = tokenizer[i];
    if (key == "large_segment_size_mb") {
      i = tokenizer.skipKey(i); // handled previously
    } else if (key == "max_split_size_mb") {
      i = parseMaxSplitSize(tokenizer, i);
    } else if (key == "max_non_split_rounding_mb") {
      i = parseMaxNonSplitRoundingSize(tokenizer, i);
    } else if (key == "garbage_collection_threshold") {
      i = parseGarbageCollectionThreshold(tokenizer, i);
    } else if (key == "roundup_power2_divisions") {
      i = parseRoundUpPower2Divisions(tokenizer, i);
    } else if (key == "expandable_segments") {
      i = parseExpandableSegments(tokenizer, i);
    } else if (key == "pinned_use_background_threads") {
      i = parsePinnedUseBackgroundThreads(tokenizer, i);
    } else if (key == "pinned_max_round_threshold_mb") {
      i = parsePinnedMaxRoundThreshold(tokenizer, i);
      max_round_threshold_set = true;
    } else if (key == "pinned_max_cached_size_mb") {
      i = parsePinnedMaxCachedSize(tokenizer, i);
      max_cached_size_set = true;
    } else {
      // A backend can allow foreign keys in the shared startup environment.
      if (getConfigParserHook() &&
          (!from_env || validateDeviceConfigEnvKeys())) {
        TORCH_CHECK_VALUE(
            getKeys().find(key) != getKeys().end(),
            "Unrecognized key '",
            key,
            "' in Accelerator allocator config.");
      }
      i = tokenizer.skipKey(i);
    }

    if (i + 1 < tokenizer.size()) {
      tokenizer.checkToken(++i, ",");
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

void AcceleratorAllocatorConfig::registerSettings(
    AllocatorSettingsRegistry& registry) {
  registry.addSize(
      "large_segment_size_mb",
      large_segment_size_,
      kMB,
      false,
      [](size_t size) {
        TORCH_CHECK_VALUE(
            size > kMinLargeAlloc,
            "large_segment_size_mb must be greater than ",
            kMinLargeAlloc / kMB);
      });
  registry.addSize("max_split_size_mb", max_split_size_, kMB, true);
  registry.addSize(
      "max_non_split_rounding_mb", max_non_split_rounding_size_, kMB, false);
  registry.addScalar(
      "garbage_collection_threshold",
      garbage_collection_threshold_,
      [](double threshold) {
        TORCH_CHECK_VALUE(
            threshold >= 0 && threshold < 1,
            "garbage_collection_threshold must be in [0, 1)");
      });
  registry.addScalar("expandable_segments", use_expandable_segments_);
  registry.addScalar(
      "pinned_use_background_threads", pinned_use_background_threads_);
  registry.addSize(
      "pinned_max_round_threshold_mb", pinned_max_round_threshold_, kMB, true);
  registry.addSize(
      "pinned_max_cached_size_mb", pinned_max_cached_size_, kMB, true);
  registry.addValidator([](const Settings& settings) {
    const auto large = settingInteger(
        settings.at("large_segment_size_mb"), "large_segment_size_mb");
    for (const auto* name :
         {"max_split_size_mb", "max_non_split_rounding_mb"}) {
      const auto& value = settings.at(name);
      if (!std::holds_alternative<std::monostate>(value)) {
        TORCH_CHECK_VALUE(
            settingInteger(value, name) >= large,
            name,
            " must be >= large_segment_size_mb");
      }
    }
  });
  registry.add(
      "roundup_power2_divisions",
      [this]() -> SettingValue {
        SettingDict divisions;
        for (size_t i = 0; i < roundup_power2_divisions_.size(); ++i) {
          TORCH_CHECK_VALUE(
              std::in_range<int64_t>(roundup_power2_divisions_[i]),
              "roundup_power2_divisions exceeds the supported integer range");
          divisions.emplace(
              int64_t{1} << i,
              static_cast<int64_t>(roundup_power2_divisions_[i]));
        }
        return divisions;
      },
      [this](const SettingValue& value) -> AllocatorSettingsRegistry::Update {
        const auto read_divisions = [](const auto& scalar) -> size_t {
          const auto* divisions = std::get_if<int64_t>(&scalar);
          if (divisions == nullptr) {
            settingTypeError("roundup_power2_divisions", "integers");
          }
          TORCH_CHECK_VALUE(
              *divisions >= 0 &&
                  (*divisions == 0 ||
                   std::has_single_bit(static_cast<uint64_t>(*divisions))),
              "roundup_power2_divisions must contain powers of two or zero");
          TORCH_CHECK_VALUE(
              std::in_range<size_t>(*divisions),
              "roundup_power2_divisions exceeds the supported integer range");
          return static_cast<size_t>(*divisions);
        };
        std::vector<size_t> parsed(kRoundUpPowerOfTwoIntervals, 0);
        if (std::holds_alternative<int64_t>(value)) {
          std::fill(parsed.begin(), parsed.end(), read_divisions(value));
        } else {
          const auto& divisions =
              settingDict(value, "roundup_power2_divisions");
          size_t last_index = 0;
          bool first = true;
          for (const auto& [boundary, count] : divisions) {
            const auto factor = read_divisions(count);
            if (const auto* bound = std::get_if<int64_t>(&boundary)) {
              TORCH_CHECK_VALUE(
                  *bound > 0 &&
                      std::has_single_bit(static_cast<uint64_t>(*bound)),
                  "roundup_power2_divisions boundaries must be powers of two");
              const auto index = std::min<size_t>(
                  std::bit_width(static_cast<uint64_t>(*bound)) - 1,
                  parsed.size() - 1);
              if (first) {
                std::fill(parsed.begin(), parsed.begin() + index, factor);
                first = false;
              }
              parsed[index] = factor;
              last_index = index;
            } else {
              TORCH_CHECK_VALUE(
                  std::get<std::string>(boundary) == ">",
                  "roundup_power2_divisions boundaries must be powers of two or '>'");
              std::fill(parsed.begin() + last_index + 1, parsed.end(), factor);
            }
          }
        }
        return [this, parsed = std::move(parsed)] {
          std::copy(
              parsed.begin(), parsed.end(), roundup_power2_divisions_.begin());
        };
      });
}

} // namespace c10::CachingAllocator
