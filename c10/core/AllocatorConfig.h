#pragma once

#include <c10/core/DeviceType.h>
#include <c10/util/Exception.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace c10::CachingAllocator {

// "small" allocations are packed in 2 MiB blocks
constexpr size_t kSmallBuffer = 2097152;
// all sizes are rounded to at least 512 bytes
constexpr size_t kMinBlockSize = 512;
// largest "small" allocation is 1 MiB
constexpr size_t kSmallSize = 1048576;
// allocations between 1 and 10 MiB may use kLargeBuffer
constexpr size_t kMinLargeAlloc = 10485760;
// round up large allocations to 2 MiB
constexpr size_t kRoundLarge = 2097152;
// number of roundup_power2_divisions intervals, from 1 MiB to 64 GiB
constexpr size_t kRoundUpPowerOfTwoIntervals = 16;

// A utility class for tokenizing allocator configuration strings into discrete
// parts. For example, the config string:
//   "key1:val1,key2:[val2,val3]"
// is tokenized into:
//   "key1", ":", "val1", ",", "key2", ":", "[", "val2", ",", "val3", "]",
//
// Tokens include keys, values, and special characters (':', ',', '[', ']').
// Whitespace is ignored.
class ConfigTokenizer {
 public:
  explicit ConfigTokenizer(const std::string& env) {
    std::string buffer;
    for (char ch : env) {
      if (ch == ',' || ch == ':' || ch == '[' || ch == ']') {
        if (!buffer.empty()) {
          config_.emplace_back(std::move(buffer));
          buffer.clear();
        }
        config_.emplace_back(1, ch);
      } else if (!std::isspace(static_cast<unsigned char>(ch))) {
        buffer += ch;
      }
    }
    if (!buffer.empty()) {
      config_.emplace_back(std::move(buffer));
    }
  }

  const std::string& operator[](size_t i) const {
    TORCH_INTERNAL_ASSERT(
        i < config_.size(), "Index out of bounds in ConfigTokenizer");
    return config_[i];
  }

  size_t size() const {
    return config_.size();
  }

  bool checkToken(size_t i, const std::string& token) const {
    checkIndex(i);
    return config_[i] == token;
  }

  size_t toSizeT(size_t i) const {
    checkIndex(i);
    return std::stoull(config_[i]);
  }

  double toDouble(size_t i) const {
    checkIndex(i);
    return std::stod(config_[i]);
  }

  bool toBool(size_t i) const {
    checkIndex(i);
    const auto& token = config_[i];
    if (token == "True") {
      return true;
    } else if (token == "False") {
      return false;
    } else {
      TORCH_CHECK_VALUE(
          false,
          "Expected 'True' or 'False' at index ",
          i,
          " in ConfigTokenizer but got '",
          token,
          "'");
    }
  }

  // Skips the current token group and returns the index of the value token.
  // Assumes the current index `i` points to a key name in a key-value pair.
  size_t skipKey(size_t i) const {
    // Expect a colon after the key
    checkToken(++i, ":");

    ++i; // Move to the value
    checkIndex(i);
    if (config_[i] != "[") {
      // Value is a single token (not a list) -> return its index
      return i;
    }

    // Skip tokens inside the list until matching ']'
    // NOLINTNEXTLINE(bugprone-inc-dec-in-conditions)
    while (++i < config_.size() && config_[i] != "]") {
    }

    TORCH_INTERNAL_ASSERT(
        i < config_.size(),
        "Expected closing bracket ']' in ConfigTokenizer but reached end of config");

    return i; // Return the index of the closing ']'
  }

 private:
  void checkIndex(size_t i) const {
    TORCH_INTERNAL_ASSERT(
        i < config_.size(), "Index out of bounds in ConfigTokenizer");
  }

  std::vector<std::string> config_;
};

// One `key:value` item of an allocator config. A list value such as
// "[64:8,>:1]" is held in `items` as {{"64", "8"}, {">", "1"}}; a list item
// without a value, as in "[1,2]", has an empty second.
struct ConfigEntry {
  std::string key;
  std::string value;
  std::optional<std::vector<std::pair<std::string, std::string>>> items;

  size_t toSizeT() const {
    return std::stoull(value);
  }

  double toDouble() const {
    return std::stod(value);
  }

  bool toBool() const {
    TORCH_CHECK_VALUE(
        value == "True" || value == "False",
        "Expected 'True' or 'False' for allocator option '",
        key,
        "' but got '",
        value,
        "'");
    return value == "True";
  }
};

// Splits an allocator config string into its entries. A key without a value
// (as in "a:,"), an empty list item (as in "[,]") or an unclosed list raises
// ValueError; a trailing comma in a list is allowed. As in
// ConfigTokenizer::skipKey, the ':' after a key and the ',' between entries are
// not checked.
C10_API std::vector<ConfigEntry> parseConfigEntries(const std::string& env);

// Typed allocator settings, keyed by option name as in a config string. See
// getAllocatorSettingsDict(). The getter returns integers as uint64_t, so that
// every value a config string accepts can be read back. A set also takes
// int64_t, so that a negative integer is a bad value and not a bad type.
// std::monostate is an unlimited size.
using SettingKey = std::variant<uint64_t, std::string>;
using SettingScalar =
    std::variant<std::monostate, bool, int64_t, uint64_t, double, std::string>;
using SettingDict = std::map<SettingKey, SettingScalar>;
using SettingValue = std::variant<
    std::monostate,
    bool,
    int64_t,
    uint64_t,
    double,
    std::string,
    SettingDict>;
using Settings = std::map<std::string, SettingValue>;

// Applies a checked setting value. It must not throw, so that a set can check
// every value before it applies any.
using SettingUpdate = std::function<void()>;

// `value` is a SettingValue or a SettingScalar.
template <typename T, typename Value>
T settingAs(const std::string& key, const Value& value, const char* expected) {
  const T* result = std::get_if<T>(&value);
  TORCH_CHECK_TYPE(result, "Allocator option '", key, "' must be ", expected);
  return *result;
}

// setAllocatorSettingsDict() stores a non-negative int64_t as uint64_t, so an
// int64_t here is negative.
template <typename Value>
uint64_t settingUnsigned(
    const std::string& key,
    const Value& value,
    const char* expected) {
  TORCH_CHECK_VALUE(
      !std::holds_alternative<int64_t>(value),
      "Allocator option '",
      key,
      "' must be ",
      expected);
  return settingAs<uint64_t>(key, value, expected);
}

template <typename Value>
double settingDouble(const std::string& key, const Value& value) {
  double result = 0;
  if (const auto* integer = std::get_if<uint64_t>(&value)) {
    result = static_cast<double>(*integer);
  } else if (const auto* negative = std::get_if<int64_t>(&value)) {
    result = static_cast<double>(*negative);
  } else {
    result = settingAs<double>(key, value, "a number");
  }
  TORCH_CHECK_VALUE(
      std::isfinite(result), "Allocator option '", key, "' must be finite");
  return result;
}

// One option of an allocator config. `prepare` checks a new value and returns
// the update that applies it, `parse` does the same for the value in a config
// string entry, and `get` returns the current value. The option builders below
// make `parse` from `prepare`, so both check a value the same way.
template <typename Config>
struct ConfigOption {
  using Prepare = std::function<
      SettingUpdate(Config&, const std::string&, const SettingValue&)>;
  std::function<SettingUpdate(Config&, const ConfigEntry&)> parse;
  std::function<SettingValue(const Config&)> get;
  Prepare prepare;
};

template <typename Config>
using ConfigOptions = std::unordered_map<std::string, ConfigOption<Config>>;

template <typename Config, typename Field>
ConfigOption<Config> boolOption(Field Config::* field) {
  typename ConfigOption<Config>::Prepare prepare =
      [field](Config& config, const std::string& key, const SettingValue& value)
      -> SettingUpdate {
    const bool parsed = settingAs<bool>(key, value, "a bool");
    return [&config, field, parsed] { config.*field = parsed; };
  };
  return {
      [prepare](Config& config, const ConfigEntry& entry) {
        return prepare(config, entry.key, entry.toBool());
      },
      [field](const Config& config) -> SettingValue {
        return static_cast<bool>(config.*field);
      },
      prepare};
}

// A size option in units of `unit` bytes. If `unlimited`, SIZE_MAX bytes is
// std::monostate. `check` gets the new size in bytes. A config string caps a
// size that is too large instead of raising.
template <typename Config, typename Field>
ConfigOption<Config> sizeOption(
    Field Config::* field,
    size_t unit,
    bool unlimited,
    std::function<void(size_t)> check = nullptr) {
  constexpr size_t kUnlimited = std::numeric_limits<size_t>::max();
  typename ConfigOption<Config>::Prepare prepare =
      [field, unit, unlimited, check = std::move(check)](
          Config& config,
          const std::string& key,
          const SettingValue& value) -> SettingUpdate {
    size_t bytes = kUnlimited;
    if (!unlimited || !std::holds_alternative<std::monostate>(value)) {
      const auto count = settingUnsigned(
          key,
          value,
          unlimited ? "a non-negative integer or None"
                    : "a non-negative integer");
      TORCH_CHECK_VALUE(
          count <= kUnlimited / unit,
          "Allocator option '",
          key,
          "' is too large");
      bytes = count * unit;
      if (check) {
        check(bytes);
      }
    }
    return [&config, field, bytes] { config.*field = bytes; };
  };
  return {
      [prepare, unit](Config& config, const ConfigEntry& entry) {
        const uint64_t count = std::min(entry.toSizeT(), kUnlimited / unit);
        return prepare(config, entry.key, count);
      },
      [field, unit, unlimited](const Config& config) -> SettingValue {
        const size_t bytes = config.*field;
        if (unlimited && bytes == kUnlimited) {
          return std::monostate{};
        }
        return uint64_t{bytes / unit};
      },
      prepare};
}

// A floating point option. `check` gets the new value.
template <typename Config, typename Field>
ConfigOption<Config> doubleOption(
    Field Config::* field,
    std::function<void(double)> check) {
  typename ConfigOption<Config>::Prepare prepare =
      [field, check = std::move(check)](
          Config& config,
          const std::string& key,
          const SettingValue& value) -> SettingUpdate {
    const double parsed = settingDouble(key, value);
    check(parsed);
    return [&config, field, parsed] { config.*field = parsed; };
  };
  return {
      [prepare](Config& config, const ConfigEntry& entry) {
        return prepare(config, entry.key, entry.toDouble());
      },
      [field](const Config& config) -> SettingValue {
        return static_cast<double>(config.*field);
      },
      prepare};
}

template <typename Config>
void getOptionSettings(
    const Config& config,
    const ConfigOptions<Config>& options,
    Settings& settings) {
  for (const auto& [key, option] : options) {
    if (option.get) { // Aliases have no getter.
      settings.emplace(key, option.get(config));
    }
  }
}

// Checks and removes the options in `settings` that `options` has, and appends
// the updates that apply them.
template <typename Config>
void prepareOptionSettings(
    Config& config,
    const ConfigOptions<Config>& options,
    Settings& settings,
    std::vector<SettingUpdate>& updates) {
  for (auto it = settings.begin(); it != settings.end();) {
    if (auto option = options.find(it->first); option != options.end()) {
      updates.push_back(option->second.prepare(config, it->first, it->second));
      it = settings.erase(it);
    } else {
      ++it;
    }
  }
}

/**
 * Note [AcceleratorAllocatorConfig design]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * This class configures memory allocation for both device and host memory. A
 * single `AcceleratorAllocatorConfig` instance is shared across all accelerator
 * backends, such as CUDA and XPU, under the assumption that relevant
 * environment variables apply uniformly to all accelerators. Device-specific
 * configuration extensions are supported via hooks (see
 * `registerDeviceConfigParserHook`).
 *
 * Recommended design:
 * - Place common configurations in `AcceleratorAllocatorConfig`.
 * - Extend backend-specific configurations in corresponding device-specific
 *     classes, such as `CUDAAllocatorConfig`, etc.
 *
 * Scope:
 * - Configuration options must be environment-variable driven.
 *
 * Naming Convention:
 * - Public API names in `AcceleratorAllocatorConfig` should be device-generic.
 * - Members prefixed with `pinned_` are specific to the host/pinned allocator.
 * - Environment variable names should be generic across backends.
 * - Comma-separated key-value pairs in the format: `key:value`. Use square
 *     brackets `[]` for list values Example: `key1:123, key2:[val1,val2]`
 *
 * Environment Variables:
 * - The primary environment variable for configuration is `PYTORCH_ALLOC_CONF`.
 * - For backward compatibility, `PYTORCH_CUDA_ALLOC_CONF` is also supported
 *     with lower priority.
 */

class C10_API AcceleratorAllocatorConfig {
 public:
  static AcceleratorAllocatorConfig& instance();

  C10_DISABLE_COPY_AND_ASSIGN(AcceleratorAllocatorConfig);
  AcceleratorAllocatorConfig(AcceleratorAllocatorConfig&&) = delete;
  AcceleratorAllocatorConfig& operator=(AcceleratorAllocatorConfig&&) = delete;
  ~AcceleratorAllocatorConfig() = default;

  /* Device allocator settings */

  static size_t large_segment_size() {
    return instance().large_segment_size_;
  }

  // Returns the maximum block size (in MB) that is allowed to be split. The
  // default is unlimited (all blocks can be split).
  static size_t max_split_size() {
    return instance().max_split_size_;
  }

  // Returns the maximum block size (in MB) that is allowed to be rounded up
  // without requiring splitting when searching for a free block. The default is
  // 20 MiB.
  static size_t max_non_split_rounding_size() {
    return instance().max_non_split_rounding_size_;
  }

  // Return the number of divisions used when rounding up allocation sizes (in
  // MB) to the nearest power-of-2 boundary.
  static size_t roundup_power2_divisions(size_t size);

  // Returns a copy of the division factors used for rounding up allocation
  // sizes. These divisions apply to size intervals between 1MB and 64GB.
  static std::vector<size_t> roundup_power2_divisions() {
    const auto& divisions = instance().roundup_power2_divisions_;
    return std::vector<size_t>(divisions.begin(), divisions.end());
  }

  // Returns the threshold that triggers garbage collection when the ratio of
  // used memory to maximum allowed memory exceeds this value. The value is in
  // [0, 1); the default, 0, means no garbage collection is triggered.
  static double garbage_collection_threshold() {
    return instance().garbage_collection_threshold_;
  }

  // Returns whether the expandable segment feature is enabled. This allows the
  // allocator to start with one segment that grows as needed, rather than
  // creating a new segment for each allocation. Default is false (expandable
  // segments disabled).
  static bool use_expandable_segments() {
    return instance().use_expandable_segments_;
  }

  // Returns the fraction of device memory, in [0, 1], that the allocator may
  // use. Default is 1.0.
  static double per_process_memory_fraction() {
    return instance().per_process_memory_fraction_;
  }

  /* Host allocator settings */

  // Returns whether the pinned host allocator uses background threads for
  // processing events. This is useful for improving performance in scenarios
  // where many small allocations are made. Default is false (background threads
  // disabled).
  static bool pinned_use_background_threads() {
    return instance().pinned_use_background_threads_;
  }

  // Returns the max size to allocate power-of-2.
  static size_t pinned_max_round_threshold() {
    return instance().pinned_max_round_threshold_;
  }

  // Returns the max size to cache blocks in the free list.
  static size_t pinned_max_cached_size() {
    return instance().pinned_max_cached_size_;
  }

  /* Settings for both device and host allocator */

  // Returns the current allocator settings as a string. This string is useful
  // to expand device-specific allocator configurations
  static std::string last_allocator_settings() {
    std::lock_guard<std::mutex> lock(instance().last_allocator_settings_mutex_);
    return instance().last_allocator_settings_;
  }

  // Use `Construct On First Use Idiom` to avoid `Static Initialization Order`
  // issue.
  static std::unordered_set<std::string>& getMutableKeys();

  // Returns the set of valid keys for the allocator configuration.
  // This set is used to validate the presence and correctness of keys in
  // device-specific configuration parsers.
  static const std::unordered_set<std::string>& getKeys();

  // Optional hook for parsing additional device-specific allocator settings.
  // This allows backends (e.g., CUDA, XPU) to register a custom parser for
  // their own environment configuration extensions. setAllocatorSettings(env)
  // calls the hook with `env` and parseConfigEntries(env).
  using ConfigParserHook = std::function<
      void(const std::string& env, const std::vector<ConfigEntry>& entries)>;
  static ConfigParserHook& getConfigEntryParserHook();

  // Registers a device-specific configuration parser hook and its key. This
  // allows backends to parse additional device-specific configuration options.
  // The hook is called by setAllocatorSettings. If a hook is already
  // registered, it will be replaced with the new one, and the typed settings
  // hooks of the old parser are cleared; see registerDeviceSettingsHooks().
  static void registerDeviceConfigParserHook(
      ConfigParserHook&& hook,
      const std::unordered_set<std::string>& keys) {
    getConfigEntryParserHook() = std::move(hook);
    getDeviceSettingsHooks() = {};
    auto& mutable_keys = getMutableKeys();
    for (auto& key : keys) {
      TORCH_CHECK_VALUE(
          mutable_keys.insert(key).second,
          "Duplicated key '",
          key,
          "' found in device-specific configuration parser hook registration");
    }
  }

  // Registers a hook that only parses the settings string.
  static void registerDeviceConfigParserHook(
      std::function<void(const std::string&)>&& hook,
      const std::unordered_set<std::string>& keys) {
    ConfigParserHook wrapped;
    if (hook) {
      wrapped = [hook = std::move(hook)](
                    const std::string& env, const std::vector<ConfigEntry>&) {
        hook(env);
      };
    }
    registerDeviceConfigParserHook(std::move(wrapped), keys);
  }

  // Calls the registered device-specific configuration parser hook with the
  // provided environment string and its entries. This allows backends to parse
  // additional device-specific configuration options from the environment
  // variable. If no hook is registered, this function does nothing.
  static void callDeviceConfigParserHook(
      const std::string& env,
      const std::vector<ConfigEntry>& entries) {
    if (getConfigEntryParserHook()) {
      getConfigEntryParserHook()(env, entries);
    }
  }

  static void callDeviceConfigParserHook(const std::string& env) {
    callDeviceConfigParserHook(env, parseConfigEntries(env));
  }

  // The typed settings of the device config, as getSettings() and
  // prepareSettings() below. REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK sets them
  // after the parse hook when the parser has those methods.
  struct DeviceSettingsHooks {
    std::function<void(Settings&)> get;
    std::function<void(Settings&, std::vector<SettingUpdate>&)> prepare;
  };
  static DeviceSettingsHooks& getDeviceSettingsHooks();

  // Parses the environment variable `env` to update the allocator settings.
  // If the environment variable is not set, it does nothing.
  // The configuration string should be a comma-separated list of key-value
  // pairs, where each key is a configuration option and the value is the
  // corresponding setting. For example:
  // "max_split_size_mb:100,max_non_split_rounding_mb:20,garbage_collection_threshold:0.5,roundup_power2_divisions:[64:8,256:4,1024:4,>:1],expandable_segments:true,pinned_use_background_threads:true"
  void parseArgs(const std::string& env);

  // Applies parsed config entries; parseArgs(env) uses this after
  // parseConfigEntries(env). max_split_size_mb, roundup_power2_divisions and
  // garbage_collection_threshold go back to their defaults when absent, and
  // max_non_split_rounding_mb to large_segment_size_mb; other keys keep their
  // values. `settings` is the string that getAllocatorSettings() returns.
  // Other keys are skipped: PYTORCH_ALLOC_CONF, parsed here at first use, can
  // hold keys of another backend. setAllocatorSettings() rejects unknown keys.
  void parseArgs(
      const std::vector<ConfigEntry>& entries,
      const std::string& settings);

  // The current value of each option. See getAllocatorSettingsDict().
  void getSettings(Settings& settings) const;

  // Checks and removes the options in `settings` that this config has, and
  // appends the updates that apply them. See setAllocatorSettingsDict().
  void prepareSettings(Settings& settings, std::vector<SettingUpdate>& updates);

 private:
  AcceleratorAllocatorConfig();

  static const ConfigOptions<AcceleratorAllocatorConfig>& options();

  /* The following members are specifically used for the device allocator. */

  // "large" allocations may be packed in blocks of this size
  std::atomic<size_t> large_segment_size_{20971520}; // 20 MB by default
  // The maximum block size that is allowed to be split.
  std::atomic<size_t> max_split_size_{std::numeric_limits<size_t>::max()};
  // The maximum allowable extra size of a memory block without requiring
  // splitting when searching for a free block.
  std::atomic<size_t> max_non_split_rounding_size_;
  // Used to store how memory allocations of different sizes should be rounded
  // up to the nearest power of 2 divisions.
  std::array<std::atomic<size_t>, kRoundUpPowerOfTwoIntervals>
      roundup_power2_divisions_{};
  // The threshold that triggers garbage collection when the ratio of used
  // memory to maximum allowed memory exceeds this value.
  std::atomic<double> garbage_collection_threshold_{0};
  // A flag to enable expandable segments feature.
  std::atomic<bool> use_expandable_segments_{false};
  // The fraction of device memory that the allocator may use.
  std::atomic<double> per_process_memory_fraction_{1.0};

  /* The following members are specifically used for the host allocator. */

  // A flag to enable background thread for processing events.
  std::atomic<bool> pinned_use_background_threads_{false};

  // Above this threshold, don't round allocations to power-of-2.
  std::atomic<size_t> pinned_max_round_threshold_{
      std::numeric_limits<size_t>::max()};
  // Above this threshold, don't cache blocks in the free list.
  std::atomic<size_t> pinned_max_cached_size_{
      std::numeric_limits<size_t>::max()};

  /* The following members are used for both device and host allocator. */

  // Record the last allocator config environment setting.
  std::mutex last_allocator_settings_mutex_;
  std::string last_allocator_settings_;
};

C10_API void setAllocatorSettings(const std::string& env);

C10_API inline std::string getAllocatorSettings() {
  return AcceleratorAllocatorConfig::instance().last_allocator_settings();
}

// Returns every option that setAllocatorSettingsDict() can set, with the value
// in effect, including defaults. Sizes are in MiB, as in a config string.
C10_API Settings getAllocatorSettingsDict();

// Sets the options in `settings` and leaves the others unchanged, unlike
// setAllocatorSettings(env). As in a config string, a larger
// large_segment_size_mb also raises max_non_split_rounding_mb unless it is
// given. Every value is checked before any is applied.
// getAllocatorSettings() keeps returning the last config string. Allocators
// read the options without a lock, so an allocation during a set can see some
// options changed and others not yet.
C10_API void setAllocatorSettingsDict(Settings settings);

struct DeviceConfigParserHookRegistry {
  // `hook` takes (env, entries) or only env; see ConfigParserHook.
  template <typename Hook>
  explicit DeviceConfigParserHookRegistry(
      Hook&& hook,
      const std::unordered_set<std::string>& keys) {
    // Use static method to avoid static initialization order fiasco issues
    AcceleratorAllocatorConfig::registerDeviceConfigParserHook(
        std::forward<Hook>(hook), keys);
  }
};

// Sets the typed settings hooks to those of `Parser`. Call it after
// registerDeviceConfigParserHook(), which clears them.
template <typename Parser>
bool registerDeviceSettingsHooks() {
  constexpr bool has_get = requires(Parser& parser, Settings& settings) {
    parser.getSettings(settings);
  };
  constexpr bool has_prepare = requires(
      Parser& parser, Settings& settings, std::vector<SettingUpdate>& updates) {
    parser.prepareSettings(settings, updates);
  };
  static_assert(
      has_get == has_prepare,
      "An allocator config parser needs both getSettings and prepareSettings, or neither");
  if constexpr (has_get) {
    AcceleratorAllocatorConfig::getDeviceSettingsHooks() = {
        [](Settings& settings) { Parser::instance().getSettings(settings); },
        [](Settings& settings, std::vector<SettingUpdate>& updates) {
          Parser::instance().prepareSettings(settings, updates);
        }};
  }
  return true;
}

// Assume each config parser has `getKeys` and a `parseArgs` method that takes
// the parsed entries or the settings string. The lambda is generic so that only
// the parseArgs call the parser supports is instantiated. A parser with
// `getSettings` and `prepareSettings` also gets its options in
// getAllocatorSettingsDict() and setAllocatorSettingsDict().
#define REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(parser_cls)                  \
  namespace {                                                             \
  static at::CachingAllocator::DeviceConfigParserHookRegistry             \
      g_device_config_parse_hook_registry_instance(                       \
          [](const auto& env, const auto& entries) {                      \
            auto&& parser = parser_cls::instance();                       \
            if constexpr (requires { parser.parseArgs(entries); }) {      \
              parser.parseArgs(entries);                                  \
            } else {                                                      \
              parser.parseArgs(env);                                      \
            }                                                             \
          },                                                              \
          parser_cls::getKeys());                                         \
  static const bool g_device_settings_hooks_registered [[maybe_unused]] = \
      at::CachingAllocator::registerDeviceSettingsHooks<parser_cls>();    \
  }

} // namespace c10::CachingAllocator
