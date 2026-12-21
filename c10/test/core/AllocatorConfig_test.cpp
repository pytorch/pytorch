#include <c10/core/AllocatorConfig.h>

#include <gtest/gtest.h>

using namespace c10::CachingAllocator;
constexpr size_t kMB = 1024 * 1024ul;

struct ExtendedAllocatorConfig {
  static ExtendedAllocatorConfig& instance() {
    static ExtendedAllocatorConfig instance;
    return instance;
  }

  // Returns the device-specific option value in bytes.
  static size_t device_specific_option() {
    return instance().device_specific_option_;
  }

  static const std::unordered_set<std::string>& getKeys() {
    return keys_;
  }

  void parseArgs(const std::string& env) {
    // Parse device-specific options from the environment variable
    ConfigTokenizer tokenizer(env);
    for (size_t i = 0; i < tokenizer.size(); i++) {
      const auto& key = tokenizer[i];
      if (key == "device_specific_option_mb") {
        tokenizer.checkToken(++i, ":");
        device_specific_option_ = tokenizer.toSizeT(++i) * kMB;
      } else {
        i = tokenizer.skipKey(i);
      }

      if (i + 1 < tokenizer.size()) {
        tokenizer.checkToken(++i, ",");
      }
    }
  }

  void getSettings(Settings& settings) const {
    settings.emplace(
        "device_specific_option_mb", uint64_t{device_specific_option_ / kMB});
  }

  void prepareSettings(
      Settings& settings,
      std::vector<SettingUpdate>& updates) {
    const auto it = settings.find("device_specific_option_mb");
    if (it == settings.end()) {
      return;
    }
    const size_t bytes =
        settingUnsigned(it->first, it->second, "an integer") * kMB;
    updates.push_back([this, bytes] { device_specific_option_ = bytes; });
    settings.erase(it);
  }

 private:
  // Device-specific option, e.g., memory limit for a specific device.
  std::atomic<size_t> device_specific_option_{0};
  inline static std::unordered_set<std::string> keys_{
      "device_specific_option_mb"};
};

REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(ExtendedAllocatorConfig)

TEST(AllocatorConfigTest, allocator_config_test) {
  // A failed config string can leave options changed, and a config string
  // never resets large_segment_size_mb, so restore them for repeated runs.
  const auto saved = getAllocatorSettingsDict();
  std::string env =
      "max_split_size_mb:40,"
      "max_non_split_rounding_mb:30,"
      "garbage_collection_threshold:0.5,"
      "roundup_power2_divisions:[64:8,128:2,256:4,512:2,1024:4,>:1],"
      "expandable_segments:True,"
      "per_process_memory_fraction:0.5,"
      "pinned_use_background_threads:True,"
      "device_specific_option_mb:64";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::large_segment_size(), 20 * kMB);
  EXPECT_EQ(AcceleratorAllocatorConfig::max_split_size(), 40 * kMB);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::max_non_split_rounding_size(), 30 * kMB);
  EXPECT_EQ(AcceleratorAllocatorConfig::garbage_collection_threshold(), 0.5);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(32 * kMB), 8);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(64 * kMB), 8);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(128 * kMB), 2);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(256 * kMB), 4);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(512 * kMB), 2);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(1024 * kMB), 4);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(2048 * kMB), 1);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(4096 * kMB), 1);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(8192 * kMB), 1);
  EXPECT_EQ(AcceleratorAllocatorConfig::use_expandable_segments(), true);
  EXPECT_EQ(AcceleratorAllocatorConfig::per_process_memory_fraction(), 0.5);
  EXPECT_EQ(AcceleratorAllocatorConfig::pinned_use_background_threads(), true);
  EXPECT_EQ(ExtendedAllocatorConfig::device_specific_option(), 64 * kMB);

  env =
      "large_segment_size_mb:15,"
      "max_split_size_mb:20,"
      "max_non_split_rounding_mb:40,"
      "garbage_collection_threshold:0.8";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::large_segment_size(), 15 * kMB);
  EXPECT_EQ(AcceleratorAllocatorConfig::max_split_size(), 20 * kMB);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::max_non_split_rounding_size(), 40 * kMB);
  EXPECT_EQ(AcceleratorAllocatorConfig::garbage_collection_threshold(), 0.8);

  // roundup_power2_divisions knob array syntax
  env = "roundup_power2_divisions:[128:8,256:16,512:1,2048:8,>:2]";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(64 * kMB), 8);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(128 * kMB), 8);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(256 * kMB), 16);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(512 * kMB), 1);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(1024 * kMB), 0);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(2048 * kMB), 8);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(4096 * kMB), 2);

  // roundup_power2_divisions single value syntax for backward compatibility
  env = "roundup_power2_divisions:4";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(64 * kMB), 4);
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(256 * kMB), 4);
  EXPECT_EQ(
      AcceleratorAllocatorConfig::roundup_power2_divisions(2048 * kMB), 4);

  env = "expandable_segments:False,";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::use_expandable_segments(), false);

  env = "pinned_use_background_threads:False";
  c10::CachingAllocator::setAllocatorSettings(env);
  EXPECT_EQ(c10::CachingAllocator::getAllocatorSettings(), env);
  EXPECT_EQ(AcceleratorAllocatorConfig::pinned_use_background_threads(), false);

  // max_split_size_mb must be >= large_segment_size_mb
  env = "max_split_size_mb:20,large_segment_size_mb:25";
  EXPECT_THROW(c10::CachingAllocator::setAllocatorSettings(env), c10::Error);

  env = "foo:123,bar:456";
  EXPECT_THROW(c10::CachingAllocator::setAllocatorSettings(env), c10::Error);
  setAllocatorSettingsDict(saved);
}

TEST(AllocatorConfigTest, parse_config_entries) {
  auto entries = parseConfigEntries(
      " max_split_size_mb : 40, roundup_power2_divisions:[64:8,>:1],"
      "expandable_segments:True,");
  ASSERT_EQ(entries.size(), 3);
  EXPECT_EQ(entries[0].key, "max_split_size_mb");
  EXPECT_EQ(entries[0].toSizeT(), 40);
  EXPECT_FALSE(entries[0].items);
  EXPECT_EQ(entries[1].key, "roundup_power2_divisions");
  using Items = std::vector<std::pair<std::string, std::string>>;
  EXPECT_EQ(entries[1].items, (Items{{"64", "8"}, {">", "1"}}));
  EXPECT_TRUE(entries[2].toBool());
  EXPECT_THROW(entries[0].toBool(), c10::ValueError);
  EXPECT_EQ(parseConfigEntries("a:[]")[0].items, Items{});
  EXPECT_EQ(
      parseConfigEntries("a:[1,2]")[0].items, (Items{{"1", ""}, {"2", ""}}));
  EXPECT_EQ(parseConfigEntries("a:[64:8,]")[0].items, (Items{{"64", "8"}}));
  EXPECT_TRUE(parseConfigEntries("").empty());
  for (const char* env :
       {"a", "a:1,b:", "a:,", "a:[1,2", "a:[,]", "a:[64:8,,>:2]", "a:[1:]"}) {
    EXPECT_THROW(parseConfigEntries(env), c10::ValueError) << env;
  }

  // Syntax errors leave the settings unchanged.
  setAllocatorSettings("max_split_size_mb:40");
  for (const char* env :
       {"max_split_size_mb:,", "roundup_power2_divisions:[,]"}) {
    EXPECT_THROW(setAllocatorSettings(env), c10::ValueError) << env;
    EXPECT_EQ(getAllocatorSettings(), "max_split_size_mb:40");
    EXPECT_EQ(AcceleratorAllocatorConfig::max_split_size(), 40 * kMB);
  }
  EXPECT_THROW(
      setAllocatorSettings("roundup_power2_divisions:[64,2]"), c10::ValueError);
}

TEST(AllocatorConfigTest, string_only_hook) {
  std::string seen;
  // Restores the hook and the keys even if registration throws, so that later
  // tests and repeats of this one see the original state.
  struct Restore {
    AcceleratorAllocatorConfig::ConfigParserHook hook =
        AcceleratorAllocatorConfig::getConfigEntryParserHook();
    AcceleratorAllocatorConfig::DeviceSettingsHooks settings_hooks =
        AcceleratorAllocatorConfig::getDeviceSettingsHooks();
    ~Restore() {
      AcceleratorAllocatorConfig::getMutableKeys().erase("string_only_mb");
      AcceleratorAllocatorConfig::getConfigEntryParserHook() = std::move(hook);
      AcceleratorAllocatorConfig::getDeviceSettingsHooks() =
          std::move(settings_hooks);
    }
  } restore;
  ASSERT_TRUE(AcceleratorAllocatorConfig::getDeviceSettingsHooks().get);
  AcceleratorAllocatorConfig::registerDeviceConfigParserHook(
      [&seen](const std::string& env) { seen = env; }, {"string_only_mb"});
  // The dict no longer reaches ExtendedAllocatorConfig.
  EXPECT_FALSE(AcceleratorAllocatorConfig::getDeviceSettingsHooks().get);
  EXPECT_EQ(getAllocatorSettingsDict().count("device_specific_option_mb"), 0u);
  setAllocatorSettings("string_only_mb:1");
  EXPECT_EQ(seen, "string_only_mb:1");
  EXPECT_THROW(
      setAllocatorSettingsDict({{"string_only_mb", uint64_t{1}}}),
      c10::ValueError);
  AcceleratorAllocatorConfig::callDeviceConfigParserHook("string_only_mb:2");
  EXPECT_EQ(seen, "string_only_mb:2");

  AcceleratorAllocatorConfig::registerDeviceConfigParserHook(
      std::function<void(const std::string&)>(), {});
  EXPECT_FALSE(AcceleratorAllocatorConfig::getConfigEntryParserHook());
}

TEST(AllocatorConfigTest, settings_dict) {
  setAllocatorSettings("max_split_size_mb:40,garbage_collection_threshold:0.5");
  const auto legacy = getAllocatorSettings();
  const auto saved = getAllocatorSettingsDict();
  EXPECT_EQ(std::get<uint64_t>(saved.at("max_split_size_mb")), 40u);
  EXPECT_EQ(std::get<double>(saved.at("garbage_collection_threshold")), 0.5);
  EXPECT_TRUE(std::holds_alternative<std::monostate>(
      saved.at("pinned_max_cached_size_mb")));
  EXPECT_EQ(
      std::get<SettingDict>(saved.at("roundup_power2_divisions")).size(), 16u);

  // Only the given options change, and the config string is kept.
  const SettingDict divisions{
      {uint64_t{256}, uint64_t{4}}, {std::string(">"), uint64_t{1}}};
  setAllocatorSettingsDict(
      {{"max_split_size_mb", std::monostate{}},
       {"roundup_power2_divisions", divisions}});
  EXPECT_EQ(
      AcceleratorAllocatorConfig::max_split_size(),
      std::numeric_limits<size_t>::max());
  EXPECT_EQ(AcceleratorAllocatorConfig::garbage_collection_threshold(), 0.5);
  EXPECT_EQ(getAllocatorSettings(), legacy);
  const auto from_dict = AcceleratorAllocatorConfig::roundup_power2_divisions();
  setAllocatorSettings("roundup_power2_divisions:[256:4,>:1]");
  EXPECT_EQ(AcceleratorAllocatorConfig::roundup_power2_divisions(), from_dict);

  // As in a config string, max_non_split_rounding_mb follows a larger
  // large_segment_size_mb. An int is int64_t.
  setAllocatorSettingsDict({{"large_segment_size_mb", 40}});
  EXPECT_EQ(
      AcceleratorAllocatorConfig::max_non_split_rounding_size(), 40 * kMB);
  setAllocatorSettingsDict({{"large_segment_size_mb", uint64_t{20}}});
  EXPECT_EQ(
      AcceleratorAllocatorConfig::max_non_split_rounding_size(), 40 * kMB);

  // A failed set changes nothing.
  const auto current = getAllocatorSettingsDict();
  const std::vector<Settings> bad{
      {{"expandable_segments", true}, {"max_split_size_mb", 2.5}},
      {{"expandable_segments", true},
       {"max_split_size_mb", std::numeric_limits<uint64_t>::max()}},
      {{"expandable_segments", true}, {"garbage_collection_threshold", 1.0}},
      {{"expandable_segments", true}, {"unknown", true}},
      {{"expandable_segments", uint64_t{1}}},
      {{"large_segment_size_mb", uint64_t{1024}},
       {"max_non_split_rounding_mb", uint64_t{40}}},
      {{"roundup_power2_divisions", SettingDict{{uint64_t{3}, uint64_t{4}}}}},
      {{"roundup_power2_divisions",
        SettingDict{{std::string("<"), uint64_t{4}}}}},
      {{"device_specific_option_mb", uint64_t{1}}, {"unknown", true}}};
  for (const auto& settings : bad) {
    EXPECT_THROW(setAllocatorSettingsDict(settings), c10::Error);
    EXPECT_EQ(getAllocatorSettingsDict(), current);
  }
  // A negative integer is a bad value, and a float a bad type.
  EXPECT_THROW(
      setAllocatorSettingsDict({{"max_split_size_mb", -1}}), c10::ValueError);
  EXPECT_THROW(
      setAllocatorSettingsDict(
          {{"roundup_power2_divisions", SettingDict{{uint64_t{256}, -1}}}}),
      c10::ValueError);
  EXPECT_THROW(
      setAllocatorSettingsDict({{"max_split_size_mb", 2.0}}), c10::TypeError);
  EXPECT_EQ(getAllocatorSettingsDict(), current);

  setAllocatorSettingsDict(saved);
  EXPECT_EQ(getAllocatorSettingsDict(), saved);
}

// A config string and a dict check each option the same way.
TEST(AllocatorConfigTest, string_and_dict_checks) {
  const auto saved = getAllocatorSettingsDict();
  setAllocatorSettingsDict(
      {{"large_segment_size_mb", uint64_t{20}},
       {"max_split_size_mb", std::monostate{}},
       {"max_non_split_rounding_mb", uint64_t{20}}});
  setAllocatorSettings(
      "garbage_collection_threshold:0,roundup_power2_divisions:0");
  EXPECT_EQ(AcceleratorAllocatorConfig::garbage_collection_threshold(), 0.0);
  const std::vector<std::pair<std::string, Settings>> bad{
      {"garbage_collection_threshold:1",
       {{"garbage_collection_threshold", 1.0}}},
      {"roundup_power2_divisions:3",
       {{"roundup_power2_divisions", uint64_t{3}}}},
      {"large_segment_size_mb:5", {{"large_segment_size_mb", uint64_t{5}}}},
      {"max_split_size_mb:10", {{"max_split_size_mb", uint64_t{10}}}},
      {"per_process_memory_fraction:1.5",
       {{"per_process_memory_fraction", 1.5}}}};
  for (const auto& [env, settings] : bad) {
    std::string string_error, dict_error;
    try {
      setAllocatorSettings(env);
    } catch (const c10::ValueError& e) {
      string_error = e.what_without_backtrace();
    }
    try {
      setAllocatorSettingsDict(settings);
    } catch (const c10::ValueError& e) {
      dict_error = e.what_without_backtrace();
    }
    EXPECT_FALSE(string_error.empty()) << env;
    EXPECT_EQ(string_error, dict_error) << env;
  }
  setAllocatorSettingsDict(saved);
}

TEST(AllocatorConfigTest, device_settings_dict) {
  const auto saved = getAllocatorSettingsDict();
  EXPECT_EQ(
      std::get<uint64_t>(saved.at("device_specific_option_mb")),
      ExtendedAllocatorConfig::device_specific_option() / kMB);

  setAllocatorSettingsDict({{"device_specific_option_mb", uint64_t{80}}});
  EXPECT_EQ(ExtendedAllocatorConfig::device_specific_option(), 80 * kMB);
  // An unknown key, found after the device option is checked, leaves it
  // unchanged.
  EXPECT_THROW(
      setAllocatorSettingsDict(
          {{"device_specific_option_mb", uint64_t{96}}, {"unknown", true}}),
      c10::ValueError);
  EXPECT_EQ(ExtendedAllocatorConfig::device_specific_option(), 80 * kMB);

  setAllocatorSettingsDict(saved);
  EXPECT_EQ(getAllocatorSettingsDict(), saved);
}

// PYTORCH_ALLOC_CONF is shared by every backend, so the parse at first use
// skips keys that no config knows, and setAllocatorSettings() rejects them
// before it applies anything.
TEST(AllocatorConfigTest, unknown_keys) {
  const auto saved = getAllocatorSettingsDict();
  AcceleratorAllocatorConfig::instance().parseArgs(
      "other_backend_option:1,max_split_size_mb:64");
  EXPECT_EQ(AcceleratorAllocatorConfig::max_split_size(), 64 * kMB);
  EXPECT_THROW(
      setAllocatorSettings("max_split_size_mb:128,other_backend_option:1"),
      c10::ValueError);
  EXPECT_EQ(AcceleratorAllocatorConfig::max_split_size(), 64 * kMB);
  setAllocatorSettingsDict(saved);
}
