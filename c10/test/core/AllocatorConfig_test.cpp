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

 private:
  // Device-specific option, e.g., memory limit for a specific device.
  std::atomic<size_t> device_specific_option_{0};
  inline static std::unordered_set<std::string> keys_{
      "device_specific_option_mb"};
};

REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(ExtendedAllocatorConfig)

TEST(AllocatorConfigTest, allocator_config_test) {
  std::string env =
      "max_split_size_mb:40,"
      "max_non_split_rounding_mb:30,"
      "garbage_collection_threshold:0.5,"
      "roundup_power2_divisions:[64:8,128:2,256:4,512:2,1024:4,>:1],"
      "expandable_segments:True,"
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
  ASSERT_THROW(c10::CachingAllocator::setAllocatorSettings(env), c10::Error);

  env = "foo:123,bar:456";
  ASSERT_THROW(c10::CachingAllocator::setAllocatorSettings(env), c10::Error);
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
    ~Restore() {
      AcceleratorAllocatorConfig::getMutableKeys().erase("string_only_mb");
      AcceleratorAllocatorConfig::getConfigEntryParserHook() = std::move(hook);
    }
  } restore;
  AcceleratorAllocatorConfig::registerDeviceConfigParserHook(
      [&seen](const std::string& env) { seen = env; }, {"string_only_mb"});
  setAllocatorSettings("string_only_mb:1");
  EXPECT_EQ(seen, "string_only_mb:1");
  AcceleratorAllocatorConfig::callDeviceConfigParserHook("string_only_mb:2");
  EXPECT_EQ(seen, "string_only_mb:2");

  AcceleratorAllocatorConfig::registerDeviceConfigParserHook(
      std::function<void(const std::string&)>(), {});
  EXPECT_FALSE(AcceleratorAllocatorConfig::getConfigEntryParserHook());
}
