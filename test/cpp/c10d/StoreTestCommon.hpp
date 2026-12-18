#pragma once

#include <torch/csrc/distributed/c10d/Store.hpp>
#include "TestUtils.hpp"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>

#include <gtest/gtest.h>

namespace c10d {
namespace test {

inline void set(
    Store& store,
    const std::string& key,
    const std::string& value) {
  std::vector<uint8_t> data(value.begin(), value.end());
  store.set(key, data);
}

inline std::vector<uint8_t> compareSet(
    Store& store,
    const std::string& key,
    const std::string& expectedValue,
    const std::string& desiredValue) {
  std::vector<uint8_t> expectedData(expectedValue.begin(), expectedValue.end());
  std::vector<uint8_t> desiredData(desiredValue.begin(), desiredValue.end());
  return store.compareSet(key, expectedData, desiredData);
}

inline void check(
    Store& store,
    const std::string& key,
    const std::string& expected) {
  auto tmp = store.get(key);
  auto actual = std::string((const char*)tmp.data(), tmp.size());
  EXPECT_EQ(actual, expected);
}

inline void deleteKey(Store& store, const std::string& key) {
  store.deleteKey(key);
}

inline void testAddOverflow(Store& writer, Store& reader) {
  const auto max = std::numeric_limits<int64_t>::max();
  const auto min = std::numeric_limits<int64_t>::min();

  auto expectOverflow = [](Store& store, const char* key, int64_t delta) {
    try {
      store.add(key, delta);
      ADD_FAILURE() << "Expected counter overflow";
    } catch (const c10::DistStoreError& error) {
      EXPECT_NE(
          std::string(error.what())
              .find("Store::add result is outside int64 range"),
          std::string::npos);
    }
  };

  EXPECT_EQ(writer.add("counter", max - 1), max - 1);
  EXPECT_EQ(reader.add("counter", 1), max);
  expectOverflow(writer, "counter", 1);
  check(reader, "counter", std::to_string(max));
  EXPECT_EQ(reader.add("counter", -1), max - 1);

  EXPECT_EQ(writer.add("negative", min + 1), min + 1);
  EXPECT_EQ(reader.add("negative", -1), min);
  expectOverflow(writer, "negative", -1);
  check(reader, "negative", std::to_string(min));
  EXPECT_EQ(reader.add("negative", 1), min + 1);
  EXPECT_EQ(reader.add("negative", max), 0);

  for (int round = 0; round < 8; ++round) {
    const std::string key = "concurrent_" + std::to_string(round);
    EXPECT_EQ(writer.add(key, max - 1), max - 1);
    std::atomic<int> successes{0};
    std::atomic<int> overflows{0};
    std::mutex mutex;
    std::condition_variable start;
    int ready = 0;
    bool go = false;
    auto increment = [&](Store& store) {
      {
        std::unique_lock<std::mutex> lock(mutex);
        ++ready;
        start.notify_all();
        start.wait(lock, [&] { return go; });
      }
      try {
        EXPECT_EQ(store.add(key, 1), max);
        ++successes;
      } catch (const c10::DistStoreError& error) {
        EXPECT_NE(
            std::string(error.what())
                .find("Store::add result is outside int64 range"),
            std::string::npos);
        ++overflows;
      } catch (const std::exception& error) {
        ADD_FAILURE() << error.what();
      } catch (...) {
        ADD_FAILURE() << "Unexpected exception from Store::add";
      }
    };
    std::thread a([&] { increment(writer); });
    std::thread b([&] { increment(reader); });
    {
      std::unique_lock<std::mutex> lock(mutex);
      start.wait(lock, [&] { return ready == 2; });
      go = true;
      start.notify_all();
    }
    a.join();
    b.join();
    EXPECT_EQ(successes.load(), 1);
    EXPECT_EQ(overflows.load(), 1);
    check(reader, key, std::to_string(max));
  }
}

} // namespace test
} // namespace c10d
