#pragma once

#include <torch/csrc/distributed/c10d/Store.hpp>
#include "TestUtils.hpp"

#include <array>
#include <atomic>
#include <future>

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

inline void deleteKey(
    Store& store,
    const std::string& key) {
  store.deleteKey(key);
}

inline void testReusableBarrier(Store& store) {
  using namespace std::chrono_literals;
  for (int i = 0; i < 3; ++i) {
    EXPECT_THROW(
        store.barrierReusable("repeated", 2, 20ms), c10::DistStoreError);
  }
  EXPECT_THROW(store.barrierReusable("invalid", 0, 1s), c10::DistStoreError);
  EXPECT_THROW(store.barrierReusable("invalid", 1, -1ms), c10::DistStoreError);

  constexpr int workers = 4;
  constexpr int rounds = 25;
  std::array<std::atomic<int>, workers> entered{};
  std::array<std::future<void>, workers> tasks;
  for (int rank = 0; rank < workers; ++rank) {
    tasks[rank] = std::async(std::launch::async, [&, rank] {
      auto handle = store.clone();
      for (int round = 1; round <= rounds; ++round) {
        entered[rank].store(round);
        handle->barrierReusable("repeated", workers, 5s);
        for (const auto& peer : entered) {
          EXPECT_GE(peer.load(), round);
        }
      }
    });
  }
  for (auto& task : tasks) {
    task.get();
  }
  EXPECT_THROW(store.barrierReusable("repeated", 2, 20ms), c10::DistStoreError);
  store.barrierReusable("repeated", 1, 1s);
}

} // namespace test
} // namespace c10d
