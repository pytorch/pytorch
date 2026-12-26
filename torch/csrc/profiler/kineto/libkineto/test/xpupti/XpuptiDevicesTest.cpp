/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <vector>

#include <sycl/sycl.hpp>

#include "src/plugin/xpupti/XpuptiSyclDevices.h"

namespace KN = KINETO_NAMESPACE;

namespace {

KN::XpuDeviceUuid uuid(std::uint8_t byte) {
  KN::XpuDeviceUuid id{};
  id.fill(byte);
  return id;
}

std::vector<sycl::device> levelZeroGpus() {
  std::vector<sycl::device> gpus;
  for (const auto& platform : sycl::platform::get_platforms()) {
    if (platform.get_backend() == sycl::backend::ext_oneapi_level_zero) {
      std::ranges::copy_if(
          platform.get_devices(),
          std::back_inserter(gpus),
          &sycl::device::is_gpu);
    }
  }
  return gpus;
}

} // namespace

TEST(XpuDeviceUuidsTest, ParsesHexUuidsInOrder) {
  const auto uuids = KN::parseXpuDeviceUuids(
      "01010101010101010101010101010101,"
      "ABABABABABABABABABABABABABABABAB");
  ASSERT_TRUE(uuids);
  EXPECT_EQ(*uuids, (std::vector{uuid(0x01), uuid(0xab)}));
}

TEST(XpuDeviceUuidsTest, ParsesAnEmptyListAsNoDevice) {
  const auto uuids = KN::parseXpuDeviceUuids("");
  ASSERT_TRUE(uuids);
  EXPECT_TRUE(uuids->empty());
}

TEST(XpuDeviceUuidsTest, RejectsAMalformedEntry) {
  EXPECT_FALSE(KN::parseXpuDeviceUuids("0101"));
  EXPECT_FALSE(KN::parseXpuDeviceUuids("0g010101010101010101010101010101"));
  EXPECT_FALSE(
      KN::parseXpuDeviceUuids("01010101010101010101010101010101,,"
                              "02020202020202020202020202020202"));
}

TEST(XpuDeviceOrderTest, PutsTheTorchDevicesFirstInTheirOrder) {
  const std::vector<std::optional<KN::XpuDeviceUuid>> gpus{
      uuid(1), uuid(2), uuid(3)};
  const std::vector<KN::XpuDeviceUuid> torchDevices{uuid(3), uuid(2)};
  EXPECT_EQ(
      KN::orderXpuDevices(gpus, torchDevices), (std::vector<size_t>{2, 1, 0}));
}

TEST(XpuDeviceOrderTest, KeepsTheGpuOrderWithoutTorchDevices) {
  const std::vector<std::optional<KN::XpuDeviceUuid>> gpus{
      uuid(1), std::nullopt, uuid(3)};
  EXPECT_EQ(KN::orderXpuDevices(gpus, {}), (std::vector<size_t>{0, 1, 2}));
}

TEST(XpuDeviceOrderTest, KeepsTheGpuOrderIfATorchDeviceMatchesNoGpu) {
  const std::vector<std::optional<KN::XpuDeviceUuid>> gpus{
      uuid(1), std::nullopt, uuid(2)};
  // c10 gives a device without a UUID an all-zero one.
  const std::vector<KN::XpuDeviceUuid> torchDevices{uuid(2), uuid(0)};
  EXPECT_EQ(
      KN::orderXpuDevices(gpus, torchDevices), (std::vector<size_t>{0, 1, 2}));
}

TEST(XpuDeviceOrderTest, KeepsTheGpuOrderIfATorchDeviceRepeats) {
  const std::vector<std::optional<KN::XpuDeviceUuid>> gpus{uuid(1), uuid(2)};
  const std::vector<KN::XpuDeviceUuid> torchDevices{uuid(2), uuid(2)};
  EXPECT_EQ(
      KN::orderXpuDevices(gpus, torchDevices), (std::vector<size_t>{0, 1}));
}

TEST(XpuptiDevicesTest, ListsEveryGpuInTheTorchOrder) {
  const auto gpus = levelZeroGpus();
  if (gpus.empty()) {
    GTEST_SKIP() << "no Level Zero GPU";
  }
  std::vector<KN::XpuDeviceUuid> torchDevices;
  for (const auto& gpu : gpus | std::views::reverse) {
    if (const auto id = KN::xpuDeviceUuid(gpu)) {
      torchDevices.push_back(*id);
    }
  }
  if (torchDevices.size() != gpus.size()) {
    GTEST_SKIP() << "a GPU has no UUID";
  }
  const auto devices = KN::enumerateXpuDevices(torchDevices);
  EXPECT_TRUE(std::ranges::equal(devices, gpus | std::views::reverse));
  EXPECT_TRUE(std::ranges::equal(KN::enumerateXpuDevices({}), gpus));
}
