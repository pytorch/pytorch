/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <vector>

#include <sycl/sycl.hpp>

#include "src/plugin/xpupti/XpuptiDevices.h"

namespace KN = KINETO_NAMESPACE;

namespace {

constexpr KN::XpuGpuInfo dGpu(size_t platform) {
  return {platform, /*integrated=*/false};
}

constexpr KN::XpuGpuInfo iGpu(size_t platform) {
  return {platform, /*integrated=*/true};
}

size_t countLevelZeroGpus() {
  size_t count = 0;
  for (const auto& platform : sycl::platform::get_platforms()) {
    if (platform.get_backend() == sycl::backend::ext_oneapi_level_zero) {
      count += std::ranges::count_if(
          platform.get_devices(),
          [](const sycl::device& device) { return device.is_gpu(); });
    }
  }
  return count;
}

} // namespace

TEST(XpuDeviceOrderTest, TakesTheDGpusAndPutsAnIGpuNextToThemLast) {
  const std::vector<KN::XpuGpuInfo> gpus{iGpu(0), dGpu(0), dGpu(0)};
  const auto order = KN::orderXpuDevices(gpus);
  EXPECT_EQ(order.positions, (std::vector<size_t>{1, 2, 0}));
  EXPECT_EQ(order.torchDeviceCount, 2);
}

TEST(XpuDeviceOrderTest, SkipsAnEarlierPlatformWithIGpusOnly) {
  // Windows lists the iGPU and the dGPU on separate platforms.
  const std::vector<KN::XpuGpuInfo> gpus{iGpu(0), dGpu(1)};
  const auto order = KN::orderXpuDevices(gpus);
  EXPECT_EQ(order.positions, (std::vector<size_t>{1, 0}));
  EXPECT_EQ(order.torchDeviceCount, 1);
}

TEST(XpuDeviceOrderTest, TakesTheDGpusOfTheFirstPlatformOnly) {
  const std::vector<KN::XpuGpuInfo> gpus{dGpu(0), dGpu(1), dGpu(0)};
  const auto order = KN::orderXpuDevices(gpus);
  EXPECT_EQ(order.positions, (std::vector<size_t>{0, 2, 1}));
  EXPECT_EQ(order.torchDeviceCount, 2);
}

TEST(XpuDeviceOrderTest, TakesIGpusWhereThereIsNoDGpu) {
  const std::vector<KN::XpuGpuInfo> gpus{iGpu(0), iGpu(1)};
  const auto order = KN::orderXpuDevices(gpus);
  EXPECT_EQ(order.positions, (std::vector<size_t>{0, 1}));
  EXPECT_EQ(order.torchDeviceCount, 1);
}

TEST(XpuDeviceOrderTest, HasNoDeviceWithoutAGpu) {
  const auto order = KN::orderXpuDevices({});
  EXPECT_TRUE(order.positions.empty());
  EXPECT_EQ(order.torchDeviceCount, 0);
}

TEST(XpuptiDevicesTest, TorchDevicesAreGpusOfOneKindOnOnePlatform) {
  const auto devices = KN::enumerateTorchXpuDevices();
  if (devices.empty()) {
    GTEST_SKIP() << "no Level Zero GPU";
  }
  const auto platform = devices.front().get_platform();
  const bool integrated =
      devices.front().has(sycl::aspect::ext_oneapi_is_integrated_gpu);
  for (const auto& device : devices) {
    EXPECT_TRUE(device.is_gpu());
    EXPECT_EQ(device.get_platform(), platform);
    EXPECT_EQ(
        device.has(sycl::aspect::ext_oneapi_is_integrated_gpu), integrated);
  }
}

TEST(XpuptiDevicesTest, OtherGpusComeAfterTheTorchDevices) {
  const auto torchDevices = KN::enumerateTorchXpuDevices();
  const auto devices = KN::enumerateXpuDevicesTorchFirst();
  ASSERT_GE(devices.size(), torchDevices.size());
  EXPECT_TRUE(
      std::equal(torchDevices.begin(), torchDevices.end(), devices.begin()));
  EXPECT_EQ(devices.size(), countLevelZeroGpus());
}
