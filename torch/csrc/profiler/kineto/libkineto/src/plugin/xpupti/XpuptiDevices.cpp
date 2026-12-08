/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiDevices.h"

#include <algorithm>

namespace KINETO_NAMESPACE {
namespace {

struct LevelZeroGpus {
  std::vector<sycl::device> devices;
  std::vector<XpuGpuInfo> infos;
};

LevelZeroGpus listLevelZeroGpus() {
  LevelZeroGpus gpus;
  size_t platformPosition = 0;
  for (const auto& platform : sycl::platform::get_platforms()) {
    if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) {
      continue;
    }
    for (const auto& device : platform.get_devices()) {
      if (device.is_gpu()) {
        gpus.devices.push_back(device);
        gpus.infos.push_back(
            {platformPosition,
             device.has(sycl::aspect::ext_oneapi_is_integrated_gpu)});
      }
    }
    ++platformPosition;
  }
  return gpus;
}

std::vector<sycl::device> enumerateXpuDevices(bool torchOnly) {
  const auto gpus = listLevelZeroGpus();
  const auto order = orderXpuDevices(gpus.infos);
  const size_t count =
      torchOnly ? order.torchDeviceCount : order.positions.size();
  std::vector<sycl::device> devices;
  devices.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    devices.push_back(gpus.devices[order.positions[i]]);
  }
  return devices;
}

} // namespace

XpuDeviceOrder orderXpuDevices(std::span<const XpuGpuInfo> gpus) {
  XpuDeviceOrder order{{}, 0};
  for (const bool integrated : {false, true}) {
    const auto first =
        std::ranges::find(gpus, integrated, &XpuGpuInfo::integrated);
    if (first == gpus.end()) {
      continue;
    }
    for (size_t i = 0; i < gpus.size(); ++i) {
      if (gpus[i].platform == first->platform &&
          gpus[i].integrated == integrated) {
        order.positions.push_back(i);
      }
    }
    break;
  }
  order.torchDeviceCount = order.positions.size();
  for (size_t i = 0; i < gpus.size(); ++i) {
    if (std::ranges::find(order.positions, i) == order.positions.end()) {
      order.positions.push_back(i);
    }
  }
  return order;
}

std::vector<sycl::device> enumerateTorchXpuDevices() {
  return enumerateXpuDevices(/*torchOnly=*/true);
}

std::vector<sycl::device> enumerateXpuDevicesTorchFirst() {
  return enumerateXpuDevices(/*torchOnly=*/false);
}

} // namespace KINETO_NAMESPACE
