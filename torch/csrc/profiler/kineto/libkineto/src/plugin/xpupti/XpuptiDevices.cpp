/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "XpuptiSyclDevices.h"

#include "Logger.h"

#include <algorithm>
#include <charconv>
#include <iterator>

namespace KINETO_NAMESPACE {

std::optional<std::vector<XpuDeviceUuid>> parseXpuDeviceUuids(
    std::string_view text) {
  std::vector<XpuDeviceUuid> uuids;
  while (!text.empty()) {
    const auto comma = text.find(',');
    const auto entry = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view{}
                                           : text.substr(comma + 1);
    if (entry.size() != 2 * XpuDeviceUuid{}.size()) {
      return std::nullopt;
    }
    XpuDeviceUuid& uuid = uuids.emplace_back();
    for (size_t i = 0; i < uuid.size(); ++i) {
      const char* first = entry.data() + 2 * i;
      const auto [end, error] =
          std::from_chars(first, first + 2, uuid[i], /*base=*/16);
      if (error != std::errc{} || end != first + 2) {
        return std::nullopt;
      }
    }
  }
  return uuids;
}

std::vector<size_t> orderXpuDevices(
    std::span<const std::optional<XpuDeviceUuid>> gpus,
    std::span<const XpuDeviceUuid> torchDevices) {
  std::vector<size_t> positions;
  positions.reserve(gpus.size());
  for (const auto& uuid : torchDevices) {
    const auto it = std::ranges::find(gpus, std::optional{uuid});
    const auto position = static_cast<size_t>(it - gpus.begin());
    if (it == gpus.end() ||
        std::ranges::find(positions, position) != positions.end()) {
      LOG(WARNING) << "XPUPTI_TORCH_DEVICE_UUIDS does not match the XPU "
                      "devices one to one, so trace devices keep the Level "
                      "Zero order";
      positions.clear();
      break;
    }
    positions.push_back(position);
  }
  for (size_t i = 0; i < gpus.size(); ++i) {
    if (std::ranges::find(positions, i) == positions.end()) {
      positions.push_back(i);
    }
  }
  return positions;
}

std::optional<XpuDeviceUuid> xpuDeviceUuid(const sycl::device& device) {
  if (!device.has(sycl::aspect::ext_intel_device_info_uuid)) {
    return std::nullopt;
  }
  const auto uuid = device.get_info<sycl::ext::intel::info::device::uuid>();
  XpuDeviceUuid result;
  std::ranges::copy(uuid, result.begin());
  return result;
}

std::vector<sycl::device> enumerateXpuDevices(
    std::span<const XpuDeviceUuid> torchDevices) {
  std::vector<sycl::device> gpus;
  for (const auto& platform : sycl::platform::get_platforms()) {
    if (platform.get_backend() == sycl::backend::ext_oneapi_level_zero) {
      std::ranges::copy_if(
          platform.get_devices(),
          std::back_inserter(gpus),
          &sycl::device::is_gpu);
    }
  }
  std::vector<std::optional<XpuDeviceUuid>> uuids;
  uuids.reserve(gpus.size());
  std::ranges::transform(gpus, std::back_inserter(uuids), xpuDeviceUuid);
  std::vector<sycl::device> devices;
  devices.reserve(gpus.size());
  for (const size_t position : orderXpuDevices(uuids, torchDevices)) {
    devices.push_back(gpus[position]);
  }
  return devices;
}

} // namespace KINETO_NAMESPACE
