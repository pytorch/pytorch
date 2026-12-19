/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

namespace KINETO_NAMESPACE {

// A Level Zero GPU, as far as the order of XPU devices depends on it.
struct XpuGpuInfo {
  size_t platform; // Position among the Level Zero platforms.
  bool integrated;
};

struct XpuDeviceOrder {
  // Positions in the list of GPUs: the torch.xpu devices first and in its
  // order, then the other GPUs in the order of the list.
  std::vector<size_t> positions;
  size_t torchDeviceCount;
};

// Orders the Level Zero GPUs, listed platform by platform, by the rule of
// c10/xpu/XPUFunctions.cpp: torch.xpu takes the dGPUs of the first platform
// that has one, otherwise the iGPUs of the first platform that has one.
[[nodiscard]] XpuDeviceOrder orderXpuDevices(std::span<const XpuGpuInfo> gpus);

// The XPU devices in the order of torch.xpu device indices.
[[nodiscard]] std::vector<sycl::device> enumerateTorchXpuDevices();

// Every Level Zero GPU, those of torch.xpu first and in its order, so that a
// device's index is its torch.xpu index wherever it has one.
[[nodiscard]] std::vector<sycl::device> enumerateXpuDevicesTorchFirst();

} // namespace KINETO_NAMESPACE
