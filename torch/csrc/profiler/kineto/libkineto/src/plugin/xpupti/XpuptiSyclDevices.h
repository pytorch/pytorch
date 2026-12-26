/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include "XpuptiDevices.h"

#include <optional>
#include <span>
#include <vector>

#include <sycl/sycl.hpp>

namespace KINETO_NAMESPACE {

[[nodiscard]] std::optional<XpuDeviceUuid> xpuDeviceUuid(
    const sycl::device& device);

// Every Level Zero GPU in trace order, so that a device's index is its
// torch.xpu index wherever PyTorch listed it.
[[nodiscard]] std::vector<sycl::device> enumerateXpuDevices(
    std::span<const XpuDeviceUuid> torchDevices);

} // namespace KINETO_NAMESPACE
