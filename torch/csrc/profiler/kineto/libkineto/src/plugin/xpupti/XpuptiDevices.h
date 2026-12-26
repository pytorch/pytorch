/*
 * Copyright (C) Intel Corporation
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace KINETO_NAMESPACE {

using XpuDeviceUuid = std::array<std::uint8_t, 16>;

// Parses XPUPTI_TORCH_DEVICE_UUIDS, which PyTorch sets to the UUIDs of the
// torch.xpu devices in index order: 32 hex digits each, comma-separated.
// Returns nullopt if an entry is malformed.
[[nodiscard]] std::optional<std::vector<XpuDeviceUuid>> parseXpuDeviceUuids(
    std::string_view text);

// Positions in `gpus` in trace order: the GPUs of `torchDevices` first and in
// its order, then the others in the order of `gpus`. If a torch device matches
// no GPU or repeats, all keep the order of `gpus`, since the torch indices
// could not be kept.
[[nodiscard]] std::vector<size_t> orderXpuDevices(
    std::span<const std::optional<XpuDeviceUuid>> gpus,
    std::span<const XpuDeviceUuid> torchDevices);

} // namespace KINETO_NAMESPACE
