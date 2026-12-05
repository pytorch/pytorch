#pragma once

#include <torch/headeronly/macros/Macros.h>

#include <cstdint>

HIDDEN_NAMESPACE_BEGIN(torch, stable, accelerator)

// This is bigger than DeviceIndex in c10/core/Device.h but it is the type we
// can converge on in this world as DeviceIndex in libtorch is not stable.
/**
 * @brief Device index type for stable ABI.
 *
 * Minimum compatible version: PyTorch 2.9.
 */
using DeviceIndex = int32_t;

HIDDEN_NAMESPACE_END(torch, stable, accelerator)
