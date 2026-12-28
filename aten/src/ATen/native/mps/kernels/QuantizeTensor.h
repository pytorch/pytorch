#pragma once
#include <c10/metal/common.h>

C10_METAL_CONSTEXPR uint32_t quantize_nvfp4_block_size = 16;

struct QuantizeNVFP4Params {
  // Number of 16-element blocks per (M, K) matrix plane: M * (K / 16).
  uint32_t blocks_per_plane;
  // Non-zero when a single scalar outer scale is broadcast across all planes.
  uint32_t broadcast_outer_scale;
};

static_assert(
    sizeof(QuantizeNVFP4Params) == 8,
    "QuantizeNVFP4Params layout must match Metal");
