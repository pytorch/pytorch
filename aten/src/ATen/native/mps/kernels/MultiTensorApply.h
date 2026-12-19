#pragma once
#include <c10/metal/common.h>

// Shared by the multi-tensor-apply host code and the Amp/FusedOptimizerOps
// kernels: argument buffer slots are laid out as depth * kmaxTensors + index.
C10_METAL_CONSTEXPR uint32_t kChunkSize = 65536;
C10_METAL_CONSTEXPR uint32_t kmaxThreadGroups = 32;
C10_METAL_CONSTEXPR uint32_t kmaxTensors = 32;

// Passed in a constant buffer, so it must stay under 4 KB
struct MetadataArguments {
  uint64_t numels[kmaxTensors];
  uint64_t threadgroup_to_tensor[kmaxThreadGroups];
  uint64_t threadgroup_to_chunk[kmaxThreadGroups];
};
