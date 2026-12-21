#pragma once
#include <c10/metal/common.h>

// Shared by the multi-tensor-apply host code and the Amp/FusedOptimizerOps
// kernels: argument buffer slots are laid out as depth * kmaxTensors + index.
C10_METAL_CONSTEXPR uint32_t kMultiTensorChunkSize = 65536;
C10_METAL_CONSTEXPR uint32_t kmaxThreadGroups = 32;
C10_METAL_CONSTEXPR uint32_t kmaxTensors = 32;

struct MetadataArguments {
  uint64_t numels[kmaxTensors];
  uint64_t threadgroup_to_tensor[kmaxThreadGroups];
  uint64_t threadgroup_to_chunk[kmaxThreadGroups];
};
static_assert(
    sizeof(MetadataArguments) <= 4096,
    "MetadataArguments is passed via setBytes, which is limited to 4 KB");
