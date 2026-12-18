#pragma once

#include <c10/core/Allocator.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/FunctionRef.h>

namespace torch::cuda::graph_runtime {
class HostTraceVariant;
}

namespace c10::cuda::CUDACachingAllocator {

class GraphReplayAccess {
  friend class torch::cuda::graph_runtime::HostTraceVariant;

  // Run the allocation schedule and enqueue the graph under the native
  // allocator's recursive lock. Other threads must not reuse or release
  // scheduled frees before the launch. The callback runs synchronously.
  static C10_CUDA_API void withDeviceAllocatorLock(
      c10::DeviceIndex device,
      c10::function_ref<void()> callback);
};

// A pre-launch free on another stream records its lifetime event too early.
C10_CUDA_API bool isAllocationOnStream(const DataPtr& ptr, CUDAStream stream);

} // namespace c10::cuda::CUDACachingAllocator
