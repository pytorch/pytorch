#pragma once

#include <c10/core/Allocator.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/cuda/CUDAStream.h>

namespace c10::cuda::CUDACachingAllocator {

// A pre-launch free on another stream records its lifetime event too early.
C10_CUDA_API bool isAllocationOnStream(const DataPtr& ptr, CUDAStream stream);

} // namespace c10::cuda::CUDACachingAllocator
