#pragma once
#ifdef USE_CUDA
#include <ATen/DeviceIPC.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Logging.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/Export.h>

namespace torch {

[[deprecated("Use at::detail::IPCCollect() instead.")]]
inline bool CudaIPCCollect() {
  return at::detail::IPCCollect();
}

} // namespace torch

#endif // USE_CUDA
