#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/Exceptions.h>
#include <cstdint>

namespace at::cuda {

namespace {

#if !(defined(USE_ROCM)) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
__global__ void set_conditional_handle_kernel(
    cudaGraphConditionalHandle handle,
    const bool* value) {
  cudaGraphSetConditional(handle, *value);
}
#endif

#if !defined(USE_ROCM)

// Byte-granular fill kernel used by rewrite_small_memsets.
__global__ __launch_bounds__(128, 8) void graph_fill_kernel(
    uint8_t* __restrict__ dst,
    uint8_t value,
    uint64_t nbytes) {
  const uint32_t v32 = static_cast<uint32_t>(value) * 0x01010101u;
  const uint4 v16 = make_uint4(v32, v32, v32, v32);
  const uint32_t prefix = static_cast<uint32_t>(
      (16u - (reinterpret_cast<uintptr_t>(dst) & 15u)) & 15u);
  if (blockIdx.x == 0 && threadIdx.x < prefix && threadIdx.x < nbytes) {
    dst[threadIdx.x] = value;
  }
  if (nbytes <= prefix) {
    return;
  }
  uint8_t* const d = dst + prefix;
  const uint64_t body = nbytes - prefix;
  const uint64_t nvec = body >> 4;
  const uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = idx; i < nvec; i += stride) {
    reinterpret_cast<uint4*>(d)[i] = v16;
  }
  if (blockIdx.x == 0) {
    const uint64_t rem = nvec << 4;
    if (rem + threadIdx.x < body) {
      d[rem + threadIdx.x] = value;
    }
  }
}

#endif // !defined(USE_ROCM)

} // namespace

void CUDAGraph::set_conditional_handle(
    cudaGraphConditionalHandle handle,
    const Tensor& scalar_cuda_pred_tensor) {
#if !(defined(USE_ROCM)) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  set_conditional_handle_kernel<<<1, 1, 0, getCurrentCUDAStream()>>>(
      handle, scalar_cuda_pred_tensor.const_data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  AT_ERROR("not allowed");
  return;
#endif
}

uintptr_t get_graph_fill_kernel(c10::DeviceIndex device) {
#if !defined(USE_ROCM)
  CUDAGuard device_guard(device);
  cudaFunction_t fn = nullptr;
  C10_CUDA_CHECK(cudaGetFuncBySymbol(
      &fn, reinterpret_cast<const void*>(&graph_fill_kernel)));
  return reinterpret_cast<uintptr_t>(fn);
#else
  TORCH_CHECK(false, "get_graph_fill_kernel is only supported on Nvidia CUDA");
#endif
}

} // namespace at::cuda
