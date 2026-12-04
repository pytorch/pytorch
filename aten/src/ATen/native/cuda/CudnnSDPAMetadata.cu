#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cudnn/MHA.h>
#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#endif
#include <c10/cuda/CUDAException.h>

namespace at::native {
namespace {

__global__ void fill_cudnn_sdpa_metadata(
    int32_t* data,
    int64_t extent,
    int64_t batch,
    int64_t sq,
    int64_t sk,
    int64_t q_stride,
    int64_t k_stride,
    int64_t v_stride,
    int64_t o_stride,
    int64_t stats_stride) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < batch) {
    data[i] = static_cast<int32_t>(sq);
    data[extent + i] = static_cast<int32_t>(sk);
  }
  if (i <= batch) {
    data[2 * extent + i] = static_cast<int32_t>(i * q_stride);
    data[3 * extent + i] = static_cast<int32_t>(i * k_stride);
    data[4 * extent + i] = static_cast<int32_t>(i * v_stride);
    data[5 * extent + i] = static_cast<int32_t>(i * o_stride);
    data[6 * extent + i] = static_cast<int32_t>(i * stats_stride);
  }
}

} // namespace

Tensor make_cudnn_sdpa_metadata(
    const Tensor& query,
    int64_t batch,
    int64_t sq,
    int64_t sk,
    const std::array<int64_t, 5>& batch_strides) {
  const auto extent = cudnn_sdpa_metadata_stride(batch);
  auto metadata = at::empty({7 * extent}, query.options().dtype(kInt));
  constexpr int threads = 256;
  fill_cudnn_sdpa_metadata<<<(batch + 1 + threads - 1) / threads, threads, 0,
                             at::cuda::getCurrentCUDAStream()>>>(
      metadata.data_ptr<int32_t>(), extent, batch, sq, sk,
      batch_strides[0], batch_strides[1], batch_strides[2], batch_strides[3], batch_strides[4]);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return metadata;
}

} // namespace at::native
