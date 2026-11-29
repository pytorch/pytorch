#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/native/cuda/ScaledGroupMM.h>

#if !defined(USE_ROCM)

#if defined(AT_CUDA_BUILD_SM121A)
#include <ATen/ceil_div.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cute/arch/mma_sm120.hpp>
#include <cstdint>
#include <limits>

namespace {

constexpr int kWarpRows = 16;
constexpr int kWarpCols = 8;
constexpr int kWarps = 4;

#if defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ uint32_t load_scale_vec(const uint8_t* scales, bool full_k) {
  // Scale tensor storage offsets need not be 4-byte aligned.
  return uint32_t(scales[0]) | (uint32_t(scales[1]) << 8) |
      (full_k ? (uint32_t(scales[2]) << 16) | (uint32_t(scales[3]) << 24) : 0);
}
#endif

template <bool Nvfp4, typename Output>
__global__ void block_scaled_grouped_mm_kernel(
    const uint32_t* a,
    const uint32_t* b,
    const uint8_t* scale_a,
    const uint8_t* scale_b,
    const int32_t* offs,
    int64_t rows,
    int64_t cols,
    int64_t packed_k,
    int64_t stride_a,
    int64_t stride_b,
    int64_t stride_b_group,
    int64_t stride_out,
    Output* out) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL)
  using namespace cute::SM120::BLOCKSCALED;
  using Mma = std::conditional_t<
      Nvfp4,
      SM120_16x8x64_TN_VS<cute::float_e2m1_t, cute::float_e2m1_t, float, cute::float_ue4m3_t, 16>,
      SM120_16x8x32_TN_VS<cute::float_e4m3_t, cute::float_e4m3_t, float, cute::float_ue8m0_t, 32>>;
  const int64_t scale_k = packed_k / (Nvfp4 ? 8 : 32);
  const int group = blockIdx.y;
  const int64_t start = group == 0 ? 0 : offs[group - 1];
  const int64_t end = offs[group];
  CUDA_KERNEL_ASSERT(start >= 0 && start <= end && end <= rows);
  CUDA_KERNEL_ASSERT(group + 1 != gridDim.y || end == rows);

  const int lane = threadIdx.x % C10_WARP_SIZE;
  const int lane_group = lane / 4;
  const int lane_in_group = lane % 4;
  const int64_t first_col =
      (int64_t(blockIdx.x) * kWarps + threadIdx.x / C10_WARP_SIZE) * kWarpCols;
  if (first_col >= cols) {
    return;
  }
  const int64_t col = first_col + lane_group;
  b += group * stride_b_group + col * stride_b;
  scale_b += (group * cols + col) * scale_k;

  // The k32 FP8 and k64 packed FP4 atoms share a 32-byte K fragment.
  // A supplies two rows per lane; scale threads use lane bit 0 to pick one.
  for (int64_t tile = start + int64_t(blockIdx.z) * kWarpRows; tile < end;
       tile += int64_t(gridDim.z) * kWarpRows) {
    const int64_t row0 = tile + lane_group;
    const int64_t row1 = row0 + 8;
    const int64_t scale_row = row0 + (lane_in_group % 2) * 8;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int64_t k = 0; k < (packed_k + 31) / 32; ++k) {
      const int64_t fragment = 8 * k + lane_in_group;
      // The final NVFP4 atom may have only 32 logical K values.
      const bool full_k = !Nvfp4 || (k * 32 + 16 < packed_k);
      const uint32_t a0 = row0 < end ? a[row0 * stride_a + fragment] : 0;
      const uint32_t a1 = row1 < end ? a[row1 * stride_a + fragment] : 0;
      const uint32_t a2 = row0 < end && full_k ? a[row0 * stride_a + fragment + 4] : 0;
      const uint32_t a3 = row1 < end && full_k ? a[row1 * stride_a + fragment + 4] : 0;
      const uint32_t b0 = b[fragment];
      const uint32_t b1 = full_k ? b[fragment + 4] : 0;
      if constexpr (Nvfp4) {
        const uint32_t sa = scale_row < end ? load_scale_vec(scale_a + scale_row * scale_k + 4 * k, full_k) : 0;
        const uint32_t sb = load_scale_vec(scale_b + 4 * k, full_k);
        Mma::fma(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1,
                 acc0, acc1, acc2, acc3, sa, sb);
      } else {
        constexpr uint8_t e8m0_one = 127;
        const uint8_t sa = scale_row < end ? scale_a[scale_row * scale_k + k] : e8m0_one;
        const uint8_t sb = scale_b[k];
        Mma::fma(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1,
                 acc0, acc1, acc2, acc3, sa, sb);
      }
    }
    const int64_t dst_col = first_col + 2 * lane_in_group;
    if (row0 < end) {
      out[row0 * stride_out + dst_col] = static_cast<Output>(acc0);
      out[row0 * stride_out + dst_col + 1] = static_cast<Output>(acc1);
    }
    if (row1 < end) {
      out[row1 * stride_out + dst_col] = static_cast<Output>(acc2);
      out[row1 * stride_out + dst_col + 1] = static_cast<Output>(acc3);
    }
  }
#else
  CUDA_KERNEL_ASSERT(false && "This kernel requires sm_121a");
#endif
}

template <bool Nvfp4, typename Output>
void launch_grouped_mm(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b,
    const at::Tensor& offs,
    const at::Tensor& out) {
  const auto rows = a.size(0);
  const auto cols = b.size(2);
  const auto groups = b.size(0);
  const dim3 grid(
      at::ceil_div(cols, int64_t(kWarpCols * kWarps)),
      groups,
      std::min<int64_t>(65535, at::ceil_div(rows, int64_t(kWarpRows) * groups)));
  block_scaled_grouped_mm_kernel<Nvfp4, Output><<<
      grid, kWarps * C10_WARP_SIZE, 0, c10::cuda::getCurrentCUDAStream()>>>(
      static_cast<const uint32_t*>(a.const_data_ptr()),
      static_cast<const uint32_t*>(b.const_data_ptr()),
      static_cast<const uint8_t*>(scale_a.const_data_ptr()),
      static_cast<const uint8_t*>(scale_b.const_data_ptr()),
      offs.const_data_ptr<int32_t>(), rows, cols, a.size(1),
      a.stride(0) / 4, b.stride(2) / 4, b.stride(0) / 4, out.stride(0),
      out.mutable_data_ptr<Output>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace
#endif

namespace at::cuda::detail {

void sm121_block_scaled_grouped_mm(
    const at::Tensor& mat_a,
    const at::Tensor& mat_b,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b,
    const at::Tensor& offs,
    int block_size,
    const at::Tensor& out) {
#if defined(AT_CUDA_BUILD_SM121A)
  const bool nvfp4 = block_size == 16;
  const auto scale_dtype = nvfp4 ? at::kFloat8_e4m3fn : at::kFloat8_e8m0fnu;
  const auto rows = mat_a.size(0);
  const auto packed_k = mat_a.size(1);
  const auto groups = mat_b.size(0);
  const auto cols = mat_b.size(2);
  TORCH_CHECK_VALUE(packed_k > 0 && packed_k % (nvfp4 ? 16 : 32) == 0,
      "SM121 grouped GEMM requires a positive K divisible by 32");
  TORCH_CHECK_VALUE(rows <= std::numeric_limits<int32_t>::max() &&
      groups <= 65535 && (rows == 0 || groups > 0) &&
      at::ceil_div(cols, int64_t(kWarpCols * kWarps)) <= std::numeric_limits<int32_t>::max(),
      "SM121 grouped GEMM dimensions exceed the offset or launch grid limits");
  const auto scale_k = packed_k / block_size * (nvfp4 ? 2 : 1);
  TORCH_CHECK_VALUE(scale_a.scalar_type() == scale_dtype && scale_b.scalar_type() == scale_dtype,
      "SM121 grouped GEMM requires scales of dtype ", scale_dtype);
  TORCH_CHECK_VALUE(scale_a.is_contiguous() && scale_a.sizes() == IntArrayRef({rows, scale_k}),
      "SM121 grouped GEMM requires contiguous scale_a of shape (", rows, ", ", scale_k, ")");
  TORCH_CHECK_VALUE(scale_b.is_contiguous() && scale_b.sizes() == IntArrayRef({groups, cols, scale_k}),
      "SM121 grouped GEMM requires contiguous scale_b of shape (", groups, ", ", cols, ", ", scale_k, ")");
  if (out.numel() == 0) {
    return;
  }
  TORCH_CHECK_VALUE(
      reinterpret_cast<uintptr_t>(offs.const_data_ptr()) % alignof(int32_t) == 0,
      "SM121 grouped GEMM requires offsets aligned to ", alignof(int32_t), " bytes");
  if (nvfp4) {
    if (out.scalar_type() == at::kFloat) {
      launch_grouped_mm<true, float>(mat_a, mat_b, scale_a, scale_b, offs, out);
    } else {
      launch_grouped_mm<true, at::BFloat16>(mat_a, mat_b, scale_a, scale_b, offs, out);
    }
  } else if (out.scalar_type() == at::kFloat) {
    launch_grouped_mm<false, float>(mat_a, mat_b, scale_a, scale_b, offs, out);
  } else {
    launch_grouped_mm<false, at::BFloat16>(mat_a, mat_b, scale_a, scale_b, offs, out);
  }
#else
  TORCH_CHECK_NOT_IMPLEMENTED(false,
      "SM121 block-scaled grouped GEMM requires building PyTorch with TORCH_CUDA_ARCH_LIST=12.1a");
#endif
}

} // namespace at::cuda::detail
#endif // !defined(USE_ROCM)
