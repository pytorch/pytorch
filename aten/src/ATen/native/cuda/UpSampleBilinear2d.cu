// Adapted from interp.cpp from Caffe util by Pauline Luc
// Originally developed by George Papandreou
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <cstdint>
#include <ATen/core/Tensor.h>
#include <ATen/AccumulateType.h>
#include <ATen/ceil_div.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorUtils.h>
#include <ATen/Utils.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/UpSample.cuh>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/cuda/detail/KernelUtils.h>
#include <ATen/native/cuda/LaunchUtils.h>
#ifdef USE_ROCM
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/util/irange.h>
#include <vector>
#endif

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_upsample_bicubic2d_aa_backward_native.h>
#include <ATen/ops/_upsample_bicubic2d_aa_native.h>
#include <ATen/ops/_upsample_bilinear2d_aa_backward_native.h>
#include <ATen/ops/_upsample_bilinear2d_aa_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/upsample_bilinear2d_backward_native.h>
#include <ATen/ops/upsample_bilinear2d_native.h>
#include <ATen/ops/zeros.h>
#endif

namespace at::native {
namespace {

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_out_frame(
    const int n,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor<const scalar_t, 4> idata,
    PackedTensorAccessor<scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int height1 = idata.size(2);
  const int width1 = idata.size(3);
  const int width2 = odata.size(3);

  if (index < n) {
    const int w2 = index % width2; // 0:width2-1
    const int h2 = index / width2; // 0:height2-1

    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
    //
    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
    //
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; ++c) {
        const accscalar_t val = h0lambda *
                (w0lambda * idata[n][c][h1][w1] +
                 w1lambda * idata[n][c][h1][w1 + w1p]) +
            h1lambda *
                (w0lambda * idata[n][c][h1 + h1p][w1] +
                 w1lambda * idata[n][c][h1 + h1p][w1 + w1p]);
        odata[n][c][h2][w2] = static_cast<scalar_t>(val);
      }
    }
  }
}

#ifdef USE_ROCM
// Architectures with a perf sweep for the heuristics in this file.
enum class TunedArch : int8_t { kNone, kGfx950, kGfx942, kGfx1250 };

// isGPUArch builds a std::vector<std::string> and a std::string on every
// call, and the callers run on every forward and backward. Resolve the
// architecture once per device. gfx1250-strict is a peer target of gfx1250
// and shares its thresholds; isGPUArch does not match it through "gfx1250".
TunedArch tuned_arch() {
  static const std::vector<TunedArch> arch_by_device = [] {
    const auto& hooks = at::detail::getCUDAHooks();
    const auto num_devices = at::cuda::device_count();
    std::vector<TunedArch> v(num_devices, TunedArch::kNone);
    for (const auto device : c10::irange(num_devices)) {
      if (hooks.isGPUArch({"gfx950"}, device)) {
        v[device] = TunedArch::kGfx950;
      } else if (hooks.isGPUArch({"gfx942"}, device)) {
        v[device] = TunedArch::kGfx942;
      } else if (hooks.isGPUArch({"gfx1250", "gfx1250-strict"}, device)) {
        v[device] = TunedArch::kGfx1250;
      }
    }
    return v;
  }();
  return arch_by_device[c10::cuda::current_device()];
}

// upsample_bilinear2d_out_frame runs one thread per output pixel and loops
// over all N*C planes. Below this many output pixels per CU it leaves the
// device idle, and the one-thread-per-element kernels below are faster.
// Architectures without a perf sweep keep the plane kernel.
int64_t plane_kernel_min_pixels_per_sm() {
  switch (tuned_arch()) {
    case TunedArch::kGfx950:
      return 512;
    case TunedArch::kGfx942:
      return 256;
    case TunedArch::kGfx1250:
      return 768;
    case TunedArch::kNone:
      break;
  }
  return 0;
}

// One thread per output element, w2 fastest so neighbouring lanes store
// neighbouring addresses. Handles any input/output strides.
template <typename scalar_t, typename accscalar_t, typename index_t>
C10_LAUNCH_BOUNDS_1(256)
__global__ void upsample_bilinear2d_out_frame_per_element(
    const index_t numel,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata) {
  const int height1 = idata.size(2);
  const int width1 = idata.size(3);
  const index_t channels = odata.size(1);
  const index_t height2 = odata.size(2);
  const index_t width2 = odata.size(3);

  CUDA_KERNEL_LOOP_TYPE(index, numel, index_t) {
    const int w2 = index % width2;
    index_t index_temp = index / width2;
    const int h2 = index_temp % height2;
    index_temp /= height2;
    const int c = index_temp % channels;
    const int n = index_temp / channels;

    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

    const accscalar_t val = h0lambda *
            (w0lambda * idata[n][c][h1][w1] +
             w1lambda * idata[n][c][h1][w1 + w1p]) +
        h1lambda *
            (w0lambda * idata[n][c][h1 + h1p][w1] +
             w1lambda * idata[n][c][h1 + h1p][w1 + w1p]);
    odata[n][c][h2][w2] = static_cast<scalar_t>(val);
  }
}

// Four consecutive w2 of one output row per thread: the row weights are
// computed once and the outputs leave in one vector store. Requires a
// contiguous output with width % 4 == 0 aligned to the vector size.
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(256)
__global__ void upsample_bilinear2d_out_frame_vec4(
    const int32_t numel4,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    scalar_t* __restrict__ odata,
    const int32_t channels,
    const int32_t height2,
    const int32_t width2) {
  using vec_t = at::native::memory::aligned_vector<scalar_t, 4>;
  const int height1 = idata.size(2);
  const int width1 = idata.size(3);
  const int32_t width2_4 = width2 / 4;

  CUDA_KERNEL_LOOP_TYPE(index4, numel4, int32_t) {
    const int w2_base = (index4 % width2_4) * 4;
    int32_t index_temp = index4 / width2_4;
    const int h2 = index_temp % height2;
    index_temp /= height2;
    const int c = index_temp % channels;
    const int n = index_temp / channels;

    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    vec_t out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          rwidth, w2_base + k, align_corners, /*cubic=*/false);
      const int w1 = w1r;
      const int w1p = (w1 < width1 - 1) ? 1 : 0;
      const accscalar_t w1lambda = w1r - w1;
      const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
      const accscalar_t val = h0lambda *
              (w0lambda * idata[n][c][h1][w1] +
               w1lambda * idata[n][c][h1][w1 + w1p]) +
          h1lambda *
              (w0lambda * idata[n][c][h1 + h1p][w1] +
               w1lambda * idata[n][c][h1 + h1p][w1 + w1p]);
      out.val[k] = static_cast<scalar_t>(val);
    }
    *reinterpret_cast<vec_t*>(odata + static_cast<int64_t>(index4) * 4) = out;
  }
}

bool use_per_element_kernels(const Tensor& output) {
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const int64_t plane_numel = output.size(2) * output.size(3);
  return output.numel() > 0 &&
      plane_numel < static_cast<int64_t>(props->multiProcessorCount) *
          plane_kernel_min_pixels_per_sm();
}

template <typename scalar_t>
void upsample_bilinear2d_out_per_element_launch(
    const Tensor& output,
    const Tensor& input,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  using accscalar_t = at::acc_type<scalar_t, true>;
  const int channels = input.size(1);
  const int input_height = input.size(2);
  const int input_width = input.size(3);
  const int output_height = output.size(2);
  const int output_width = output.size(3);
  const int64_t numel = output.numel();
  const int64_t plane_numel =
      static_cast<int64_t>(output_height) * output_width;

  constexpr int64_t elem_threads = 256;
  const int64_t max_blocks =
      at::cuda::getCurrentDeviceProperties()->maxGridSize[0];
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto idata = input.packed_accessor64<const scalar_t, 4>();
  auto odata = output.packed_accessor64<scalar_t, 4>();

  const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
      input_height, output_height, align_corners, scales_h);
  const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
      input_width, output_width, align_corners, scales_w);

  const bool use_32bit_indexing =
      canUse32BitIndexMath(input) && canUse32BitIndexMath(output);
  // vec4 helps only when upsampling: when downsampling, the input read
  // dominates and the scalar kernel is faster.
  const bool use_vec4 = use_32bit_indexing && output.is_contiguous() &&
      output_width % 4 == 0 &&
      reinterpret_cast<uintptr_t>(output.const_data_ptr()) %
              (4 * sizeof(scalar_t)) == 0 &&
      static_cast<int64_t>(input_height) * input_width <= plane_numel;

  if (use_vec4) {
    const int64_t numel4 = numel / 4;
    const int64_t num_blocks =
        std::min(ceil_div(numel4, elem_threads), max_blocks);
    upsample_bilinear2d_out_frame_vec4<scalar_t, accscalar_t>
        <<<num_blocks, elem_threads, 0, stream>>>(
            static_cast<int32_t>(numel4), rheight, rwidth, align_corners,
            idata, output.mutable_data_ptr<scalar_t>(), channels,
            output_height, output_width);
  } else {
    const int64_t num_blocks =
        std::min(ceil_div(numel, elem_threads), max_blocks);
    if (use_32bit_indexing) {
      upsample_bilinear2d_out_frame_per_element<scalar_t, accscalar_t, int32_t>
          <<<num_blocks, elem_threads, 0, stream>>>(
              static_cast<int32_t>(numel), rheight, rwidth, align_corners,
              idata, odata);
    } else {
      upsample_bilinear2d_out_frame_per_element<scalar_t, accscalar_t, int64_t>
          <<<num_blocks, elem_threads, 0, stream>>>(
              numel, rheight, rwidth, align_corners, idata, odata);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

template <typename scalar_t, typename accscalar_t, typename index_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_nhwc_out_frame(
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    const int channels,
    const int height1,
    const int width1,
    const int height2,
    const int width2,
    const scalar_t* idata,
    scalar_t* odata,
    const index_t out_numel) {

  const index_t index = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (index < out_numel) {
    const index_t c = index % channels;
    const index_t w2 = (index / channels) % width2;
    const index_t h2 = (index / channels / width2) % height2;
    const index_t n = index / channels / width2 / height2;

    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

    const accscalar_t val = h0lambda * (
        w0lambda * idata[idx_cl<index_t>(n, h1, w1, c, height1, width1, channels)] +
        w1lambda * idata[idx_cl<index_t>(n, h1, w1 + w1p, c, height1, width1, channels)]
      ) + h1lambda * (
        w0lambda * idata[idx_cl<index_t>(n, h1 + h1p, w1, c, height1, width1, channels)] +
        w1lambda * idata[idx_cl<index_t>(n, h1 + h1p, w1 + w1p, c, height1, width1, channels)]
      );
    odata[idx_cl<index_t>(n, h2, w2, c, height2, width2, channels)] = static_cast<scalar_t>(val);
  }
}

// Helper function to compute output pixel range that can contribute to input pixel
template <typename accscalar_t>
__device__ __forceinline__ void compute_output_range(
    int input_pos,
    accscalar_t scale,
    int output_size,
    bool align_corners,
    int& min_output,
    int& max_output) {
  if (scale == static_cast<accscalar_t>(0)) {
    min_output = input_pos == 0 ? 0 : 1;
    max_output = input_pos == 0 ? output_size - 1 : 0;
    return;
  }

  accscalar_t lo, hi;
  if (align_corners) {
      lo = static_cast<accscalar_t>(input_pos - 1) / scale;
      hi = static_cast<accscalar_t>(input_pos + 1) / scale;
  } else {
      lo = (input_pos - static_cast<accscalar_t>(0.5)) / scale - static_cast<accscalar_t>(0.5);
      hi = (input_pos + static_cast<accscalar_t>(1.5)) / scale - static_cast<accscalar_t>(0.5);
  }
  const int min_output_bound = static_cast<int>(std::ceil(lo));
  const int max_output_bound = static_cast<int>(std::floor(hi));
  // The inverse bounds are rounded in accscalar_t, and so is the forward source
  // index that the callers use to filter by exact interpolation participation.
  // Include one extra output on each side. The rounding error grows with the
  // output coordinate (about a few eps * output_size outputs), so widen the
  // margin once an axis has 2^19 or more outputs. Below that the margin is 1.
  const int margin = 1 + (output_size >> 19);
  min_output = min_output_bound > margin ? min_output_bound - margin : 0;
  max_output = max_output_bound < output_size - 1 - margin ? max_output_bound + margin : output_size - 1;
}

template <typename accscalar_t>
__device__ __forceinline__ accscalar_t compute_linear_axis_weight(
    const int input_pos,
    const int input_base,
    const int input_step,
    const accscalar_t input_lambda) {
  accscalar_t weight = 0;
  if (input_pos == input_base) {
    weight += static_cast<accscalar_t>(1) - input_lambda;
  }
  if (input_pos == input_base + input_step) {
    weight += input_lambda;
  }
  return weight;
}

template <typename scalar_t, typename accscalar_t>
__device__ __forceinline__ void upsample_bilinear2d_backward_gather(
    const size_t index,
    const int height1,
    const int width1,
    const int height2,
    const int width2,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  size_t index_temp = index;
  const int w1 = index_temp % width1;
  index_temp /= width1;
  const int h1 = index_temp % height1;
  const size_t nc_idx = index_temp / height1;

  accscalar_t grad_sum = 0;
  const size_t output_plane = static_cast<size_t>(height2) * width2;

  int h2_min, h2_max, w2_min, w2_max;
  compute_output_range<accscalar_t>(h1, rheight, height2, align_corners, h2_min, h2_max);
  compute_output_range<accscalar_t>(w1, rwidth, width2, align_corners, w2_min, w2_max);

  for (int h2 = h2_min; h2 <= h2_max; h2++) {
    for (int w2 = w2_min; w2 <= w2_max; w2++) {
      const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
          rheight, h2, align_corners, /*cubic=*/false);
      const int h1_base = static_cast<int>(h1r);
      const int h1p = (h1_base < height1 - 1) ? 1 : 0;
      const accscalar_t h1lambda = h1r - h1_base;
      const bool h1_participates =
          h1 == h1_base || h1 == h1_base + h1p;

      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          rwidth, w2, align_corners, /*cubic=*/false);
      const int w1_base = static_cast<int>(w1r);
      const int w1p = (w1_base < width1 - 1) ? 1 : 0;
      const accscalar_t w1lambda = w1r - w1_base;
      const bool w1_participates =
          w1 == w1_base || w1 == w1_base + w1p;

      if (h1p == 0 || w1p == 0) {
        // Preserve each corner contribution at aliased boundaries; merging zero
        // weights changes IEEE-754 results for non-finite inputs.
        if (h1_participates && w1_participates) {
          const size_t output_idx =
              nc_idx * output_plane + static_cast<size_t>(h2) * width2 + w2;
          const accscalar_t output = static_cast<accscalar_t>(odata[output_idx]);
          const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
          const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
          if (h1 == h1_base && w1 == w1_base) {
            grad_sum += h0lambda * w0lambda * output;
          }
          if (h1 == h1_base && w1 == w1_base + w1p) {
            grad_sum += h0lambda * w1lambda * output;
          }
          if (h1 == h1_base + h1p && w1 == w1_base) {
            grad_sum += h1lambda * w0lambda * output;
          }
          if (h1 == h1_base + h1p && w1 == w1_base + w1p) {
            grad_sum += h1lambda * w1lambda * output;
          }
        }
      } else {
        const accscalar_t h1_weight = compute_linear_axis_weight(
            h1, h1_base, h1p, h1lambda);
        const accscalar_t w1_weight = compute_linear_axis_weight(
            w1, w1_base, w1p, w1lambda);
        const accscalar_t weight = h1_weight * w1_weight;
        if (h1_participates && w1_participates) {
          const size_t output_idx =
              nc_idx * output_plane + static_cast<size_t>(h2) * width2 + w2;
          grad_sum += weight * static_cast<accscalar_t>(odata[output_idx]);
        }
      }
    }
  }

  idata[index] = static_cast<scalar_t>(grad_sum);
}

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_backward_gather_out_frame(
    const size_t nc,
    const int height1,
    const int width1,
    const int height2,
    const int width2,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  const size_t i_numel = nc * width1 * height1;
  for (size_t index = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
       index < i_numel;
       index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    upsample_bilinear2d_backward_gather<scalar_t, accscalar_t>(
        index,
        height1,
        width1,
        height2,
        width2,
        rheight,
        rwidth,
        align_corners,
        idata,
        odata);
  }
}

template <typename scalar_t, typename accscalar_t, int vec_size>
__device__ __forceinline__ void upsample_bilinear2d_backward_gather_nhwc(
    const size_t index,
    const int channels,
    const int input_height,
    const int input_width,
    const int output_height,
    const int output_width,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  using vector_t = memory::aligned_vector<scalar_t, vec_size>;
  const int channel_vectors = channels / vec_size;
  size_t index_temp = index;
  const int c = (index_temp % channel_vectors) * vec_size;
  index_temp /= channel_vectors;
  const int iw = index_temp % input_width;
  index_temp /= input_width;
  const int ih = index_temp % input_height;
  const size_t n = index_temp / input_height;

  int h2_min, h2_max, w2_min, w2_max;
  compute_output_range<accscalar_t>(
      ih, rheight, output_height, align_corners, h2_min, h2_max);
  compute_output_range<accscalar_t>(
      iw, rwidth, output_width, align_corners, w2_min, w2_max);

  accscalar_t grad_sum[vec_size] = {};
  for (int h2 = h2_min; h2 <= h2_max; h2++) {
    for (int w2 = w2_min; w2 <= w2_max; w2++) {
      const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
          rheight, h2, align_corners, /*cubic=*/false);
      const int h1_base = static_cast<int>(h1r);
      const int h1p = (h1_base < input_height - 1) ? 1 : 0;
      const accscalar_t h1lambda = h1r - h1_base;
      const bool h1_participates =
          ih == h1_base || ih == h1_base + h1p;

      const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
          rwidth, w2, align_corners, /*cubic=*/false);
      const int w1_base = static_cast<int>(w1r);
      const int w1p = (w1_base < input_width - 1) ? 1 : 0;
      const accscalar_t w1lambda = w1r - w1_base;
      const bool w1_participates =
          iw == w1_base || iw == w1_base + w1p;

      if (h1p == 0 || w1p == 0) {
        // Preserve each corner contribution at aliased boundaries; merging zero
        // weights changes IEEE-754 results for non-finite inputs.
        if (h1_participates && w1_participates) {
          const size_t output_index =
              (((n * output_height + h2) * output_width + w2) * channels + c);
          const vector_t output =
              reinterpret_cast<const vector_t*>(odata)[output_index / vec_size];
          const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
          const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
#pragma unroll
          for (int lane = 0; lane < vec_size; ++lane) {
            const accscalar_t output_lane =
                static_cast<accscalar_t>(output.val[lane]);
            if (ih == h1_base && iw == w1_base) {
              grad_sum[lane] += h0lambda * w0lambda * output_lane;
            }
            if (ih == h1_base && iw == w1_base + w1p) {
              grad_sum[lane] += h0lambda * w1lambda * output_lane;
            }
            if (ih == h1_base + h1p && iw == w1_base) {
              grad_sum[lane] += h1lambda * w0lambda * output_lane;
            }
            if (ih == h1_base + h1p && iw == w1_base + w1p) {
              grad_sum[lane] += h1lambda * w1lambda * output_lane;
            }
          }
        }
      } else {
        const accscalar_t h1_weight = compute_linear_axis_weight(
            ih, h1_base, h1p, h1lambda);
        const accscalar_t w1_weight = compute_linear_axis_weight(
            iw, w1_base, w1p, w1lambda);
        const accscalar_t weight = h1_weight * w1_weight;
        if (h1_participates && w1_participates) {
          const size_t output_index =
              (((n * output_height + h2) * output_width + w2) * channels + c);
          const vector_t output =
              reinterpret_cast<const vector_t*>(odata)[output_index / vec_size];
#pragma unroll
          for (int lane = 0; lane < vec_size; ++lane) {
            grad_sum[lane] +=
                weight * static_cast<accscalar_t>(output.val[lane]);
          }
        }
      }
    }
  }

  const size_t input_index =
      (((n * input_height + ih) * input_width + iw) * channels + c);
  vector_t input;
#pragma unroll
  for (int lane = 0; lane < vec_size; ++lane) {
    input.val[lane] = static_cast<scalar_t>(grad_sum[lane]);
  }
  reinterpret_cast<vector_t*>(idata)[input_index / vec_size] = input;
}

template <typename scalar_t, typename accscalar_t, int vec_size>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_backward_gather_nhwc_out_frame(
    const size_t numel,
    const int channels,
    const int input_height,
    const int input_width,
    const int output_height,
    const int output_width,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  for (size_t index = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
       index < numel;
       index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    upsample_bilinear2d_backward_gather_nhwc<scalar_t, accscalar_t, vec_size>(
        index,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        rheight,
        rwidth,
        align_corners,
        idata,
        odata);
  }
}

// Backward (adjoint) operation 1 <- 2 (accumulates)
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_backward_out_frame(
    const size_t nc,
    const int height1,
    const int width1,
    const int height2,
    const int width2,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  // In C++, integer multiplication, like in standard arithmetic, is generally commutative.
  const size_t i_numel = nc * width1 * height1;
#ifdef USE_ROCM
  for (size_t index = blockDim.x * blockIdx.x + threadIdx.x; index < i_numel;
       index += blockDim.x * gridDim.x) {
    upsample_bilinear2d_backward_gather<scalar_t, accscalar_t>(
        index,
        height1,
        width1,
        height2,
        width2,
        rheight,
        rwidth,
        align_corners,
        idata,
        odata);
  }
#else
  const size_t o_numel = nc * width2 * height2;
  for (size_t index = blockDim.x * blockIdx.x + threadIdx.x; index < o_numel;
       index += blockDim.x * gridDim.x) {
    size_t index_temp = index;
    const int w2 = index_temp % width2; // 0:width2-1
    index_temp /= width2;
    const int h2 = index_temp % height2; // 0:height2-1
    const size_t nc = index_temp / height2;
    //
    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
    //
    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
    //
    const scalar_t d2val = odata[index];
    fastAtomicAdd(
        idata,
        idx(nc, height1, width1, h1, w1),
        i_numel,
        static_cast<scalar_t>(h0lambda * w0lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx(nc, height1, width1, h1, w1 + w1p),
        i_numel,
        static_cast<scalar_t>(h0lambda * w1lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx(nc, height1, width1, h1 + h1p, w1),
        i_numel,
        static_cast<scalar_t>(h1lambda * w0lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx(nc, height1, width1, h1 + h1p, w1 + w1p),
        i_numel,
        static_cast<scalar_t>(h1lambda * w1lambda * d2val),
        true);
  }
#endif
}

template <typename scalar_t, typename accscalar_t, typename index_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bilinear2d_backward_nhwc_out_frame(
    const int height1,
    const int width1,
    const int height2,
    const int width2,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata,
    const int channels,
    const index_t o_numel,
    const index_t i_numel) {

  const index_t index = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (index < o_numel) {
    const index_t c = index % channels;
    const index_t w2 = (index / channels) % width2;
    const index_t h2 = (index / channels / width2) % height2;
    const index_t n = index / channels / width2 / height2;

    const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(
        rheight, h2, align_corners, /*cubic=*/false);
    const int h1 = h1r;
    const int h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - h1;
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

    const scalar_t d2val = odata[index];
    fastAtomicAdd(
        idata,
        idx_cl<index_t>(n, h1, w1, c, height1, width1, channels),
        i_numel,
        static_cast<scalar_t>(h0lambda * w0lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx_cl<index_t>(n, h1, w1 + w1p, c, height1, width1, channels),
        i_numel,
        static_cast<scalar_t>(h0lambda * w1lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx_cl<index_t>(n, h1 + h1p, w1, c, height1, width1, channels),
        i_numel,
        static_cast<scalar_t>(h1lambda * w0lambda * d2val),
        true);
    fastAtomicAdd(
        idata,
        idx_cl<index_t>(n, h1 + h1p, w1 + w1p, c, height1, width1, channels),
        i_numel,
        static_cast<scalar_t>(h1lambda * w1lambda * d2val),
        true);
  }
}

static void upsample_bilinear2d_out_cuda_template(
    const Tensor& output,
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg input_arg{input, "input", 1}, output_arg{output, "output", 2};
  checkAllSameGPU(__func__, {input_arg, output_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int channels = input.size(1);
  int input_height = input.size(2);
  int input_width = input.size(3);

  const auto memory_format = input.suggest_memory_format();

  if (input.sizes() == output.sizes()) {
    output.copy_(input);
    return;
  }

  // heuristic: only use channels_last path when it's faster than the contiguous path
  const bool channels_last_path =
      memory_format == at::MemoryFormat::ChannelsLast && channels >= 16 &&
      output.is_contiguous(memory_format);

#ifdef USE_ROCM
  // Output planes too small to fill the device get one thread per output
  // element instead of the plane loop in upsample_bilinear2d_out_frame.
  if (!channels_last_path && use_per_element_kernels(output)) {
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        input.scalar_type(), "upsample_bilinear2d_out_frame", [&] {
          upsample_bilinear2d_out_per_element_launch<scalar_t>(
              output, input, align_corners, scales_h, scales_w);
        });
    return;
  }
#endif

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_bilinear2d_out_frame", [&] {
    if (channels_last_path) {
      using accscalar_t = at::acc_type<scalar_t, true>;

      const int channels = input.size(1);
      const int height1 = input.size(2);
      const int width1 = input.size(3);
      const int height2 = output.size(2);
      const int width2 = output.size(3);

      // const int num_kernels = output_height * output_width;
      const int64_t num_kernels = output.numel();

      if (num_kernels == 0) {
        return;
      }

      const int64_t num_threads = std::min(
          at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream();

      // One thread per output element, so the grid is bounded by maxGridSize[0].
      const int64_t num_blocks = ceil_div(num_kernels, num_threads);
      TORCH_CHECK(
          num_blocks <= at::cuda::getCurrentDeviceProperties()->maxGridSize[0],
          "upsample_bilinear2d: output ", output.sizes(),
          " is too large for the channels_last CUDA kernel launch");

      at::Tensor input_cl = input.contiguous(at::MemoryFormat::ChannelsLast);

      const scalar_t* idata = input_cl.const_data_ptr<scalar_t>();
      scalar_t* odata = output.mutable_data_ptr<scalar_t>();

      const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
          input_height, output_height, align_corners, scales_h);
      const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales_w);

      if (canUse32BitIndexMath(input_cl) && canUse32BitIndexMath(output)) {
        upsample_bilinear2d_nhwc_out_frame<scalar_t, accscalar_t, int32_t>
          <<<num_blocks, num_threads, 0, stream>>>(
            rheight, rwidth, align_corners,
            channels, height1, width1, height2, width2,
            idata, odata,
            static_cast<int32_t>(output.numel()));
      } else {
        upsample_bilinear2d_nhwc_out_frame<scalar_t, accscalar_t, int64_t>
          <<<num_blocks, num_threads, 0, stream>>>(
            rheight, rwidth, align_corners,
            channels, height1, width1, height2, width2,
            idata, odata,
            output.numel());
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      // non-channels_last case, not necessarily contiguous
      const int64_t num_kernels = output_height * output_width;
      const int64_t num_threads = std::min(
          at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream();

      using accscalar_t = at::acc_type<scalar_t, true>;

      auto idata = input.packed_accessor64<const scalar_t, 4>();
      auto odata = output.packed_accessor64<scalar_t, 4>();

      const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
          input_height, output_height, align_corners, scales_h);
      const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales_w);

      upsample_bilinear2d_out_frame<scalar_t, accscalar_t>
          <<<ceil_div(num_kernels, num_threads),
             num_threads,
             0,
             stream>>>(
              num_kernels, rheight, rwidth, align_corners, idata, odata);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  });
}

// The channels_last kernels need C >= 4 and a CL-contiguous grad_input.
bool nhwc_eligible(const Tensor& grad_output, const Tensor& grad_input) {
  return grad_output.suggest_memory_format() == at::MemoryFormat::ChannelsLast &&
      grad_input.size(1) >= 4 &&
      grad_input.is_contiguous(at::MemoryFormat::ChannelsLast);
}

#ifdef USE_ROCM
// Contributions per grad_input address, 4 * o_numel / i_numel, between which
// the NHWC gather beats zero-fill plus atomic scatter on channels_last.
//
// Lower bound: below it the scatter is barely contended and launches fewer
// threads. 0 means the architecture has no perf sweep and keeps the scatter.
// Only gfx942 splits the lower bound by dtype. There, bf16/fp32 gather loses at
// ratios 4.5-6.25 and wins from 16, while fp16 wins from 4, because its packed
// 16-bit atomics are slow under contention. On gfx950 and gfx1250 the
// campaigns showed bf16/fp32 at 0.93x of the scatter or better at the cut, so
// one cut serves every dtype; no per-dtype sweep was run to place a separate
// fp16 cut there. double is not benchmarked on gfx950 and gfx1250 and uses the
// fp32 bounds; on gfx942 it was swept and wins wherever fp32 does.
//
// Upper bound: each gather thread loops over its whole grad_output window, so
// with a tiny input plane the window is large and the grid small. A gfx950
// sweep of pyramid-pooling shapes put the bf16/fp32 cut between the last
// winning ratio (~455) and the first losing one (~1820). fp16 gather won at
// every ratio measured, so it has no cap (0). Architectures without a
// high-ratio sweep use the gfx950 cap. On gfx942 the ratio alone does not
// separate winners from losers for bf16/fp32/double: inputs of about 200k
// elements or fewer lose at every ratio from 16 up, larger ones win through
// ratio 16384. A grid-size check would be the better gate.
struct NhwcGatherBounds {
  int64_t min_contributions;
  int64_t max_contributions;
};

NhwcGatherBounds nhwc_gather_bounds(at::ScalarType dtype) {
  const bool is_half = dtype == at::ScalarType::Half;
  const int64_t max_contributions = is_half ? 0 : 512;
  switch (tuned_arch()) {
    case TunedArch::kGfx950:
      return {6, max_contributions};
    case TunedArch::kGfx942:
      return {is_half ? 4 : 16, max_contributions};
    case TunedArch::kGfx1250:
      return {2, max_contributions};
    case TunedArch::kNone:
      break;
  }
  return {0, 0};
}

bool use_nhwc_gather(const Tensor& grad_output, const Tensor& grad_input) {
  if (!nhwc_eligible(grad_output, grad_input)) {
    return false;
  }
  const NhwcGatherBounds bounds = nhwc_gather_bounds(grad_output.scalar_type());
  const int64_t contributions_x_input = 4 * grad_output.numel();
  return bounds.min_contributions > 0 &&
      contributions_x_input >= bounds.min_contributions * grad_input.numel() &&
      (bounds.max_contributions == 0 ||
       contributions_x_input < bounds.max_contributions * grad_input.numel());
}
#endif

// Grid for the grid-stride gather kernels, which write every grad_input
// element and have no zero-fill to fall back on.
size_t gather_num_blocks(size_t work_items, int num_threads) {
  size_t max_blocks = static_cast<size_t>(
      at::cuda::getCurrentDeviceProperties()->maxGridSize[0]);
#ifdef USE_ROCM
  // HIP rejects or silently drops a launch of 2^32 or more work-items, which
  // would leave grad_input unset.
  constexpr size_t kHipMaxGlobalWorkSize = 4294967295ULL;  // UINT32_MAX
  max_blocks = std::min(
      max_blocks, kHipMaxGlobalWorkSize / static_cast<size_t>(num_threads));
#endif
  return std::min(
      ceil_div(work_items, static_cast<size_t>(num_threads)), max_blocks);
}

// Writes every grad_input element, so the caller skips zero-fill.
template <typename scalar_t>
void upsample_bilinear2d_backward_gather_nhwc_launch(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    int nbatch,
    int channels,
    int input_height,
    int input_width,
    int output_height,
    int output_width,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  using accscalar_t = at::acc_type<scalar_t, true>;
  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
      input_height, output_height, align_corners, scales_h);
  const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
      input_width, output_width, align_corners, scales_w);

  Tensor grad_output = grad_output_.contiguous(at::MemoryFormat::ChannelsLast);
  constexpr int vector_size = 16 / sizeof(scalar_t);
  const bool vectorized =
      vector_size > 1 &&
      channels % vector_size == 0 &&
      memory::can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(
          grad_input.const_data_ptr<scalar_t>())) >= vector_size &&
      memory::can_vectorize_up_to<scalar_t>(reinterpret_cast<const char*>(
          grad_output.const_data_ptr<scalar_t>())) >= vector_size;
  const size_t num_input_elements = static_cast<size_t>(nbatch) * channels *
      input_height * input_width;
  const size_t work_items = vectorized
      ? num_input_elements / vector_size
      : num_input_elements;
  const size_t num_blocks = gather_num_blocks(work_items, num_threads);
  if (vectorized) {
    upsample_bilinear2d_backward_gather_nhwc_out_frame<
        scalar_t, accscalar_t, vector_size><<<num_blocks, num_threads, 0, stream>>>(
        work_items,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        rheight,
        rwidth,
        align_corners,
        grad_input.mutable_data_ptr<scalar_t>(),
        grad_output.const_data_ptr<scalar_t>());
  } else {
    upsample_bilinear2d_backward_gather_nhwc_out_frame<
        scalar_t, accscalar_t, 1><<<num_blocks, num_threads, 0, stream>>>(
        work_items,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        rheight,
        rwidth,
        align_corners,
        grad_input.mutable_data_ptr<scalar_t>(),
        grad_output.const_data_ptr<scalar_t>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void upsample_bilinear2d_backward_out_cuda_template(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  int output_height = output_size[0];
  int output_width = output_size[1];

  int nbatch = input_size[0];
  int channels = input_size[1];
  int input_height = input_size[2];
  int input_width = input_size[3];

  if (grad_input.numel() == 0) {
    return;
  }

  const bool use_nhwc = nhwc_eligible(grad_output_, grad_input);

  // initialization to zero is required here. As we launch one thread per output
  // element, and atomicAdd to input gradient. Given a sparse sampling case, our
  // threads are not covering the whole input tensor.
  grad_input.zero_();

  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

#ifdef USE_ROCM
  constexpr bool use_input = true;
#else
  constexpr bool use_input = false;
#endif

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output_.scalar_type(), "upsample_bilinear2d_backward_out_frame", [&] {
    if (use_nhwc) {
      using accscalar_t = at::acc_type<scalar_t, true>;

      Tensor grad_output = grad_output_.contiguous(at::MemoryFormat::ChannelsLast);

      auto idata = grad_input.mutable_data_ptr<scalar_t>();
      auto odata = grad_output.const_data_ptr<scalar_t>();

      const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
          input_height, output_height, align_corners, scales_h);
      const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales_w);

      const size_t num_kernels = static_cast<size_t>(nbatch) * channels * output_height * output_width;

      // One thread per output element, so the grid is bounded by maxGridSize[0].
      const size_t num_blocks = ceil_div(num_kernels, static_cast<size_t>(num_threads));
      TORCH_CHECK(
          num_blocks <= static_cast<size_t>(at::cuda::getCurrentDeviceProperties()->maxGridSize[0]),
          "upsample_bilinear2d_backward: grad_output ", grad_output.sizes(),
          " is too large for the channels_last CUDA kernel launch");

      if (canUse32BitIndexMath(grad_input) && canUse32BitIndexMath(grad_output)) {
        upsample_bilinear2d_backward_nhwc_out_frame<scalar_t, accscalar_t, int32_t>
            <<<num_blocks, num_threads, 0, stream>>>(
                input_height, input_width, output_height, output_width,
                rheight, rwidth, align_corners,
                idata, odata, channels,
                static_cast<int32_t>(grad_output.numel()),
                static_cast<int32_t>(grad_input.numel()));
      } else {
        upsample_bilinear2d_backward_nhwc_out_frame<scalar_t, accscalar_t, int64_t>
            <<<num_blocks, num_threads, 0, stream>>>(
                input_height, input_width, output_height, output_width,
                rheight, rwidth, align_corners,
                idata, odata, channels,
                grad_output.numel(),
                grad_input.numel());
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      using accscalar_t = at::acc_type<scalar_t, true>;

      // This is needed for non-contiguous tensors.
      Tensor grad_input_c = grad_input.is_contiguous() ? grad_input : at::zeros(grad_input.sizes(), grad_input.options());
      Tensor grad_output = grad_output_.contiguous();

      auto idata = grad_input_c.mutable_data_ptr<scalar_t>();
      auto odata = grad_output.const_data_ptr<scalar_t>();

      const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
          input_height, output_height, align_corners, scales_h);
      const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales_w);

      const size_t num_kernels = static_cast<size_t>(nbatch) * channels * (use_input ? input_height * input_width : output_height * output_width);

      upsample_bilinear2d_backward_out_frame<scalar_t, accscalar_t>
          <<<ceil_div(num_kernels, static_cast<size_t>(num_threads)),
             num_threads,
             0,
             stream>>>(
              nbatch * channels,
              input_height,
              input_width,
              output_height,
              output_width,
              rheight,
              rwidth,
              align_corners,
              idata,
              odata);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      if (!grad_input.is_contiguous()) {
          grad_input.copy_(grad_input_c);
      }
    }
  });
}

static void upsample_bilinear2d_backward_out_cuda_template_deterministic(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  const int output_height = output_size[0];
  const int output_width = output_size[1];
  const int nbatch = input_size[0];
  const int channels = input_size[1];
  const int input_height = input_size[2];
  const int input_width = input_size[3];

  if (grad_input.numel() == 0) {
    return;
  }

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output_.scalar_type(), "upsample_bilinear2d_backward_gather", [&] {
    using accscalar_t = at::acc_type<scalar_t, true>;

    if (grad_input.is_contiguous(at::MemoryFormat::ChannelsLast)) {
      upsample_bilinear2d_backward_gather_nhwc_launch<scalar_t>(
          grad_input,
          grad_output_,
          nbatch,
          channels,
          input_height,
          input_width,
          output_height,
          output_width,
          align_corners,
          scales_h,
          scales_w);
      return;
    }

    const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
        input_height, output_height, align_corners, scales_h);
    const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
        input_width, output_width, align_corners, scales_w);

    Tensor grad_input_c = grad_input.is_contiguous()
        ? grad_input
        : at::empty(grad_input.sizes(), grad_input.options());
    Tensor grad_output = grad_output_.contiguous();

    const size_t num_input_elements =
        static_cast<size_t>(nbatch) * channels * input_height * input_width;
    const size_t num_blocks =
        gather_num_blocks(num_input_elements, num_threads);

    upsample_bilinear2d_backward_gather_out_frame<scalar_t, accscalar_t>
        <<<num_blocks, num_threads, 0, stream>>>(
            static_cast<size_t>(nbatch) * channels,
            input_height,
            input_width,
            output_height,
            output_width,
            rheight,
            rwidth,
            align_corners,
            grad_input_c.mutable_data_ptr<scalar_t>(),
            grad_output.const_data_ptr<scalar_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!grad_input.is_contiguous()) {
      grad_input.copy_(grad_input_c);
    }
  });
}

// Code for upsampling with antialias
template <typename scalar_t, typename accscalar_t, typename InterpFilter>
C10_LAUNCH_BOUNDS_1(256) // 256 performs better then 1024
__global__ void upsample_gen2d_aa_out_frame(
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata,
    const InterpFilter & interp_filter) {

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  const int output_x = threadIdx.x + blockIdx.x * blockDim.x;
  const int output_y = threadIdx.y + blockIdx.y * blockDim.y;

  if (output_x >= output_width || output_y >= output_height) {
    return;
  }

  const accscalar_t half = 0.5;
  const accscalar_t support_h = static_cast<accscalar_t>(
      (height_scale >= 1.0) ? (interp_filter.size * half) * height_scale : interp_filter.size * half);
  const accscalar_t support_w = static_cast<accscalar_t>(
      (width_scale >= 1.0) ? (interp_filter.size * half) * width_scale : interp_filter.size * half);

  const int interp_height = (int)ceilf(support_h) * 2 + 1;
  const int interp_width = (int)ceilf(support_w) * 2 + 1;

  // Setup weights and a buffer using shared memory
  extern __shared__ int smem[];
  scalar_t* wx = reinterpret_cast<scalar_t*>(smem) + interp_width * threadIdx.x;
  scalar_t* wy = reinterpret_cast<scalar_t*>(smem) + interp_width * blockDim.x + interp_height * threadIdx.y;
  const int offset = interp_width * blockDim.x + interp_height * blockDim.y;
  scalar_t *buffer2 = reinterpret_cast<scalar_t*>(smem) + offset + \
      interp_height * (threadIdx.x + threadIdx.y * blockDim.x);

  // Compute weights and kernel spans
  int xmin, xsize, ymin, ysize;
  accscalar_t xcenter, ycenter;
  upsample_antialias::_compute_weights_span(
      output_x, input_width, width_scale, support_w, xmin, xsize, xcenter);
  upsample_antialias::_compute_weights_span(
      output_y, input_height, height_scale, support_h, ymin, ysize, ycenter);

  if (threadIdx.y == 0)
  {
    // All threadIdx.y have the same wx weights
    upsample_antialias::_compute_weights<scalar_t, accscalar_t>(
        wx,
        width_scale,
        interp_width,
        interp_filter,
        xmin - xcenter,
        xsize);
  }

  if (threadIdx.x == 0)
  {
    // All threadIdx.x have the same wy weights
    upsample_antialias::_compute_weights<scalar_t, accscalar_t>(
        wy,
        height_scale,
        interp_height,
        interp_filter,
        ymin - ycenter,
        ysize);
  }

  __syncthreads();

  const scalar_t * buffer1;

  // Parallelized across batch/channels
  for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
    int n = i / channels;
    int c = i % channels;
    // interpolate on y-axis for ymin to ymin + ysize
    for (int y = 0; y < ysize; y++) {
      buffer1 = &(idata[n][c][ymin + y][xmin]);
      buffer2[y] = static_cast<scalar_t>(
          upsample_antialias::interpolate_aa_single_dim<scalar_t, accscalar_t>(
              buffer1, wx, xsize));
    }
    odata[n][c][output_y][output_x] = static_cast<scalar_t>(
        upsample_antialias::interpolate_aa_single_dim<scalar_t, accscalar_t>(
            buffer2, wy, ysize));
  }
}

// Code for upsampling with antialias
template <typename scalar_t, typename accscalar_t, typename InterpFilter>
C10_LAUNCH_BOUNDS_1(256) // 256 performs better then 1024
__global__ void upsample_gen2d_aa_backward_out_frame(
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    PackedTensorAccessor64<scalar_t, 4> idata,
    const PackedTensorAccessor64<const scalar_t, 4> odata,
    const InterpFilter & interp_filter) {

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  const int output_x = threadIdx.x + blockIdx.x * blockDim.x;
  const int output_y = threadIdx.y + blockIdx.y * blockDim.y;

  if (output_x >= output_width || output_y >= output_height) {
    return;
  }

  // special case: output just copy
  if (input_height == output_height && input_width == output_width) {
    for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
      int n = i / channels;
      int c = i % channels;
      const scalar_t val = odata[n][c][output_y][output_x];
      idata[n][c][output_y][output_x] = val;
    }
    return;
  }

  const accscalar_t support_h = static_cast<accscalar_t>(
      (height_scale >= 1.0) ? (interp_filter.size * 0.5) * height_scale
                            : interp_filter.size * 0.5);
  const accscalar_t support_w = static_cast<accscalar_t>(
      (width_scale >= 1.0) ? (interp_filter.size * 0.5) * width_scale
                           : interp_filter.size * 0.5);

  const int interp_height = (int)ceilf(support_h) * 2 + 1;
  const int interp_width = (int)ceilf(support_w) * 2 + 1;

  // Setup weights using shared memory
  extern __shared__ int smem[];
  scalar_t* wx = reinterpret_cast<scalar_t*>(smem) + interp_width * threadIdx.x;
  scalar_t* wy = reinterpret_cast<scalar_t*>(smem) + interp_width * blockDim.x + interp_height * threadIdx.y;

  // Compute weights and kernel spans
  int xmin, xsize, ymin, ysize;
  accscalar_t xcenter, ycenter;
  upsample_antialias::_compute_weights_span(
      output_x, input_width, width_scale, support_w, xmin, xsize, xcenter);
  upsample_antialias::_compute_weights_span(
      output_y, input_height, height_scale, support_h, ymin, ysize, ycenter);

  if (threadIdx.y == 0)
  {
    // All threadIdx.y have the same wx weights
    upsample_antialias::_compute_weights<scalar_t, accscalar_t>(
        wx,
        width_scale,
        interp_width,
        interp_filter,
        xmin - xcenter,
        xsize);
  }

  if (threadIdx.x == 0)
  {
    // All threadIdx.x have the same wy weights
    upsample_antialias::_compute_weights<scalar_t, accscalar_t>(
        wy,
        height_scale,
        interp_height,
        interp_filter,
        ymin - ycenter,
        ysize);
  }

  __syncthreads();

  // Parallelized across batch/channels
  for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
    int n = i / channels;
    int c = i % channels;
    scalar_t out_value = odata[n][c][output_y][output_x];
    for (int y = 0; y < ysize; y++) {
      for (int x = 0; x < xsize; x++) {
        upsample_increment_value_bounded<scalar_t, accscalar_t>(
            idata,
            n,
            c,
            input_height,
            input_width,
            ymin + y,
            xmin + x,
            wx[x] * wy[y] * out_value);
      }
    }
  }
}

// In the code below interp_filter_t distinguishes between bilinear and bicubic interpolations
// InterpFilter as BilinearFilterFunctor <--> bilinear
// InterpFilter as BicubicFilterFunctor <--> bicubic
template<typename InterpFilter>
static void upsample_gen2d_aa_out_cuda_template(
    const Tensor& output,
    const Tensor& input_,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg input_arg{input_, "input_", 1}, output_arg{output, "output", 2};
  checkAllSameGPU("upsample_gen2d_aa_out_cuda", {input_arg, output_arg});

  // An empty batch would otherwise launch the kernel with grid.z == 0, which
  // fails with "invalid argument".
  if (output.numel() == 0) {
    return;
  }

  // TODO: remove this when the cuda kernel is updated to support the channels_last memory format.
  // This is a temporary hack to prevent a silence correctness issue when calling this kernel
  // with tensors in channels_last format.
  auto output_c = output.is_contiguous() ? output : at::empty(output.sizes(), output.options());
  auto input = input_.contiguous();

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input.size(2);
  int input_width = input.size(3);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  size_t sharedMemPerBlock = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;
  int* maxThreadsDim = at::cuda::getCurrentDeviceProperties()->maxThreadsDim;
  int maxThreadsPerBlock = std::min(at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 256);
  int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
  int block_x = std::min<int>(maxThreadsDim[0], at::cuda::warp_size());
  int grid_x = std::min<int>(maxGridSize[0], ceil_div(output_width, block_x));

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_bilinear2d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = input.packed_accessor64<const scalar_t, 4>();
        auto odata = output_c.template packed_accessor64<scalar_t, 4>();

        const accscalar_t height_scale = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t width_scale = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        // We are using shared memory to store weights wx, wy and a buffer of size wy unique per thread
        // Let's compute block_y size depending on given height_scale and width_scale
        // We have the following relationship:
        // shmem_size / sizeofdtype =
        //  interp_width * block_x +   <-- wx allocation
        //  interp_height * block_y * (block_x + 1)   <-- wy and buffer allocations

        auto interp_filter = InterpFilter();
        const int interp_height = 1 + 2 * (int)ceilf(
            (height_scale >= 1.0) ? interp_filter.size * 0.5 * height_scale : interp_filter.size * 0.5);
        const int interp_width = 1 + 2 * (int)ceilf(
            (width_scale >= 1.0) ? interp_filter.size * 0.5 * width_scale : interp_filter.size * 0.5);

        int numer = sharedMemPerBlock * 1.0 / sizeof(scalar_t) - interp_width * block_x;
        int denom = interp_height * (block_x + 1);
        int block_y = lastPow2((unsigned int) (numer / denom));
        block_y = std::min<int>(maxThreadsPerBlock / block_x, block_y);
        const dim3 block(block_x, block_y);

        int grid_y = std::min<int>(maxGridSize[1], ceil_div(output_height, block_y));
        int grid_z = std::min<int>(maxGridSize[2], input.size(0) * input.size(1));
        const dim3 grid(grid_x, grid_y, grid_z);

        // Compute actual size of required shared memory and verify if we can allocate it
        // - wx and wy size:
        size_t weights_per_block = interp_width * block_x + interp_height * block_y;
        // - buffer size:
        weights_per_block += interp_height * block_y * block_x;
        size_t shmem_size = weights_per_block * sizeof(scalar_t);
        TORCH_CHECK(
            shmem_size <= sharedMemPerBlock,
            "Provided interpolation parameters can not be handled with current algorithm implementation. ",
            "Please reduce the scale factor. Too much shared memory required: ",
            shmem_size, " vs ", sharedMemPerBlock);

        upsample_gen2d_aa_out_frame<scalar_t, accscalar_t>
            <<<grid,
               block,
               shmem_size,
               stream>>>(height_scale, width_scale, idata, odata, interp_filter);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });

  if (!output.is_contiguous()) {
      output.copy_(output_c);
  }
}

// In the code below interp_filter_t distinguishes between bilinear and bicubic interpolations
// InterpFilter as BilinearFilterFunctor <--> bilinear
// InterpFilter as BicubicFilterFunctor <--> bicubic
template<typename InterpFilter>
static void upsample_gen2d_aa_backward_out_cuda_template(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {

  // Inspired from UpSampleBicubic2d.cu::upsample_bicubic2d_backward_out_cuda_template
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(
      "upsample_gen2d_backward_out_cuda", {grad_output_arg, grad_input_arg});

  // An empty batch or channel dim would otherwise launch the kernel with
  // grid.z == 0, which fails with "invalid argument".
  if (grad_input.numel() == 0) {
    return;
  }

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input_size[2];
  int input_width = input_size[3];

  Tensor grad_output = grad_output_.contiguous();

  grad_input.zero_();

  const int num_threads = std::min(at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int* maxThreadsDim = at::cuda::getCurrentDeviceProperties()->maxThreadsDim;
  int block_x = std::min<int>(maxThreadsDim[0], at::cuda::warp_size());
  int block_y = std::min<int>(maxThreadsDim[1], num_threads / block_x);
  const dim3 block(block_x, block_y);

  int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
  int grid_x = std::min<int>(maxGridSize[0], ceil_div(output_width, block_x));
  int grid_y = std::min<int>(maxGridSize[1], ceil_div(output_height, block_y));
  int grid_z = std::min<int>(maxGridSize[2], input_size[0] * input_size[1]);
  const dim3 grid(grid_x, grid_y, grid_z);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output.scalar_type(), "upsample_gen2d_backward_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 4>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 4>();

        const accscalar_t height_scale = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t width_scale = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        auto interp_filter = InterpFilter();
        const int interp_height = 1 + 2 * (int)ceilf(
            (height_scale >= 1.0) ? interp_filter.size * 0.5 * height_scale : interp_filter.size * 0.5);
        const int interp_width = 1 + 2 * (int)ceilf(
            (width_scale >= 1.0) ? interp_filter.size * 0.5 * width_scale : interp_filter.size * 0.5);

        size_t weights_per_block = interp_width * block_x + interp_height * block_y;
        size_t shmem_size = weights_per_block * sizeof(scalar_t);
        size_t sharedMemPerBlock = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;
        TORCH_CHECK(
            shmem_size <= sharedMemPerBlock,
            "Provided interpolation parameters can not be handled with current algorithm implementation. ",
            "Please reduce the scale factor. Too much shared memory required: ",
            shmem_size, " vs ", sharedMemPerBlock);

        upsample_gen2d_aa_backward_out_frame<scalar_t, accscalar_t>
            <<<grid,
               block,
               shmem_size,
               stream>>>(height_scale, width_scale, idata, odata, interp_filter);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

template <typename accscalar_t, typename interp_filter_t>
__device__ __forceinline__ bool _compute_aa_weight_for_input(
    int out_idx,
    int in_idx,
    int input_size,
    accscalar_t scale,
    accscalar_t support,
    accscalar_t invscale,
    const interp_filter_t& interp_filter,
    accscalar_t& out_weight) {
  int xmin, xsize;
  accscalar_t center;
  upsample_antialias::_compute_weights_span(
      out_idx, input_size, scale, support, xmin, xsize, center);
  if (in_idx < xmin || in_idx >= xmin + xsize) {
    return false;
  }
  accscalar_t total_w = 0;
  accscalar_t w_in = 0;
  const accscalar_t xmin_m_center = xmin - center;
  for (int j = 0; j < xsize; j++) {
    accscalar_t w = interp_filter(
        (j + xmin_m_center + static_cast<accscalar_t>(0.5)) * invscale);
    total_w += w;
    if (xmin + j == in_idx) {
      w_in = w;
    }
  }
  out_weight = (total_w != 0) ? (w_in / total_w) : static_cast<accscalar_t>(0);
  return true;
}

template <typename scalar_t, typename accscalar_t, typename interp_filter_t>
C10_LAUNCH_BOUNDS_1(256)
__global__ void upsample_gen2d_aa_backward_out_frame_deterministic(
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    PackedTensorAccessor64<scalar_t, 4> idata,
    const PackedTensorAccessor64<const scalar_t, 4> odata,
    const interp_filter_t interp_filter) {
  const int64_t batchsize = idata.size(0);
  const int64_t channels = idata.size(1);
  const int64_t input_height = idata.size(2);
  const int64_t input_width = idata.size(3);
  const int64_t output_height = odata.size(2);
  const int64_t output_width = odata.size(3);

  const int64_t x_start =
      static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(blockIdx.x) * blockDim.x;
  const int64_t y_start =
      static_cast<int64_t>(threadIdx.y) + static_cast<int64_t>(blockIdx.y) * blockDim.y;
  const int64_t x_stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const int64_t y_stride = static_cast<int64_t>(blockDim.y) * gridDim.y;

  if (input_height == output_height && input_width == output_width) {
    for (int64_t input_y = y_start; input_y < input_height; input_y += y_stride) {
      for (int64_t input_x = x_start; input_x < input_width; input_x += x_stride) {
        for (int64_t i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
          int64_t n = i / channels;
          int64_t c = i % channels;
          idata[n][c][input_y][input_x] = odata[n][c][input_y][input_x];
        }
      }
    }
    return;
  }

  const accscalar_t support_h = static_cast<accscalar_t>(
      (height_scale >= 1.0) ? (interp_filter.size * 0.5) * height_scale
                            : interp_filter.size * 0.5);
  const accscalar_t support_w = static_cast<accscalar_t>(
      (width_scale >= 1.0) ? (interp_filter.size * 0.5) * width_scale
                           : interp_filter.size * 0.5);
  const accscalar_t invscale_h = (height_scale >= 1.0)
      ? static_cast<accscalar_t>(1.0) / height_scale
      : static_cast<accscalar_t>(1.0);
  const accscalar_t invscale_w = (width_scale >= 1.0)
      ? static_cast<accscalar_t>(1.0) / width_scale
      : static_cast<accscalar_t>(1.0);

  for (int64_t input_y = y_start; input_y < input_height; input_y += y_stride) {
    int out_y_min = 0;
    int out_y_max = static_cast<int>(output_height);
    if (height_scale > 0) {
      double lo_y = floor(
          (static_cast<double>(input_y) - static_cast<double>(support_h) - 0.5) /
              static_cast<double>(height_scale) -
          0.5) -
          1.0;
      double hi_y = ceil(
          (static_cast<double>(input_y) + static_cast<double>(support_h) + 0.5) /
              static_cast<double>(height_scale) -
          0.5) +
          1.0;
      out_y_min = static_cast<int>(
          fmin(static_cast<double>(output_height), fmax(0.0, lo_y)));
      out_y_max = static_cast<int>(
          fmin(static_cast<double>(output_height), fmax(0.0, hi_y)));
    }

    for (int64_t input_x = x_start; input_x < input_width; input_x += x_stride) {
      int out_x_min = 0;
      int out_x_max = static_cast<int>(output_width);
      if (width_scale > 0) {
        double lo_x = floor(
            (static_cast<double>(input_x) - static_cast<double>(support_w) - 0.5) /
                static_cast<double>(width_scale) -
            0.5) -
            1.0;
        double hi_x = ceil(
            (static_cast<double>(input_x) + static_cast<double>(support_w) + 0.5) /
                static_cast<double>(width_scale) -
            0.5) +
            1.0;
        out_x_min = static_cast<int>(
            fmin(static_cast<double>(output_width), fmax(0.0, lo_x)));
        out_x_max = static_cast<int>(
            fmin(static_cast<double>(output_width), fmax(0.0, hi_x)));
      }

      for (int64_t i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
        int64_t n = i / channels;
        int64_t c = i % channels;
        accscalar_t sum = 0;
        for (int oy = out_y_min; oy < out_y_max; oy++) {
          accscalar_t wy = 0;
          if (!_compute_aa_weight_for_input(
                  oy,
                  static_cast<int>(input_y),
                  static_cast<int>(input_height),
                  height_scale,
                  support_h,
                  invscale_h,
                  interp_filter,
                  wy)) {
            continue;
          }
          accscalar_t row_sum = 0;
          for (int ox = out_x_min; ox < out_x_max; ox++) {
            accscalar_t wx = 0;
            if (!_compute_aa_weight_for_input(
                    ox,
                    static_cast<int>(input_x),
                    static_cast<int>(input_width),
                    width_scale,
                    support_w,
                    invscale_w,
                    interp_filter,
                    wx)) {
              continue;
            }
            row_sum += wx * static_cast<accscalar_t>(odata[n][c][oy][ox]);
          }
          sum += wy * row_sum;
        }
        idata[n][c][input_y][input_x] = static_cast<scalar_t>(sum);
      }
    }
  }
}

template <typename InterpFilter>
static void upsample_gen2d_aa_backward_out_cuda_template_deterministic(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(
      "upsample_gen2d_backward_out_cuda", {grad_output_arg, grad_input_arg});

  if (grad_input.numel() == 0) {
    return;
  }

  int output_height = output_size[0];
  int output_width = output_size[1];

  int input_height = input_size[2];
  int input_width = input_size[3];

  Tensor grad_output = grad_output_.contiguous();

  const int num_threads =
      std::min(at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int* maxThreadsDim = at::cuda::getCurrentDeviceProperties()->maxThreadsDim;
  int block_x = std::min<int>(maxThreadsDim[0], at::cuda::warp_size());
  int block_y = std::min<int>(maxThreadsDim[1], num_threads / block_x);
  const dim3 block(block_x, block_y);

  int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
  int grid_x = std::min<int>(maxGridSize[0], ceil_div(input_width, block_x));
  int grid_y = std::min<int>(maxGridSize[1], ceil_div(input_height, block_y));
  int grid_z = std::min<int>(maxGridSize[2], input_size[0] * input_size[1]);
  const dim3 grid(grid_x, grid_y, grid_z);

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      grad_output.scalar_type(),
      "upsample_gen2d_aa_backward_out_frame_deterministic",
      [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 4>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 4>();

        const accscalar_t height_scale = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t width_scale = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        auto interp_filter = InterpFilter();

        upsample_gen2d_aa_backward_out_frame_deterministic<
            scalar_t,
            accscalar_t><<<grid, block, 0, stream>>>(
            height_scale, width_scale, idata, odata, interp_filter);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

} // namespace

TORCH_IMPL_FUNC(upsample_bilinear2d_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& output) {
  upsample_bilinear2d_out_cuda_template(output, input, output_size, align_corners, scales_h, scales_w);
}

TORCH_IMPL_FUNC(upsample_bilinear2d_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& grad_input) {
  // See Note [Enabling Deterministic Operations]
  // Use alternate implementation which avoids atomicAdd
  if (globalContext().deterministicAlgorithms()
#ifdef USE_ROCM
      || use_nhwc_gather(grad_output, grad_input)
#endif
  ) {
    upsample_bilinear2d_backward_out_cuda_template_deterministic(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  } else {
    upsample_bilinear2d_backward_out_cuda_template(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  }
}

TORCH_IMPL_FUNC(_upsample_bilinear2d_aa_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& output) {

  upsample_gen2d_aa_out_cuda_template<upsample_antialias::BilinearFilterFunctor>(
      output, input, output_size, align_corners, scales_h, scales_w);
}

TORCH_IMPL_FUNC(_upsample_bilinear2d_aa_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& grad_input) {
  // See Note [Writing Nondeterministic Operations]
  // Nondeterministic because of atomicAdd usage
  globalContext().alertNotDeterministic("upsample_bilinear2d_aa_backward_out_cuda");
  upsample_gen2d_aa_backward_out_cuda_template<upsample_antialias::BilinearFilterFunctor>(
      grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
}

// We define bicubic anti-alias function implementations in this file instead of
// UpSampleBicubic2d.cu as we are using a single generic implementation
TORCH_IMPL_FUNC(_upsample_bicubic2d_aa_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& output) {
  upsample_gen2d_aa_out_cuda_template<upsample_antialias::BicubicFilterFunctor>(
      output, input, output_size, align_corners, scales_h, scales_w);
}

TORCH_IMPL_FUNC(_upsample_bicubic2d_aa_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& grad_input) {
  // See Note [Enabling Deterministic Operations]
  // Use alternate implementation which avoids atomicAdd
  if (globalContext().deterministicAlgorithms()) {
    upsample_gen2d_aa_backward_out_cuda_template_deterministic<upsample_antialias::BicubicFilterFunctor>(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  } else {
    upsample_gen2d_aa_backward_out_cuda_template<upsample_antialias::BicubicFilterFunctor>(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
  }
}

} // namespace at::native
