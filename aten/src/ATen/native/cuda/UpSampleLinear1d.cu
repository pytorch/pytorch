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
#include <ATen/native/CanUse32BitIndexMath.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/upsample_linear1d_native.h>
#include <ATen/ops/upsample_linear1d_backward_native.h>
#endif

#include <limits>

namespace at::native {
namespace {

#ifndef USE_ROCM
// Scale along the axis together with its reciprocal. Inverting the source
// position needs the reciprocal, and passing it in avoids a float division per
// input pixel, which dominates when the per-pixel work is small.
template <typename accscalar_t>
struct LinearScale {
  accscalar_t scale;
  accscalar_t inv_scale;
};

// First input read by output pixel `output_pos`, computed with the same
// rounded source coordinate as the forward kernel. Input `p` is read by an
// output when this base is `p` or `p - 1` (the second tap is `base + 1`).
// For large sizes fp32 can round the coordinate to input_size itself, which
// no input owns, so it is clamped into the input before narrowing.
template <typename accscalar_t>
__device__ __forceinline__ int linear_source_base(
    const LinearScale<accscalar_t> scale,
    const int output_pos,
    const bool align_corners,
    const int width1) {
  const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
      scale.scale, output_pos, align_corners, /*cubic=*/false);
  return min(static_cast<int>(w1r), width1 - 1);
}

// Helper function to compute output pixel range that can contribute to input pixel
template <typename accscalar_t>
__device__ __forceinline__ void compute_output_range(
    int input_pos,
    LinearScale<accscalar_t> scale,
    int output_size,
    bool align_corners,
    int width1,
    int& min_output,
    int& max_output) {
  if (scale.scale == static_cast<accscalar_t>(0)) {
    // A single output reads the first two inputs; nothing else contributes.
    min_output = 0;
    max_output = input_pos <= 1 ? output_size - 1 : -1;
    return;
  }

  accscalar_t lo, hi;
  if (align_corners) {
    lo = (static_cast<accscalar_t>(input_pos) - 1) * scale.inv_scale;
    hi = (static_cast<accscalar_t>(input_pos) + 1) * scale.inv_scale;
  } else {
    lo = (static_cast<accscalar_t>(input_pos) - static_cast<accscalar_t>(0.5)) *
            scale.inv_scale -
        static_cast<accscalar_t>(0.5);
    hi = (static_cast<accscalar_t>(input_pos) + static_cast<accscalar_t>(1.5)) *
            scale.inv_scale -
        static_cast<accscalar_t>(0.5);
  }
  // The inverse bounds are rounded in accscalar_t and can be off by a few
  // outputs, especially for long inputs. Clamp them to the valid range first so
  // the narrowing to int cannot overflow, then refine below using the exact
  // forward mapping.
  int first;
  // With align_corners=false the source index of the first output is clamped
  // from below at 0, so inputs 0 and 1 can be read by any output; skip the
  // estimate and refine from 0.
  if (input_pos <= 1 || !(lo > static_cast<accscalar_t>(0))) {
    first = 0;
  } else if (lo >= static_cast<accscalar_t>(output_size)) {
    first = output_size;
  } else {
    first = static_cast<int>(std::min(
        static_cast<int64_t>(std::ceil(lo)), static_cast<int64_t>(output_size)));
  }
  int last;
  if (!(hi >= static_cast<accscalar_t>(0))) {
    last = -1;
  } else if (hi >= static_cast<accscalar_t>(output_size - 1)) {
    last = output_size - 1;
  } else {
    last = static_cast<int>(std::floor(hi));
  }

  // First output whose clamped base reaches input_pos - 1.
  while (first > 0 && linear_source_base(scale, first - 1, align_corners, width1) >= input_pos - 1) {
    --first;
  }
  while (first < output_size && linear_source_base(scale, first, align_corners, width1) < input_pos - 1) {
    ++first;
  }
  // Last output whose clamped base does not exceed input_pos.
  while (last < output_size - 1 && linear_source_base(scale, last + 1, align_corners, width1) <= input_pos) {
    ++last;
  }
  while (last >= 0 && linear_source_base(scale, last, align_corners, width1) > input_pos) {
    --last;
  }

  if (first <= last) {
    min_output = first;
    max_output = last;
  } else {
    min_output = 0;
    max_output = -1;
  }
}

// Input-centric gather used by the deterministic backward. Each thread owns one
// input element and accumulates the contributions of all output elements that
// read it, in a fixed order, so no atomics are required.
//
// Unlike the 2d modes this stays on the ncw layout: a 3d tensor has no
// channels-last memory format, and transposing it into (n, w, c) and back costs
// more than vectorizing the narrow channel blocks saves.
template <typename scalar_t, typename accscalar_t, typename index_t>
__device__ __forceinline__ void upsample_linear1d_backward_gather(
    const index_t index,
    const int width1,
    const int width2,
    const LinearScale<accscalar_t> scale,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  const index_t w1 = index % width1;
  const index_t nc_idx = index / width1;

  int w2_min, w2_max;
  compute_output_range<accscalar_t>(
      static_cast<int>(w1), scale, width2, align_corners, width1, w2_min, w2_max);

  accscalar_t grad_sum = 0;
  for (int w2 = w2_min; w2 <= w2_max; w2++) {
    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        scale.scale, w2, align_corners, /*cubic=*/false);
    const int w1_base = min(static_cast<int>(w1r), width1 - 1);
    const int w1p = (w1_base < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = min(
        max(w1r - w1_base, static_cast<accscalar_t>(0)),
        static_cast<accscalar_t>(1));
    const accscalar_t output =
        static_cast<accscalar_t>(odata[nc_idx * width2 + w2]);

    if (w1p == 0) {
      // The two taps alias the last input element. Keep them separate so that
      // 0 * NaN/Inf still propagates like the atomic implementation.
      if (w1 == w1_base) {
        grad_sum += (static_cast<accscalar_t>(1) - w1lambda) * output;
        grad_sum += w1lambda * output;
      }
    } else if (w1 == w1_base) {
      grad_sum += (static_cast<accscalar_t>(1) - w1lambda) * output;
    } else if (w1 == w1_base + w1p) {
      grad_sum += w1lambda * output;
    }
  }

  idata[index] = static_cast<scalar_t>(grad_sum);
}

template <typename scalar_t, typename accscalar_t, typename index_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_linear1d_backward_gather_out_frame(
    const index_t nc,
    const int width1,
    const int width2,
    const LinearScale<accscalar_t> scale,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  const index_t i_numel = nc * width1;
  // The stride is computed in 64 bits: for a 32-bit index_t the product of the
  // block size and the grid size can exceed INT32_MAX and wrap.
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t loop_index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       loop_index < static_cast<int64_t>(i_numel);
       loop_index += stride) {
    upsample_linear1d_backward_gather<scalar_t, accscalar_t, index_t>(
        static_cast<index_t>(loop_index), width1, width2, scale, align_corners, idata, odata);
  }
}
#endif

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(512)
__global__ void upsample_linear1d_out_frame(
    const int n,
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 3> idata,
    PackedTensorAccessor64<scalar_t, 3> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int width1 = idata.size(2);
  const int width2 = odata.size(2);

  if (index < n) {
    const int w2 = index % width2;
    // special case: just copy
    if (width1 == width2) {
      const int w1 = w2;
      for (int n = 0; n < batchsize; n++) {
        for (int c = 0; c < channels; ++c) {
          const scalar_t val = idata[n][c][w1];
          odata[n][c][w2] = val;
        }
      }
      return;
    }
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
        const accscalar_t val =
            w0lambda * idata[n][c][w1] + w1lambda * idata[n][c][w1 + w1p];
        odata[n][c][w2] = static_cast<scalar_t>(val);
      }
    }
  }
}


// Unrolled version for upsample_linear1d_out_frame
// This version exposes more parallelism by launching more threads.
// Instead of each thread looping over "batchsize" and "channels",
// more threads are launched and each thread does only one interpolation.
// The launch site only takes this path when batchsize * channels * width2 fits
// in an int32, so the flat thread index stays 32-bit.
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(512)
__global__ void upsample_linear1d_out_frame_unrolled(
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 3> idata,
    PackedTensorAccessor64<scalar_t, 3> odata) {

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int width1 = idata.size(2);
  const int width2 = odata.size(2);

  const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
  const int num_total = batchsize * channels * width2;
  if (thread_id >= num_total) return;

  // Get a unique (n, c, w2) from thread_id
  const int n = thread_id / (channels * width2);
  const int c = (thread_id - n*(channels * width2)) / width2;
  const int w2 = thread_id - n*(channels * width2) - c*width2;

  // special case: just copy
  if (width1 == width2) {
    odata[n][c][w2] = idata[n][c][w2];
    return;
  }

  const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
      rwidth, w2, align_corners, /*cubic=*/false);
  const int w1 = w1r;
  const int w1p = (w1 < width1 - 1) ? 1 : 0;
  const accscalar_t w1lambda = w1r - w1;
  const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

  const accscalar_t val =
      w0lambda * idata[n][c][w1] + w1lambda * idata[n][c][w1 + w1p];
  odata[n][c][w2] = static_cast<scalar_t>(val);
}


// Backward (adjoint) operation 1 <- 2 (accumulates)
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(512)
__global__ void upsample_linear1d_out_frame_backward(
    const int n,
    const accscalar_t rwidth,
    const bool align_corners,
    PackedTensorAccessor64<scalar_t, 3> idata,
    const PackedTensorAccessor64<const scalar_t, 3> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int width1 = idata.size(2);
  const int width2 = odata.size(2);

  if (index < n) {
    const int w2 = index % width2;
    // special case: just copy
    if (width1 == width2) {
      const int w1 = w2;
      for (int n = 0; n < batchsize; n++) {
        for (int c = 0; c < channels; ++c) {
          const scalar_t val = odata[n][c][w1];
          idata[n][c][w2] = val;
        }
      }
      return;
    }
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
        const scalar_t d2val = odata[n][c][w2];
        fastAtomicAdd(
            idata, static_cast<scalar_t>(w0lambda * d2val), n, c, w1);
        fastAtomicAdd(
            idata, static_cast<scalar_t>(w1lambda * d2val), n, c, w1 + w1p);
      }
    }
  }
}


// Backward (adjoint) operation 1 <- 2 (accumulates)
// Unrolled version for upsample_linear1d_out_frame_backward
// This version exposes more parallelism by launching more threads
// and each thread does only one backward interpolation. As in the forward
// kernel, the launch site keeps the flat thread index within an int32.
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(512)
__global__ void upsample_linear1d_out_frame_backward_unrolled(
    const accscalar_t rwidth,
    const bool align_corners,
    PackedTensorAccessor64<scalar_t, 3> idata,
    const PackedTensorAccessor64<const scalar_t, 3> odata) {

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int width1 = idata.size(2);
  const int width2 = odata.size(2);

  const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
  const int num_total = batchsize * channels * width2;
  if (thread_id >= num_total) return;

  // Get a unique (n, c, w2) from thread_id
  const int n = thread_id / (channels * width2);
  const int c = (thread_id - n*(channels * width2)) / width2;
  const int w2 = thread_id - n*(channels * width2) - c*width2;

  // special case: just copy
  if (width1 == width2) {
    idata[n][c][w2] = odata[n][c][w2];
    return;
  }

  const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
      rwidth, w2, align_corners, /*cubic=*/false);
  const int w1 = w1r;
  const int w1p = (w1 < width1 - 1) ? 1 : 0;
  const accscalar_t w1lambda = w1r - w1;
  const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

  const scalar_t d2val = odata[n][c][w2];
  gpuAtomicAddNoReturn(&idata[n][c][w1], static_cast<scalar_t>(w0lambda * d2val));
  gpuAtomicAddNoReturn(
      &idata[n][c][w1 + w1p], static_cast<scalar_t>(w1lambda * d2val));
}

static void upsample_linear1d_out_cuda_template(
    const Tensor& output,
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales) {
  TensorArg input_arg{input, "input", 1}, output_arg{output, "output", 2};
  checkAllSameGPU(__func__, {input_arg, output_arg});

  if (output.numel() == 0) {
    return;
  }

  int output_width = output_size[0];

  int input_width = input.size(2);

  AT_ASSERT(input_width > 0 && output_width > 0);

  const int num_kernels = output_width;
  const int num_threads = 512;
  const int num_blocks = ceil_div(num_kernels, num_threads);
  constexpr int num_blocks_threshold = 128;
      //at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // The unrolled kernels index one thread per output element with 32-bit math,
  // and on ROCm gridDim.x * blockDim.x must fit in uint32_t (the HSA AQL
  // dispatch packet stores grid_size_{x,y,z} as uint32_t). Both limits are
  // respected by only taking that path when the output fits in an int32, minus
  // the num_threads that ceil_div adds before dividing.
  const int64_t num_total = input.size(0) * input.size(1) * output_width;
  const bool use_unrolled = num_blocks < num_blocks_threshold &&
      num_total <= std::numeric_limits<int32_t>::max() - num_threads;

  // Use unrolled version if the number of blocks is small
  if (use_unrolled){

    AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_linear1d_out_frame_unrolled", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = input.packed_accessor64<const scalar_t, 3>();
        auto odata = output.packed_accessor64<scalar_t, 3>();

        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales);

        upsample_linear1d_out_frame_unrolled<scalar_t, accscalar_t>
            <<<ceil_div(static_cast<int>(num_total), num_threads),
               num_threads,
               0,
               stream>>>(rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
    return;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_linear1d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = input.packed_accessor64<const scalar_t, 3>();
        auto odata = output.packed_accessor64<scalar_t, 3>();

        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales);

        upsample_linear1d_out_frame<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads),
               num_threads,
               0,
               stream>>>(num_kernels, rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

static void upsample_linear1d_backward_out_cuda_template(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales) {
  TensorArg grad_output_arg{grad_output_, "grad_output_", 1},
      grad_input_arg{grad_input, "grad_input", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  int output_width = output_size[0];

  int input_width = input_size[2];

  Tensor grad_output = grad_output_.contiguous();

  grad_input.zero_();

  if (grad_input.numel() == 0 || grad_output.numel() == 0) {
    return;
  }

  const int num_kernels = output_width;
  const int num_threads = 512;
  const int num_blocks = ceil_div(num_kernels, num_threads);
  constexpr int num_blocks_threshold = 128;
      //at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // See the note on the forward launch: the unrolled kernels require the output
  // to fit in an int32 for both 32-bit indexing and the ROCm grid limit.
  const int64_t num_total = input_size[0] * input_size[1] * output_width;
  const bool use_unrolled = num_blocks < num_blocks_threshold &&
      num_total <= std::numeric_limits<int32_t>::max() - num_threads;

  // Use unrolled version if the number of blocks is small
  if (use_unrolled){
    AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output.scalar_type(), "upsample_linear1d_out_frame_backward_unrolled", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 3>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 3>();

        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales);

        upsample_linear1d_out_frame_backward_unrolled<scalar_t, accscalar_t>
            <<<ceil_div(static_cast<int>(num_total), num_threads),
               num_threads,
               0,
               stream>>>(rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
    return;
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output.scalar_type(), "upsample_linear1d_out_frame_backward", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 3>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 3>();

        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales);

        upsample_linear1d_out_frame_backward<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads),
               num_threads,
               0,
               stream>>>(num_kernels, rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

#ifndef USE_ROCM
static void upsample_linear1d_backward_out_cuda_template_deterministic(
    const Tensor& grad_input,
    const Tensor& grad_output_,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales) {
  TensorArg grad_input_arg{grad_input, "grad_input", 1},
      grad_output_arg{grad_output_, "grad_output_", 2};
  checkAllSameGPU(__func__, {grad_output_arg, grad_input_arg});

  const int64_t nbatch = input_size[0];
  const int64_t channels = input_size[1];

  if (grad_input.numel() == 0) {
    return;
  }

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

  TORCH_CHECK(
      output_size[0] <= std::numeric_limits<int>::max() &&
          input_size[2] <= std::numeric_limits<int>::max(),
      "upsample_linear1d_backward: width exceeds ", std::numeric_limits<int>::max());
  const int output_width = static_cast<int>(output_size[0]);
  const int input_width = static_cast<int>(input_size[2]);

  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output_.scalar_type(), "upsample_linear1d_backward_gather", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales);
        // A zero scale means a single output at source position 0; keep the
        // reciprocal finite so the device side can rely on it.
        const LinearScale<accscalar_t> width_scale{
            rwidth, rwidth > 0 ? 1 / rwidth : 1};

        Tensor grad_input_c = grad_input.is_contiguous()
            ? grad_input
            : at::empty(grad_input.sizes(), grad_input.options());
        Tensor grad_output = grad_output_.contiguous();

        const int64_t nc = nbatch * channels;
        const size_t num_input_elements = static_cast<size_t>(nc) * input_width;
        const size_t num_blocks = std::min(
            ceil_div(num_input_elements, static_cast<size_t>(num_threads)),
            static_cast<size_t>(
                at::cuda::getCurrentDeviceProperties()->maxGridSize[0]));

        if (canUse32BitIndexMath(grad_input_c) &&
            canUse32BitIndexMath(grad_output)) {
          upsample_linear1d_backward_gather_out_frame<
              scalar_t, accscalar_t, int32_t>
              <<<num_blocks, num_threads, 0, stream>>>(
                  static_cast<int32_t>(nc),
                  input_width,
                  output_width,
                  width_scale,
                  align_corners,
                  grad_input_c.mutable_data_ptr<scalar_t>(),
                  grad_output.const_data_ptr<scalar_t>());
        } else {
          upsample_linear1d_backward_gather_out_frame<
              scalar_t, accscalar_t, int64_t>
              <<<num_blocks, num_threads, 0, stream>>>(
                  nc,
                  input_width,
                  output_width,
                  width_scale,
                  align_corners,
                  grad_input_c.mutable_data_ptr<scalar_t>(),
                  grad_output.const_data_ptr<scalar_t>());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (!grad_input.is_contiguous()) {
          grad_input.copy_(grad_input_c);
        }
      });
}
#endif

} // namespace

TORCH_IMPL_FUNC(upsample_linear1d_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales,
    const Tensor& output
) {
  upsample_linear1d_out_cuda_template(output, input, output_size, align_corners, scales);
}

TORCH_IMPL_FUNC(upsample_linear1d_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales,
    const Tensor& grad_input
) {
#ifdef USE_ROCM
  // See Note [Writing Nondeterministic Operations]
  // Nondeterministic because of atomicAdd usage
  globalContext().alertNotDeterministic("upsample_linear1d_backward_out_cuda");
  upsample_linear1d_backward_out_cuda_template(
      grad_input, grad_output, output_size, input_size, align_corners, scales);
#else
  // See Note [Enabling Deterministic Operations]
  // Use alternate implementation which avoids atomicAdd
  if (globalContext().deterministicAlgorithms()) {
    upsample_linear1d_backward_out_cuda_template_deterministic(
        grad_input, grad_output, output_size, input_size, align_corners, scales);
  } else {
    upsample_linear1d_backward_out_cuda_template(
        grad_input, grad_output, output_size, input_size, align_corners, scales);
  }
#endif
}

} // namespace at::native
