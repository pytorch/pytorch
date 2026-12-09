#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <cmath>
#include <limits>
#include <ATen/core/Tensor.h>
#include <ATen/AccumulateType.h>
#include <ATen/ceil_div.h>
#include <ATen/Dispatch.h>
#include <ATen/TensorUtils.h>
#include <ATen/Utils.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/UpSample.cuh>
#include <c10/util/irange.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty_like.h>
#include <ATen/ops/upsample_bicubic2d_native.h>
#include <ATen/ops/upsample_bicubic2d_backward_native.h>
#endif

namespace at::native {
namespace {

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_out_frame(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  // Special case: input and output are the same size, just copy
  const int output_x = index % output_width;
  const int output_y = index / output_width;

  if (input_height == output_height && input_width == output_width) {
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; c++) {
        const scalar_t val = idata[n][c][output_y][output_x];
        odata[n][c][output_y][output_x] = val;
      }
    }
    return;
  }

  // Interpolation kernel
  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int in_x = floorf(real_x);
  accscalar_t t_x = real_x - in_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int in_y = floorf(real_y);
  accscalar_t t_y = real_y - in_y;

  for (int n = 0; n < batchsize; n++) {
    for (int c = 0; c < channels; c++) {
      accscalar_t coefficients[4];

      for (int k = 0; k < 4; k++) {
        coefficients[k] = cubic_interp1d(
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x - 1),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 0),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 1),
            upsample_get_value_bounded<scalar_t>(
                idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 2),
            t_x);
      }

      odata[n][c][output_y][output_x] = static_cast<scalar_t>(cubic_interp1d(
          coefficients[0],
          coefficients[1],
          coefficients[2],
          coefficients[3],
          t_y));
    }
  }
}

// Parallelized across batch*channels via blockIdx.z.
// Faster than upsample_bicubic2d_out_frame when the output spatial size is
// small (e.g. Kimi K2.5 position embeddings: 64x64 to 74x74 with 1152 channels).
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_out_frame_parallel(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 4> idata,
    PackedTensorAccessor64<scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  const int output_x = index % output_width;
  const int output_y = index / output_width;

  if (input_height == output_height && input_width == output_width) {
    for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
      int n = i / channels;
      int c = i % channels;
      const scalar_t val = idata[n][c][output_y][output_x];
      odata[n][c][output_y][output_x] = val;
    }
    return;
  }

  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int in_x = floorf(real_x);
  accscalar_t t_x = real_x - in_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int in_y = floorf(real_y);
  accscalar_t t_y = real_y - in_y;

  for (int i = blockIdx.z; i < batchsize * channels; i += gridDim.z) {
    int n = i / channels;
    int c = i % channels;
    accscalar_t coefficients[4];

    for (const auto k : c10::irange(4)) {
      coefficients[k] = cubic_interp1d(
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x - 1),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 0),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 1),
          upsample_get_value_bounded<scalar_t>(
              idata, n, c, input_height, input_width, in_y - 1 + k, in_x + 2),
          t_x);
    }

    odata[n][c][output_y][output_x] = static_cast<scalar_t>(cubic_interp1d(
        coefficients[0],
        coefficients[1],
        coefficients[2],
        coefficients[3],
        t_y));
  }
}

// Compiled out on ROCm; see upsample_bicubic2d_backward_out_cuda.
#ifndef USE_ROCM
constexpr int kBicubicGatherChTile = 4;
constexpr int kBicubicGatherMaxCachedW = 16;

template <typename coord_t>
__device__ __forceinline__ void compute_bicubic_output_range_typed(
    const int input_pos,
    const int input_size,
    const coord_t scale,
    const int output_size,
    const bool align_corners,
    const int pad,
    int& min_output,
    int& max_output) {
  const coord_t half = static_cast<coord_t>(0.5);
  const coord_t pad_coord = static_cast<coord_t>(pad);

  if (input_pos == 0) {
    min_output = 0;
  } else {
    const coord_t lo_real = static_cast<coord_t>(input_pos - 2);
    const coord_t lo =
        align_corners ? lo_real / scale : (lo_real + half) / scale - half;
    if (lo <= pad_coord) {
      min_output = 0;
    } else if (lo >= static_cast<coord_t>(output_size) + pad_coord) {
      min_output = output_size;
    } else {
      min_output = static_cast<int>(std::floor(lo) - pad_coord);
    }
  }

  if (input_pos == input_size - 1) {
    max_output = output_size - 1;
  } else {
    const coord_t hi_real = static_cast<coord_t>(input_pos + 2);
    const coord_t hi =
        align_corners ? hi_real / scale : (hi_real + half) / scale - half;
    if (hi < -pad_coord) {
      max_output = -1;
    } else if (hi >= static_cast<coord_t>(output_size - 1 - pad)) {
      max_output = output_size - 1;
    } else {
      max_output = static_cast<int>(std::ceil(hi)) + pad;
    }
  }
}

// Output coordinate range [min_output, max_output] whose 4-tap clamped cubic
// footprint can include input_pos. Uses accscalar_t for normal sizes (< 2^22)
// and double with widened padding above 2^22; filtered below by exact taps.
template <typename accscalar_t>
__device__ __forceinline__ void compute_bicubic_output_range(
    const int input_pos,
    const int input_size,
    const accscalar_t scale,
    const int output_size,
    const bool align_corners,
    int& min_output,
    int& max_output) {
  if (input_size == 1) {
    min_output = 0;
    max_output = output_size - 1;
    return;
  }

  if (!::isfinite(scale) || scale <= static_cast<accscalar_t>(0)) {
    const bool scan = !::isfinite(scale) || input_pos <= 2;
    min_output = scan ? 0 : 1;
    max_output = scan ? output_size - 1 : 0;
    return;
  }

  // Use accscalar_t (float32) for normal output sizes (< 2^22), where the +/-1
  // pad always has >=1 spare pixel and avoids slow FP64 division on GPU.
  if (output_size < (1 << 22)) {
    compute_bicubic_output_range_typed<accscalar_t>(
        input_pos,
        input_size,
        scale,
        output_size,
        align_corners,
        /*pad=*/1,
        min_output,
        max_output);
    return;
  }

  const int pad = 1 + (output_size >> 23);
  compute_bicubic_output_range_typed<double>(
      input_pos,
      input_size,
      static_cast<double>(scale),
      output_size,
      align_corners,
      pad,
      min_output,
      max_output);
}

template <typename accscalar_t>
__device__ __forceinline__ accscalar_t compute_bicubic_interior_weight(
    const int input_pos,
    const accscalar_t scale,
    const int output_pos,
    const bool align_corners,
    bool& participates) {
  const accscalar_t real_pos = area_pixel_compute_source_index<accscalar_t>(
      scale, output_pos, align_corners, /*cubic=*/true);
  if (!::isfinite(real_pos)) {
    participates = false;
    return static_cast<accscalar_t>(0);
  }

  const accscalar_t floored = std::floor(real_pos);
  if (floored < static_cast<accscalar_t>(input_pos - 2) ||
      floored > static_cast<accscalar_t>(input_pos + 1)) {
    participates = false;
    return static_cast<accscalar_t>(0);
  }

  const int base = static_cast<int>(floored);
  const int k = input_pos - base + 1;
  if (k < 0 || k > 3) {
    participates = false;
    return static_cast<accscalar_t>(0);
  }

  participates = true;
  accscalar_t coeffs[4];
  get_cubic_upsampling_coefficients<accscalar_t>(coeffs, real_pos - floored);
  return coeffs[k];
}

// Weights of output_pos's taps that clamp onto input_pos; returns count (0-4).
// Clamps floor(real_pos) in int64_t so base - 1 and base + 2 never overflow.
template <typename accscalar_t>
__device__ __forceinline__ int compute_bicubic_border_taps(
    const int input_pos,
    const int input_size,
    const accscalar_t scale,
    const int output_pos,
    const bool align_corners,
    accscalar_t tap_weights[4]) {
  const accscalar_t real_pos = area_pixel_compute_source_index<accscalar_t>(
      scale, output_pos, align_corners, /*cubic=*/true);
  if (!::isfinite(real_pos)) {
    if (real_pos > static_cast<accscalar_t>(0)) {
      if (input_pos == input_size - 1) {
        tap_weights[0] = tap_weights[1] = tap_weights[2] = tap_weights[3] =
            std::numeric_limits<accscalar_t>::quiet_NaN();
        return 4;
      }
      return 0;
    }

    if (input_pos == 0) {
      tap_weights[0] = tap_weights[1] = tap_weights[2] = tap_weights[3] =
          std::numeric_limits<accscalar_t>::quiet_NaN();
      return 4;
    }
    return 0;
  }

  const accscalar_t floored = std::floor(real_pos);
  int64_t base;
  if (floored > static_cast<accscalar_t>(input_size + 1)) {
    base = static_cast<int64_t>(input_size) + 2;
  } else if (floored < static_cast<accscalar_t>(-3)) {
    base = -3;
  } else {
    base = static_cast<int64_t>(floored);
  }

  const int64_t max_idx = static_cast<int64_t>(input_size - 1);
  const int64_t lo_tap = max(min(base - 1, max_idx), int64_t{0});
  const int64_t hi_tap = max(min(base + 2, max_idx), int64_t{0});
  if (input_pos < lo_tap || input_pos > hi_tap) {
    return 0;
  }

  accscalar_t coeffs[4];
  get_cubic_upsampling_coefficients<accscalar_t>(coeffs, real_pos - floored);
  int count = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int64_t clamped = max(min(base - 1 + k, max_idx), int64_t{0});
    if (clamped == input_pos) {
      tap_weights[count++] = coeffs[k];
    }
  }
  return count;
}

// TODO: each thread loops over both output axes (O(scale_h * scale_w)), so
// deterministic calls past 1024x input area fall back to the decomposition in
// F.interpolate. A separable two-pass gather (W into [N, C, H_out, W_in], then
// H) would cap per-thread work to one axis; UpSampleBilinear2d.cu shares this.
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(256)
__global__ void upsample_bicubic2d_backward_gather_out_frame(
    const size_t nc,
    const int input_height,
    const int input_width,
    const int output_height,
    const int output_width,
    const accscalar_t rheight,
    const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata,
    const scalar_t* __restrict__ odata) {
  const size_t input_plane = static_cast<size_t>(input_height) * input_width;
  const size_t output_plane = static_cast<size_t>(output_height) * output_width;
  const size_t nc_tiles =
      (nc + kBicubicGatherChTile - 1) / kBicubicGatherChTile;
  const size_t total_work = nc_tiles * input_plane;

  for (size_t index = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
       index < total_work;
       index += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const size_t spatial = index % input_plane;
    const size_t nc_base = (index / input_plane) * kBicubicGatherChTile;
    const int iw = spatial % input_width;
    const int ih = spatial / input_width;

    int h2_min, h2_max, w2_min, w2_max;
    compute_bicubic_output_range<accscalar_t>(
        ih, input_height, rheight, output_height, align_corners, h2_min, h2_max);
    compute_bicubic_output_range<accscalar_t>(
        iw, input_width, rwidth, output_width, align_corners, w2_min, w2_max);

    const int n_ch = static_cast<int>(
        min(static_cast<size_t>(kBicubicGatherChTile), nc - nc_base));
    accscalar_t grad_sum[kBicubicGatherChTile] = {};

    // Interior pixels have at most one tap per axis; border pixels can have
    // multiple clamped taps, which must be added separately to preserve
    // IEEE-754 non-finite (Inf * 0 = NaN) behavior matching CPU/scatter.
    const bool is_interior =
        (ih > 0 && ih < input_height - 1 && iw > 0 && iw < input_width - 1);
    const bool cache_w =
        is_interior && (w2_max - w2_min + 1) <= kBicubicGatherMaxCachedW;

    int w2_idx[kBicubicGatherMaxCachedW];
    accscalar_t wx_cache[kBicubicGatherMaxCachedW];
    int n_w = 0;

    if (cache_w) {
      // wx depends only on (iw, w2): compute it once per thread (interior fast path).
      for (int w2 = w2_min; w2 <= w2_max; ++w2) {
        bool x_part = false;
        const accscalar_t wx = compute_bicubic_interior_weight<accscalar_t>(
            iw, rwidth, w2, align_corners, x_part);
        if (x_part) {
          w2_idx[n_w] = w2;
          wx_cache[n_w] = wx;
          ++n_w;
        }
      }

      if (n_w > 0) {
        for (int h2 = h2_min; h2 <= h2_max; ++h2) {
          bool y_part = false;
          const accscalar_t wy = compute_bicubic_interior_weight<accscalar_t>(
              ih, rheight, h2, align_corners, y_part);
          if (!y_part) {
            continue;
          }

          const size_t row_off = static_cast<size_t>(h2) * output_width;
          for (int wi = 0; wi < n_w; ++wi) {
            const accscalar_t weight = wy * wx_cache[wi];
            const size_t out_off =
                nc_base * output_plane + row_off + w2_idx[wi];
            if (n_ch == kBicubicGatherChTile) {
#pragma unroll
              for (int c = 0; c < kBicubicGatherChTile; ++c) {
                grad_sum[c] += weight *
                    static_cast<accscalar_t>(odata[out_off + c * output_plane]);
              }
            } else {
              for (int c = 0; c < n_ch; ++c) {
                grad_sum[c] += weight *
                    static_cast<accscalar_t>(odata[out_off + c * output_plane]);
              }
            }
          }
        }
      }
    } else {
      for (int h2 = h2_min; h2 <= h2_max; ++h2) {
        accscalar_t wy_taps[4];
        const int ny = compute_bicubic_border_taps<accscalar_t>(
            ih, input_height, rheight, h2, align_corners, wy_taps);
        if (ny == 0) {
          continue;
        }

        const size_t row_off = static_cast<size_t>(h2) * output_width;
        for (int w2 = w2_min; w2 <= w2_max; ++w2) {
          accscalar_t wx_taps[4];
          const int nx = compute_bicubic_border_taps<accscalar_t>(
              iw, input_width, rwidth, w2, align_corners, wx_taps);
          if (nx == 0) {
            continue;
          }

          const size_t out_off = nc_base * output_plane + row_off + w2;
          if (ny == 1 && nx == 1) {
            const accscalar_t weight = wy_taps[0] * wx_taps[0];
            for (int c = 0; c < n_ch; ++c) {
              grad_sum[c] += weight *
                  static_cast<accscalar_t>(odata[out_off + c * output_plane]);
            }
          } else {
            for (int c = 0; c < n_ch; ++c) {
              const accscalar_t out_val =
                  static_cast<accscalar_t>(odata[out_off + c * output_plane]);
              for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                  grad_sum[c] += (out_val * wy_taps[iy]) * wx_taps[ix];
                }
              }
            }
          }
        }
      }
    }

    const size_t in_off = nc_base * input_plane + spatial;
    for (int c = 0; c < n_ch; ++c) {
      idata[in_off + c * input_plane] = static_cast<scalar_t>(grad_sum[c]);
    }
  }
}

static void upsample_bicubic2d_backward_out_cuda_template_gather(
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

  TORCH_CHECK(
      output_size[0] <= std::numeric_limits<int>::max() &&
          output_size[1] <= std::numeric_limits<int>::max() &&
          input_size[2] <= std::numeric_limits<int>::max() &&
          input_size[3] <= std::numeric_limits<int>::max(),
      "upsample_bicubic2d_backward_gather requires spatial dimensions <= INT_MAX, got output=",
      output_size,
      " input=",
      input_size);

  const int output_height = static_cast<int>(output_size[0]);
  const int output_width = static_cast<int>(output_size[1]);
  const int64_t nbatch = input_size[0];
  const int64_t channels = input_size[1];
  const int input_height = static_cast<int>(input_size[2]);
  const int input_width = static_cast<int>(input_size[3]);

  if (grad_input.numel() == 0) {
    return;
  }

  if (grad_output_.sizes() == grad_input.sizes()) {
    grad_input.copy_(grad_output_);
    return;
  }

  const auto* properties = at::cuda::getCurrentDeviceProperties();
  const int num_threads = std::min(properties->maxThreadsPerBlock, 256);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output_.scalar_type(), "upsample_bicubic2d_backward_gather", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        Tensor grad_input_c = grad_input.is_contiguous()
            ? grad_input
            : at::empty_like(grad_input, at::MemoryFormat::Contiguous);
        Tensor grad_output = grad_output_.contiguous();

        const size_t nc =
            static_cast<size_t>(nbatch) * static_cast<size_t>(channels);
        const size_t nc_tiles =
            ceil_div(nc, static_cast<size_t>(kBicubicGatherChTile));
        const size_t work_items =
            nc_tiles * static_cast<size_t>(input_height) * input_width;
        const size_t num_blocks = std::min(
            ceil_div(work_items, static_cast<size_t>(num_threads)),
            static_cast<size_t>(properties->maxGridSize[0]));
        upsample_bicubic2d_backward_gather_out_frame<scalar_t, accscalar_t>
            <<<num_blocks, num_threads, 0, stream>>>(
                nc,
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
#endif

// Backward (adjoint) operation 1 <- 2 (accumulates)
template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(1024)
__global__ void upsample_bicubic2d_backward_out_frame(
    const int num_elements,
    const accscalar_t height_scale,
    const accscalar_t width_scale,
    const bool align_corners,
    PackedTensorAccessor64<scalar_t, 4> idata,
    const PackedTensorAccessor64<const scalar_t, 4> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int input_height = idata.size(2);
  const int input_width = idata.size(3);
  const int output_height = odata.size(2);
  const int output_width = odata.size(3);

  if (index >= num_elements) {
    return;
  }

  const int output_x = index % output_width;
  const int output_y = index / output_width;
  // special case: output_xust copy
  if (input_height == output_height && input_width == output_width) {
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; ++c) {
        const scalar_t val = odata[n][c][output_y][output_x];
        idata[n][c][output_y][output_x] = val;
      }
    }
    return;
  }

  accscalar_t real_x = area_pixel_compute_source_index(
      width_scale, output_x, align_corners, /*cubic=*/true);
  int input_x = floorf(real_x);
  accscalar_t t_x = real_x - input_x;

  accscalar_t real_y = area_pixel_compute_source_index(
      height_scale, output_y, align_corners, /*cubic=*/true);
  int input_y = floorf(real_y);
  accscalar_t t_y = real_y - input_y;

  accscalar_t x_coeffs[4];
  accscalar_t y_coeffs[4];

  get_cubic_upsampling_coefficients(x_coeffs, t_x);
  get_cubic_upsampling_coefficients(y_coeffs, t_y);

  for (int n = 0; n < batchsize; n++) {
    for (int c = 0; c < channels; ++c) {
      scalar_t out_value = odata[n][c][output_y][output_x];
      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          upsample_increment_value_bounded<scalar_t, accscalar_t>(
              idata,
              n,
              c,
              input_height,
              input_width,
              input_y - 1 + i,
              input_x - 1 + j,
              out_value * y_coeffs[i] * x_coeffs[j]);
        }
      }
    }
  }
}

static void upsample_bicubic2d_out_cuda_template(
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

  int input_height = input.size(2);
  int input_width = input.size(3);

  const int num_output_elements = output_height * output_width;
  const int max_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);

  // Launch kernel
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_bicubic2d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = input.packed_accessor64<const scalar_t, 4>();
        auto odata = output.packed_accessor64<scalar_t, 4>();

        // Get scaling factors
        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        const int num_blocks = ceil_div(num_output_elements, max_threads);

        // For small output spatial sizes the original kernel underutilizes
        // the GPU because it loops over batch*channels sequentially.
        // The parallel variant spreads that work across blockIdx.z instead.
        // Threshold of 18432 covers all VLM position embedding resizing
        // shapes (up to ~130x130 grids from 2048x2048 images) while
        // staying well below the crossover point where the original
        // kernel catches up (~65k+ output elements).
        if (num_output_elements <= 18432 && input.size(0) * input.size(1) > 0) {
          int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
          int grid_z = std::min<int>(maxGridSize[2],
                                     input.size(0) * input.size(1));
          dim3 grid(num_blocks, 1, grid_z);
          upsample_bicubic2d_out_frame_parallel<scalar_t, accscalar_t>
              <<<grid, max_threads, 0, stream>>>(
                  num_output_elements,
                  rheight,
                  rwidth,
                  align_corners,
                  idata,
                  odata);
        } else {
          upsample_bicubic2d_out_frame<scalar_t, accscalar_t>
              <<<num_blocks, max_threads, 0, stream>>>(
                  num_output_elements,
                  rheight,
                  rwidth,
                  align_corners,
                  idata,
                  odata);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

static void upsample_bicubic2d_backward_out_cuda_template(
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

  int input_height = input_size[2];
  int input_width = input_size[3];

  Tensor grad_output = grad_output_.contiguous();

  grad_input.zero_();

  const int num_kernels = output_height * output_width;
  const int num_threads = std::min(
      at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, 1024);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      grad_output.scalar_type(), "upsample_bicubic2d_backward_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;

        auto idata = grad_input.packed_accessor64<scalar_t, 4>();
        auto odata = grad_output.packed_accessor64<const scalar_t, 4>();

        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(
            input_height, output_height, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
            input_width, output_width, align_corners, scales_w);

        upsample_bicubic2d_backward_out_frame<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads),
               num_threads,
               0,
               stream>>>(
                num_kernels, rheight, rwidth, align_corners, idata, odata);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

} // namespace

TORCH_IMPL_FUNC(upsample_bicubic2d_out_cuda) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& output) {
  upsample_bicubic2d_out_cuda_template(output, input, output_size, align_corners, scales_h, scales_w);
}

TORCH_IMPL_FUNC(upsample_bicubic2d_backward_out_cuda) (
    const Tensor& grad_output,
    IntArrayRef output_size,
    IntArrayRef input_size,
    bool align_corners,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    const Tensor& grad_input) {
  // TODO: enable the gather on ROCm after building and timing it there. Until
  // then ROCm keeps the scatter, and interpolate uses the decomposition in
  // deterministic mode.
#ifndef USE_ROCM
  // Gather backward is deterministic (zero atomics) and parallelizes across
  // N*C*H_in*W_in. Always use it in deterministic mode. In default mode, use
  // it where it beats the atomic scatter:
  // - fp16/bf16, up to 16x the input area: their atomics are slow.
  // - fp32/fp64, up to 4x the area and 16x per axis, with >= 64 channels.
  //   Each scatter thread loops over all N*C planes, so from 64 channels the
  //   gather wins at every batch size. The gate reads channels only, so the
  //   batch size never changes the kernel.
  const double out_h = output_size[0];
  const double out_w = output_size[1];
  const double in_h = input_size[2];
  const double in_w = input_size[3];
  const double area_ratio = (out_h * out_w) / (in_h * in_w);
  const bool is_low_prec = grad_output.scalar_type() == at::ScalarType::Half ||
      grad_output.scalar_type() == at::ScalarType::BFloat16;
  const bool gather_wins = is_low_prec
      ? area_ratio <= 16.0
      : (area_ratio <= 4.0 && out_h <= 16.0 * in_h && out_w <= 16.0 * in_w &&
         input_size[1] >= 64);
  if (globalContext().deterministicAlgorithms() || gather_wins) {
    upsample_bicubic2d_backward_out_cuda_template_gather(
        grad_input, grad_output, output_size, input_size, align_corners, scales_h, scales_w);
    return;
  }
#endif
  // See Note [Writing Nondeterministic Operations]
  // Nondeterministic because of atomicAdd usage
  globalContext().alertNotDeterministic("upsample_bicubic2d_backward_out_cuda");
  upsample_bicubic2d_backward_out_cuda_template(
      grad_input,
      grad_output,
      output_size,
      input_size,
      align_corners,
      scales_h,
      scales_w);
}

} // namespace at::native
