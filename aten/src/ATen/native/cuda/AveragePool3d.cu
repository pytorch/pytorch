#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/KernelUtils.h>
#include <ATen/native/Pool.h>
#include <c10/macros/Macros.h>
#include <c10/util/safe_conv.h>
#include <ATen/cuda/detail/IndexUtils.cuh>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <ATen/cuda/detail/TensorInfo.cuh>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/avg_pool3d_native.h>
#include <ATen/ops/avg_pool3d_backward_native.h>
#endif

#include <limits>
#include <type_traits>


namespace at::native {
namespace {

__device__ inline int min(int a, int b) {
  return a <= b ? a : b;
}

__device__ inline int max(int a, int b) {
  return a >= b ? a : b;
}

template <typename scalar_t, typename accscalar_t>
__global__ void avg_pool3d_cuda_update_output(
  PackedTensorAccessor64<const scalar_t, 4> input,
  PackedTensorAccessor64<scalar_t, 4> output,
  int kT, int kH, int kW,
  int dT, int dH, int dW,
  int padT, int padH, int padW,
  bool count_include_pad,
  int offsetZ, int divisor_override)
{
  int oCol   = blockIdx.x * blockDim.x + threadIdx.x;
  int oRow   = blockIdx.y * blockDim.y + threadIdx.y;
  int oFrame = (blockIdx.z + offsetZ) % output.size(1); // output frame/time
  int slice  = (blockIdx.z + offsetZ) / output.size(1); // output slice/feature

  if (oRow < output.size(2) && oCol < output.size(3))
  {
    accscalar_t sum = 0.0;

    int tstart = oFrame * dT - padT;
    int hstart = oRow   * dH - padH;
    int wstart = oCol   * dW - padW;
    int tend = min(tstart + kT, input.size(1) + padT);
    int hend = min(hstart + kH, input.size(2) + padH);
    int wend = min(wstart + kW, input.size(3) + padW);
    int pool_size = (tend - tstart) * (hend - hstart) * (wend - wstart);
    tstart = max(tstart, 0);
    hstart = max(hstart, 0);
    wstart = max(wstart, 0);
    tend = min(tend, input.size(1));
    hend = min(hend, input.size(2));
    wend = min(wend, input.size(3));

    if (tstart >= tend || hstart >= hend || wstart >= wend) {
      output[slice][oFrame][oRow][oCol] = scalar_t(0);
      return;
    }

    accscalar_t divide_factor;
    if (divisor_override) {
      divide_factor = static_cast<accscalar_t>(divisor_override);
    } else {
      if(count_include_pad) {
        divide_factor = static_cast<accscalar_t>(pool_size);
      } else {
        divide_factor = static_cast<accscalar_t>((tend - tstart) * (hend - hstart) * (wend - wstart));
      }
    }

    int ti, hi, wi;
    for (ti = tstart; ti < tend; ++ti)
    {
      for (hi = hstart; hi < hend; ++hi)
      {
        for (wi = wstart; wi < wend; ++wi)
        {
          const scalar_t val = input[slice][ti][hi][wi];
          sum += val;
        }
      }
    }

    output[slice][oFrame][oRow][oCol] = static_cast<scalar_t>(sum / divide_factor);
  }
}

// Inner-most loop size (kW) passed as template parameter for
// performance reasons.
//
template<int KERNEL_WIDTH, typename scalar_t, typename accscalar_t>
__global__ void avg_pool3d_cuda_update_output(
  PackedTensorAccessor64<const scalar_t, 4> input,
  PackedTensorAccessor64<scalar_t, 4> output,
  int kT, int kH,
  int dT, int dH, int dW,
  int padT, int padH, int padW,
  bool count_include_pad,
  int offsetZ, int divisor_override)
{
  int oCol   = blockIdx.x * blockDim.x + threadIdx.x;
  int oRow   = blockIdx.y * blockDim.y + threadIdx.y;
  int oFrame = (blockIdx.z + offsetZ) % output.size(1); // output frame/time
  int slice  = (blockIdx.z + offsetZ) / output.size(1); // output slice/feature

  if (oRow < output.size(2) && oCol < output.size(3))
  {
    accscalar_t sum = 0.0;

    int tstart = oFrame * dT - padT;
    int hstart = oRow   * dH - padH;
    int wstart = oCol   * dW - padW;
    int tend = min(tstart + kT, input.size(1) + padT);
    int hend = min(hstart + kH, input.size(2) + padH);
    int wend = min(wstart + KERNEL_WIDTH, input.size(3) + padW);
    int pool_size = (tend - tstart) * (hend - hstart) * (wend - wstart);
    tstart = max(tstart, 0);
    hstart = max(hstart, 0);
    wstart = max(wstart, 0);
    tend = min(tend, input.size(1));
    hend = min(hend, input.size(2));
    wend = min(wend, input.size(3));

    if (tstart >= tend || hstart >= hend || wstart >= wend) {
      output[slice][oFrame][oRow][oCol] = scalar_t(0);
      return;
    }

    accscalar_t divide_factor;
    if (divisor_override) {
      divide_factor = static_cast<accscalar_t>(divisor_override);
    } else {
      if(count_include_pad) {
        divide_factor = static_cast<accscalar_t>(pool_size);
      } else {
        divide_factor = static_cast<accscalar_t>((tend - tstart) * (hend - hstart) * (wend - wstart));
      }
    }

    int ti, hi, wi;
    for (ti = tstart; ti < tend; ++ti)
    {
      for (hi = hstart; hi < hend; ++hi)
      {
        for (wi = wstart; wi < wend; ++wi)
        {
          const scalar_t val = input[slice][ti][hi][wi];
          sum += val;
        }
      }
    }

    output[slice][oFrame][oRow][oCol] = static_cast<scalar_t>(sum / divide_factor);
  }
}

template <typename scalar_t, typename accscalar_t>
__global__ void avg_pool3d_single_backward_out_frame_stride1(
  PackedTensorAccessor64<const scalar_t, 4> gradOutput,
  PackedTensorAccessor64<scalar_t, 4> gradInput,
  int kT, int kH, int kW,
  accscalar_t normFactor,
  int offsetZ)
{
  int iCol   = blockIdx.x * blockDim.x + threadIdx.x;
  int iRow   = blockIdx.y * blockDim.y + threadIdx.y;
  int iFrame = (blockIdx.z + offsetZ) % gradInput.size(1); // input frame/time
  int slice  = (blockIdx.z + offsetZ) / gradInput.size(1); // input slice/feature

  // guard against over-tiled threads
  if (iRow < gradInput.size(2) && iCol < gradInput.size(3))
  {
    accscalar_t sum = 0.0;
    const scalar_t *gOut = &gradOutput[slice][max(0, iFrame - kT + 1)]
      [max(0, iRow - kH + 1)][max(0, iCol - kW + 1)];
    int frameOffset = 0;
    for (int oFrame  = max(0, iFrame - kT + 1);
         oFrame < min(iFrame + 1, gradOutput.size(1));
         ++oFrame)
    {
      int rowOffset = frameOffset;
      for (int oRow = max(0, iRow - kH + 1);
           oRow < min(iRow + 1, gradOutput.size(2));
           ++oRow)
      {
        int colOffset = rowOffset;
        for (int oCol = max(0, iCol - kW + 1);
             oCol < min(iCol + 1, gradOutput.size(3));
             ++oCol)
        {
          sum += gOut[colOffset];
          ++colOffset;
        }
        rowOffset += gradOutput.size(3);
      }
      frameOffset += gradOutput.size(2) * gradOutput.size(3);
    }
    gradInput[slice][iFrame][iRow][iCol] = static_cast<scalar_t>(sum * normFactor);
  }
}

// Output o covers inputs [o * d - pad, o * d - pad + k). For an input index
// 0 <= i < isize, the covering outputs are [first_covering_output, last_covering_output].
__device__ __forceinline__ int first_covering_output(int i, int k, int d, int pad) {
  const int x = i + pad - k;  // need o * d > x
  return x < 0 ? 0 : x / d + 1;
}

__device__ __forceinline__ int last_covering_output(int i, int d, int pad, int osize) {
  return min((i + pad) / d, osize - 1);  // need o * d <= i + pad
}

// Backward for overlapping windows with 64-bit indexing (tensors with more than
// INT32_MAX elements; see avg_pool3d_cuda_update_grad_input_gather_fast for the
// common case): one thread per gradInput element gathers every gradOutput
// element whose window covers it, in a fixed order, accumulating in
// accscalar_t. No atomics.
template <typename scalar_t, typename accscalar_t>
__global__ void avg_pool3d_cuda_update_grad_input_gather(
  PackedTensorAccessor64<const scalar_t, 4> gradOutput,
  PackedTensorAccessor64<scalar_t, 4> gradInput,
  int kT, int kH, int kW,
  int dT, int dH, int dW,
  int padT, int padH, int padW,
  bool count_include_pad, int64_t offsetZ,
  bool uniform_divisor, accscalar_t hoisted_divide_factor)
{
  const int iCol = blockIdx.x * blockDim.x + threadIdx.x;
  const int iRow = blockIdx.y * blockDim.y + threadIdx.y;
  const int64_t plane = blockIdx.z + offsetZ;
  const int iFrame = plane % gradInput.size(1); // input frame/time
  const int64_t slice = plane / gradInput.size(1); // input slice/feature

  // guard against over-tiled threads
  if (iRow >= gradInput.size(2) || iCol >= gradInput.size(3)) {
    return;
  }

  const int isizeT = gradInput.size(1);
  const int isizeH = gradInput.size(2);
  const int isizeW = gradInput.size(3);

  const int oT0 = first_covering_output(iFrame, kT, dT, padT);
  const int oT1 = last_covering_output(iFrame, dT, padT, gradOutput.size(1));
  const int oH0 = first_covering_output(iRow, kH, dH, padH);
  const int oH1 = last_covering_output(iRow, dH, padH, gradOutput.size(2));
  const int oW0 = first_covering_output(iCol, kW, dW, padW);
  const int oW1 = last_covering_output(iCol, dW, padW, gradOutput.size(3));

  accscalar_t sum = 0;
  for (int oFrame = oT0; oFrame <= oT1; ++oFrame) {
    for (int oRow = oH0; oRow <= oH1; ++oRow) {
      for (int oCol = oW0; oCol <= oW1; ++oCol) {
        const accscalar_t grad =
            static_cast<accscalar_t>(gradOutput[slice][oFrame][oRow][oCol]);
        if (uniform_divisor) {
          sum += grad;
          continue;
        }
        // Same window and divisor arithmetic as the forward kernel.
        const int tstart = oFrame * dT - padT;
        const int hstart = oRow * dH - padH;
        const int wstart = oCol * dW - padW;
        const int tend = min(tstart + kT, isizeT + padT);
        const int hend = min(hstart + kH, isizeH + padH);
        const int wend = min(wstart + kW, isizeW + padW);
        accscalar_t divide_factor;
        if (count_include_pad) {
          divide_factor = static_cast<accscalar_t>(
              (tend - tstart) * (hend - hstart) * (wend - wstart));
        } else {
          divide_factor = static_cast<accscalar_t>(
              (min(tend, isizeT) - max(tstart, 0)) *
              (min(hend, isizeH) - max(hstart, 0)) *
              (min(wend, isizeW) - max(wstart, 0)));
        }
        sum += grad / divide_factor;
      }
    }
  }
  if (uniform_divisor) {
    sum /= hoisted_divide_factor;
  }
  gradInput[slice][iFrame][iRow][iCol] = static_cast<scalar_t>(sum);
}

// Divisor of window o along one dimension; the product over the three
// dimensions is exactly the forward kernel's divide_factor.
__device__ __forceinline__ int avg_pool3d_window_length(
    int o, int k, int d, int pad, int isize, bool count_include_pad) {
  const int start = o * d - pad;
  const int end = min(start + k, isize + pad);
  return count_include_pad ? end - start : min(end, isize) - max(start, 0);
}

template <typename accscalar_t>
__device__ __forceinline__ accscalar_t avg_pool3d_reciprocal(
    int len, int k, accscalar_t inv_k) {
  // Interior windows have the full length k; 1/k is precomputed (correctly
  // rounded, same value as computing it here).
  return len == k ? inv_k : accscalar_t(1) / static_cast<accscalar_t>(len);
}

constexpr int kAvgPool3dGatherVec = 4;  // gradInput elements per thread, along W

// Fast deterministic backward for overlapping windows (32-bit indexing).
// Each thread produces kAvgPool3dGatherVec consecutive gradInput elements of
// one row. Integer division uses precomputed IntDividers.
//
// NCOL > 0: the union of the covering output columns of the thread's elements
// fits in NCOL registers. Each column is first summed over every covering
// (frame, row) pair, then each element adds the columns that cover it. Every
// gradOutput element is loaded once per thread.
// NCOL == 0: any window width; each element loops over its covering outputs.
//
// The summation order is fixed, so the result is bitwise reproducible.
template <typename scalar_t, typename accscalar_t, bool UNIFORM, int NCOL>
C10_LAUNCH_BOUNDS_1(256)
__global__ void avg_pool3d_cuda_update_grad_input_gather_fast(
    const scalar_t* __restrict__ gradOutput,
    scalar_t* __restrict__ gradInput,
    int isizeT, int isizeH, int isizeW,
    int osizeT, int osizeH, int osizeW,
    int kT, int kH, int kW,
    int padT, int padH, int padW,
    at::cuda::detail::IntDivider<uint32_t> divT,
    at::cuda::detail::IntDivider<uint32_t> divH,
    at::cuda::detail::IntDivider<uint32_t> divW,
    at::cuda::detail::IntDivider<uint32_t> divGroupsW,
    at::cuda::detail::IntDivider<uint32_t> divSizeH,
    at::cuda::detail::IntDivider<uint32_t> divSizeT,
    int total, bool count_include_pad, accscalar_t inv_divide_factor,
    accscalar_t inv_kT, accscalar_t inv_kH, accscalar_t inv_kW)
{
  constexpr int VEC = kAvgPool3dGatherVec;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  // index = ((plane * isizeH) + iRow) * groupsW + group
  const auto qr = divGroupsW.divmod(index);
  const auto pr = divSizeH.divmod(qr.div);
  const auto st = divSizeT.divmod(pr.div);
  const int iCol0 = static_cast<int>(qr.mod) * VEC;
  const int iRow = pr.mod;
  const int plane = pr.div;
  const int slice = st.div;
  const int iFrame = st.mod;

  // Covering outputs: o * d - pad <= i < o * d - pad + k.
  auto first = [](int i, int k, int pad, const at::cuda::detail::IntDivider<uint32_t>& div) {
    const int x = i + pad - k;
    return x < 0 ? 0 : static_cast<int>(div.div(x)) + 1;
  };
  auto last = [](int i, int pad, int osize, const at::cuda::detail::IntDivider<uint32_t>& div) {
    return min(static_cast<int>(div.div(i + pad)), osize - 1);
  };
  const int dT = divT.divisor, dH = divH.divisor, dW = divW.divisor;
  const int oT0 = first(iFrame, kT, padT, divT), oT1 = last(iFrame, padT, osizeT, divT);
  const int oH0 = first(iRow, kH, padH, divH), oH1 = last(iRow, padH, osizeH, divH);
  int oW0[VEC], oW1[VEC];
#pragma unroll
  for (int v = 0; v < VEC; ++v) {
    const int iCol = min(iCol0 + v, isizeW - 1);
    oW0[v] = first(iCol, kW, padW, divW);
    oW1[v] = last(iCol, padW, osizeW, divW);
  }

  const int osizeHW = osizeH * osizeW;
  const scalar_t* gradOutputPlane = gradOutput + slice * osizeT * osizeHW;
  accscalar_t sum[VEC];
#pragma unroll
  for (int v = 0; v < VEC; ++v) {
    sum[v] = 0;
  }

  if constexpr (NCOL > 0) {
    const int colBegin = oW0[0];
    const int ncols = oW1[VEC - 1] - colBegin + 1;
    accscalar_t col[NCOL];
#pragma unroll
    for (int j = 0; j < NCOL; ++j) {
      col[j] = 0;
    }
    for (int oFrame = oT0; oFrame <= oT1; ++oFrame) {
      const accscalar_t wT = UNIFORM ? accscalar_t(1) : avg_pool3d_reciprocal(
          avg_pool3d_window_length(oFrame, kT, dT, padT, isizeT, count_include_pad), kT, inv_kT);
      for (int oRow = oH0; oRow <= oH1; ++oRow) {
        const scalar_t* row = gradOutputPlane + oFrame * osizeHW + oRow * osizeW + colBegin;
        const accscalar_t w = UNIFORM ? accscalar_t(1) : wT * avg_pool3d_reciprocal(
            avg_pool3d_window_length(oRow, kH, dH, padH, isizeH, count_include_pad), kH, inv_kH);
#pragma unroll
        for (int j = 0; j < NCOL; ++j) {
          if (j < ncols) {
            const accscalar_t g = static_cast<accscalar_t>(row[j]);
            col[j] = UNIFORM ? col[j] + g : col[j] + w * g;
          }
        }
      }
    }
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
#pragma unroll
      for (int j = 0; j < NCOL; ++j) {
        const int oCol = colBegin + j;
        if (oCol >= oW0[v] && oCol <= oW1[v]) {
          sum[v] += UNIFORM ? col[j] : col[j] * avg_pool3d_reciprocal(
              avg_pool3d_window_length(oCol, kW, dW, padW, isizeW, count_include_pad), kW, inv_kW);
        }
      }
    }
  } else {
    for (int oFrame = oT0; oFrame <= oT1; ++oFrame) {
      const accscalar_t wT = UNIFORM ? accscalar_t(1) : avg_pool3d_reciprocal(
          avg_pool3d_window_length(oFrame, kT, dT, padT, isizeT, count_include_pad), kT, inv_kT);
      for (int oRow = oH0; oRow <= oH1; ++oRow) {
        const scalar_t* row = gradOutputPlane + oFrame * osizeHW + oRow * osizeW;
        const accscalar_t w = UNIFORM ? accscalar_t(1) : wT * avg_pool3d_reciprocal(
            avg_pool3d_window_length(oRow, kH, dH, padH, isizeH, count_include_pad), kH, inv_kH);
        accscalar_t rowSum[VEC];
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          rowSum[v] = 0;
        }
        for (int oCol = oW0[0]; oCol <= oW1[VEC - 1]; ++oCol) {
          accscalar_t g = static_cast<accscalar_t>(row[oCol]);
          if (!UNIFORM) {
            g *= avg_pool3d_reciprocal(
                avg_pool3d_window_length(oCol, kW, dW, padW, isizeW, count_include_pad), kW, inv_kW);
          }
#pragma unroll
          for (int v = 0; v < VEC; ++v) {
            if (oCol >= oW0[v] && oCol <= oW1[v]) {
              rowSum[v] += g;
            }
          }
        }
#pragma unroll
        for (int v = 0; v < VEC; ++v) {
          sum[v] += UNIFORM ? rowSum[v] : w * rowSum[v];
        }
      }
    }
  }

  scalar_t* out = gradInput + (plane * isizeH + iRow) * isizeW + iCol0;
#pragma unroll
  for (int v = 0; v < VEC; ++v) {
    if (iCol0 + v < isizeW) {
      out[v] = static_cast<scalar_t>(UNIFORM ? sum[v] * inv_divide_factor : sum[v]);
    }
  }
}

template <typename scalar_t, typename accscalar_t>
__global__ void avg_pool3d_cuda_update_grad_input(
  PackedTensorAccessor64<const scalar_t, 4> gradOutput,
  PackedTensorAccessor64<scalar_t, 4> gradInput,
  int kT, int kH, int kW,
  int dT, int dH, int dW,
  int padT, int padH, int padW,
  bool count_include_pad, int offsetZ,
  bool uniform_divisor, accscalar_t hoisted_divide_factor)
{
  int oCol   = blockIdx.x * blockDim.x + threadIdx.x;
  int oRow   = blockIdx.y * blockDim.y + threadIdx.y;
  int oFrame = (blockIdx.z + offsetZ) % gradOutput.size(1); // gradOutput frame/time
  int slice  = (blockIdx.z + offsetZ) / gradOutput.size(1); // gradOutput slice/feature

  // guard against over-tiled threads
  if (oRow < gradOutput.size(2) && oCol < gradOutput.size(3))
  {
    int tstart = oFrame * dT - padT;
    int hstart = oRow   * dH - padH;
    int wstart = oCol   * dW - padW;
    int tend = min(tstart + kT, gradInput.size(1) + padT);
    int hend = min(hstart + kH, gradInput.size(2) + padH);
    int wend = min(wstart + kW, gradInput.size(3) + padW);
    // The clamp below bounds the scatter loop, so it stays. When the divisor is
    // uniform across every window (see the host-side flag) it is hoisted in and
    // we skip the per-thread pool_size / clamped-volume arithmetic.
    accscalar_t divide_factor;
    if (uniform_divisor) {
      divide_factor = hoisted_divide_factor;
    } else if (count_include_pad) {
      divide_factor = static_cast<accscalar_t>(
          (tend - tstart) * (hend - hstart) * (wend - wstart));
    } else {
      divide_factor = static_cast<accscalar_t>(
          (min(tend, gradInput.size(1)) - max(tstart, 0)) *
          (min(hend, gradInput.size(2)) - max(hstart, 0)) *
          (min(wend, gradInput.size(3)) - max(wstart, 0)));
    }
    tstart = max(tstart, 0);
    hstart = max(hstart, 0);
    wstart = max(wstart, 0);
    tend = min(tend, gradInput.size(1));
    hend = min(hend, gradInput.size(2));
    wend = min(wend, gradInput.size(3));

    scalar_t val = static_cast<scalar_t>(
      static_cast<accscalar_t>(gradOutput[slice][oFrame][oRow][oCol]) / divide_factor);
    for (int iFrame = tstart; iFrame < tend; ++iFrame)
    {
      for (int iRow = hstart; iRow < hend; ++iRow)
      {
        for (int iCol = wstart; iCol < wend; ++iCol)
        {
          gradInput[slice][iFrame][iRow][iCol] = val;
        }
      }
    }
  }
}

} // anonymous namespace

#define LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(KW) case KW:      \
  avg_pool3d_cuda_update_output<KW, scalar_t, accscalar_t>  \
    <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>( \
       work_input.packed_accessor64<const scalar_t, 4>(),   \
       work_output.packed_accessor64<scalar_t, 4>(),        \
       kT, kH,                                              \
       dT, dH, dW,                                          \
       padT, padH, padW,                                    \
       count_include_pad,                                   \
       offsetZ, divisor);                                   \
  C10_CUDA_KERNEL_LAUNCH_CHECK();                           \
  break


TORCH_IMPL_FUNC(avg_pool3d_out_cuda) (
  const Tensor& input,
  IntArrayRef kernel_size,
  IntArrayRef stride,
  IntArrayRef padding,
  bool ceil_mode,
  bool count_include_pad,
  std::optional<int64_t> divisor_override,
  const Tensor& output
) {
  TensorArg output_arg{ output, "output", 1 };
  TensorArg input_arg{ input, "input", 2 };

  checkAllSameGPU(__func__, {output_arg, input_arg});

  const int kT = c10::safe_conv<int>(kernel_size[0], "int");
  const int kH =
      kernel_size.size() == 1 ? kT : c10::safe_conv<int>(kernel_size[1], "int");
  const int kW =
      kernel_size.size() == 1 ? kT : c10::safe_conv<int>(kernel_size[2], "int");

  const int dT = stride.empty() ? kT : c10::safe_conv<int>(stride[0], "int");
  const int dH = stride.empty() ? kH
      : stride.size() == 1      ? dT
                                : c10::safe_conv<int>(stride[1], "int");
  const int dW = stride.empty() ? kW
      : stride.size() == 1      ? dT
                                : c10::safe_conv<int>(stride[2], "int");

  const int padT = c10::safe_conv<int>(padding[0], "int");
  const int padH =
      padding.size() == 1 ? padT : c10::safe_conv<int>(padding[1], "int");
  const int padW =
      padding.size() == 1 ? padT : c10::safe_conv<int>(padding[2], "int");

  // if divisor==0 then we will ignore it
  int64_t divisor = 0;
  if (divisor_override.has_value()) {
    divisor = divisor_override.value();
  }

  const int64_t nbatch = input.ndimension() == 5 ? input.size(-5) : 1;
  const int64_t nslices = input.size(-4);
  const int64_t itime = input.size(-3);
  const int64_t iheight = input.size(-2);
  const int64_t iwidth = input.size(-1);

  const int64_t otime = pooling_output_shape<int64_t>(itime, kT, padT, dT, 1, ceil_mode);
  const int64_t oheight = pooling_output_shape<int64_t>(iheight, kH, padH, dH, 1, ceil_mode);
  const int64_t owidth = pooling_output_shape<int64_t>(iwidth, kW, padW, dW, 1, ceil_mode);

  Tensor work_input = input.contiguous();
  Tensor work_output = output;
  if (input.ndimension() == 5) {
    // Collapse batch and feature dimensions.
    work_input = work_input.reshape({nbatch * nslices, itime, iheight, iwidth});
    work_output = work_output.reshape({nbatch * nslices, otime, oheight, owidth});
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
    input.scalar_type(),
    "avg_pool3d_out_cuda",
    [&] {
      using accscalar_t = acc_type<scalar_t, true>;
      int64_t totalZ = otime * nslices * nbatch;
      int64_t offsetZ = 0;
      dim3 block(32, 8);

      while (totalZ > 0) {
        dim3 grid(ceil_div(owidth, static_cast<int64_t>(block.x)),
                  ceil_div(oheight, static_cast<int64_t>(block.y)),
                  totalZ > 65535 ? 65535 : totalZ);

        switch (kW) {
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(1);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(2);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(3);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(4);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(5);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(6);
          LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH(7);
        default:
          avg_pool3d_cuda_update_output<scalar_t, accscalar_t>
            <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                work_input.packed_accessor64<const scalar_t, 4>(),
                work_output.packed_accessor64<scalar_t, 4>(),
                kT, kH, kW,
                dT, dH, dW,
                padT, padH, padW,
                count_include_pad,
                offsetZ, divisor);
          C10_CUDA_KERNEL_LAUNCH_CHECK();
          break;
        }

        totalZ -= 65535;
        offsetZ += 65535;
      }
    }
  );
}

#undef LAUNCH_UPDATE_OUTPUT_KERNEL_WIDTH


TORCH_IMPL_FUNC(avg_pool3d_backward_out_cuda) (
  const Tensor& gradOutput,
  const Tensor& input,
  IntArrayRef kernel_size,
  IntArrayRef stride,
  IntArrayRef padding,
  bool ceil_mode,
  bool count_include_pad,
  std::optional<int64_t> divisor_override,
  const Tensor& gradInput
) {
  TensorArg gradInput_arg{ gradInput, "gradInput", 1 };
  TensorArg gradOutput_arg{ gradOutput, "gradOutput", 2 };
  TensorArg input_arg{ input, "input", 3 };

  checkAllSameGPU(__func__,
                  {gradInput_arg, gradOutput_arg, input_arg});

  const int kT = c10::safe_conv<int>(kernel_size[0], "int");
  const int kH =
      kernel_size.size() == 1 ? kT : c10::safe_conv<int>(kernel_size[1], "int");
  const int kW =
      kernel_size.size() == 1 ? kT : c10::safe_conv<int>(kernel_size[2], "int");

  const int dT = stride.empty() ? kT : c10::safe_conv<int>(stride[0], "int");
  const int dH = stride.empty() ? kH
      : stride.size() == 1      ? dT
                                : c10::safe_conv<int>(stride[1], "int");
  const int dW = stride.empty() ? kW
      : stride.size() == 1      ? dT
                                : c10::safe_conv<int>(stride[2], "int");

  const int padT = c10::safe_conv<int>(padding[0], "int");
  const int padH =
      padding.size() == 1 ? padT : c10::safe_conv<int>(padding[1], "int");
  const int padW =
      padding.size() == 1 ? padT : c10::safe_conv<int>(padding[2], "int");

  TORCH_CHECK((gradOutput.ndimension() == 4 || gradOutput.ndimension() == 5),
    "non-empty 4D or 5D (batch mode) tensor expected for gradOutput");

  // if divisor==0 then we will ignore it
  int64_t divisor = 0;
  if (divisor_override.has_value()) {
    divisor = divisor_override.value();
  }

  const int64_t nbatch = input.ndimension() == 5 ? input.size(-5) : 1;
  const int64_t nslices = input.size(-4);
  const int64_t itime = input.size(-3);
  const int64_t iheight = input.size(-2);
  const int64_t iwidth = input.size(-1);

  const int64_t otime = gradOutput.size(-3);
  const int64_t oheight = gradOutput.size(-2);
  const int64_t owidth = gradOutput.size(-1);

  const bool kernelsOverlap = (dT < kT) || (dH < kH) || (dW < kW);

  // When the divisor is the same for every window the general backward kernels
  // can hoist it and skip the per-thread pool_size / clamp-volume arithmetic.
  // Floor mode guarantees each window fits inside the padded input, so with
  // count_include_pad (or no padding, or an explicit override) it is uniform.
  const bool uniform_divisor = divisor_override.has_value() ||
      (!ceil_mode && (count_include_pad || (padT == 0 && padH == 0 && padW == 0)));

  const bool stride1_no_pad = dT == 1 && dH == 1 && dW == 1 &&
      padT == 0 && padH == 0 && padW == 0;

  // The stride-1 and overlapping-window (gather) kernels write every
  // gradInput element; the non-overlapping scatter kernel leaves gaps.
  if (!stride1_no_pad && !kernelsOverlap) {
    gradInput.zero_();
  }
  if (gradInput.numel() == 0) {
    return;
  }

  Tensor work_grad_input = gradInput;
  Tensor work_grad_output = gradOutput.contiguous();

  if (input.ndimension() == 5) {
    // Collapse batch and feature dimensions.
    work_grad_input = work_grad_input.reshape({nbatch * nslices, itime, iheight, iwidth});
    work_grad_output = work_grad_output.reshape({nbatch * nslices, otime, oheight, owidth});
  }


  // Optimizing for stride 1 is probably only of limited value, but this
  // specialization yields 3x speedup over the gpuAtomicAdd implementation.
  // Padding must be 0, otherwise, pool size may change.
  if (stride1_no_pad) {
    AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, input.scalar_type(),
      "avg_pool3d_backward_out_frame_stride1",
      [&] {
        using accscalar_t = acc_type<scalar_t, true>;
        int64_t totalZ = itime * nslices * nbatch;
        int64_t offsetZ = 0;
        dim3 block(32, 8);

        accscalar_t divide_factor;
        if (divisor) {
          divide_factor = static_cast<accscalar_t>(divisor);
        } else {
          divide_factor = static_cast<accscalar_t>(kT * kH * kW);
        }

        while (totalZ > 0) {
          dim3 grid(ceil_div(iwidth, static_cast<int64_t>(block.x)),
                    ceil_div(iheight, static_cast<int64_t>(block.y)),
                    totalZ > 65535 ? 65535 : totalZ);

          avg_pool3d_single_backward_out_frame_stride1<scalar_t, accscalar_t>
            <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
              work_grad_output.packed_accessor64<const scalar_t, 4>(),
              work_grad_input.packed_accessor64<scalar_t, 4>(),
              kT, kH, kW,
              1.0f/divide_factor,
              offsetZ);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          totalZ -= 65535;
          offsetZ += 65535;
        }
      }
    );
  }
  else {
    AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16, input.scalar_type(),
      "avg_pool3d_backward_out_frame",
      [&] {
        using accscalar_t = acc_type<scalar_t, true>;
        const accscalar_t hoisted_divide_factor =
            static_cast<accscalar_t>(divisor ? divisor : kT * kH * kW);
        dim3 block(32, 8);

        if (kernelsOverlap) {
          // Overlapping windows: gather per gradInput element in a fixed
          // order (deterministic, no atomics).
          constexpr int VEC = kAvgPool3dGatherVec;
          const int64_t groupsW = ceil_div(iwidth, static_cast<int64_t>(VEC));
          const int64_t total = nbatch * nslices * itime * iheight * groupsW;
          if (work_grad_input.is_contiguous() &&
              work_grad_input.numel() <= std::numeric_limits<int32_t>::max() &&
              work_grad_output.numel() <= std::numeric_limits<int32_t>::max()) {
            using at::cuda::detail::IntDivider;
            const accscalar_t inv_divide_factor = accscalar_t(1) / hoisted_divide_factor;
            // Bound on the covering output columns of VEC consecutive inputs.
            const int ncols = (kW + VEC - 1 + dW - 1) / dW + 1;
            const dim3 grid(ceil_div(total, int64_t(256)));
            const auto launch = [&](auto uniform, auto ncol) {
              avg_pool3d_cuda_update_grad_input_gather_fast<
                  scalar_t, accscalar_t, decltype(uniform)::value, decltype(ncol)::value>
                <<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
                  work_grad_output.const_data_ptr<scalar_t>(),
                  work_grad_input.mutable_data_ptr<scalar_t>(),
                  itime, iheight, iwidth, otime, oheight, owidth,
                  kT, kH, kW, padT, padH, padW,
                  IntDivider<uint32_t>(dT), IntDivider<uint32_t>(dH),
                  IntDivider<uint32_t>(dW), IntDivider<uint32_t>(groupsW),
                  IntDivider<uint32_t>(iheight), IntDivider<uint32_t>(itime),
                  static_cast<int>(total), count_include_pad, inv_divide_factor,
                  accscalar_t(1) / kT, accscalar_t(1) / kH, accscalar_t(1) / kW);
            };
            const auto launch_ncol = [&](auto uniform) {
              if (ncols <= 4) {
                launch(uniform, std::integral_constant<int, 4>{});
              } else if (ncols <= 6) {
                launch(uniform, std::integral_constant<int, 6>{});
              } else if (ncols <= 8) {
                launch(uniform, std::integral_constant<int, 8>{});
              } else {
                launch(uniform, std::integral_constant<int, 0>{});
              }
            };
            if (uniform_divisor) {
              launch_ncol(std::true_type{});
            } else {
              launch_ncol(std::false_type{});
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
          }
          // 64-bit indexing.
          int64_t totalZ = itime * nslices * nbatch;
          int64_t offsetZ = 0;
          while (totalZ > 0) {
            dim3 grid(ceil_div(iwidth, static_cast<int64_t>(block.x)),
                      ceil_div(iheight, static_cast<int64_t>(block.y)),
                      totalZ > 65535 ? 65535 : totalZ);
            avg_pool3d_cuda_update_grad_input_gather<scalar_t, accscalar_t>
              <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                  work_grad_output.packed_accessor64<const scalar_t, 4>(),
                  work_grad_input.packed_accessor64<scalar_t, 4>(),
                  kT, kH, kW,
                  dT, dH, dW,
                  padT, padH, padW,
                  count_include_pad,
                  offsetZ,
                  uniform_divisor, hoisted_divide_factor);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            totalZ -= 65535;
            offsetZ += 65535;
          }
          return;
        }

        int64_t totalZ = otime * nslices * nbatch;
        int64_t offsetZ = 0;

        while (totalZ > 0) {
          dim3 grid(ceil_div(owidth, static_cast<int64_t>(block.x)),
                    ceil_div(oheight, static_cast<int64_t>(block.y)),
                    totalZ > 65535 ? 65535 : totalZ);

          avg_pool3d_cuda_update_grad_input<scalar_t, accscalar_t>
            <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                work_grad_output.packed_accessor64<const scalar_t, 4>(),
                work_grad_input.packed_accessor64<scalar_t, 4>(),
                kT, kH, kW,
                dT, dH, dW,
                padT, padH, padW,
                count_include_pad,
                offsetZ,
                uniform_divisor, hoisted_divide_factor);
          C10_CUDA_KERNEL_LAUNCH_CHECK();

          totalZ -= 65535;
          offsetZ += 65535;
        }
      }
    );
  }
}

} // at::native
