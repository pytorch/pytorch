#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/ceil_div.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/Atomic.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/TensorUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/Utils.h>
#include <c10/util/Exception.h>
#include <c10/util/IntegerDivider.h>
#include <c10/util/llvmMathExtras.h>
#include <ATen/native/cuda/LaunchUtils.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_adaptive_avg_pool2d_backward_native.h>
#include <ATen/ops/_adaptive_avg_pool2d_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#endif

#include <ATen/native/AdaptivePooling.h>
#include <ATen/native/CanUse32BitIndexMath.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#define START_IND(a,b,c) ((int64_t)((a / b) * c + ((a % b) * c) / b))
#define END_IND(a,b,c) (1 + ((int64_t)(a + 1) * c - 1) / b)

#define START_IND_INT(a,b,c) ((a * c) / b)
#define END_IND_INT(a,b,c) (((a + 1) * c + b - 1) / b)
// #define START_IND(a,b,c) a * c / b
// #define END_IND(a,b,c)  (a + 1) * c / b + ((a + 1) * c % b > 0)?1:0

#define CUDA_MAX_THREADS 1024 // this is safe, in reality 256 is our limit
#define BLOCK_STRIDE 2 // increasing block_stride to lower # of blocks launched

namespace at::native {

namespace {

  // 4d tensor B x D x H x W
  // All kernels view batch dim B and feature dim D as collapsed.

  /*
   * Description:
   *    this function adaptively average pools an input 4D tensor along dimensions 2 and 3
   *    4D input, 4D output
   */
   template <typename scalar_t, typename index_t>
  __global__ void adaptive_average_pool(const scalar_t *input, scalar_t *output,
                          index_t isizeH, index_t isizeW,
                          index_t osizeH, index_t osizeW,
                          int64_t istrideD, int64_t istrideH, int64_t istrideW)
  {
    using opmath_t = at::opmath_type<scalar_t>;
    // iterators on output pixels
    index_t oh, ow;

    // select input/output plane based on thread/block ID
    const index_t plane = blockIdx.x;

    output = output + plane*osizeH*osizeW;
    input = input + plane*istrideD;

    index_t ostartH = blockDim.y*blockIdx.y + threadIdx.y;
    index_t oendH = osizeH;
    const index_t ostepH = blockDim.y*gridDim.y;

    index_t ostartW = threadIdx.x;
    index_t oendW = osizeW;
    const index_t ostepW = blockDim.x;

    // For all output pixels...
    for(oh = ostartH; oh < oendH; oh += ostepH) {

      index_t istartH = START_IND(oh, osizeH, isizeH);
      index_t iendH   = END_IND(oh, osizeH, isizeH);
      index_t kH = iendH - istartH;

      for(ow = ostartW; ow < oendW; ow += ostepW) {

        index_t istartW = START_IND(ow, osizeW, isizeW);
        index_t iendW   = END_IND(ow, osizeW, isizeW);
        index_t kW = iendW - istartW;

        // Compute the average pooling over corresponding input pixels
        const scalar_t *ptr_input = input + istartH*istrideH + istartW*istrideW;
        scalar_t *ptr_output = output + oh*osizeW + ow;
        opmath_t sum = static_cast<opmath_t>(0);
        index_t ih, iw;
        for(ih = 0; ih < kH; ++ih) {
          for(iw = 0; iw < kW; ++iw) {
            scalar_t val = ptr_input[iw*istrideW];
            sum += val;
          }
          ptr_input += istrideH; // next input line
        }
        // Update output
        *ptr_output = sum / kH / kW;
      }
    }
  }

  template <typename T, typename opmath_t, int kPlanes, bool kFullPlanes>
  __device__ __forceinline__ void accumulate_gradoutput_row(
      opmath_t (&acc)[kPlanes],
      const T* __restrict__ gradOutput,
      const int64_t p0,
      [[maybe_unused]] const int n_p,
      const int64_t out_plane,
      const int64_t row_base,
      const uint32_t ostartW,
      const uint32_t oendW,
      const uint32_t isizeW,
      const c10::IntDivider<uint32_t>& div_osizeW,
      const opmath_t f_kH) {
    for (uint32_t ow = ostartW; ow < oendW; ++ow) {
      const uint32_t kW = 1 + div_osizeW.div((ow + 1) * isizeW - 1) -
          div_osizeW.div(ow * isizeW);
      const opmath_t weight =
          static_cast<opmath_t>(1) / (f_kH * static_cast<opmath_t>(kW));
      const int64_t go_off = row_base + ow;

      // Static indexing over kPlanes keeps acc[] in registers with no spills.
      #pragma unroll
      for (int p = 0; p < kPlanes; ++p) {
        if constexpr (kFullPlanes) {
          acc[p] += static_cast<opmath_t>(
                        gradOutput[(p0 + p) * out_plane + go_off]) *
              weight;
        } else if (p < n_p) {
          acc[p] += static_cast<opmath_t>(
                        gradOutput[(p0 + p) * out_plane + go_off]) *
              weight;
        }
      }
    }
  }

  // 2D-tiled deterministic gather: each thread handles one (ih, iw) across up
  // to kPlanes planes. With kPlanesOnThreadZ, each z thread takes its own group.
  template <typename T, int kPlanes, bool kPlanesOnThreadZ>
  C10_LAUNCH_BOUNDS_1(256)
  __global__ void adaptive_average_gradinput_32bit(
      T* __restrict__ gradInput,
      const T* __restrict__ gradOutput,
      const int64_t nc,
      const uint32_t isizeH,
      const uint32_t isizeW,
      const uint32_t osizeH,
      const uint32_t osizeW,
      const c10::IntDivider<uint32_t> div_isizeH,
      const c10::IntDivider<uint32_t> div_isizeW,
      const c10::IntDivider<uint32_t> div_osizeH,
      const c10::IntDivider<uint32_t> div_osizeW) {
    using opmath_t = at::opmath_type<T>;
    const uint32_t iw = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ih = blockIdx.y * blockDim.y + threadIdx.y;
    if (iw >= isizeW || ih >= isizeH) {
      return;
    }

    const uint32_t ostartH = div_isizeH.div(ih * osizeH);
    const uint32_t oendH = 1 + div_isizeH.div((ih + 1) * osizeH - 1);
    const uint32_t ostartW = div_isizeW.div(iw * osizeW);
    const uint32_t oendW = 1 + div_isizeW.div((iw + 1) * osizeW - 1);

    const int64_t in_plane = static_cast<int64_t>(isizeH) * isizeW;
    const int64_t out_plane = static_cast<int64_t>(osizeH) * osizeW;
    const int64_t in_offset = static_cast<int64_t>(ih) * isizeW + iw;

    // Without z threads, p0 is block-uniform, which keeps the plane address
    // math in uniform registers (faster on large planes).
    const int64_t z_index = kPlanesOnThreadZ
        ? static_cast<int64_t>(blockIdx.z) * blockDim.z + threadIdx.z
        : static_cast<int64_t>(blockIdx.z);
    const int64_t z_stride = kPlanesOnThreadZ
        ? static_cast<int64_t>(gridDim.z) * blockDim.z
        : static_cast<int64_t>(gridDim.z);

    for (int64_t p0 = z_index * kPlanes; p0 < nc; p0 += z_stride * kPlanes) {
      const int n_p =
          (nc - p0 < kPlanes) ? static_cast<int>(nc - p0) : kPlanes;
      opmath_t acc[kPlanes];
      #pragma unroll
      for (int p = 0; p < kPlanes; ++p) {
        acc[p] = static_cast<opmath_t>(0);
      }

      for (uint32_t oh = ostartH; oh < oendH; ++oh) {
        const uint32_t kH =
            1 + div_osizeH.div((oh + 1) * isizeH - 1) - div_osizeH.div(oh * isizeH);
        const int64_t row_base = static_cast<int64_t>(oh) * osizeW;
        const opmath_t f_kH = static_cast<opmath_t>(kH);

        // Specialize full kPlanes groups to skip bounds checks in the inner loop.
        if (n_p == kPlanes) {
          accumulate_gradoutput_row<T, opmath_t, kPlanes, true>(
              acc, gradOutput, p0, n_p, out_plane, row_base, ostartW, oendW,
              isizeW, div_osizeW, f_kH);
        } else {
          accumulate_gradoutput_row<T, opmath_t, kPlanes, false>(
              acc, gradOutput, p0, n_p, out_plane, row_base, ostartW, oendW,
              isizeW, div_osizeW, f_kH);
        }
      }

      if (n_p == kPlanes) {
        #pragma unroll
        for (int p = 0; p < kPlanes; ++p) {
          gradInput[(p0 + p) * in_plane + in_offset] = static_cast<T>(acc[p]);
        }
      } else {
        #pragma unroll
        for (int p = 0; p < kPlanes; ++p) {
          if (p < n_p) {
            gradInput[(p0 + p) * in_plane + in_offset] = static_cast<T>(acc[p]);
          }
        }
      }
    }
  }

  /*
   * Description:
   *    64-bit fallback deterministic gather kernel for shapes where
   *    isize * osize exceeds INT32_MAX or grid dimensions exceed maxGridSize.
   */
  template <typename T>
  C10_LAUNCH_BOUNDS_1(256)
  __global__ void adaptive_average_gradinput_64bit(
      T* __restrict__ gradInput,
      const T* __restrict__ gradOutput,
      int64_t nc,
      int64_t isizeH,
      int64_t isizeW,
      int64_t osizeH,
      int64_t osizeW) {
    using opmath_t = at::opmath_type<T>;
    const int64_t in_plane = isizeH * isizeW;
    const int64_t out_plane = osizeH * osizeW;
    const int64_t numel = nc * in_plane;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t idx =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < numel;
         idx += stride) {
      const int64_t plane = idx / in_plane;
      const int64_t rem = idx % in_plane;
      const int64_t ih = rem / isizeW;
      const int64_t iw = rem % isizeW;

      const int64_t ostartH = START_IND(ih, isizeH, osizeH);
      const int64_t oendH = END_IND(ih, isizeH, osizeH);
      const int64_t ostartW = START_IND(iw, isizeW, osizeW);
      const int64_t oendW = END_IND(iw, isizeW, osizeW);

      const T* const plane_go = gradOutput + plane * out_plane;
      opmath_t sum = static_cast<opmath_t>(0);
      for (int64_t oh = ostartH; oh < oendH; ++oh) {
        const int64_t kH =
            END_IND(oh, osizeH, isizeH) - START_IND(oh, osizeH, isizeH);
        const opmath_t f_kH = static_cast<opmath_t>(kH);
        const T* const row_go = plane_go + oh * osizeW;
        for (int64_t ow = ostartW; ow < oendW; ++ow) {
          const int64_t kW =
              END_IND(ow, osizeW, isizeW) - START_IND(ow, osizeW, isizeW);
          const opmath_t weight =
              static_cast<opmath_t>(1) / (f_kH * static_cast<opmath_t>(kW));
          sum += static_cast<opmath_t>(row_go[ow]) * weight;
        }
      }
      gradInput[idx] = static_cast<T>(sum);
    }
  }

  /*
   * Description:
   *    this function computes the gradInput from gradOutput
   *    (uses atomic add)
   */
   template <typename T, typename index_t>
  __global__ void atomic_adaptive_average_gradinput(
    T *gradInput, const T *gradOutput,
    index_t isizeH, index_t isizeW, index_t osizeH, index_t osizeW
  )
  {
    // iterators on output indices
    index_t oh, ow;

    // select input/output plane based on thread/block ID
    const index_t plane = blockIdx.x;

    gradOutput = gradOutput + plane*osizeW*osizeH;
    gradInput = gradInput + plane*isizeW*isizeH;

    index_t ostartH = blockDim.y*blockIdx.y + threadIdx.y;
    index_t oendH = osizeH;
    index_t ostepH = blockDim.y*gridDim.y;

    index_t ostartW = threadIdx.x;
    index_t oendW = osizeW;
    index_t ostepW = blockDim.x;

    // For all output pixels...
    for(oh = ostartH; oh < oendH; oh += ostepH) {

      index_t istartH = START_IND(oh, osizeH, isizeH);
      index_t iendH   = END_IND(oh, osizeH, isizeH);
      index_t kH = iendH - istartH;

      for(ow = ostartW; ow < oendW; ow += ostepW) {

        index_t istartW = START_IND(ow, osizeW, isizeW);
        index_t iendW   = END_IND(ow, osizeW, isizeW);
        index_t kW = iendW - istartW;

        // Compute the gradients for over corresponding input pixels
        T *ptr_gradInput = gradInput + istartH*isizeW + istartW;
        const T *ptr_gradOutput = gradOutput + oh*osizeW + ow;
        T grad_delta = *ptr_gradOutput / kW / kH;

        index_t ih, iw;
        for(ih = 0; ih < kH; ++ih) {
          for(iw = 0; iw < kW; ++iw) {
            // atomic add since different threads could update same variable
            gpuAtomicAddNoReturn(&(ptr_gradInput[iw]), grad_delta);
          }
          ptr_gradInput += isizeW; // next input line
        }
      }
    }
  }

  /*
   * Description:
   *    this function adaptively average pools an input 4D tensor along dimensions 2 and 3
   *    NHWC layout for both input and output tensor
   *    4D input, 4D output
   */
   template <typename index_t, typename scalar_t>
  C10_LAUNCH_BOUNDS_1(CUDA_MAX_THREADS)
  __global__ void adaptive_average_pool_nhwc(const scalar_t* __restrict__ input, scalar_t* __restrict__ output,
                          int sizeB, int sizeC,
                          int isizeH, int isizeW,
                          int osizeH, int osizeW,
                          int kernel_stride_C, int kernel_size_C,
                          index_t istrideB, index_t istrideC,
                          index_t istrideH, index_t istrideW)
  {
    using opmath_t = at::opmath_type<scalar_t>;
    extern __shared__ int smem[];
    opmath_t *out_cached = reinterpret_cast<opmath_t*>(smem);

    // flattening cta for pre-computation & smem initialization;
    int thread_id = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    int block_size = blockDim.x * blockDim.y * blockDim.z;

    // use shared memory to store temporary output value. This is simply to
    // reduce register usage.
    for (index_t i = thread_id; i < kernel_size_C*blockDim.x*blockDim.y*blockDim.z; i+= block_size) {
      out_cached[i] = opmath_t(0.0);
    }

    __syncthreads();

    // each CTA handles a portion of a single slice on batch dimension;
    int batch_id = blockIdx.x % sizeB;
    int channel_id = blockIdx.x / sizeB;
    int channel_offset = threadIdx.x + channel_id * blockDim.x;

    // each CTA handles a single slice on batch dimension;
    // We use gridDim.x to handle striding on C as well.
    output = output + batch_id * osizeH * osizeW * sizeC;
    input = input + batch_id * istrideB;

    // split out_cached and exclusively it assigned to each thread;
    out_cached = &out_cached[(threadIdx.z * blockDim.y + threadIdx.y) * kernel_size_C * blockDim.x];

    // iterate on output H & W.
    // Each CTA handles a consecutive H & W section (TILE); Do NOT stride CTA on
    // tile so there's a better chance to hit L1 cache.
    index_t oH = (osizeH + gridDim.z-1) / gridDim.z;
    index_t oW = (osizeW + gridDim.y-1) / gridDim.y;
    index_t ostartH = threadIdx.z + blockIdx.z*oH;
    index_t oendH = ::min(ostartH+oH, osizeH);
    index_t ostartW = threadIdx.y + blockIdx.y*oW;
    index_t oendW = ::min(ostartW+oW, osizeW);

    // Stride for threads, each warp can reuse L1 as they go. So theoretically
    // better chance to survive cache eviction.
    for (int oh = ostartH; oh < oendH; oh+=blockDim.z) {
      int istartH = START_IND_INT(oh, osizeH, isizeH);
      int iendH = END_IND_INT(oh, osizeH, isizeH);
      for (int ow = ostartW; ow < oendW; ow+=blockDim.y) {
        int istartW = START_IND_INT(ow, osizeW, isizeW);
        int iendW = END_IND_INT(ow, osizeW, isizeW);
        scalar_t factor = scalar_t(1.0) / ((iendH-istartH) * (iendW-istartW));

        // loop on input: hierarchy h->w->c, use shared memory here hopefully
        // would not stall global memory read;
        for (index_t ih = istartH; ih < iendH; ih++) {
          for (index_t iw = istartW; iw < iendW; iw++) {
            int cached_index = threadIdx.x;
            const scalar_t *ptr_input = input + ih*istrideH + iw*istrideW;
            for (index_t c = channel_offset;
                 c < sizeC;
                 c += blockDim.x*kernel_stride_C) {
              out_cached[cached_index] += ptr_input[c*istrideC];
              cached_index += blockDim.x;
            }
          }
        }
        scalar_t *ptr_output = output + (oh * osizeW + ow) * sizeC;

        int cached_index = threadIdx.x;
        // write accumulated output to global memory;
        for (index_t c = channel_offset;
             c < sizeC;
             c += blockDim.x*kernel_stride_C) {
          // This causes numerical issueptr when unit test with NCHW kernel;
          // switch to could verify the correctness;
          // output[c] = out_cached[c] / (iendH-istartH) / (iendW-istartW);
          ptr_output[c] = out_cached[cached_index] * factor;
          out_cached[cached_index] = opmath_t(0.0);
          cached_index += blockDim.x;
        }
        // no need to __syncthreads() since out_cached is not shared.
      }
    }
  }

  /*
   * Description:
   *    this function computes the gradInput from gradOutput
   *    NHWC layout for both input and output tensor
   *    4D input, 4D output
   */
   template <typename index_t, typename scalar_t>
  C10_LAUNCH_BOUNDS_1(CUDA_MAX_THREADS)
  __global__ void adaptive_average_gradinput_nhwc(scalar_t* __restrict__ gradInput, const scalar_t* __restrict__ gradOutput,
                          int sizeB, int sizeC,
                          int isizeH, int isizeW,
                          int osizeH, int osizeW,
                          int kernel_stride_C, int kernel_size_C,
                          index_t ostrideB, index_t ostrideC,
                          index_t ostrideH, index_t ostrideW)
  {
    extern __shared__ int smem[];
    index_t *ostartW_cached = smem;
    index_t *oendW_cached = &ostartW_cached[isizeW];

    // be careful with alignment, in case scalar_t is fp16, we want to assign
    // int pointers first.
    scalar_t *r_kW_cached = reinterpret_cast<scalar_t*>(&oendW_cached[isizeW]);
    scalar_t *r_kH_cached = &r_kW_cached[osizeW];
    scalar_t *out_cached = &r_kH_cached[osizeH];

    // flattening cta for pre-computation & smem initialization;
    int thread_id = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    int block_size = blockDim.x * blockDim.y * blockDim.z;

    // Precompute output start/end index per input index on width dimension;
    // Not doing this for height dimension, as that's our out-most loop.
    for (index_t i = thread_id; i < isizeW; i+= block_size) {
      ostartW_cached[i] = START_IND_INT(i, isizeW, osizeW);
      oendW_cached[i] = END_IND_INT(i, isizeW, osizeW);
    }

    // Precompute pooling height/weight factor for each output element;
    // This is used to weight output gradient when accumulate them on input
    // gradient.
    // Technically we don't have to compute it for the whole `osizeH`, since
    // each cta only covers a consecutive portion of the entire output. But it's
    // not going to save us from code divergence, and shared memory save is not
    // an issue neither, so just leave it as is for now.
    for (index_t i = thread_id; i < osizeH; i+= block_size) {
      r_kH_cached[i] = scalar_t(1.0) / (END_IND_INT(i, osizeH, isizeH) - START_IND_INT(i, osizeH, isizeH));
    }
    for (index_t i = thread_id; i < osizeW; i+= block_size) {
      r_kW_cached[i] = scalar_t(1.0) / (END_IND_INT(i, osizeW, isizeW) - START_IND_INT(i, osizeW, isizeW));
    }

    // each CTA handles a portion of a single slice on batch dimension;
    int batch_id = blockIdx.x % sizeB;
    int channel_id = blockIdx.x / sizeB;
    int channel_offset = threadIdx.x + channel_id * blockDim.x;

    // use shared memory to store temporary output value. This is simply to
    // reduce register usage.
    for (index_t i = thread_id; i < kernel_size_C*blockDim.x*blockDim.y*blockDim.z; i+= block_size) {
      out_cached[i] = scalar_t(0.0);
    }

    __syncthreads();

    // each CTA handles a portion of a single slice on batch dimension;
    // We use gridDim.x to handle striding on C as well.
    gradInput = gradInput + batch_id * isizeH * isizeW * sizeC;
    gradOutput = gradOutput + batch_id * ostrideB;

    // split out_cached and exclusively it assigned to each thread;
    out_cached = &out_cached[(threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x * kernel_size_C];

    // iterate on input H & W.
    // Each CTA handles a consecutive H & W section (TILE); Do NOT stride CTA on
    // tile so there's a better chance to hit L1 cache.
    index_t iH = (isizeH + gridDim.z-1) / gridDim.z;
    index_t iW = (isizeW + gridDim.y-1) / gridDim.y;
    index_t istartH = threadIdx.z + blockIdx.z*iH;
    index_t iendH = ::min(istartH+iH, isizeH);
    index_t istartW = threadIdx.y + blockIdx.y*iW;
    index_t iendW = ::min(istartW+iW, isizeW);

    // Stride for threads, each warp can reuse L1 as they go. So theoretically
    // better chance to survive cache eviction.
    for (index_t ih = istartH; ih < iendH; ih+=blockDim.z) {
      index_t ostartH = START_IND_INT(ih, isizeH, osizeH);
      index_t oendH = END_IND_INT(ih, isizeH, osizeH);
      for (index_t iw = istartW; iw < iendW; iw+=blockDim.y) {
        // loop on output: hierarchy h->w->c, so we could reuse weight factor f
        // because it remains the same for given oh & ow
        for(index_t oh = ostartH; oh < oendH; ++oh) {
          for(index_t ow = ostartW_cached[iw]; ow < oendW_cached[iw]; ++ow) {
            scalar_t f = r_kW_cached[ow] * r_kH_cached[oh];
            const scalar_t* ptr_gradOutput = gradOutput + oh*ostrideH + ow*ostrideW;
            int cached_index = threadIdx.x;
            for (index_t c = channel_offset;
                 c < sizeC;
                 c += blockDim.x*kernel_stride_C) {
              // TODO: accumulate in opmath_t (as the contiguous gather kernels do)
              // for consistent bf16/fp16 precision across memory formats; doubles
              // out_cached shared memory, so requires checking occupancy/shmem limits.
              out_cached[cached_index] += ptr_gradOutput[c*ostrideC] * f;
              cached_index += blockDim.x;
            }
          }
        }
        scalar_t *ptr_gradInput = gradInput + (ih * isizeW + iw) * sizeC;
        int cached_index = threadIdx.x;
        // write accumulated gradInput to global memory;
        for (index_t c = channel_offset;
             c < sizeC;
             c += blockDim.x*kernel_stride_C) {
          ptr_gradInput[c] = out_cached[cached_index];
          out_cached[cached_index] = scalar_t(0.0);
          cached_index += blockDim.x;
        }
        // no need to __syncthreads() since out_cached is not shared.
      }
    }
  }

  // 4d tensor B x D x H x W

  void adaptive_avg_pool2d_out_cuda_template(
    Tensor& output,
    const Tensor& input,
    IntArrayRef output_size)
  {
    TensorArg input_arg{ input, "input", 1 },
              output_arg{ output, "output", 2 };
    checkAllSameGPU(__func__, {input_arg, output_arg});

    adaptive_avg_pool_check(input, output, output_size, /*pooling_dims=*/2, "adaptive_avg_pool2d()");

    Tensor input_ = input;
    switch (input.suggest_memory_format()) {
      case at::MemoryFormat::ChannelsLast: {
        // special case for tensor memory format in channels_last
        TORCH_CHECK_VALUE(input.ndimension() == 4,
                    "adaptive_avg_pool2d(): Expected 4D tensor, but got ",
                    input.sizes());

        int sizeB = input_.size(0);
        int sizeC = input_.size(1);
        int isizeH = input_.size(2);
        int isizeW = input_.size(3);

        int64_t istrideB = input_.stride(0);
        int64_t istrideC = input_.stride(1);
        int64_t istrideH = input_.stride(2);
        int64_t istrideW = input_.stride(3);

        int osizeH = output_size[0];
        int osizeW = output_size[1];
        // preserve channels_last stride on output tensor;
        if (!output.is_contiguous(at::MemoryFormat::ChannelsLast)) {
          // TODO: modify this after resize_ added `memory_format` tag
          output.resize_({sizeB, sizeC, osizeH, osizeW}).as_strided_({sizeB, sizeC, osizeH, osizeW}, {sizeC*osizeH*osizeW, 1, osizeW*sizeC, sizeC});
        }

        if (output.numel() == 0) {
          return;
        }

        const int max_threads = std::min<int>(
            at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, CUDA_MAX_THREADS);
        int* maxThreadsDim = at::cuda::getCurrentDeviceProperties()->maxThreadsDim;
        int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
        size_t sharedMemPerBlock = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;

        // Launch kernel on output tensor elements. Logic behind launch config:
        // output tensor size NCHW, strides NHWC;
        // Launch on:
        // N -> grid.x
        // H -> grid.z * block.z
        // W -> grid.y * block.y
        // C -> block.x
        // encourage larger block_y & block_z for better cache hit while maintain
        // reasonable block_x for coalesced memory access;
        int block_x = std::min<int>(
            {maxThreadsDim[0], lastPow2(sizeC), at::cuda::warp_size()});
        int block_y = std::min<int>(
            {maxThreadsDim[1], lastPow2(osizeW), max_threads / block_x});
        int block_z = std::min<int>(
            {maxThreadsDim[2], lastPow2(osizeH), max_threads / block_x / block_y});
        block_x = std::min<int>(
            {maxThreadsDim[0], lastPow2(sizeC), max_threads / block_y / block_z});
        const dim3 block(block_x, block_y, block_z);
        int kernel_stride_C = ceil_div(sizeC, block_x * 4);
        int kernel_size_C = ceil_div(sizeC, block_x * kernel_stride_C);

        // Do NOT clip grid_x, striding on Batch dimension is not in the kernel,
        // although it could be easily implemented given current kernel.
        int grid_x = sizeB*kernel_stride_C;
        // it's OK to clip grid_y & grid_z, as we block the two dimensions in the kernel;
        int grid_y = std::min<int>(
            maxGridSize[1], ceil_div(osizeW, block_y*BLOCK_STRIDE));
        int grid_z = std::min<int>(
            maxGridSize[2], ceil_div(osizeH, block_z*BLOCK_STRIDE));
        const dim3 grid(grid_x, grid_y, grid_z);


        // we are dealing with packed tensor here. max index is the same as numel.
        // TODO: to really support input tensor large enough to go beyond int32,
        // we will need to restrict out shared memory usage and adjust the launch
        // config;
        AT_ASSERT(input_.numel() < std::numeric_limits<int32_t>::max());
        AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
            input_.scalar_type(), "adaptive_avg_pool2d_nhwc_cuda", [&] {
              using opmath_t = at::opmath_type<scalar_t>;
              size_t shmem_size = (kernel_size_C * block_x * block_y * block_z) * sizeof(opmath_t);
              AT_ASSERT(shmem_size <= sharedMemPerBlock);
              adaptive_average_pool_nhwc<int32_t><<<grid, block, shmem_size, at::cuda::getCurrentCUDAStream()>>> (
                input_.const_data_ptr<scalar_t>(),
                output.mutable_data_ptr<scalar_t>(),
                sizeB, sizeC, isizeH, isizeW, osizeH, osizeW,
                kernel_stride_C, kernel_size_C,
                istrideB, istrideC, istrideH, istrideW);
              C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
          );
        break;
      }
      case at::MemoryFormat::Contiguous: {
        int64_t grid_x = input.size(-3);
        if (input.ndimension() == 4) {
           input_ = input.contiguous();
           grid_x *= input_.size(-4);
        }
        int64_t sizeD  = input_.size(-3);
        int64_t isizeH = input_.size(-2);
        int64_t isizeW = input_.size(-1);

        // For 4D input the kernel flattens batch and channel and steps them by
        // istrideD. With size(1) == 1, a contiguous input's stride(1) need not
        // be H * W (see AdaptiveMaxPooling2d.cu).
        int64_t istrideD = input.ndimension() == 4 ? isizeH * isizeW : input_.stride(-3);
        int64_t istrideH = input_.stride(-2);
        int64_t istrideW = input_.stride(-1);

        int64_t osizeH = output_size[0];
        int64_t osizeW = output_size[1];
        if (input.ndimension() == 4) {
           output.resize_({input_.size(-4), sizeD, osizeH, osizeW});
        } else {
           output.resize_({sizeD, osizeH, osizeW});
        }
        if (output.numel() == 0) {
          return;
        }

        const auto index_type =
            canUse32BitIndexMath(input_) && canUse32BitIndexMath(output)
            ? ScalarType::Int
            : ScalarType::Long;
        AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
            input_.scalar_type(), "adaptive_avg_pool2d_cuda", [&] {
              const scalar_t *input_data = input_.const_data_ptr<scalar_t>();
              scalar_t *output_data = output.mutable_data_ptr<scalar_t>();

              // cuda blocks & threads:
              int blocksH = std::max<int64_t>((int)(16L / sizeD), 1);
              dim3 blocks(grid_x, blocksH);
              dim3 threads(32, 8);

              AT_DISPATCH_INDEX_TYPES(
                  index_type, "adaptive_avg_pool2d_cuda_index", [&] {
                    // run averagepool kernel
                    adaptive_average_pool<scalar_t, index_t>
                        <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                            input_data, output_data,
                            isizeH, isizeW, osizeH, osizeW,
                            istrideD, istrideH, istrideW);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                  });
            }
          );
        break;
      }
      default:
        TORCH_CHECK(
          false,
          "Unsupported memory format. Supports only ChannelsLast, Contiguous");
    }
  }

  void adaptive_avg_pool2d_backward_out_cuda_template(
    Tensor& gradInput,
    const Tensor& gradOutput_,
    const Tensor& input)
  {
    TensorArg grad_input_arg{ gradInput, "gradInput", 1 },
              grad_output_arg{ gradOutput_, "gradOutput_", 2 },
              input_arg{ input, "input", 3 };

    adaptive_avg_pool_backward_check(
      gradInput, gradOutput_, input, /*pooling_dims=*/2, "adaptive_avg_pool2d_backward()");

    checkAllSameGPU(__func__, {grad_input_arg, grad_output_arg, input_arg});

    switch (input.suggest_memory_format()) {
      case at::MemoryFormat::ChannelsLast: {
        // special case for tensor memory format in channels_last
        TORCH_CHECK_VALUE(input.ndimension() == 4,
                    "adaptive_avg_pool2d_backward_cuda(): Expected 4D tensor, but got ", input.ndimension());

        int sizeB = input.size(0);
        int sizeC = input.size(1);
        int isizeH = input.size(2);
        int isizeW = input.size(3);

        Tensor gradOutput = gradOutput_;

        int64_t ostrideB = gradOutput.stride(0);
        int64_t ostrideC = gradOutput.stride(1);
        int64_t ostrideH = gradOutput.stride(2);
        int64_t ostrideW = gradOutput.stride(3);

        int osizeH = gradOutput.size(-2);
        int osizeW = gradOutput.size(-1);

        // preserve channels_last stride on input tensor;
        if (!gradInput.is_contiguous(at::MemoryFormat::ChannelsLast)) {
          gradInput.as_strided_(
              {sizeB, sizeC, isizeH, isizeW},
              {sizeC*isizeH*isizeW, 1, isizeW*sizeC, sizeC});
        }

        int max_threads = std::min<int>(
            at::cuda::getCurrentDeviceProperties()->maxThreadsPerBlock, CUDA_MAX_THREADS);
        int* maxThreadsDim = at::cuda::getCurrentDeviceProperties()->maxThreadsDim;
        int* maxGridSize = at::cuda::getCurrentDeviceProperties()->maxGridSize;
        size_t sharedMemPerBlock = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlock;

        // Launch kernel on input tensor elements. Logic behind launch config:
        // input tensor size NCHW, strides NHWC;
        // Launch on:
        // N(C) -> grid.x (striding on C to reduce sh_mem usage)
        // H    -> grid.z * block.z
        // W    -> grid.y * block.y
        // C    -> block.x
        // encourage larger block_y & block_z for better cache hit while maintain
        // reasonable block_x for coalesced memory access;
        bool done = false;
        do {
          int block_x = std::max<int>(std::min<int>(
              {maxThreadsDim[0], lastPow2(sizeC), at::cuda::warp_size()}), 1);
          int block_y = std::max<int>(std::min<int>(
              {maxThreadsDim[1], lastPow2(isizeW), max_threads / block_x}), 1);
          int block_z = std::max<int>(std::min<int>(
              {maxThreadsDim[2], lastPow2(isizeH), max_threads / block_x / block_y}), 1);
          block_x = std::max<int>(std::min<int>(
              {maxThreadsDim[0], lastPow2(sizeC), max_threads / block_y / block_z}), 1);
          const dim3 block(block_x, block_y, block_z);
          int kernel_stride_C = ceil_div(sizeC, block_x * 4);
          int kernel_size_C = ceil_div(sizeC, block_x * kernel_stride_C);

          // Do NOT clip grid_x, striding on Batch dimension is not in the kernel,
          // although it could be easily implemented given current kernel.
          int grid_x = sizeB*kernel_stride_C;
          // it's OK to clip grid_y & grid_z, as we block the two dimensions in the kernel;
          int grid_y = std::min<int>(
              maxGridSize[1], ceil_div(isizeW, block_y*BLOCK_STRIDE));
          int grid_z = std::min<int>(
              maxGridSize[2], ceil_div(isizeH, block_z*BLOCK_STRIDE));
          const dim3 grid(grid_x, grid_y, grid_z);

          // we are dealing with packed tensor here. max index is the same as numel.
          // TODO: to really support input tensor large enough to go beyond int32,
          // we will need to restrict out shared memory usage and adjust the launch
          // config;
          AT_ASSERT(input.numel() < std::numeric_limits<int32_t>::max());
          AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
              input.scalar_type(), "adaptive_avg_pool2d_backward_nhwc_cuda", [&] {
                size_t shmem_size = (kernel_size_C * block_x * block_y * block_z + osizeH + osizeW) * sizeof(scalar_t) + 2 * isizeW * sizeof(int32_t);
                if (shmem_size <= sharedMemPerBlock) {
                  adaptive_average_gradinput_nhwc<int32_t><<<grid, block, shmem_size, at::cuda::getCurrentCUDAStream()>>> (
                    gradInput.mutable_data_ptr<scalar_t>(),
                    gradOutput.const_data_ptr<scalar_t>(),
                    sizeB, sizeC, isizeH, isizeW, osizeH, osizeW,
                    kernel_stride_C, kernel_size_C,
                    ostrideB, ostrideC, ostrideH, ostrideW);
                  C10_CUDA_KERNEL_LAUNCH_CHECK();
                  done = true;
                } else {
                  TORCH_WARN_ONCE("Requested shmem_size exceeds sharedMemPerBlock limit! Reducing max_threads...");
                  max_threads /= 2;
                }
              }
            );
        } while (!done && max_threads);
        if (!done) {
          TORCH_INTERNAL_ASSERT(false, "Couldn't reduce launch bounds to accommodate sharedMemPerBlock limit");
        }
        break;
      }
      case at::MemoryFormat::Contiguous: {
        Tensor gradOutput = gradOutput_.contiguous();

        int64_t sizeD  = input.size(-3);
        int64_t isizeH = input.size(-2);
        int64_t isizeW = input.size(-1);

        int64_t osizeH = gradOutput.size(-2);
        int64_t osizeW = gradOutput.size(-1);

        int64_t nc = sizeD;
        if (input.ndimension() == 4) {
          nc *= input.size(-4);
        }

        const int64_t numel = nc * isizeH * isizeW;
        const auto* props = at::cuda::getCurrentDeviceProperties();

        // Most blocks a launch may use along grid dim `axis` with `threads` per block.
        const auto max_blocks = [props](int axis, int64_t threads) -> int64_t {
#ifdef USE_ROCM
          // HIP limits per-dimension global work size to UINT32_MAX.
          constexpr int64_t kHipMaxGlobalWorkSize = 4294967295LL; // UINT32_MAX
          return std::min<int64_t>(
              props->maxGridSize[axis], kHipMaxGlobalWorkSize / threads);
#else
          (void)threads;
          return props->maxGridSize[axis];
#endif
        };

        const bool is_deterministic =
            globalContext().deterministicAlgorithms();
        const bool is_low_prec =
            input.scalar_type() == kHalf || input.scalar_type() == kBFloat16;
        // Extreme upsampling (>64x output/input area) in non-deterministic
        // fp32/fp64 mode keeps the scatter atomic kernel so a single input
        // pixel does not loop serially over many output pixels.
        // TODO: key this fallback on total parallelism (nc * isizeH * isizeW vs
        // SM count) rather than area ratio alone. On large-nc 256x upsampling
        // ((8, 256, 4, 4) -> (64, 64) fp32), gather (~35 us) beats atomic (~71 us);
        // needs a sweep over area ratio and nc before replacing the 64x cutoff.
        const bool use_atomic_extreme_up = !is_deterministic && !is_low_prec &&
            nc <= max_blocks(/*axis=*/0, /*threads=*/32) &&
            static_cast<double>(osizeH) * osizeW >
                64.0 * static_cast<double>(isizeH) * isizeW;

        if (use_atomic_extreme_up) {
          gradInput.zero_();
          const auto index_type =
              canUse32BitIndexMath(input) && canUse32BitIndexMath(gradInput) &&
                  canUse32BitIndexMath(gradOutput)
              ? ScalarType::Int
              : ScalarType::Long;
          AT_DISPATCH_FLOATING_TYPES(
              input.scalar_type(), "adaptive_avg_pool2d_backward_cuda", [&] {
                const scalar_t *gradOutput_data = gradOutput.const_data_ptr<scalar_t>();
                scalar_t *gradInput_data = gradInput.mutable_data_ptr<scalar_t>();
                int blocksH = std::max((int)(16L / sizeD), 1);
                dim3 blocks(nc, blocksH);
                dim3 threads(32, 8);
                AT_DISPATCH_INDEX_TYPES(
                    index_type, "adaptive_avg_pool2d_backward_cuda_index", [&] {
                      atomic_adaptive_average_gradinput<scalar_t, index_t>
                          <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                              gradInput_data, gradOutput_data,
                              isizeH, isizeW, osizeH, osizeW);
                      C10_CUDA_KERNEL_LAUNCH_CHECK();
                    });
              });
        } else {
          constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
          constexpr int kPlanes = 4;

          // Up to 256 threads tile (iw, ih); leftover threads take more plane
          // groups along z (capped by maxThreadsDim[2] and 64). tz shrinks so
          // the grid keeps at least 4 blocks per SM.
          // Example: input (16, 512, 1, 1024) gets block (32, 1, 8): one row of
          // 32 columns, 8 plane groups.
          const int64_t tx =
              std::min<int64_t>(32, c10::llvm::PowerOf2Ceil(isizeW));
          const int64_t ty =
              std::min<int64_t>(256 / tx, c10::llvm::PowerOf2Ceil(isizeH));
          const int64_t gx = (isizeW + tx - 1) / tx;
          const int64_t gy = (isizeH + ty - 1) / ty;
          const int64_t plane_groups = (nc + kPlanes - 1) / kPlanes;
          const int64_t min_blocks = 4 * props->multiProcessorCount;
          const int64_t max_tz = std::min<int64_t>(64, props->maxThreadsDim[2]);
          const int64_t tz = std::max<int64_t>(
              1,
              std::min<int64_t>(
                  {max_tz,
                   256 / (tx * ty),
                   static_cast<int64_t>(c10::llvm::PowerOf2Floor(
                       plane_groups * gx * gy / min_blocks))}));

          // c10::IntDivider<uint32_t> requires both divisor and dividend <= INT32_MAX.
          // Dividing avoids uint64_t multiplication overflow while implying each dim <= INT32_MAX.
          const bool use_tiled_32bit =
              isizeH <= kInt32Max / osizeH &&
              isizeW <= kInt32Max / osizeW &&
              gx <= max_blocks(/*axis=*/0, tx) &&
              gy <= max_blocks(/*axis=*/1, ty);

          AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16,
              input.scalar_type(), "adaptive_avg_pool2d_backward_cuda", [&] {
                const scalar_t *gradOutput_data = gradOutput.const_data_ptr<scalar_t>();
                scalar_t *gradInput_data = gradInput.mutable_data_ptr<scalar_t>();

                if (use_tiled_32bit) {
                  const uint32_t gz = static_cast<uint32_t>(std::min<int64_t>(
                      (plane_groups + tz - 1) / tz,
                      max_blocks(/*axis=*/2, tz)));
                  dim3 grid(
                      static_cast<uint32_t>(gx), static_cast<uint32_t>(gy), gz);
                  dim3 block(
                      static_cast<uint32_t>(tx),
                      static_cast<uint32_t>(ty),
                      static_cast<uint32_t>(tz));
                  auto launch_32bit = [&](auto planes_on_thread_z) {
                    adaptive_average_gradinput_32bit<
                        scalar_t,
                        kPlanes,
                        decltype(planes_on_thread_z)::value>
                        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                            gradInput_data,
                            gradOutput_data,
                            nc,
                            static_cast<uint32_t>(isizeH),
                            static_cast<uint32_t>(isizeW),
                            static_cast<uint32_t>(osizeH),
                            static_cast<uint32_t>(osizeW),
                            c10::IntDivider<uint32_t>(
                                static_cast<uint32_t>(isizeH)),
                            c10::IntDivider<uint32_t>(
                                static_cast<uint32_t>(isizeW)),
                            c10::IntDivider<uint32_t>(
                                static_cast<uint32_t>(osizeH)),
                            c10::IntDivider<uint32_t>(
                                static_cast<uint32_t>(osizeW)));
                  };
                  if (tz == 1) {
                    launch_32bit(std::false_type{});
                  } else {
                    launch_32bit(std::true_type{});
                  }
                } else {
                  const int64_t threads = 256;
                  const uint32_t blocks =
                      static_cast<uint32_t>(std::min<int64_t>(
                          (numel + threads - 1) / threads,
                          max_blocks(/*axis=*/0, threads)));
                  adaptive_average_gradinput_64bit<scalar_t>
                      <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                          gradInput_data,
                          gradOutput_data,
                          nc,
                          isizeH,
                          isizeW,
                          osizeH,
                          osizeW);
                }
                C10_CUDA_KERNEL_LAUNCH_CHECK();
              });
        }
        break;
      }
      default:
        TORCH_CHECK(
          false,
          "Unsupported memory format. Supports only ChannelsLast, Contiguous");

    }
  }

} // namespace

  Tensor& adaptive_avg_pool2d_out_cuda(
    const Tensor& input,
    IntArrayRef output_size,
    Tensor& output)
  {
    adaptive_avg_pool2d_out_cuda_template(
      output, input, output_size);
    return output;
  }

  Tensor adaptive_avg_pool2d_cuda(
    at::Tensor const& input,
    IntArrayRef output_size)
  {
    auto output = at::empty({0}, input.options());
    adaptive_avg_pool2d_out_cuda_template(
      output, input, output_size);
    return output;
  }

  Tensor& adaptive_avg_pool2d_backward_out_cuda(
    Tensor& gradInput,
    const Tensor& gradOutput,
    const Tensor& input)
  {
    gradInput.resize_as_(input);
    if (gradInput.numel() != 0) {
      adaptive_avg_pool2d_backward_out_cuda_template(
        gradInput, gradOutput, input);
    }
    return gradInput;
  }

  Tensor adaptive_avg_pool2d_backward_cuda(
    const Tensor& gradOutput,
    const Tensor& input)
  {
    auto gradInput = at::empty_like(input, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    if (gradInput.numel() != 0) {
      adaptive_avg_pool2d_backward_out_cuda_template(
        gradInput, gradOutput, input);
    }
    return gradInput;
  }

} // namespace at::native

#undef BLOCK_STRIDE
#undef CUDA_MAX_THREADS
#undef START_IND
#undef END_IND
