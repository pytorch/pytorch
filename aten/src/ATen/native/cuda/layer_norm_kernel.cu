#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/layer_norm.h>

#include <algorithm>
#include <bit>
#include <tuple>
#include <type_traits>

#include <ATen/core/Tensor.h>
#include <ATen/AccumulateType.h>
#include <ATen/Dispatch.h>
#include <ATen/ceil_div.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/detail/IndexUtils.cuh>
#include <ATen/native/cpu/mixed_data_type.h>
#include <ATen/native/cuda/block_reduce.cuh>
#include <ATen/native/cuda/thread_constants.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like_native.h>
#include <ATen/ops/native_layer_norm_native.h>
#include <ATen/ops/native_layer_norm_backward_native.h>
#include <ATen/ops/zeros_like_native.h>
#endif

#include <c10/cuda/CUDAMathCompat.h>
#include <c10/util/env.h>

#ifdef USE_ROCM
#include <ATen/cuda/detail/ROCmMacros.cuh>
#include <ATen/cuda/detail/ROCmArch.h>
#endif


namespace at::native {

namespace {

constexpr int kCUDANumThreads = 256;
constexpr int vec_size = 4; //we could make it dependent on dtype, but that would lead to different results between float and low-p types

// aligned vector generates vectorized load/store on CUDA (copy-pasted from MemoryAccess.cuh)
template<typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vector {
  scalar_t val[vec_size];
};

// Checks alignment of buffers for using vectorized loads / stores
template<typename T>
bool can_vectorize(const T * ptr, int alignment) {
  uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  return addr % alignment == 0;
};


template <typename T, typename T_ACC, bool rms_norm>
__global__ void RowwiseMomentsCUDAKernel(
    int64_t M,
    int64_t N,
    T_ACC eps,
    const T* X,
    T_ACC* mean,
    T_ACC* rstd) {
  using WelfordType = WelfordData<T_ACC, int64_t>;
  using WelfordOp =
      WelfordOps<T_ACC, T_ACC, int64_t, std::pair<T_ACC, T_ACC>>;

  alignas(WelfordType) __shared__
      char val_shared[sizeof(WelfordType) * C10_WARP_SIZE_UPPER_BOUND];
  WelfordType* val_shared_ptr = reinterpret_cast<WelfordType*>(val_shared);

#if defined(USE_ROCM)
  for (int64_t i = blockIdx.x; i < M; i += gridDim.x) {
#else
  (void)M;
  const int64_t i = blockIdx.x;
#endif
  WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
  WelfordType val(0, 0, 0, 0);

  for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
    const int64_t index = i * N + j;
    val = welford_op.reduce(val, static_cast<T_ACC>(X[index]), index);
  }
  val = cuda_utils::BlockReduce(
      val,
      welford_op,
      /*identity_element=*/WelfordType(0, 0, 0, 0),
      val_shared_ptr);

  if (threadIdx.x == 0) {
    auto [m2, m1] = welford_op.project(val);
    if constexpr (!rms_norm){
      mean[i] = m1;
      rstd[i] = c10::cuda::compat::rsqrt(m2 + eps);
    } else {
      rstd[i] = c10::cuda::compat::rsqrt(m2 + m1 * m1 + eps);
    }

  }
#if defined(USE_ROCM)
  }
#endif
}

template <typename T, typename T_ACC, bool rms_norm, typename param_t = T>
__global__ void LayerNormForwardCUDAKernel(
    int64_t M,
    int64_t N,
    const T* X,
    const T_ACC* mean,
    const T_ACC* rstd,
    const param_t* gamma,
    const param_t* beta,
    T* Y) {
#if defined(USE_ROCM)
  for (int64_t i = blockIdx.x; i < M; i += gridDim.x) {
#else
  (void)M;
  const int64_t i = blockIdx.x;
#endif
  for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
    const int64_t index = i * N + j;
    const T_ACC gamma_v =
        gamma == nullptr ? T_ACC(1) : static_cast<T_ACC>(gamma[j]);
    if constexpr (!rms_norm){
      const T_ACC beta_v =
          beta == nullptr ? T_ACC(0) : static_cast<T_ACC>(beta[j]);
      Y[index] = (static_cast<T_ACC>(X[index]) - static_cast<T_ACC>(mean[i])) *
              static_cast<T_ACC>(rstd[i]) * gamma_v +
          beta_v;
    } else {
      Y[index] = (static_cast<T_ACC>(X[index])) * static_cast<T_ACC>(rstd[i]) * gamma_v;
    }
  }
#if defined(USE_ROCM)
  }
#endif
}

struct WelfordDataLN{
  float mean;
  float sigma2;
  float count;
  C10_HOST_DEVICE WelfordDataLN(): mean(0.f), sigma2(0.f), count(0.f){}
  C10_HOST_DEVICE WelfordDataLN(float mean, float sigma2, float count): mean(mean), sigma2(sigma2), count(count) {}
};

template<typename U, bool rms_norm> __device__
WelfordDataLN cuWelfordOnlineSum(
  const U val,
  const WelfordDataLN& curr_sum)
{
  if constexpr (!rms_norm){
    U delta = val - curr_sum.mean;
    U new_count = curr_sum.count + 1.f;
    // TODO: should this use __fdividef?
    auto fn_rcp_mul = [](auto a, auto b) {return a * (1.0f / b);};
#if defined(USE_ROCM) && defined(USE_LAYERNORM_FAST_RECIPROCAL)
    //Due to low CU count, we run into accuracy issues on gfx90a with `__builtin_amdgcn_rcpf`
    U new_mean =  curr_sum.mean +  (__builtin_amdgcn_processor_is("gfx90a") ? fn_rcp_mul(delta, new_count)
                           : delta * __builtin_amdgcn_rcpf(new_count));
#else
    //proper division is slow, this is less accurate but noticeably faster:
    U new_mean = curr_sum.mean + fn_rcp_mul(delta, new_count);
#endif
    return {new_mean, curr_sum.sigma2 + delta * (val - new_mean), new_count};
  } else{
    return {0.f, curr_sum.sigma2 + val * val, 0};
  }
}

template<bool rms_norm> __device__
WelfordDataLN cuWelfordCombine(
  const WelfordDataLN dataB,
  const WelfordDataLN dataA
) {
  if constexpr (!rms_norm){
    using U = decltype(dataB.count);
    U delta = dataB.mean - dataA.mean;
    U count = dataA.count + dataB.count;
    U mean, sigma2;
    if (count > decltype(dataB.count){0}) {
      // TODO: should this use __fdividef?
      auto fn_rcp = [](auto a) {return 1.0f / a;};
#if defined(USE_ROCM) && defined(USE_LAYERNORM_FAST_RECIPROCAL)
//Due to low CU count, we run into accuracy issues on gfx90a with `__builtin_amdgcn_rcpf`
      auto coef = __builtin_amdgcn_processor_is("gfx90a") ? fn_rcp(count): __builtin_amdgcn_rcpf(count);
#else
      auto coef = fn_rcp(count); //NB we don't use --use_fast_math, but this is emulation, 1./count goes to intrinsic, `* coef` is multiplication, instead of slow fp division
#endif
      auto nB = dataB.count * coef;
      // Welford increment, not a weighted average of the two means: the rounding
      // of nA and nB does not guarantee nA+nB == 1, even with an exact reciprocal.
      mean = (dataA.count == U(0)) ? dataB.mean : dataA.mean + delta * nB;
      sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
    } else {
      mean = U(0);
      sigma2 = U(0);
    }
    return {mean, sigma2, count};
  } else {
    return {0.f, dataB.sigma2 + dataA.sigma2, 0};
  }
}

template<typename T, bool rms_norm = false, bool packed = false>
__device__ WelfordDataLN compute_stats(
  const T*  __restrict__ X,
  const int N,
  float * buf
  ) {
    //X points to the row to read
    using vec_t = aligned_vector<T, vec_size>;
    using acc_t = acc_type<T, true>;
    const vec_t * X_vec = reinterpret_cast<const vec_t*>(X);
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N/vec_size;
    WelfordDataLN wd(0.f, 0.f, 0.f);
    //no tail, we check that N is multiple of vec_size
    for (int i = thrx; i < n_vec_to_read; i += numx) {
      vec_t data = X_vec[i];
      #pragma unroll
      for (int ii=0; ii < vec_size; ii++){
        wd = cuWelfordOnlineSum<acc_t, rms_norm>(static_cast<acc_t>(data.val[ii]), wd);
      }
    }
    if constexpr (packed) {
      // reduce within the blockDim.x lanes of each row
      for (int offset = (blockDim.x >> 1); offset > 0; offset >>= 1) {
        WelfordDataLN wdB{WARP_SHFL_DOWN(wd.mean, offset, blockDim.x),
                          WARP_SHFL_DOWN(wd.sigma2, offset, blockDim.x),
                          WARP_SHFL_DOWN(wd.count, offset, blockDim.x)};
        wd = cuWelfordCombine<rms_norm>(wd, wdB);
      }
      return WelfordDataLN{WARP_SHFL(wd.mean, 0, blockDim.x), WARP_SHFL(wd.sigma2, 0, blockDim.x)/float(N), 0.f};
    } else {
      // intra-warp reduction
      for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
          WelfordDataLN wdB{WARP_SHFL_DOWN(wd.mean, offset),
                            WARP_SHFL_DOWN(wd.sigma2, offset),
                            WARP_SHFL_DOWN(wd.count, offset)};
          wd = cuWelfordCombine<rms_norm>(wd, wdB);
      }
      // threadIdx.x == 0 has correct values for each warp
      // inter-warp reductions
      if (blockDim.y > 1) {
        float * meansigmabuf = buf;
        float * countbuf = buf + blockDim.y;
        for (int offset = blockDim.y/2;  offset > 0;  offset /= 2) {
          // upper half of warps write to shared
          if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2*offset) {
            const int wrt_y = threadIdx.y - offset;
            meansigmabuf[2*wrt_y] = wd.mean;
            meansigmabuf[2*wrt_y+1] = wd.sigma2;
            countbuf[wrt_y] = wd.count;
          }
          __syncthreads();
          // lower half merges
          if (threadIdx.x == 0 && threadIdx.y < offset) {
            WelfordDataLN wdB{meansigmabuf[2*threadIdx.y],
                            meansigmabuf[2*threadIdx.y+1],
                            countbuf[threadIdx.y]};
            wd = cuWelfordCombine<rms_norm>(wd, wdB);
          }
          __syncthreads();
        }
        if (threadIdx.x == 0 && threadIdx.y ==0) {
          meansigmabuf[0] = wd.mean;
          meansigmabuf[1] = wd.sigma2/float(N);
        }
        __syncthreads();
        return WelfordDataLN{meansigmabuf[0], meansigmabuf[1],0.f};

      } else {
        return WelfordDataLN{WARP_SHFL(wd.mean,0), WARP_SHFL(wd.sigma2,0)/float(N), 0.f};
      }
    }
}


template <typename T, typename T_ACC, bool rms_norm = false, typename param_t = T, bool packed = false,
typename std::enable_if_t<!std::is_same_v<T, double>, int> = 0>
__device__ __inline__ void vectorized_layer_norm_kernel_impl(
  const int N,
  const int64_t M,
  T_ACC eps,
  const  T* __restrict__ X,
  const  param_t* gamma,
  const  param_t* beta,
  T_ACC* mean,
  T_ACC* rstd,
  T* Y){
    extern __shared__ float s_data[]; //if we made smem WelfordDataLN type, there would be bank conflicts,
    //as one thread would have to write 3 consecutive floats
    auto i1 = blockIdx.x;
    [[maybe_unused]] bool past_last_row = false;
    if constexpr (packed) {
      // packed rows share a block, rows past M reuse row M - 1 for the shuffles and skip the writes
      const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.z + threadIdx.z;
      past_last_row = row >= M;
      i1 = static_cast<unsigned int>(past_last_row ? M - 1 : row);
    }
    const int64_t row_offset = static_cast<int64_t>(i1) * static_cast<int64_t>(N);
    const T * block_row = X + row_offset;
    WelfordDataLN wd = compute_stats<T, rms_norm, packed>(block_row, N, s_data);
    if constexpr (packed) {
      if (past_last_row) {
        return;
      }
    }

    using vec_t = aligned_vector<T, vec_size>;
    using param_vec_t = aligned_vector<param_t, vec_size>;
    const vec_t * X_vec = reinterpret_cast<const vec_t*>(block_row);
    const param_vec_t * gamma_vec = (gamma != nullptr) ? reinterpret_cast<const param_vec_t*>(gamma) : nullptr;
    const param_vec_t * beta_vec = (beta != nullptr) ? reinterpret_cast<const param_vec_t*>(beta) : nullptr;
    vec_t * Y_vec = reinterpret_cast<vec_t*>(Y + row_offset);

    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N/vec_size;

    T_ACC rstd_val = c10::cuda::compat::rsqrt(wd.sigma2 + eps);

    // No tail, N is guaranteed to be multiple of vec size
    for (int i = thrx; i < n_vec_to_read; i += numx) {
      vec_t data = X_vec[i];
      vec_t out;

      // Computation is performed in T_ACC, X is cast to T_ACC and result is implicitly cast to T
      if (gamma_vec != nullptr && beta_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
          if constexpr (!rms_norm){
            out.val[ii] = static_cast<T_ACC>(gamma_vec[i].val[ii]) * (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean))
              + static_cast<T_ACC>(beta_vec[i].val[ii]);
          } else {
            out.val[ii] = static_cast<T_ACC>(gamma_vec[i].val[ii]) * (rstd_val * static_cast<T_ACC>(data.val[ii]));
          }
        }
      } else if (gamma_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
          if constexpr (!rms_norm){
            out.val[ii] = static_cast<T_ACC>(gamma_vec[i].val[ii]) * (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean));
          } else {
            out.val[ii] = static_cast<T_ACC>(gamma_vec[i].val[ii]) * (rstd_val * static_cast<T_ACC>(data.val[ii]));
          }
        }
      } else if (beta_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
            out.val[ii] = (rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean)) + static_cast<T_ACC>(beta_vec[i].val[ii]);
        }
      } else {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
          if constexpr (!rms_norm){
            out.val[ii] = rstd_val * (static_cast<T_ACC>(data.val[ii]) - wd.mean);
          } else {
            out.val[ii] = rstd_val * static_cast<T_ACC>(data.val[ii]);
          }
        }
      }
      Y_vec[i] = out;
    }
    if (thrx == 0) {
      if constexpr (!rms_norm){
        mean[i1] = wd.mean;
      }
      rstd[i1] = rstd_val;
    }
}

template <typename T, typename T_ACC, bool rms_norm = false, typename param_t = T, bool packed = false,
typename std::enable_if_t<std::is_same_v<T, double>, int> = 0>
__device__ __inline__ void vectorized_layer_norm_kernel_impl(
  const int /*N*/,
  const int64_t /*M*/,
  T_ACC /*eps*/,
  const  T* __restrict__ /*X*/,
  const  param_t* /*gamma*/,
  const  param_t* /*beta*/,
  T_ACC* /*mean*/,
  T_ACC* /*rstd*/,
  T* /*Y*/){
    CUDA_KERNEL_ASSERT(false && "doesn't work with double");
  }

//to avoid windows SFINAE errors
template <typename T, typename T_ACC, bool rms_norm = false, typename param_t = T, bool packed = false>
__global__ void vectorized_layer_norm_kernel(
  const int N,
  const int64_t M,
  T_ACC eps,
  const  T* __restrict__ X,
  const  param_t* gamma,
  const  param_t* beta,
  T_ACC* mean,
  T_ACC* rstd,
  T* Y){
    vectorized_layer_norm_kernel_impl<T, T_ACC, rms_norm, param_t, packed>(N, M, eps, X, gamma, beta, mean, rstd, Y);
  }

#ifdef USE_ROCM
// gfx1250 rms_norm only: rows of at most one warp of vectors, one warp per row, blockDim.y warps per block and
// kRowsPerWarp rows in flight per warp, so that the loads and reductions of several rows overlap. Each lane keeps its
// vector of the row in registers and loads gamma once. Every row goes through the operations of
// vectorized_layer_norm_kernel<T, T_ACC, true> for such a row (which runs in one warp on wave32) in the same order,
// each rounded on its own (contraction is off), so the results are bitwise identical to that kernel;
// test_layer_norm_vectorized_row_shapes compares the two.
template <typename T, typename T_ACC, int kRowsPerWarp, typename param_t = T>
__global__ void vectorized_rms_norm_warp_per_row_kernel(
  const int64_t M,
  const int N,
  T_ACC eps,
  const  T* __restrict__ X,
  const  param_t* gamma,
  T_ACC* rstd,
  T* Y){
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__SPIRV__)
  if constexpr (!std::is_same_v<T, double>) {
    #pragma clang fp contract(off)
    using vec_t = aligned_vector<T, vec_size>;
    using acc_t = acc_type<T, true>;
    const int lane = threadIdx.x;
    const bool has_vec = lane < N / vec_size;
    using param_vec_t = aligned_vector<param_t, vec_size>;
    const param_vec_t * gamma_vec = (gamma != nullptr) ? reinterpret_cast<const param_vec_t*>(gamma) : nullptr;
    param_vec_t gamma_val;
    if (gamma_vec != nullptr && has_vec) {
      gamma_val = gamma_vec[lane];
    }
    const int64_t num_warps = static_cast<int64_t>(gridDim.x) * blockDim.y;
    for (int64_t first_row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y; first_row < M;
         first_row += num_warps * kRowsPerWarp) {
      vec_t data[kRowsPerWarp];
      acc_t sum_sq[kRowsPerWarp];
      #pragma unroll
      for (int k = 0; k < kRowsPerWarp; k++) {
        const int64_t row = first_row + k * num_warps;
        sum_sq[k] = 0.f;
        if (has_vec && row < M) {
          data[k] = reinterpret_cast<const vec_t*>(X + row * N)[lane];
          #pragma unroll
          for (int ii=0; ii < vec_size; ii++){
            const acc_t v = static_cast<acc_t>(data[k].val[ii]);
            sum_sq[k] = sum_sq[k] + v * v;
          }
        }
      }
      for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
        #pragma unroll
        for (int k = 0; k < kRowsPerWarp; k++) {
          sum_sq[k] = sum_sq[k] + WARP_SHFL_DOWN(sum_sq[k], offset);
        }
      }
      #pragma unroll
      for (int k = 0; k < kRowsPerWarp; k++) {
        const int64_t row = first_row + k * num_warps;
        if (row < M) {
          const T_ACC rstd_val = c10::cuda::compat::rsqrt(WARP_SHFL(sum_sq[k], 0) / float(N) + eps);
          if (has_vec) {
            vec_t out;
            if (gamma_vec != nullptr) {
              #pragma unroll
              for (int ii=0; ii < vec_size; ii++){
                out.val[ii] = static_cast<T_ACC>(gamma_val.val[ii]) * (rstd_val * static_cast<T_ACC>(data[k].val[ii]));
              }
            } else {
              #pragma unroll
              for (int ii=0; ii < vec_size; ii++){
                out.val[ii] = rstd_val * static_cast<T_ACC>(data[k].val[ii]);
              }
            }
            reinterpret_cast<vec_t*>(Y + row * N)[lane] = out;
          }
          if (lane == 0) {
            rstd[row] = rstd_val;
          }
        }
      }
    }
  }
#else
  CUDA_KERNEL_ASSERT_MSG(false, "Fatal! vectorized_rms_norm_warp_per_row_kernel is gfx1250-only");
#endif
}
#endif


template<typename T, typename T_ACC, bool rms_norm, typename param_t = T>
__device__ __inline__ void compute_gI(
  const T* __restrict__ dY,
  const T* __restrict__ X,
  const T_ACC* __restrict__ mean,
  const T_ACC* __restrict__ rstd,
  const param_t* __restrict__ gamma,
  T* dX,
  const int N,
  T_ACC * buf){
    const auto i1 = blockIdx.x;
    const int64_t row_offset = static_cast<int64_t>(i1) * static_cast<int64_t>(N);
    T_ACC mean_val = 0;
    if constexpr (!rms_norm){
      mean_val = mean[i1];
    }
    const T_ACC rstd_val = rstd[i1];
    T_ACC stats_x1{0}, stats_x2{0};
    constexpr int unroll = 4;
    auto l = unroll * threadIdx.x;
    const T * X_i = X + row_offset;
    const T * dY_i = dY + row_offset;
    T * dX_i = dX + row_offset;
    //vectorized reads don't improve perf, so use regular unrolling

    for (; l+unroll - 1 < N; l += blockDim.x * unroll){
      #pragma unroll
      for (int k=0; k< unroll; k++){
          const auto gamma_val = (gamma != nullptr) ? static_cast<T_ACC>(gamma[l+k]) : T_ACC(1);
          const auto c_h = static_cast<T_ACC>(X_i[l+k]);
          const auto c_loss = static_cast<T_ACC>(dY_i[l+k]);
          if constexpr (!rms_norm){
            stats_x1 += c_loss * gamma_val;
            stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
          } else {
            stats_x2 += c_loss * gamma_val * (c_h) * rstd_val;
          }
      }
    }
    for (;  l < N; l ++) {
          const auto gamma_val = (gamma != nullptr) ? static_cast<T_ACC>(gamma[l]) : T_ACC(1);
          const auto c_h = static_cast<T_ACC>(X_i[l]);
          const auto c_loss = static_cast<T_ACC>(dY_i[l]);
          if constexpr (!rms_norm){
            stats_x1 += c_loss * gamma_val;
            stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
          } else {
            stats_x2 += c_loss * gamma_val * (c_h) * rstd_val;
          }
    }
    if constexpr (!rms_norm){
      stats_x1 = cuda_utils::BlockReduceSum(stats_x1, buf);
    }
    stats_x2 = cuda_utils::BlockReduceSum(stats_x2, buf);
    if (threadIdx.x == 0) {
      if constexpr (!rms_norm){
        buf[0] = stats_x1;
      }
      buf[1] = stats_x2;
    }
    __syncthreads();
    if constexpr (!rms_norm){
      stats_x1 = buf[0];
    }
    stats_x2 = buf[1];
    T_ACC fH = N;
    T_ACC term1 = (T_ACC(1) / fH) * rstd_val;

    for (int l = threadIdx.x; l < N; l += blockDim.x){
        const auto x = X_i[l];
        const auto dy = dY_i[l];
        const auto gamma_val = (gamma != nullptr) ? static_cast<T_ACC>(gamma[l]) : T_ACC(1);

        T_ACC f_grad_input = fH * gamma_val * dy;
        if constexpr (!rms_norm){
          f_grad_input -= (x - mean_val) * rstd_val * stats_x2;
          f_grad_input -= stats_x1;
        } else {
          f_grad_input -= (x) * rstd_val * stats_x2;
        }

        f_grad_input *= term1;
        dX_i[l] = f_grad_input;
    }
  }


template<typename T, typename T_ACC, bool rms_norm, typename param_t = T>
__global__ void layer_norm_grad_input_kernel(
  const T* __restrict__ dY,
  const T* __restrict__ X,
  const T_ACC* __restrict__ mean,
  const T_ACC* __restrict__ rstd,
  const param_t* __restrict__ gamma,
  T*  dX,
  const int N){
    alignas(sizeof(double)) extern __shared__ char s_data1[];
    T_ACC * buf = reinterpret_cast<T_ACC*>(&s_data1);

    compute_gI<T, T_ACC, rms_norm, param_t>(dY, X, mean, rstd, gamma, dX, N, buf);
  }


// This implementation gets called when input buffers (dY, X, gamma and dX) are aligned
// to vec_size * sizeof(T). Compared to the unvectorized implementation, it is about 10%
// faster measured at PT operator level, with cases seeing a 2X speedup (where N >> M).
// There are no noticeable regressions on the rest of the sizes.

template<typename T, typename T_ACC, bool rms_norm, typename param_t = T>
__global__ void layer_norm_grad_input_kernel_vectorized(
  const T* __restrict__ dY,
  const T* __restrict__ X,
  const T_ACC* __restrict__ mean,
  const T_ACC* __restrict__ rstd,
  const param_t* __restrict__ gamma,
  T* dX,
  const int N) {
  alignas(sizeof(double)) extern __shared__ char shared_data[];
  T_ACC* reduce_buf = reinterpret_cast<T_ACC*>(&shared_data);

  const auto bIdx = blockIdx.x;
  const int64_t row_offset = static_cast<int64_t>(bIdx) * static_cast<int64_t>(N);
  T_ACC mean_val = 0;
  if constexpr (!rms_norm){
    mean_val = mean[bIdx];
  }
  const T_ACC rstd_val = rstd[bIdx];
  const T* X_i = X + row_offset;
  const T* dY_i = dY + row_offset;
  T* dX_i = dX + row_offset;

  using vec_t = aligned_vector<T, vec_size>;
  using param_vec_t = aligned_vector<param_t, vec_size>;
  const vec_t* const X_i_vec_ptr = reinterpret_cast<const vec_t*>(X_i);
  const vec_t* const dY_i_vec_ptr = reinterpret_cast<const vec_t*>(dY_i);
  const param_vec_t* const gamma_vec_ptr = (gamma != nullptr) ? reinterpret_cast<const param_vec_t*>(gamma) : nullptr;
  vec_t* const dX_i_vec = reinterpret_cast<vec_t*>(dX_i);

  vec_t X_i_vec_reg, dY_i_vec_reg, dX_i_vec_reg;
  param_vec_t gamma_vec_reg;
  for (int k = 0; k < vec_size; ++k) {
    gamma_vec_reg.val[k] = param_t(1);
  }

  T_ACC stats_x1{0}, stats_x2{0};
  unsigned int l = threadIdx.x * vec_size;
  for (; l + vec_size - 1 < N; l += blockDim.x * vec_size) {
    unsigned int vec_idx = l / vec_size;
    if (gamma != nullptr) {
      gamma_vec_reg = gamma_vec_ptr[vec_idx];
    }

    X_i_vec_reg = X_i_vec_ptr[vec_idx];
    dY_i_vec_reg = dY_i_vec_ptr[vec_idx];

    for (int k = 0; k < vec_size; ++k) {
      const auto gamma_val = static_cast<T_ACC>(gamma_vec_reg.val[k]);
      const auto c_h = static_cast<T_ACC>(X_i_vec_reg.val[k]);
      const auto c_loss = static_cast<T_ACC>(dY_i_vec_reg.val[k]);
      if constexpr (!rms_norm){
        stats_x1 += c_loss * gamma_val;
        stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
      } else {
        stats_x2 += c_loss * gamma_val * (c_h) * rstd_val;
      }
    }
  }

  // Tail Loop
  for (; l < N; l++) {
    const auto gamma_val = (gamma != nullptr) ? static_cast<T_ACC>(gamma[l]) : T_ACC(1);
    const auto c_h = static_cast<T_ACC>(X_i[l]);
    const auto c_loss = static_cast<T_ACC>(dY_i[l]);
    if constexpr (!rms_norm){
      stats_x1 += c_loss * gamma_val;
      stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
    } else{
      stats_x2 += c_loss * gamma_val * (c_h) * rstd_val;
    }
  }

  // Reduction in Shared Memory
  if constexpr (!rms_norm){
    stats_x1 = cuda_utils::BlockReduceSum(stats_x1, reduce_buf);
  }
  stats_x2 = cuda_utils::BlockReduceSum(stats_x2, reduce_buf);
  if (threadIdx.x == 0) {
    if constexpr (!rms_norm){
      reduce_buf[0] = stats_x1;
    }
    reduce_buf[1] = stats_x2;
  }
  __syncthreads();
  if constexpr (!rms_norm){
    stats_x1 = reduce_buf[0];
  }
  stats_x2 = reduce_buf[1];

  T_ACC fH = N;
  T_ACC term1 = (T_ACC(1) / fH) * rstd_val;

  l = threadIdx.x * vec_size;
  for (; l + vec_size - 1 < N; l += blockDim.x * vec_size) {
    unsigned int vec_idx = l / vec_size;
    if (gamma != nullptr) {
      gamma_vec_reg = gamma_vec_ptr[vec_idx];
    }

    X_i_vec_reg = X_i_vec_ptr[vec_idx];
    dY_i_vec_reg = dY_i_vec_ptr[vec_idx];

    for (int k = 0; k < vec_size; ++k) {
      const auto gamma_val = static_cast<T_ACC>(gamma_vec_reg.val[k]);
      const auto x = static_cast<T_ACC>(X_i_vec_reg.val[k]);
      const auto dy = static_cast<T_ACC>(dY_i_vec_reg.val[k]);

      T_ACC f_grad_input = fH * gamma_val * dy;
      if constexpr (!rms_norm){
        f_grad_input -= (x - mean_val) * rstd_val * stats_x2;
        f_grad_input -= stats_x1;
      } else {
        f_grad_input -= (x) * rstd_val * stats_x2;
      }
      f_grad_input *= term1;
      dX_i_vec_reg.val[k] = f_grad_input;
    }

    dX_i_vec[vec_idx] = dX_i_vec_reg;
  }

  // Tail Loop
  for (; l < N; l += blockDim.x) {
    const auto x = X_i[l];
    const auto dy = dY_i[l];
    const auto gamma_val = (gamma != nullptr) ? static_cast<T_ACC>(gamma[l]) : T_ACC(1);

    T_ACC f_grad_input = fH * gamma_val * dy;
    if constexpr (!rms_norm){
      f_grad_input -= (x - mean_val) * rstd_val * stats_x2;
      f_grad_input -= stats_x1;
    } else {
      f_grad_input -= (x) * rstd_val * stats_x2;
    }
    f_grad_input *= term1;
    dX_i[l] = f_grad_input;
  }
}


template <typename T, typename T_ACC, bool rms_norm, typename param_t = T>
__global__ void GammaBetaBackwardSimpleCUDAKernel(
    int64_t M,
    int64_t N,
    const T* dY,
    const T* X,
    const T_ACC* mean,
    const T_ACC* rstd,
    param_t* dg,
    param_t* db) {
  const int64_t j = ((int64_t) blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < N) {
    T_ACC sum1 = 0;
    T_ACC sum2 = 0;
    for (int64_t i = 0; i < M; ++i) {
      const int64_t index = i * N + j;
      if constexpr (!rms_norm){
        sum1 += dg == nullptr ? T_ACC(0)
                              : static_cast<T_ACC>(dY[index]) *
                (static_cast<T_ACC>(X[index]) - static_cast<T_ACC>(mean[i])) *
                static_cast<T_ACC>(rstd[i]);
        sum2 += db == nullptr ? T_ACC(0) : static_cast<T_ACC>(dY[index]);
      } else {
        sum1 += dg == nullptr ? T_ACC(0)
                              : static_cast<T_ACC>(dY[index]) *
                (static_cast<T_ACC>(X[index])) * static_cast<T_ACC>(rstd[i]);
      }
    }
    if (dg != nullptr) {
      dg[j] = sum1;
    }
    if (db != nullptr) {
      if constexpr (!rms_norm){
        db[j] = sum2;
      }
    }
  }
}

template <typename T, typename T_ACC,
unsigned int block_dim_x,
unsigned int block_dim_y,
unsigned int rows_per_block_y,
bool check_x,
bool check_y,
bool rms_norm>
__device__
__forceinline__
void
blockReduceGammaBetaBackwardsHelper(
    int64_t M_start,
    int64_t M,
    int64_t N,
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd,
    T_ACC &dg_sum,
    T_ACC &db_sum
) {
  constexpr int rows_per_thread_y = rows_per_block_y / block_dim_y;
  int64_t thread_x = blockIdx.x * block_dim_x + threadIdx.x;

    int lane_id = (threadIdx.y * blockDim.x + threadIdx.x) & (C10_WARP_SIZE - 1);
    int64_t mean_index = M_start + threadIdx.y * rows_per_thread_y;
    T_ACC warp_mean = 0, warp_rstd = 0;
    if (lane_id < rows_per_thread_y && mean_index + lane_id < M) {
      if constexpr (!rms_norm){
        warp_mean = mean[mean_index + lane_id];
      }
      warp_rstd = rstd[mean_index + lane_id];
    }
    // We do a WARP_SYNC() here because we use WARP_SHFL below to access
    // warp_mean and warp_rstd.
    WARP_SYNC();

    T_ACC dY_regs[rows_per_thread_y] = {0};
    T_ACC X_regs[rows_per_thread_y] = {0};
    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      int64_t current_y = M_start + threadIdx.y * rows_per_thread_y + i;
      bool active = true;
      if (check_x && thread_x >= N) {
        active = false;
      }
      if (check_y && current_y >= M) {
        active = false;
      }
      if (active) {
        dY_regs[i] = dY[current_y * N + thread_x];
        X_regs[i] = X[current_y * N + thread_x];
      }
    }

    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      T_ACC rstd_reg = WARP_SHFL(warp_rstd, i, C10_WARP_SIZE);
      if constexpr (!rms_norm){
        T_ACC mean_reg = WARP_SHFL(warp_mean, i, C10_WARP_SIZE);
        dg_sum += dY_regs[i] * (X_regs[i] - mean_reg) * rstd_reg;
        db_sum += dY_regs[i];
      } else{
        dg_sum += dY_regs[i] * (X_regs[i]) * rstd_reg;
      }
    }
}

template <typename T, typename T_ACC,
unsigned int block_dim_x,
unsigned int block_dim_y,
unsigned int rows_per_block_y,
bool check_x,
bool check_y,
bool rms_norm>
__device__
__forceinline__
void
blockReduceGammaBetaBackwardsWithChecks(
    int64_t M,
    int64_t N,
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd,
    T_ACC &dg_sum,
    T_ACC &db_sum
) {
  for (int64_t M_start = blockIdx.y * rows_per_block_y;
        M_start < M;
        M_start += rows_per_block_y * gridDim.y) {
    int64_t M_end = M_start + rows_per_block_y - 1;
    if (!check_y || M_end < M) {
      blockReduceGammaBetaBackwardsHelper<T, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, check_x, false, rms_norm>
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    } else {
      blockReduceGammaBetaBackwardsHelper<T, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, check_x, true, rms_norm>
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    }
  }
}

// block_dim_x is the number of threads in the x dimension per block.
// block_dim_y is the number of threads in the y dimension per block.
// rows_per_block_y is the size of the tile (number of data elements)
// in the y dimension per block.
// skip_block_reduction indicates whether we want to skip the block reduction
// step.
// Current usage:
//   M >> N  (skip=true, block_dim_y==1, gridDim.y>1):
//           It's faster to use two-pass process. Write partial sums and use
//           another kernel to do a full final reduction.
//   M < 64  (skip=true, block_dim_y==1, gridDim.y==1):
//           Use 1 y-thread to sum each column. No need to further reduce.
//   M >=64  (skip=false, block_dim_y>1, gridDim.y==1):
//           Use multiple y-threads. Requires block reduce.
// aligned_grid means the data size is a multiple of tile size. In that
// case we don't need to check for boundary conditions which can provide
// a further speedup by not needing instructions to check for edge cases
// and not needing predicate registers.
// T_OUT is the type of dg/db: T for final gradients, T_ACC for the per-block
// partial sums of the huge-M path so they are not rounded before the final sum.
template <typename T, typename T_ACC, typename T_OUT,
unsigned int block_dim_x, unsigned int block_dim_y,
unsigned int rows_per_block_y,
bool skip_block_reduction,
bool aligned_grid,
bool rms_norm
>
__global__
void
__launch_bounds__(block_dim_x * block_dim_y)
 GammaBetaBackwardCUDAKernelTemplate(
    int64_t M,
    int64_t N,
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd,
    T_OUT* __restrict__ dg,
    T_OUT* __restrict__ db) {

  // This assert is a compile-time check only.
  constexpr int rows_per_thread_y = rows_per_block_y / block_dim_y;
  static_assert(rows_per_thread_y <= C10_WARP_SIZE_LOWER_BOUND);

  // skip_block_reduction must match (block_dim_y == 1).
  // See the parameter comments above.
  static_assert(skip_block_reduction == (block_dim_y == 1),
                "skip_block_reduction must match (block_dim_y == 1)");

  T_ACC dg_sum = 0;
  T_ACC db_sum = 0;

  if (aligned_grid) {
    // When N and M align perfectly with block_dim_x and block_dim_y, we
    // can skip boundary condition checks that waste instruction issue slots.
    blockReduceGammaBetaBackwardsWithChecks
          <T, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, false, false, rms_norm>
          (M, N, dY, X, mean, rstd, dg_sum, db_sum);
  } else {
    // In the general case we need to check boundary conditions in the M
    // dimension. However, we can still avoid boundary checks in the N dimension
    // for the inner blocks. So try to avoid those checks when possible.
    if (blockIdx.x * block_dim_x + block_dim_x - 1 < N) {
      blockReduceGammaBetaBackwardsWithChecks
          <T, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, false, true, rms_norm>
          (M, N, dY, X, mean, rstd, dg_sum, db_sum);
    } else {
      blockReduceGammaBetaBackwardsWithChecks
          <T, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, true, true, rms_norm>
          (M, N, dY, X, mean, rstd, dg_sum, db_sum);
    }
  }

  int64_t thread_x = ((int64_t)blockIdx.x) * block_dim_x + threadIdx.x;

  if constexpr (skip_block_reduction) {
    // Direct write path (no block reduction needed):
    //   gridDim.y == 1 (M < 64):   dg_sum is the final per-column total.
    //   gridDim.y >  1 (M >> N):   dg_sum is a per-block partial; the launcher
    //                              runs .sum(0) afterwards.
    // Note, currently blockDim.y == 1 for both cases above.
    if (aligned_grid || thread_x < N) {
      int64_t thread_y = ((int64_t)blockIdx.y) * blockDim.y + threadIdx.y;
      if (dg) {
        dg[thread_y * N + thread_x] = dg_sum;
      }
      if (db && !rms_norm) {
        db[thread_y * N + thread_x] = db_sum;
      }
    }
  } else {
    // Block reduce path: block_dim_y > 1 means multiple y-threads share each
    // column. Transpose through shmem so a warp holds an entire column, then
    // warp shuffle reduce.
    static_assert(rows_per_thread_y <= C10_WARP_SIZE_LOWER_BOUND);
    alignas(sizeof(double)) extern __shared__ char s_data1[];
    T_ACC* s_data_typed = reinterpret_cast<T_ACC*>(&s_data1);
    T_ACC* s_dg;
    T_ACC* s_db;
    int padded_bx = (block_dim_x + 1);
    // Transpose dg and db.
    s_dg = s_data_typed;
    s_db = s_data_typed + (padded_bx * block_dim_y);
    s_dg[threadIdx.y * padded_bx + threadIdx.x] = dg_sum;
    s_db[threadIdx.y * padded_bx + threadIdx.x] = db_sum;
    __syncthreads();

    // Load transposed so that a warp holds an entire column
    // Because block_dim_x != block_dim_y in the general case, we need
    // some code to handle the general case.
    static_assert(block_dim_x * block_dim_y % C10_WARP_SIZE_LOWER_BOUND == 0);
    const int warps_available_to_reduce = block_dim_x * block_dim_y / C10_WARP_SIZE;
    int thread_id = threadIdx.y * block_dim_x + threadIdx.x;
    int warp_id = thread_id / C10_WARP_SIZE;
    int lane_id = thread_id & (C10_WARP_SIZE - 1);
    #pragma unroll
    for (int i = warp_id; i < block_dim_x; i += warps_available_to_reduce) {
      T_ACC reg_db, reg_dg;
      if (lane_id < block_dim_y) {
        reg_dg = s_dg[lane_id * padded_bx + i];
        reg_db = s_db[lane_id * padded_bx + i];
      }
      #pragma unroll
      for (unsigned delta = block_dim_y >> 1; delta >= 1; delta >>= 1) {
        reg_dg += WARP_SHFL_XOR(reg_dg, delta, C10_WARP_SIZE);
        reg_db += WARP_SHFL_XOR(reg_db, delta, C10_WARP_SIZE);
      }
      // Reduce is done. Now write it out to global memory.
      int64_t out_index = ((int64_t)blockIdx.x) * block_dim_x + i;
      if (threadIdx.x == 0 && (aligned_grid || out_index < N)) {
        if (dg) {
          dg[out_index] = reg_dg;
        }
        if (db && !rms_norm) {
          db[out_index] = reg_db;
        }
      }
    }
  }
}

template<typename T, typename T_ACC, typename T_OUT,
int block_dim_x, int block_dim_y,
int rows_per_block_y,
bool skip_block_reduction,
bool rms_norm>
void LaunchAndCheckGammaBetaBackwardKernel(
  bool aligned_grid,
  dim3 blocks,
  dim3 threads,
  size_t shmem_sz,
  cudaStream_t cuda_stream,
  const T* dY_data,
  const T* X_data,
  const T_ACC* mean_data,
  const T_ACC* rstd_data,
  int64_t M,
  int64_t N,
  T_OUT* dgamma_data,
  T_OUT* dbeta_data) {
if (aligned_grid) {
    GammaBetaBackwardCUDAKernelTemplate<T, T_ACC, T_OUT, block_dim_x, block_dim_y, rows_per_block_y, skip_block_reduction, true, rms_norm>
        <<<blocks, threads, shmem_sz, cuda_stream>>>(
            M,
            N,
            dY_data,
            X_data,
            mean_data,
            rstd_data,
            dgamma_data,
            dbeta_data);
  } else {
    GammaBetaBackwardCUDAKernelTemplate<T, T_ACC, T_OUT, block_dim_x, block_dim_y, rows_per_block_y, skip_block_reduction, false, rms_norm>
        <<<blocks, threads, shmem_sz, cuda_stream>>>(
            M,
            N,
            dY_data,
            X_data,
            mean_data,
            rstd_data,
            dgamma_data,
            dbeta_data);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<typename T, typename T_ACC,
int block_dim_x, int block_dim_y,
int rows_per_block_y, bool rms_norm, typename param_t = T>
void ConfigureAndLaunchGammaBetaBackwardKernel(
    const T* dY_data,
    const T* X_data,
    const T_ACC* mean_data,
    const T_ACC* rstd_data,
    int64_t M,
    int64_t N,
    Tensor* dgamma,
    Tensor* dbeta,
    cudaStream_t cuda_stream) {
  param_t* dgamma_data =
    dgamma->defined() ? dgamma->template data_ptr<param_t>() : nullptr;
  param_t* dbeta_data = dbeta->defined() ? dbeta->template data_ptr<param_t>() : nullptr;
  bool aligned_grid = (M % rows_per_block_y == 0) && (N % block_dim_x == 0);
  dim3 threads{block_dim_x, block_dim_y};
  dim3 blocks;
  blocks.x = (N + block_dim_x - 1) / block_dim_x;
  blocks.y = 1;
  size_t shmem_sz = (block_dim_x + 1) * block_dim_y * sizeof(T_ACC) * 2;
  // Note, blocks.y is a fixed value of 1 (see above) meaning gridDim.y == 1.
  // So block_dim_y alone decides whether we need to do block reduction.
  if constexpr (block_dim_y == 1) {
    // There is only 1 y-thread per column.
    // The accumulated result is the full per column sum; skip the block reduction.
    LaunchAndCheckGammaBetaBackwardKernel<T, T_ACC, param_t, block_dim_x, block_dim_y, rows_per_block_y, true, rms_norm>(
      aligned_grid, blocks, threads, shmem_sz, cuda_stream, dY_data, X_data, mean_data, rstd_data, M, N, dgamma_data, dbeta_data);
  } else {
    // block_dim_y > 1: multiple y-threads working on each column.
    // Need to perform block reduction to get the final result.
    LaunchAndCheckGammaBetaBackwardKernel<T, T_ACC, param_t, block_dim_x, block_dim_y, rows_per_block_y, false, rms_norm>(
      aligned_grid, blocks, threads, shmem_sz, cuda_stream, dY_data, X_data, mean_data, rstd_data, M, N, dgamma_data, dbeta_data);
  }

}

// We have a situation where M >> N and N is small: parallelizing gamma/beta
// backward across the M dimension in a separate kernel (below) pays off vs.
// the single fused-tile kernel. Shared by LaunchGammaBetaBackwardCUDAKernel's
// internal check and its ROCm caller so the two conditions cannot diverge.
inline bool ShouldUseHugeMGammaBetaBackwardKernel(int64_t M, int64_t N, int block_dim_x, int sm_count) {
  return M > 64 * 1024 && N / block_dim_x < sm_count / 2;
}

// Accept block_dim_x as a template parameter so ROCm can dispatch launch
// shapes based on runtime warp size while preserving compile-time specialization.
template<typename T, typename T_ACC, int block_dim_x, bool rms_norm, typename param_t = T>
void LaunchGammaBetaBackwardCUDAKernel(
    const T* dY_data,
    const T* X_data,
    const T_ACC* mean_data,
    const T_ACC* rstd_data,
    int64_t M,
    int64_t N,
    Tensor* dgamma,
    Tensor* dbeta,
    cudaStream_t cuda_stream) {
  const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  if (ShouldUseHugeMGammaBetaBackwardKernel(M, N, block_dim_x, sm_count)) {
    // We have a situation where M >> N and N is small.
    // In this case we can speed up the computation by parallelizing in the M dimension.
    // We launch multiple blocks in the y-dimension, and compute partial sums for the
    // gradient in the first pass (skip_block_reduction=true). Then we do a .sum(0) to
    // do a final reduction.
    // Although we launch extra kernels, we can get up to a 10x speedup for large M.
    constexpr int block_dim_y = 1;
    constexpr int rows_per_block_y = 32;
    bool aligned_grid = (M % rows_per_block_y == 0) && (N % block_dim_x == 0);
    dim3 threads{block_dim_x, block_dim_y};
    dim3 blocks;
    blocks.x = (N + block_dim_x - 1) / block_dim_x;
    // int rows_per_block = my_gamma_beta_unroll_factor *
    blocks.y = (M + rows_per_block_y - 1) / rows_per_block_y;
    constexpr int max_grid_size = 64 * 1024 / 2;
    blocks.y = std::min<unsigned int>(max_grid_size / blocks.x, blocks.y);
    Tensor dgamma_blocks;
    Tensor dbeta_blocks;
    T_ACC * dgamma_blocks_ptr = nullptr;
    T_ACC * dbeta_blocks_ptr = nullptr;
    // The kernel writes N columns per row via dg[thread_y * N + thread_x];
    // dgamma->size(-1) is only the last normalized dim, and is 0 for an
    // undefined tensor. Partials stay in T_ACC: rounding them to a reduced
    // precision T loses cancellation between blocks and can overflow fp16.
    constexpr auto acc_dtype = c10::CppTypeToScalarType<T_ACC>::value;
    if (dgamma->defined()) {
      dgamma_blocks = at::empty({blocks.y * threads.y, N}, dgamma->options().dtype(acc_dtype));
      dgamma_blocks_ptr = dgamma_blocks.data_ptr<T_ACC>();
    }
    if (dbeta->defined() && !rms_norm) {
      dbeta_blocks = at::empty({blocks.y * threads.y, N}, dbeta->options().dtype(acc_dtype));
      dbeta_blocks_ptr = dbeta_blocks.data_ptr<T_ACC>();
    }
    LaunchAndCheckGammaBetaBackwardKernel<T, T_ACC, T_ACC, block_dim_x, block_dim_y, rows_per_block_y, /*skip_block_reduction=*/true, rms_norm>(
      aligned_grid, blocks, threads, 0, cuda_stream, dY_data, X_data, mean_data, rstd_data, M, N, dgamma_blocks_ptr, dbeta_blocks_ptr);

    // sum(0) is flat {N}; the gradient itself may be multi-dim.
    if (dgamma_blocks.defined()) {
      *dgamma = dgamma_blocks.sum(0).view_as(*dgamma).to(dgamma->scalar_type());
    }
    if constexpr (!rms_norm){
      if (dbeta_blocks.defined()) {
        *dbeta = dbeta_blocks.sum(0).view_as(*dbeta).to(dbeta->scalar_type());
      }
    }
  } else {
    // We are in the normal case where M is not that large.
    // We can change the tile shape (which is the last template parameter) in accordance with M.
    // For small M it is faster to have a smaller tile, otherwise we could have idle threads.
    // For larger M we use a bigger tile size.
    if (M < 64) {
      ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 1, 8, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
    } else if (M < 128) {
      ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 8, 64, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
    } else if (M < 256) {
      ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 16, 128, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
    } else {
#ifdef USE_ROCM
      if constexpr (block_dim_x == 64) {
        // GCN/CDNA devices use warp size 64 in ROCm.
        // Cap block_dim_y at 16 to keep total threads (64*16=1024) within GPU limits.
        // rows_per_thread_y = 256/16 = 16, still within warp size constraint.
        ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 16, 256, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
      } else {
        static_assert(block_dim_x == 32);
        // RDNA devices (gfx10, gfx11, gfx12) use warp size 32 in ROCm.
        // Use block_dim_y = 32 to keep total threads at 32*32=1024 within GPU limits.
        // rows_per_thread_y = 256/32 = 8, still within warp size constraint.
        ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 32, 256, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
      }
#else
      ConfigureAndLaunchGammaBetaBackwardKernel<T, T_ACC, block_dim_x, 32, 256, rms_norm, param_t>(dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
#endif
    }
  }
}

#ifdef USE_ROCM
// Long rows take the largest block when it still leaves every thread at least
// kLongRowMinVecsPerThread vectors to accumulate before the cross-warp
// reduction, and while there are few enough rows (one block each) per SM:
// kLongRowMaxRowsPerSM at kLongRowMinVecsPerThread vectors per thread
// (N = 32768), growing with the row length up to kLongRowMaxRowsPerSMCap. With
// more rows the default launch already fills the GPU and its shorter
// cross-warp reduction is faster.
constexpr int kLongRowMinVecsPerThread = 8;
constexpr int kLongRowMaxRowsPerSM = 4;
constexpr int kLongRowMaxRowsPerSMCap = 6;

// Rows of at most one warp of vectors, where the default launch gives every row
// its own one-warp block, and more rows than one block of the warp-per-row
// kernel takes.
static inline bool can_use_warp_per_row_rms_norm(
    int64_t M,
    int N,
    const cudaDeviceProp& props) {
  return N / vec_size <= props.warpSize && M > num_threads() / props.warpSize;
}

// A warp of vectorized_rms_norm_warp_per_row_kernel takes 2 or 4 rows at a time
// (at most 2 for float, whose vectors take twice the registers) when the grid
// still has kWarpPerRowMinWarpsPerSM warps per SM.
constexpr int kWarpPerRowMinWarpsPerSM = 48;

// Requires can_use_warp_per_row_rms_norm(M, N, props). Packs
// num_threads() / warp_size rows into one block, one row per warp.
template <typename T, typename T_ACC, typename param_t>
static inline void launch_warp_per_row_rms_norm_kernel(
    int N,
    int64_t M,
    T_ACC eps,
    const T* X_data,
    const param_t* gamma_data,
    T* Y_data,
    T_ACC* rstd_data,
    const cudaDeviceProp& props) {
  const int warp_size = props.warpSize;
  const int rows_per_block = num_threads() / warp_size;
  const int64_t min_warps =
      static_cast<int64_t>(kWarpPerRowMinWarpsPerSM) * props.multiProcessorCount;
  // ROCm rejects gridDim.x * blockDim.x above UINT32_MAX; the kernel strides
  // over the remaining rows.
  const int64_t max_blocks = std::numeric_limits<uint32_t>::max() / warp_size;
  const dim3 threads(warp_size, rows_per_block, 1);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto launch = [&](auto rows_per_warp_c) {
    constexpr int rows_per_warp = decltype(rows_per_warp_c)::value;
    const dim3 blocks(static_cast<uint32_t>(std::min<int64_t>(
        at::ceil_div<int64_t>(M, rows_per_block * rows_per_warp), max_blocks)));
    vectorized_rms_norm_warp_per_row_kernel<T, T_ACC, rows_per_warp, param_t>
        <<<blocks, threads, 0, stream>>>(
            M, N, eps, X_data, gamma_data, rstd_data, Y_data);
  };
  if constexpr (std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) {
    if (M >= 4 * min_warps) {
      launch(std::integral_constant<int, 4>{});
    } else if (M >= 2 * min_warps) {
      launch(std::integral_constant<int, 2>{});
    } else {
      launch(std::integral_constant<int, 1>{});
    }
  } else if constexpr (std::is_same_v<T, float>) {
    if (M >= 2 * min_warps) {
      launch(std::integral_constant<int, 2>{});
    } else {
      launch(std::integral_constant<int, 1>{});
    }
  } else {
    launch(std::integral_constant<int, 1>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline bool can_use_long_row_layer_norm(
    int64_t M,
    int N,
    const cudaDeviceProp& props) {
  const int64_t vecs_per_thread = N / vec_size / props.maxThreadsPerBlock;
  const int64_t max_rows_per_sm = std::min<int64_t>(
      vecs_per_thread * kLongRowMaxRowsPerSM / kLongRowMinVecsPerThread,
      kLongRowMaxRowsPerSMCap);
  return vecs_per_thread >= kLongRowMinVecsPerThread &&
      M <= max_rows_per_sm * props.multiProcessorCount;
}
#endif

// max_threads_per_row / warp_size must be a power of two: the cross-warp tree in
// compute_stats halves blockDim.y.
template <typename T, typename T_ACC, bool rms_norm = false, typename param_t = T>
void launch_vectorized_layer_norm_kernel(
  int N,
  int64_t M,
  T_ACC eps,
  const T* X_data,
  const param_t* gamma_data,
  const param_t* beta_data,
  T* Y_data,
  T_ACC* mean_data,
  T_ACC* rstd_data,
  int max_threads_per_row = num_threads()
) {
    //constexpr int alignment = 16; //currently unused to make sure float and half results are bw accurate
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int warp_size = at::cuda::warp_size();
#ifndef USE_ROCM
    // rows that fit in one warp are packed and share a block instead of getting one block per row,
    // with blockDim.x threads for each row and blockDim.z rows in each block (capped at 64 in CUDA),
    // not enabled on ROCm, because untested and the grid split below steps one row per block
    if (N / vec_size <= warp_size) {
      const unsigned int threads_x = std::bit_ceil(static_cast<unsigned int>(N / vec_size));
      const dim3 threads(threads_x, 1, std::min(num_threads() / threads_x, 64u));
      const dim3 blocks(static_cast<unsigned int>(at::ceil_div(M, static_cast<int64_t>(threads.z))));
      vectorized_layer_norm_kernel<T, T_ACC, rms_norm, param_t, true><<<blocks, threads, 0, stream>>>(N, M, eps, X_data,
      gamma_data, beta_data, mean_data, rstd_data, Y_data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
#endif
    // Only N / vec_size threads have a vector to read. For narrow rows (on CUDA only rows
    // over one warp, as narrower ones are packed above) launch just enough warps to cover
    // them, instead of idle warps that still take part in the cross-warp reduction.
    int threads_y = max_threads_per_row / warp_size;
    while (threads_y > 1 && (threads_y / 2) * warp_size >= N / vec_size) {
      threads_y /= 2;
    }
    const dim3 threads(warp_size, threads_y, 1);
    dim3 blocks(M);

#ifdef USE_ROCM
    uint64_t workgroupSize = static_cast<uint64_t>(blocks.x) * static_cast<uint64_t>(threads.x);
    // this caused invalid configuration problem
    if (workgroupSize > std::numeric_limits<uint32_t>::max()) {
      // Fix invalid configuration https://github.com/pytorch/pytorch/issues/136291
      blocks.x = std::numeric_limits<uint32_t>::max() / threads.x;
    }
#endif

    TORCH_INTERNAL_ASSERT_DEBUG_ONLY(threads.y % 2 == 0 || threads.y == 1);
    int nshared = threads.y > 1 ? threads.y * 3/2 *sizeof(T_ACC) : 0;
    vectorized_layer_norm_kernel<T, T_ACC, rms_norm, param_t><<<blocks, threads, nshared, stream>>>(N, M, eps, X_data,
    gamma_data, beta_data, mean_data, rstd_data, Y_data);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

#ifdef USE_ROCM
    // the blocks.x contains the max grid x dimension without invalid configuration error
    // Fix invalid configuration https://github.com/pytorch/pytorch/issues/136291
    // Ensure all elements are processed. Prepare for next round
    int64_t remaining = M - blocks.x;
    const T* X_data2 = X_data;
    T_ACC* mean_data2 = mean_data;
    T_ACC* rstd_data2 = rstd_data;
    T* Y_data2 = Y_data;

    while (remaining > 0) {
      X_data2 += static_cast<int64_t>(N) * blocks.x;
      mean_data2 += blocks.x;
      rstd_data2 += blocks.x;
      Y_data2 += static_cast<int64_t>(N) * blocks.x;

      blocks.x = (remaining > blocks.x) ? blocks.x : remaining;

      vectorized_layer_norm_kernel<T, T_ACC, rms_norm, param_t><<<blocks, threads, nshared, stream>>>(N, remaining, eps, X_data2,
        gamma_data, beta_data, mean_data2, rstd_data2, Y_data2);
      C10_CUDA_KERNEL_LAUNCH_CHECK();

      remaining -= blocks.x;
    }
#endif

}

template <typename T, typename T_ACC, bool rms_norm = false, typename param_t = T>
void LayerNormKernelImplInternal(
    const Tensor& X,
    const Tensor& gamma,
    const Tensor& beta,
    int64_t M,
    int64_t N,
    T_ACC eps,
    Tensor* Y,
    Tensor* mean,
    Tensor* rstd) {
  // assumes input, gamma and beta are of proper shape, this was checked in _check_layer_norm_inputs
  // assumes all tensors are contiguous
  TORCH_CHECK(M <= at::cuda::getCurrentDeviceProperties()->maxGridSize[0], "M should be less than maximum CUDA grid size, \
  file a support request to support bigger batches");
  const T* X_data = X.const_data_ptr<T>();
  const param_t* gamma_data = gamma.defined() ? gamma.const_data_ptr<param_t>() : nullptr;
  const param_t* beta_data = beta.defined() ? beta.const_data_ptr<param_t>() : nullptr;
  T* Y_data = Y->data_ptr<T>();
  T_ACC* mean_data = !rms_norm ? mean->data_ptr<T_ACC>() : nullptr;
  T_ACC* rstd_data = rstd->data_ptr<T_ACC>();

  // check if can take fast path - all tensors are properly aligned, N is less than 2^24 (to use float count),
  // N is multiple of vec_size (so that all rows are aligned if tensor is aligned)
  constexpr int num_vec_elems = vec_size;
  constexpr int alignment = num_vec_elems * sizeof(T);
  constexpr int param_alignment = num_vec_elems * sizeof(param_t);
  bool can_vec_X = can_vectorize(X_data, alignment);
  bool can_vec_Y = can_vectorize(Y_data, alignment);
  bool can_vec_gamma = gamma.defined() ? can_vectorize(gamma_data, param_alignment) : true;
  bool can_vec_beta = beta.defined() ? can_vectorize(beta_data, param_alignment) : true;

  if ((std::is_same_v<T, float> || std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16>) &&
  N <= static_cast<int64_t>(1ULL << std::numeric_limits<float>::digits) && N % num_vec_elems == 0 &&
  can_vec_X && can_vec_Y && can_vec_gamma && can_vec_beta) {
#ifdef USE_ROCM
    const c10::DeviceIndex device_index = X.device().index();
    if (at::cuda::detail::is_gfx1250(device_index)) {
      const cudaDeviceProp& props = *at::cuda::getDeviceProperties(device_index);
      // Narrow rows, rms_norm only: the default launch gives each row its own
      // one-warp block, whose short work leaves it bound by block dispatch and
      // by the latency of the row's load and reduction (layer_norm's longer
      // per-row work is not). The host gate must not pass a device outside
      // the device gate of vectorized_rms_norm_warp_per_row_kernel
      // (__gfx1250__, __gfx1250_strict__ or __SPIRV__), whose stub asserts.
      if constexpr (rms_norm) {
        if (can_use_warp_per_row_rms_norm(M, static_cast<int>(N), props)) {
          launch_warp_per_row_rms_norm_kernel<T, T_ACC, param_t>(
              static_cast<int>(N),
              M,
              eps,
              X_data,
              gamma_data,
              Y_data,
              rstd_data,
              props);
          return;
        }
      }
      // Both ops: long rows take the largest block per row.
      if (can_use_long_row_layer_norm(M, static_cast<int>(N), props)) {
        launch_vectorized_layer_norm_kernel<T, T_ACC, rms_norm, param_t>(
            static_cast<int>(N),
            M,
            eps,
            X_data,
            gamma_data,
            beta_data,
            Y_data,
            mean_data,
            rstd_data,
            props.maxThreadsPerBlock);
        return;
      }
    }
#endif
    launch_vectorized_layer_norm_kernel<T, T_ACC, rms_norm, param_t>(static_cast<int>(N), M, eps, X_data, gamma_data, beta_data, Y_data, mean_data, rstd_data);
  } else {
  cudaStream_t cuda_stream = at::cuda::getCurrentCUDAStream();
#ifdef USE_ROCM
  // ROCm rejects launches where gridDim.x * blockDim.x exceeds uint32_t max.
  // Bound the fallback launch and let each block stride over remaining rows.
  constexpr int64_t max_rowwise_blocks =
      std::numeric_limits<uint32_t>::max() / cuda_utils::kCUDABlockReduceNumThreads;
  const dim3 blocks(static_cast<uint32_t>(std::min(M, max_rowwise_blocks)));
  RowwiseMomentsCUDAKernel<T, T_ACC, rms_norm>
      <<<blocks, cuda_utils::kCUDABlockReduceNumThreads, 0, cuda_stream>>>(
          M, N, eps, X_data, mean_data, rstd_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  LayerNormForwardCUDAKernel<T, T_ACC, rms_norm, param_t><<<blocks, kCUDANumThreads, 0, cuda_stream>>>(
      M, N, X_data, mean_data, rstd_data, gamma_data, beta_data, Y_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  RowwiseMomentsCUDAKernel<T, T_ACC, rms_norm>
      <<<M, cuda_utils::kCUDABlockReduceNumThreads, 0, cuda_stream>>>(
          M, N, eps, X_data, mean_data, rstd_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  LayerNormForwardCUDAKernel<T, T_ACC, rms_norm, param_t><<<M, kCUDANumThreads, 0, cuda_stream>>>(
      M, N, X_data, mean_data, rstd_data, gamma_data, beta_data, Y_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#endif
  }
}

void LayerNormKernelImpl(
    const Tensor& X,
    const Tensor& gamma,
    const Tensor& beta,
    int64_t M,
    int64_t N,
    double eps,
    Tensor* Y,
    Tensor* mean,
    Tensor* rstd) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "LayerNormKernelImpl",
      [&]() {
        using acc_t = acc_type<scalar_t, true>;
        LayerNormKernelImplInternal<scalar_t, acc_t>(
            X, gamma, beta, M, N, static_cast<acc_t>(eps), Y, mean, rstd);
      });
}

void RmsNormKernelImpl(
  const Tensor& X,
  const Tensor& gamma,
  int64_t M,
  int64_t N,
  double eps,
  Tensor* Y,
  Tensor* rstd) {
AT_DISPATCH_FLOATING_TYPES_AND2(
    at::ScalarType::Half,
    at::ScalarType::BFloat16,
    X.scalar_type(),
    "RmsNormKernelImpl",
    [&]() {
      using acc_t = acc_type<scalar_t, true>;
      // pass in at::Tensor() for beta and nullptr for mean, they won't be accessed with rms_norm = True
      if (is_mixed_type(X, gamma)) {
        LayerNormKernelImplInternal<scalar_t, acc_t, true, acc_t>(
            X, gamma, at::Tensor(), M, N, static_cast<acc_t>(eps), Y, nullptr, rstd);
      } else {
        LayerNormKernelImplInternal<scalar_t, acc_t, true, scalar_t>(
            X, gamma, at::Tensor(), M, N, static_cast<acc_t>(eps), Y, nullptr, rstd);
      }
    });
}

template<typename T, typename T_ACC, bool rms_norm> __device__
void cuLoadWriteStridedInputs(
    const int i1_block,
    const int thr_load_row_off,
    const int thr_load_col_off,
    const int i2_off,
    const int row_stride,
    T_ACC* warp_buf1,
    T_ACC* warp_buf2,
    const T* input,
    const T* dout,
    const int i1_end,
    const int64_t N,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd)
{
  int i1 = i1_block+thr_load_row_off;
  if (i1 < i1_end) {
    T_ACC curr_mean = 0;
    if constexpr (!rms_norm){
      curr_mean = mean[i1];
    }
    T_ACC curr_rstd = rstd[i1];
    for (int k = 0;  k < blockDim.y;  ++k) {
      int i2 = i2_off + k;
      int64_t load_idx = static_cast<int64_t>(i1)*static_cast<int64_t>(N)+i2;
      int write_idx = thr_load_row_off*row_stride+thr_load_col_off+k;
      if (i2<N) {
        T curr_input = static_cast<T>(input[load_idx]);
        T curr_dout = static_cast<T>(dout[load_idx]);
        if constexpr (!rms_norm) {
          warp_buf1[write_idx] = curr_dout;
        }
        warp_buf2[write_idx] = curr_dout * (curr_input - curr_mean) * curr_rstd;
      } else {
        if constexpr (!rms_norm) {
          warp_buf1[write_idx] = T(0);
        }
        warp_buf2[write_idx] = T(0);
      }
    }
  } else {
    for (int k = 0;  k < blockDim.y;  ++k) {
      int write_idx = thr_load_row_off*row_stride+thr_load_col_off+k;
      if constexpr (!rms_norm) {
        warp_buf1[write_idx] = T(0);
      }
      warp_buf2[write_idx] = T(0);
    }
  }
}

template<typename T, typename T_ACC, bool rms_norm> __device__
void cuLoadAddStridedInputs(
    const int i1_block,
    const int thr_load_row_off,
    const int thr_load_col_off,
    const int i2_off,
    const int row_stride,
    T_ACC* warp_buf1,
    T_ACC* warp_buf2,
    const T* input,
    const T* dout,
    const int i1_end,
    const int64_t N,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd)
{
  int i1 = i1_block+thr_load_row_off;
  if (i1 < i1_end) {

    T_ACC curr_mean = 0;
    if constexpr (!rms_norm){
      curr_mean = mean[i1];
    }
    T_ACC curr_rstd = rstd[i1];
    for (int k = 0;  k < blockDim.y;  ++k) {
      int i2 = i2_off + k;
      int64_t load_idx = static_cast<int64_t>(i1)*static_cast<int64_t>(N)+i2;
      int write_idx = thr_load_row_off*row_stride+thr_load_col_off+k;
      if (i2<N) {
        T_ACC curr_input = static_cast<T_ACC>(input[load_idx]);
        T_ACC curr_dout = static_cast<T_ACC>(dout[load_idx]);
        if constexpr (!rms_norm) {
          warp_buf1[write_idx] += curr_dout;
        }
        warp_buf2[write_idx] += curr_dout * (curr_input - curr_mean) * curr_rstd;
      }
    }
  }
}

template<typename T, typename T_ACC, bool rms_norm> __global__
void cuComputePartGradGammaBeta(
    const T* __restrict__ dout,
    const T* __restrict__ input,
    const int64_t M,
    const int64_t N,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd,
    T_ACC* part_grad_gamma,
    T_ACC* part_grad_beta)
{
    const int numsegs_M = (M+blockDim.y*blockDim.y-1) / (blockDim.y*blockDim.y);
    const int segs_per_block = (numsegs_M + gridDim.y - 1) / gridDim.y;
    const int i1_beg = blockIdx.y * segs_per_block * blockDim.y*blockDim.y;
    const int i1_beg_plus_one = (blockIdx.y+1) * segs_per_block * blockDim.y*blockDim.y;
    const int i1_end = i1_beg_plus_one < M ? i1_beg_plus_one : M;
    const int row_stride = blockDim.x+1;
    const int thr_load_col_off = (threadIdx.x*blockDim.y)&(blockDim.x-1);
    const int thr_load_row_off = (threadIdx.x*blockDim.y)/blockDim.x + threadIdx.y*blockDim.y;
    const int i2_off = blockIdx.x * blockDim.x + thr_load_col_off;
    alignas(sizeof(double)) extern __shared__ char shared[];
    T_ACC * buf = reinterpret_cast<T_ACC*>(&shared); // buf has at least blockDim.x * blockDim.y * blockDim.y + (blockDim.y - 1)*(blockDim.x/blockDim.y) elements
    T_ACC* warp_buf1 = buf;
    T_ACC* warp_buf2 = warp_buf1 + blockDim.y * blockDim.y * row_stride;
    // compute partial sums from strided inputs
    // do this to increase number of loads in flight
    cuLoadWriteStridedInputs<T, T_ACC, rms_norm>(i1_beg,thr_load_row_off,thr_load_col_off,i2_off,row_stride,warp_buf1,warp_buf2,input,dout,i1_end,N,mean,rstd);
    for (int i1_block = i1_beg+blockDim.y*blockDim.y;  i1_block < i1_end;  i1_block+=blockDim.y*blockDim.y) {
      cuLoadAddStridedInputs<T, T_ACC, rms_norm>(i1_block,thr_load_row_off,thr_load_col_off,i2_off,row_stride,warp_buf1,warp_buf2,input,dout,i1_end,N,mean,rstd);
    }
    __syncthreads();
    // inter-warp reductions
    // sum within each warp
    T_ACC acc1 = T_ACC(0);
    T_ACC acc2 = T_ACC(0);
    for (int k = 0;  k < blockDim.y;  ++k) {
      int row1 = threadIdx.y + k*blockDim.y;
      int idx1 = row1*row_stride + threadIdx.x;
      if constexpr (!rms_norm) {
        acc1 += warp_buf1[idx1];
      }
      acc2 += warp_buf2[idx1];
    }
    if constexpr (!rms_norm) {
      warp_buf1[threadIdx.y*row_stride+threadIdx.x] = acc1;
    }
    warp_buf2[threadIdx.y*row_stride+threadIdx.x] = acc2;
    __syncthreads();
    // sum all warps
    for (int offset = blockDim.y/2;  offset > 1;  offset /= 2) {
      if (threadIdx.y < offset) {
        int row1 = threadIdx.y;
        int row2 = threadIdx.y + offset;
        int idx1 = row1*row_stride + threadIdx.x;
        int idx2 = row2*row_stride + threadIdx.x;
        if constexpr (!rms_norm) {
          warp_buf1[idx1] += warp_buf1[idx2];
        }
        warp_buf2[idx1] += warp_buf2[idx2];
      }
      __syncthreads();
    }
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.y == 0 && i2 < N) {
      int row1 = threadIdx.y;
      int row2 = threadIdx.y + 1;
      int idx1 = row1*row_stride + threadIdx.x;
      int idx2 = row2*row_stride + threadIdx.x;
      if constexpr (!rms_norm) {
        part_grad_beta[blockIdx.y*N+i2] = warp_buf1[idx1] + warp_buf1[idx2];
      }
      part_grad_gamma[blockIdx.y*N+i2] = warp_buf2[idx1] + warp_buf2[idx2];
    }
}

template<typename T, typename T_ACC, bool rms_norm, typename param_t = T> __global__
void cuComputeGradGammaBeta(
    const T_ACC* part_grad_gamma,
    const T_ACC* part_grad_beta,
    const int part_size,
    const int64_t M,
    const int64_t N,
    param_t* grad_gamma,
    param_t* grad_beta)
{
    // sum partial gradients for gamma and beta
    alignas(sizeof(double)) extern __shared__ char shared[];
    T_ACC * buf = reinterpret_cast<T_ACC*>(&shared);
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;

    // each warp does sequential reductions until reduced part_size is num_warps
    int num_warp_reductions = part_size / blockDim.y;
    T_ACC sum_gamma = T_ACC(0);
    T_ACC sum_beta = T_ACC(0);
    const T_ACC* part_grad_gamma_ptr = part_grad_gamma + threadIdx.y * num_warp_reductions * N + i2;
    // part_grad_beta is nullptr when rms_norm (see LaunchTwoPassGammaBetaBackwardCUDAKernel),
    // so only form the offset pointer when it will actually be dereferenced below.
    const T_ACC* part_grad_beta_ptr = nullptr;
    if constexpr (!rms_norm) {
      part_grad_beta_ptr = part_grad_beta + threadIdx.y * num_warp_reductions * N + i2;
    }

    if (i2 < N) {
        for (int warp_offset = 0;  warp_offset < num_warp_reductions;  ++warp_offset) {
          sum_gamma += part_grad_gamma_ptr[warp_offset*N];
          if constexpr (!rms_norm){
            sum_beta += part_grad_beta_ptr[warp_offset*N];
          }
        }
    }

    // inter-warp reductions
    const int nbsize3 = blockDim.x * blockDim.y / 2;
    for (int offset = blockDim.y/2;  offset >= 1;  offset /= 2) {
      // top half write to shared memory
      if (threadIdx.y >= offset && threadIdx.y < 2*offset) {
        const int write_idx = (threadIdx.y - offset) * blockDim.x + threadIdx.x;
        buf[write_idx] = sum_gamma;
        buf[write_idx+nbsize3] = sum_beta;
      }
      __syncthreads();
      // bottom half sums
      if (threadIdx.y < offset) {
        const int read_idx = threadIdx.y * blockDim.x + threadIdx.x;
        sum_gamma += buf[read_idx];
        if constexpr (!rms_norm){
          sum_beta += buf[read_idx+nbsize3];
        }
      }
      __syncthreads();
    }

    // write out fully summed gradients
    if (threadIdx.y == 0 && i2 < N) {
      if (grad_gamma) {
          grad_gamma[i2] = sum_gamma;
      }
      if (grad_beta) {
          if constexpr (!rms_norm){
            grad_beta[i2] = sum_beta;
          }
      }
    }
}

// Two-pass gamma/beta backward: cuComputePartGradGammaBeta reduces
// dgamma/dbeta partial sums across part_size row-blocks, then
// cuComputeGradGammaBeta finishes the reduction across those partial sums.
template <typename T, typename T_ACC, bool rms_norm, typename param_t = T>
void LaunchTwoPassGammaBetaBackwardCUDAKernel(
    const T* dY_data,
    const Tensor& X,
    const T_ACC* mean_data,
    const T_ACC* rstd_data,
    int64_t M,
    int64_t N,
    int warp_size,
    Tensor* dgamma,
    Tensor* dbeta,
    cudaStream_t cuda_stream) {
  const T* X_data = X.const_data_ptr<T>();
  param_t* dgamma_data = dgamma->defined() ? dgamma->template data_ptr<param_t>() : nullptr;
  param_t* dbeta_data = dbeta->defined() ? dbeta->template data_ptr<param_t>() : nullptr;
  const int part_size = warp_size;
  const dim3 threads2(warp_size, 4, 1);
  const dim3 blocks2((N + threads2.x - 1) / threads2.x, part_size, 1);
  const int nshared2_a = 2 * sizeof(T_ACC) * threads2.y * threads2.y * (threads2.x + 1);
  const int nshared2_b = threads2.x * threads2.y * sizeof(T_ACC);
  const int nshared2 = nshared2_a > nshared2_b ? nshared2_a : nshared2_b;

  const auto part_grad_dtype = at::toAccumulateType(X.scalar_type(), true);
  Tensor part_grad_gamma = at::empty({part_size, N}, X.options().dtype(part_grad_dtype));
  // part_grad_beta is only meaningful for the layer_norm (non-rms) backward:
  // cuComputeGradGammaBeta discards it under if constexpr (!rms_norm), so
  // skip allocating and writing it entirely when rms_norm is true.
  T_ACC* part_grad_beta_data = nullptr;
  Tensor part_grad_beta;
  if constexpr (!rms_norm) {
    part_grad_beta = at::native::empty_like(part_grad_gamma);
    part_grad_beta_data = part_grad_beta.template data_ptr<T_ACC>();
  }

  cuComputePartGradGammaBeta<T, T_ACC, rms_norm><<<blocks2, threads2, nshared2, cuda_stream>>>(
      dY_data, X_data, M, N, mean_data, rstd_data,
      part_grad_gamma.template data_ptr<T_ACC>(),
      part_grad_beta_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  const dim3 threads3(warp_size, 8, 1); // Optimization for ROCm
  const dim3 blocks3((N + threads3.x - 1) / threads3.x, 1, 1);
  const int nshared3 = threads3.x * threads3.y * sizeof(T_ACC);

  cuComputeGradGammaBeta<T, T_ACC, rms_norm, param_t><<<blocks3, threads3, nshared3, cuda_stream>>>(
      part_grad_gamma.template data_ptr<T_ACC>(),
      part_grad_beta_data,
      part_size, M, N, dgamma_data, dbeta_data);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<typename T, typename T_ACC, bool rms_norm, typename param_t = T> __global__
void cuComputeGradInput(
    const T* __restrict__ dout,
    const T* __restrict__ input,
    const int64_t M,
    const int64_t N,
    const T_ACC* __restrict__ mean,
    const T_ACC* __restrict__ rstd,
    const param_t* gamma,
    T* grad_input)
{
  for (int i1=blockIdx.y; i1 < M; i1 += gridDim.y) {
    const int64_t row_offset = static_cast<int64_t>(i1) * static_cast<int64_t>(N);
    T_ACC sum_loss1 = T_ACC(0);
    T_ACC sum_loss2 = T_ACC(0);
    T_ACC c_mean = 0;
    if constexpr (!rms_norm){
      c_mean = mean[i1];
    }
    const T_ACC c_rstd = rstd[i1];
    const T* k_input = input + row_offset;
    const T* k_dout = dout + row_offset;
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    if (gamma != NULL) {
      // Optimization for ROCm MI100
      for( int l = 0; l < N ; l += numx) {
        int idx = l + thrx;
        const T_ACC gamma_idx = (idx<N) ? static_cast<T_ACC>(gamma[idx]) : T_ACC(0);
        const T_ACC c_h = static_cast<T_ACC>((idx<N) ? k_input[idx] : T(0));
        const T_ACC c_loss = static_cast<T_ACC>((idx<N) ? k_dout[idx] : T(0));
        if constexpr (!rms_norm){
          sum_loss1 += c_loss * gamma_idx;
          sum_loss2 += c_loss * gamma_idx * (c_h - c_mean) * c_rstd;
        } else{
          sum_loss2 += c_loss * gamma_idx * (c_h) * c_rstd;
        }
      }
    } else {
      for( int l = 0; l < N ; l += numx) {
        int idx = l + thrx;
        const T_ACC c_h = static_cast<T_ACC>((idx<N) ? k_input[idx] : T(0));
        const T_ACC c_loss = static_cast<T_ACC>((idx<N) ? k_dout[idx] : T(0));
        if constexpr (!rms_norm){
          sum_loss1 += c_loss;
          sum_loss2 += c_loss * (c_h - c_mean) * c_rstd;
        } else {
          sum_loss2 += c_loss * (c_h) * c_rstd;
        }
      }
    }
    // intra-warp reductions
    for (int mask = blockDim.x/2;  mask > 0;  mask /= 2) {
      if constexpr (!rms_norm){
        sum_loss1 += WARP_SHFL_XOR(sum_loss1, mask);
      }
      sum_loss2 += WARP_SHFL_XOR(sum_loss2, mask);
    }
    // inter-warp reductions
    if (blockDim.y > 1) {
      alignas(sizeof(double)) extern __shared__ char shared[];
      T_ACC * buf = reinterpret_cast<T_ACC*>(&shared);
      for (int offset = blockDim.y/2;  offset > 0;  offset /= 2) {
        // upper half of warps write to shared
        if (threadIdx.y >= offset && threadIdx.y < 2*offset) {
          const int wrt_i = (threadIdx.y - offset) * blockDim.x + threadIdx.x;
          if constexpr (!rms_norm){
            buf[2*wrt_i] = sum_loss1;
          }
          buf[2*wrt_i+1] = sum_loss2;
        }
        __syncthreads();
        // lower half merges
        if (threadIdx.y < offset) {
          const int read_i = threadIdx.y * blockDim.x + threadIdx.x;
          if constexpr (!rms_norm){
            sum_loss1 += buf[2*read_i];
          }
          sum_loss2 += buf[2*read_i+1];
        }
        __syncthreads();
      }
      if (threadIdx.y == 0) {
        if constexpr (!rms_norm){
          buf[2*threadIdx.x] = sum_loss1;
        }
        buf[2*threadIdx.x+1] = sum_loss2;
      }
      __syncthreads();
      if (threadIdx.y !=0) {
        if constexpr (!rms_norm){
          sum_loss1 = buf[2*threadIdx.x];
        }
        sum_loss2 = buf[2*threadIdx.x+1];
      }
    }
    // all threads now have the two sums over l
    T_ACC fH = (T_ACC)N;
    T_ACC term1 = (T_ACC(1) / fH) * c_rstd;
    T* k_grad_input = grad_input + row_offset;
    if (gamma != NULL) {
      for (int l = thrx;  l < N;  l+=numx) {
        const T_ACC c_h = static_cast<T_ACC>(k_input[l]);
        const T_ACC c_loss = static_cast<T_ACC>(k_dout[l]);
        T_ACC f_grad_input = fH * c_loss * gamma[l];
        if constexpr (!rms_norm){
          f_grad_input -= sum_loss1;
          f_grad_input -= (c_h - c_mean) * c_rstd * sum_loss2;
        } else {
          f_grad_input -= (c_h) * c_rstd * sum_loss2;
        }
        f_grad_input *= term1;
        k_grad_input[l] = static_cast<T>(f_grad_input);
      }
    } else {
      for (int l = thrx;  l < N;  l+=numx) {
        const T_ACC c_h = static_cast<T_ACC>(k_input[l]);
        const T_ACC c_loss = static_cast<T_ACC>(k_dout[l]);
        T_ACC f_grad_input = fH * c_loss;
        if constexpr (!rms_norm){
          f_grad_input -= sum_loss1;
          f_grad_input -= (c_h - c_mean) * c_rstd * sum_loss2;
        } else {
          f_grad_input -= (c_h) * c_rstd * sum_loss2;
        }
        f_grad_input *= term1;
        k_grad_input[l] = static_cast<T>(f_grad_input);
      }
    }
    // prevent race where buf is written again before reads are done
    __syncthreads();
  }
}

template <typename T, bool rms_norm = false, typename param_t = T>
void LayerNormBackwardKernelImplInternal(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& mean,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma,
    Tensor* dbeta) {
  using T_ACC = acc_type<T, true>;
  TORCH_CHECK(dY.numel() == M * N);
  if constexpr (!rms_norm){
    TORCH_CHECK(mean.numel() == M);
  }
  TORCH_CHECK(rstd.numel() == M);
  TORCH_CHECK(M <= at::cuda::getCurrentDeviceProperties()->maxGridSize[0], "M should be less than maximum CUDA grid size, \
  file a support request to support bigger batches");
  TORCH_CHECK(N <= std::numeric_limits<int>::max(), "Normalized shape should have less than INT_MAX elements, \
  file a support request to support bigger normalized shapes");
  const T* dY_data = dY.template const_data_ptr<T>();
  const T* X_data = X.template const_data_ptr<T>();
  const T_ACC* mean_data = mean.template const_data_ptr<T_ACC>();
  const T_ACC* rstd_data = rstd.template const_data_ptr<T_ACC>();
  const param_t* gamma_data =
      gamma.defined() ? gamma.template const_data_ptr<param_t>() : nullptr;
  T* dX_data = dX->defined() ? dX->template data_ptr<T>() : nullptr;
  cudaStream_t cuda_stream = at::cuda::getCurrentCUDAStream();
  const int warp_size = at::cuda::warp_size();
  if (dX_data != nullptr) {
    // One thread per vec_size elements, rounded up to whole warps because BlockReduceSum reduces warp by warp; the
    // extra threads in the last warp add zeros. Keep nshared sized for num_threads(), not threads_per_row: after the
    // reduction, thread 0 writes buf[1], which would be past the end of a one-warp block's single slot.
    const int threads_per_row = std::min<int64_t>(at::round_up<int64_t>(at::ceil_div<int64_t>(N, vec_size), warp_size), num_threads());
#ifdef USE_ROCM
    if (M >= 32768) {
      const uint64_t maxGridY = at::cuda::getCurrentDeviceProperties()->maxGridSize[1];
      const dim3 blocks1(1, std::min((uint64_t)M, maxGridY), 1);
      dim3 threads1(warp_size, 4, 1);
      threads1.y = 2; // Optimization for ROCm
      int nshared =
              threads1.y > 1 ?
              threads1.y*threads1.x*sizeof(T_ACC) :
              0;
      cuComputeGradInput<T, T_ACC, rms_norm, param_t><<<blocks1, threads1, nshared, cuda_stream>>>(
              dY_data,
              X_data,
              M, N,
              mean_data,
              rstd_data,
              gamma_data,
              dX_data);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      const dim3 blocks(M);
      int nshared = (num_threads()/warp_size) * sizeof(T_ACC);
      layer_norm_grad_input_kernel<T, T_ACC, rms_norm, param_t><<<blocks, threads_per_row, nshared, cuda_stream>>>(dY_data,
      X_data, mean_data, rstd_data, gamma_data, dX_data, N);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
#else
    const dim3 blocks(M);
    int nshared = (num_threads() / warp_size) * sizeof(T_ACC);

    bool bVectorSizeMultiple = (N % vec_size == 0);
    bool bTargetDataTypes = (std::is_same_v<T, float> || std::is_same_v<T, at::Half> ||
      std::is_same_v<T, at::BFloat16>);
    const unsigned int alignment = sizeof(T) * vec_size;
    const unsigned int param_alignment = sizeof(param_t) * vec_size;
    bool bAlignedBuffers = can_vectorize(dY_data, alignment) && can_vectorize(X_data, alignment) &&
      can_vectorize(gamma_data, param_alignment) && can_vectorize(dX_data, alignment);
    if (bAlignedBuffers && bTargetDataTypes && bVectorSizeMultiple) {
      layer_norm_grad_input_kernel_vectorized<T, T_ACC, rms_norm, param_t><<<blocks, threads_per_row, nshared, cuda_stream>>>(dY_data,
          X_data, mean_data, rstd_data, gamma_data, dX_data, N);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      layer_norm_grad_input_kernel<T, T_ACC, rms_norm, param_t><<<blocks, threads_per_row, nshared, cuda_stream>>>(dY_data,
          X_data, mean_data, rstd_data, gamma_data, dX_data, N);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
#endif
  }

  if (dgamma->defined() || dbeta->defined()) {
#if defined(USE_ROCM)
    if (M < 128) {
      param_t* dgamma_data =
          dgamma->defined() ? dgamma->template data_ptr<param_t>() : nullptr;
      param_t* dbeta_data =
          dbeta->defined() ? dbeta->template data_ptr<param_t>() : nullptr;
      // For small batch size, do colwise reduce directly.
      const int64_t B = (N + kCUDANumThreads - 1) / kCUDANumThreads;
      GammaBetaBackwardSimpleCUDAKernel<T, T_ACC, rms_norm, param_t>
          <<<B, kCUDANumThreads, 0, cuda_stream>>>(
              M,
              N,
              dY_data,
              X_data,
              mean_data,
              rstd_data,
              dgamma_data,
              dbeta_data);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
      const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      // Hoisted above the dispatch below: an unexpected warp size must be
      // caught regardless of which path (tiled or two-pass) M would route to.
      TORCH_INTERNAL_ASSERT(
          warp_size == 32 || warp_size == 64,
          "Unexpected ROCm warp size: ",
          warp_size);
      // Below this M the single-pass tiled kernel still wins on ROCm; above it
      // the two-pass kernel's M-parallel reduction more than pays for the
      // extra launch and the part_grad round trip. Bracketed by benchmarks on
      // MI350X: every measured tiled win is at M <= 1024, every measured
      // two-pass win at M >= 4096.
      constexpr int64_t kGammaBetaTwoPassMinM = 2048;
      // LaunchGammaBetaBackwardCUDAKernel also special-cases M >> N (huge M,
      // small N), which stays on the tiled M-parallel path regardless of the
      // bound above.
      const bool use_tiled_kernel = M < kGammaBetaTwoPassMinM ||
          ShouldUseHugeMGammaBetaBackwardKernel(M, N, warp_size, sm_count);
      if (use_tiled_kernel) {
        // Single-pass tiled reduction with coalesced memory access and
        // adaptive tile sizing, dispatched on the current warp size.
        if (warp_size == 64) {
          LaunchGammaBetaBackwardCUDAKernel<T, T_ACC, 64, rms_norm, param_t>(
            dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
        } else {
          LaunchGammaBetaBackwardCUDAKernel<T, T_ACC, 32, rms_norm, param_t>(
            dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
        }
      } else {
        LaunchTwoPassGammaBetaBackwardCUDAKernel<T, T_ACC, rms_norm, param_t>(
            dY_data, X, mean_data, rstd_data, M, N, warp_size, dgamma, dbeta, cuda_stream);
      }
    }
#else
    LaunchGammaBetaBackwardCUDAKernel<T, T_ACC, 32, rms_norm, param_t>(
      dY_data, X_data, mean_data, rstd_data, M, N, dgamma, dbeta, cuda_stream);
#endif
  }
}

void LayerNormBackwardKernelImpl(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& mean,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma,
    Tensor* dbeta) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "LayerNormBackwardKernelImpl",
      [&]() {
        LayerNormBackwardKernelImplInternal<scalar_t>(
            dY.contiguous(), X, mean, rstd, gamma, M, N, dX, dgamma, dbeta);
      });
}

void RMSNormBackwardKernelImpl(
    const Tensor& dY,
    const Tensor& X,
    const Tensor& rstd,
    const Tensor& gamma,
    int64_t M,
    int64_t N,
    Tensor* dX,
    Tensor* dgamma) {
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      X.scalar_type(),
      "RMSNormBackwardKernelImpl",
      [&]() {
        using acc_t = acc_type<scalar_t, true>;
        // pass in rstd for mean and dgamma for dbeta, they won't be accessed with rms_norm = True
        if (is_mixed_type(X, gamma)) {
          LayerNormBackwardKernelImplInternal<scalar_t, true, acc_t>(
              dY.contiguous(), X, rstd, rstd, gamma, M, N, dX, dgamma, dgamma);
        } else {
          LayerNormBackwardKernelImplInternal<scalar_t, true, scalar_t>(
              dY.contiguous(), X, rstd, rstd, gamma, M, N, dX, dgamma, dgamma);
        }
      });
}

} // namespace


std::tuple<Tensor, Tensor, Tensor> layer_norm_cuda(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight_opt /* optional */,
    const std::optional<Tensor>& bias_opt /* optional */,
    double eps) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  c10::MaybeOwned<Tensor> bias_maybe_owned =
      at::borrow_from_optional_tensor(bias_opt);
  const Tensor& bias = *bias_maybe_owned;

  auto M_N = _check_layer_norm_inputs(input, normalized_shape, weight, bias);
  auto M = M_N.first;
  auto N = M_N.second;
  auto X = input.expect_contiguous();
  auto gamma = weight.expect_contiguous();
  auto beta = bias.expect_contiguous();

  Tensor Y = at::native::empty_like(
      *X,
      std::nullopt /* dtype */,
      std::nullopt /* layout */,
      std::nullopt /* device */,
      std::nullopt /* pin_memory */,
      LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  auto acc_type = at::toAccumulateType(input.scalar_type(), /*is_cuda=*/true);
  Tensor mean = at::empty({M}, X->options().dtype(acc_type));
  Tensor rstd = at::empty({M}, X->options().dtype(acc_type));
  // Calling the kernel for M==0 gives a CUDA error
  // See: https://github.com/pytorch/pytorch/pull/28614
  if (M > 0) {
    LayerNormKernelImpl(*X, *gamma, *beta, M, N, eps, &Y, &mean, &rstd);
  }
  const auto input_shape = input.sizes();
  const size_t axis = input.dim() - normalized_shape.size();

  std::vector<int64_t> stat_shape;
  for (const auto idx: c10::irange(axis)) {
    stat_shape.push_back(input_shape[idx]);
  }
  for ([[maybe_unused]] const auto idx : c10::irange(axis, input.dim())) {
    stat_shape.push_back(1);
  }

  mean = mean.view(stat_shape);
  rstd = rstd.view(stat_shape);

  return std::make_tuple(std::move(Y), std::move(mean), std::move(rstd));
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_cuda(
    const Tensor& dY,
    const Tensor& input,
    IntArrayRef normalized_shape,
    const Tensor& mean,
    const Tensor& rstd,
    const std::optional<Tensor>& weight_opt /* optional */,
    const std::optional<Tensor>& bias_opt /* optional */,
    std::array<bool, 3> grad_input_mask) {
  // See [Note: hacky wrapper removal for optional tensor]
  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  c10::MaybeOwned<Tensor> bias_maybe_owned =
      at::borrow_from_optional_tensor(bias_opt);
  const Tensor& bias = *bias_maybe_owned;

  auto M_N = _check_layer_norm_inputs(input, normalized_shape, weight, bias);
  auto M = M_N.first;
  auto N = M_N.second;
  auto X = input.expect_contiguous();
  auto gamma = weight.expect_contiguous();
  auto beta = bias.expect_contiguous();

  Tensor dX;
  Tensor dgamma;
  Tensor dbeta;
  if (grad_input_mask[0]) {
    dX = at::native::empty_like(
        *X,
        std::nullopt /* dtype */,
        std::nullopt /* layout */,
        std::nullopt /* device */,
        std::nullopt /* pin_memory */,
        LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (grad_input_mask[1]) {
    dgamma = M > 0 ? at::native::empty_like(
                         *gamma,
                         std::nullopt /* dtype */,
                         std::nullopt /* layout */,
                         std::nullopt /* device */,
                         std::nullopt /* pin_memory */,
                         LEGACY_CONTIGUOUS_MEMORY_FORMAT)
                   : at::native::zeros_like(
                         *gamma,
                         std::nullopt /* dtype */,
                         std::nullopt /* layout */,
                         std::nullopt /* device */,
                         std::nullopt /* pin_memory */,
                         LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (grad_input_mask[2]) {
    dbeta = M > 0 ? at::native::empty_like(
                        *beta,
                        std::nullopt /* dtype */,
                        std::nullopt /* layout */,
                        std::nullopt /* device */,
                        std::nullopt /* pin_memory */,
                        LEGACY_CONTIGUOUS_MEMORY_FORMAT)
                  : at::native::zeros_like(
                        *beta,
                        std::nullopt /* dtype */,
                        std::nullopt /* layout */,
                        std::nullopt /* device */,
                        std::nullopt /* pin_memory */,
                        LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (M > 0 && N > 0) {
    LayerNormBackwardKernelImpl(
        dY, *X, mean, rstd, *gamma, M, N, &dX, &dgamma, &dbeta);
  }
  return std::make_tuple(std::move(dX), std::move(dgamma), std::move(dbeta));
}

/* RMSNorm is implemented by reusing layer_norm's kernels */
std::tuple<Tensor, Tensor> _fused_rms_norm_cuda(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight_opt /* optional */,
    std::optional<double> eps){

  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  if (is_mixed_type(input, weight)) {
    check_mixed_data_type(input, weight);
  }
  auto M_N = _check_layer_norm_inputs(input, normalized_shape, weight, weight);
  auto M = M_N.first;
  auto N = M_N.second;
  auto X = input.expect_contiguous();
  auto gamma = weight.expect_contiguous();

  auto acc_type = at::toAccumulateType(input.scalar_type(), /*is_cuda=*/true);
  double eps_val;
  if (acc_type == at::ScalarType::Float) {
    eps_val = eps.value_or(std::numeric_limits<float>::epsilon());
  } else {
    eps_val = eps.value_or(std::numeric_limits<double>::epsilon());
  }

  Tensor Y = at::native::empty_like(
      *X,
      std::nullopt /* dtype */,
      std::nullopt /* layout */,
      std::nullopt /* device */,
      std::nullopt /* pin_memory */,
      LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  Tensor rstd = at::empty({M}, X->options().dtype(acc_type));

  if (M > 0) {
    RmsNormKernelImpl(*X, *gamma, M, N, eps_val, &Y, &rstd);
  }

  const auto input_shape = input.sizes();
  const size_t axis = input.dim() - normalized_shape.size();

  std::vector<int64_t> stat_shape;
  for (const auto idx: c10::irange(axis)) {
    stat_shape.push_back(input_shape[idx]);
  }
  for ([[maybe_unused]] const auto idx : c10::irange(axis, input.dim())) {
    stat_shape.push_back(1);
  }

  rstd = rstd.view(stat_shape);

  return std::make_tuple(std::move(Y), std::move(rstd));
}


std::tuple<Tensor, Tensor> _fused_rms_norm_backward_cuda(
    const Tensor& dY,
    const Tensor& input,
    IntArrayRef normalized_shape,
    const Tensor& rstd,
    const std::optional<Tensor>& weight_opt /* optional */,
    std::array<bool, 2> grad_input_mask) {

  c10::MaybeOwned<Tensor> weight_maybe_owned =
      at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  if (is_mixed_type(input, weight)) {
    check_mixed_data_type(input, weight);
  }

  auto M_N = _check_layer_norm_inputs(input, normalized_shape, weight, weight);
  auto M = M_N.first;
  auto N = M_N.second;
  auto X = input.expect_contiguous();
  auto gamma = weight.expect_contiguous();

  Tensor dX;
  Tensor dgamma;
  if (grad_input_mask[0]) {
    dX = at::native::empty_like(
        *X,
        std::nullopt /* dtype */,
        std::nullopt /* layout */,
        std::nullopt /* device */,
        std::nullopt /* pin_memory */,
        LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  if (grad_input_mask[1]) {
    dgamma = M > 0 ? at::native::empty_like(
                         *gamma,
                         std::nullopt /* dtype */,
                         std::nullopt /* layout */,
                         std::nullopt /* device */,
                         std::nullopt /* pin_memory */,
                         LEGACY_CONTIGUOUS_MEMORY_FORMAT)
                   : at::native::zeros_like(
                         *gamma,
                         std::nullopt /* dtype */,
                         std::nullopt /* layout */,
                         std::nullopt /* device */,
                         std::nullopt /* pin_memory */,
                         LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }

  if (M > 0 && N > 0) {
    RMSNormBackwardKernelImpl(
        dY, *X, rstd, *gamma, M, N, &dX, &dgamma);
  }
  return std::make_tuple(std::move(dX), std::move(dgamma));
}

REGISTER_DISPATCH(LayerNormKernel, &LayerNormKernelImpl)
REGISTER_DISPATCH(LayerNormBackwardKernel, &LayerNormBackwardKernelImpl)

} // namespace at::native
