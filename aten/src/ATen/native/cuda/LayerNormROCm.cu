// Cached-row LayerNorm / RMSNorm kernels for ROCm. layer_norm_kernel.cu offers every problem to the two entry
// points at the bottom of this file first; they launch nothing and return false unless the device is one of the
// architectures in wave_size() and the shape and pointers fit, and the caller then runs its existing kernels.
//
// Forward: the row is loaded once into registers (NV 16-byte vectors per thread), reduced with DPP lane
// butterflies (plus one LDS slot and one barrier per reduction when a row spans several waves) and normalised
// from registers, so X is read exactly once. Statistics are a corrected two-pass (mean, then one reduction of
// the centred sum and sum of squares), which keeps the accuracy of the Welford kernel on large-mean inputs.
// Narrow rows are packed several to a wave (8 or 16 lanes per row) so no lane idles.
//
// Backward: one persistent kernel writes dX and accumulates per-block dgamma/dbeta partials in registers (gamma
// is loaded once per block); a small second kernel reduces the [blocks, N] fp32 workspace.
//
//   dx = rstd * (g - mean(g) - xhat * mean(g * xhat))        (LayerNorm, g = dY * gamma)
//   dx = rstd * (g - xhat * mean(g * xhat))                  (RMSNorm,   xhat = x * rstd)
//
// Template parameters of the kernels and of the dispatch code:
//   W     wave size the kernel is written for (64: gfx950, 32: gfx1250)
//   G     lanes per row group: 8 or 16 (several rows per wave), or W
//   WPR   waves per row (only with G == W)
//   NV    16-byte vectors per thread; a row has at most NV * G * WPR of them
//   FULL  the row has exactly NV * G * WPR vectors, i.e. no tail
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cuda/LayerNormROCm.h>

#ifdef USE_ROCM

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

namespace at::native {

namespace {

// A fat binary holds one code object per --offload-arch. The kernel bodies are compiled only into the code
// objects of the architectures they are written for; everywhere else a kernel is an empty stub, which usable()
// below refuses to launch.
template <int W>
constexpr bool built_for() {
#if defined(__gfx950__)
  return W == 64;
#elif defined(__gfx1250__)
  return W == 32;
#else
  return false;
#endif
}

// ---- DPP lane reductions ----------------------------------------------------------------------------------
template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xF, 0xF, false));
}

// Sum over the G lanes of a row group; every lane of the group ends with the same bits.
template <int W, int G>
__device__ __forceinline__ float group_sum(float v) {
  static_assert((W == 32 || W == 64) && (G == 8 || G == 16 || G == W), "unsupported group size");
  v += dpp<0xB1>(v);                          // quad_perm [1,0,3,2]
  v += dpp<0x4E>(v);                          // quad_perm [2,3,0,1]
  v += dpp<0x141>(v);                         // row_half_mirror
  if constexpr (G >= 16) v += dpp<0x140>(v);  // row_mirror
  if constexpr (G == 32) {
    v += __shfl_xor(v, 16, 32);  // the two 16-lane rows
  } else if constexpr (G == 64) {
    // the four 16-lane rows -> wave-uniform scalar
    const float a = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float b = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float c = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float d = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    v = (a + b) + (c + d);
  }
  return v;
}

// Threads per block; rows per block = block_size / (G * WPR).
template <int W, int G, int WPR>
constexpr int block_size() {
  return G == W && WPR > 1 ? W * WPR : 256;
}

// Replaces K per-thread values by their sums over the row: DPP inside the row group, then, for a row of several
// waves, one LDS cell per wave and value (red[K * WPR]) and a single barrier. Successive reductions must use
// different cells, because a wave can start writing the next one while another is still reading this one.
template <int W, int G, int WPR, int K>
__device__ __forceinline__ void row_sum(float (&v)[K], float* red) {
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = group_sum<W, G>(v[k]);
  if constexpr (WPR > 1) {
    if (threadIdx.x % W == 0) {
#pragma unroll
      for (int k = 0; k < K; ++k) red[k * WPR + threadIdx.x / W] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = red[k * WPR];
#pragma unroll
    for (int w = 1; w < WPR; ++w) {
#pragma unroll
      for (int k = 0; k < K; ++k) v[k] += red[k * WPR + w];
    }
  }
}

// ---- forward --------------------------------------------------------------------------------------------
// AFF: 0 no affine, 1 gamma only, 2 gamma and beta. Compile-time so every load stays unconditional and the
// loads are batched. Without FULL, vectors past the end of the row are read from the row's last vector (again
// to keep every load unconditional), left out of the sums and not stored.
template <int W, typename T, bool RMS, int NV, int G, int WPR, bool FULL, int AFF>
__global__ __launch_bounds__((block_size<W, G, WPR>())) void ln_fwd_kernel(
    const T* __restrict__ X, const T* __restrict__ gamma, const T* __restrict__ beta, T* __restrict__ Y,
    float* __restrict__ mean_out, float* __restrict__ rstd_out, int64_t M, int N, float eps, float inv_n) {
  if constexpr (built_for<W>()) {
    constexpr int VEC = 16 / sizeof(T);
    constexpr int BLOCK = block_size<W, G, WPR>();
    constexpr int TPR = G * WPR;  // threads per row
    constexpr int ROWS = BLOCK / TPR;
    static_assert(BLOCK % TPR == 0, "block must hold whole rows");
    using V = memory::aligned_vector<T, VEC>;

    // row_sum cells: [0, WPR) for the first reduction (one sum per wave), [WPR, 3 * WPR) for the second (two sums)
    __shared__ float red[WPR > 1 ? 3 * WPR : 1];

    const int tid = threadIdx.x;
    const int c = tid % TPR;
    int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS + tid / TPR;
    const bool row_ok = row < M;
    if (!row_ok) row = M - 1;  // keep every lane of the wave active for the DPP reductions

    // vector v of this thread: its element index, clamped into the row, and whether it lies inside the row
    auto vidx = [&](int v) {
      const int idx = (v * TPR + c) * VEC;
      return FULL ? idx : min(idx, N - VEC);
    };
    auto valid = [&](int v) { return FULL || (v * TPR + c) * VEC < N; };

    const T* xr = X + row * static_cast<int64_t>(N);
    V xv[NV];
    V wv[NV];
    V bv[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) xv[v] = *reinterpret_cast<const V*>(xr + vidx(v));
    constexpr bool has_w = AFF >= 1, has_b = !RMS && AFF == 2;
    auto load_wb = [&]() {
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        if constexpr (has_w) wv[v] = *reinterpret_cast<const V*>(gamma + vidx(v));
        if constexpr (has_b) bv[v] = *reinterpret_cast<const V*>(beta + vidx(v));
      }
    };
    // Short rows: gamma/beta in flight during the reductions. Wide rows: load them after the reductions so the
    // 2*NV extra vector registers do not cost occupancy.
    constexpr bool PRELOAD = NV <= 2;
    if constexpr (PRELOAD) load_wb();

    // Sum of x * x (RMSNorm) or of x (LayerNorm) over the row. A vector past the end of the row is left out by
    // not taking the sum that includes it (one select per vector). A 0/1 factor would turn an Inf read there, or
    // a square that overflows, into NaN.
    float s[1] = {0.f};
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      float t = s[0];
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const float x = static_cast<float>(xv[v].val[e]);
        t += RMS ? x * x : x;
      }
      s[0] = valid(v) ? t : s[0];
    }
    row_sum<W, G, WPR>(s, red);
    float mean = 0.f, var = s[0] * inv_n;
    if constexpr (!RMS) {
      // corrected two-pass: mean0 = sum(x)/N, then ONE reduction of (sum d, sum d^2) with d = x - mean0.
      // mean = mean0 + sum(d)/N repairs the rounding of mean0 (constant rows come out exactly), and
      // var = E[d^2] - E[d]^2 has no large-mean cancellation because d is already centred.
      // mean0 has to be rounded on its own: contracted into d = fma(-sum, inv_n, x), d is not 0 on a constant row
      // whose mean0 rounds to x, and the mean moves off x.
      const float mean0 = [&] {
#pragma clang fp contract(off)
        return s[0] * inv_n;
      }();
      float cs[2] = {0.f, 0.f};
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        float t0 = cs[0], t1 = cs[1];
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          const float d = static_cast<float>(xv[v].val[e]) - mean0;
          t0 += d;
          t1 += d * d;
        }
        cs[0] = valid(v) ? t0 : cs[0];
        cs[1] = valid(v) ? t1 : cs[1];
      }
      row_sum<W, G, WPR>(cs, red + WPR);
      const float corr = cs[0] * inv_n;
      mean = mean0 + corr;
      var = cs[1] * inv_n - corr * corr;
      var = var < 0.f ? 0.f : var;  // not fmaxf: a NaN variance has to stay NaN
    }
    const float rstd = c10::cuda::compat::rsqrt(var + eps);

    if (row_ok && c == 0) {
      if constexpr (!RMS) mean_out[row] = mean;
      rstd_out[row] = rstd;
    }
    if (!row_ok) return;
    if constexpr (!PRELOAD) load_wb();

    T* yr = Y + row * static_cast<int64_t>(N);
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      V o;
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const float x = static_cast<float>(xv[v].val[e]);
        float t = RMS ? x * rstd : (x - mean) * rstd;
        if constexpr (has_b) {
          t = fmaf(t, static_cast<float>(wv[v].val[e]), static_cast<float>(bv[v].val[e]));
        } else if constexpr (has_w) {
          t = t * static_cast<float>(wv[v].val[e]);
        }
        o.val[e] = static_cast<T>(t);
      }
      if (valid(v)) *reinterpret_cast<V*>(yr + (v * TPR + c) * VEC) = o;
    }
  }
}

// ---- backward --------------------------------------------------------------------------------------------
constexpr int kBwdMaxCols = 64;  // columns per thread (NV * VEC): register-resident dgamma/dbeta accumulators
constexpr int kBwdPrefetchMaxCols = 16;
constexpr int kBwdMaxLds = 48 * 1024;  // bytes of LDS used to merge the row groups of a block

// Expects gamma and always accumulates the dgamma (and, for LayerNorm, dbeta) partials in registers; the dX-only
// cases stay on the existing kernels. A gradient's partials are merged and written to the workspace only when
// its pointer (part_g, part_b) is not null. RMSNorm always has part_g.
template <int W, typename T, bool RMS, int NV, int G, int WPR, bool FULL>
__global__ __launch_bounds__((block_size<W, G, WPR>())) void ln_bwd_kernel(
    const T* __restrict__ dY, const T* __restrict__ X, const float* __restrict__ mean,
    const float* __restrict__ rstd, const T* __restrict__ gamma, T* __restrict__ dX, float* __restrict__ part_g,
    float* __restrict__ part_b, int64_t M, int N, float inv_n) {
  if constexpr (built_for<W>()) {
    constexpr int VEC = 16 / sizeof(T);
    constexpr int BLOCK = block_size<W, G, WPR>();
    constexpr int TPR = G * WPR;
    constexpr int ROWS = BLOCK / TPR;
    constexpr int CPT = NV * VEC;  // columns per thread
    static_assert(BLOCK % TPR == 0, "block must hold whole rows");
    using V = memory::aligned_vector<T, VEC>;

    // row_sum cells: up to two sums per wave, in [0, 2 * WPR) on even iterations and [2 * WPR, 4 * WPR) on odd
    __shared__ float red[WPR > 1 ? 4 * WPR : 1];
    __shared__ float lds[ROWS > 1 ? ROWS * TPR * CPT : 1];

    const int tid = threadIdx.x;
    const int c = tid % TPR;
    const int grp = tid / TPR;

    auto vidx = [&](int v) {
      const int idx = (v * TPR + c) * VEC;
      return FULL ? idx : min(idx, N - VEC);
    };
    auto valid = [&](int v) { return FULL || (v * TPR + c) * VEC < N; };

    V wv[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) wv[v] = *reinterpret_cast<const V*>(gamma + vidx(v));

    float dg[CPT];
    float db[RMS ? 1 : CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
      dg[k] = 0.f;
      if constexpr (!RMS) db[k] = 0.f;
    }

    const int64_t gstride = static_cast<int64_t>(gridDim.x) * ROWS;
    const int64_t first = static_cast<int64_t>(blockIdx.x) * ROWS;
    const int64_t row0 = first + grp;
    const int64_t iters = first < M ? (M - first + gstride - 1) / gstride : 0;

    V xv[NV], yv[NV], xn[NV], yn[NV];
    float mu = 0.f, rs = 0.f, mun = 0.f, rsn = 0.f;
    auto load_row = [&](int64_t row, V* xo, V* yo, float& m_o, float& r_o) {
      const int64_t rl = row < M ? row : M - 1;
      const T* xr = X + rl * static_cast<int64_t>(N);
      const T* yr = dY + rl * static_cast<int64_t>(N);
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        const int i = vidx(v);
        xo[v] = *reinterpret_cast<const V*>(xr + i);
        yo[v] = *reinterpret_cast<const V*>(yr + i);
      }
      r_o = rstd[rl];
      if constexpr (!RMS) m_o = mean[rl];
    };
    // Prefetching the next row doubles the x / dY registers; skip it when the block is register-starved.
    constexpr bool PREFETCH = CPT <= kBwdPrefetchMaxCols && BLOCK < 1024;
    if constexpr (PREFETCH) {
      if (iters > 0) load_row(row0, xv, yv, mu, rs);
    }

    for (int64_t it = 0; it < iters; ++it) {
      const int64_t row = row0 + it * gstride;
      const bool rv = row < M;
      if constexpr (PREFETCH) {
        if (it + 1 < iters) load_row(row + gstride, xn, yn, mun, rsn);
      } else {
        load_row(row, xv, yv, mu, rs);
      }

      // pass 1: row sums of g (LayerNorm only) and of g * xhat, and the dgamma / dbeta partials. As in the
      // forward, a vector past the end of the row is left out by not taking the sums that include it.
      constexpr int GX = RMS ? 0 : 1;  // s[GX] = sum(g * xhat); for LayerNorm s[0] = sum(g)
      float s[GX + 1] = {};
#pragma unroll
      for (int v = 0; v < NV; ++v) {
        float t0 = s[0], t1 = s[GX];
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          const float x = static_cast<float>(xv[v].val[e]);
          float dy = static_cast<float>(yv[v].val[e]);
          if constexpr (ROWS > 1) dy = rv ? dy : 0.f;  // rows past M contribute nothing to dgamma/dbeta
          const float xh = RMS ? x * rs : (x - mu) * rs;
          const float g = dy * static_cast<float>(wv[v].val[e]);
          if constexpr (!RMS) t0 += g;
          t1 = fmaf(g, xh, t1);
          dg[v * VEC + e] = fmaf(dy, xh, dg[v * VEC + e]);
          if constexpr (!RMS) db[v * VEC + e] += dy;
        }
        if constexpr (!RMS) s[0] = valid(v) ? t0 : s[0];
        s[GX] = valid(v) ? t1 : s[GX];
      }
      // the LDS cells alternate with the parity of the iteration, so no second barrier is needed
      row_sum<W, G, WPR>(s, red + (it & 1) * 2 * WPR);
      const float c1 = RMS ? 0.f : s[0] * inv_n, c2 = s[GX] * inv_n;

      // pass 2: dx
      if (rv) {
        T* dxr = dX + row * static_cast<int64_t>(N);
#pragma unroll
        for (int v = 0; v < NV; ++v) {
          V o;
#pragma unroll
          for (int e = 0; e < VEC; ++e) {
            const float x = static_cast<float>(xv[v].val[e]);
            const float xh = RMS ? x * rs : (x - mu) * rs;
            const float g = static_cast<float>(yv[v].val[e]) * static_cast<float>(wv[v].val[e]);
            o.val[e] = static_cast<T>(fmaf(-xh, c2, g - c1) * rs);
          }
          if (valid(v)) *reinterpret_cast<V*>(dxr + (v * TPR + c) * VEC) = o;
        }
      }
      if constexpr (PREFETCH) {
        if (it + 1 < iters) {
#pragma unroll
          for (int v = 0; v < NV; ++v) {
            xv[v] = xn[v];
            yv[v] = yn[v];
          }
          mu = mun;
          rs = rsn;
        }
      }
    }

    // merge the row groups of this block and write one workspace row
    auto write_out = [&](float* acc, float* dst) {
      if constexpr (ROWS > 1) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < CPT; ++k) lds[(grp * CPT + k) * TPR + c] = acc[k];
        __syncthreads();
        if (grp == 0) {
#pragma unroll
          for (int k = 0; k < CPT; ++k) {
            float s = lds[k * TPR + c];
#pragma unroll
            for (int g = 1; g < ROWS; ++g) s += lds[(g * CPT + k) * TPR + c];
            acc[k] = s;
          }
        }
      }
      if (grp == 0) {
#pragma unroll
        for (int v = 0; v < NV; ++v) {
          const int base = (v * TPR + c) * VEC;
#pragma unroll
          for (int e = 0; e < VEC; ++e)
            if (FULL || base + e < N) dst[base + e] = acc[v * VEC + e];
        }
      }
    };
    const int64_t ws_row = static_cast<int64_t>(blockIdx.x) * N;
    if (RMS || part_g != nullptr) write_out(dg, part_g + ws_row);
    if constexpr (!RMS) {
      if (part_b != nullptr) write_out(db, part_b + ws_row);
    }
  }
}

// second stage: out[j] = sum_p part[p][j], for one gradient (part_a -> out_a) or, with BOTH, for two at once
// block = 8 column groups (4 columns each, float4 loads) x 32 row slices; every thread issues its row loads
// back to back (unrolled) so the loads of the whole workspace column are in flight together. N % 4 == 0.
// No caller passes a null out_a. Its check stays: without it the compiler interleaves the loads with the adds.
template <typename T, bool BOTH>
__global__ __launch_bounds__(256) void ln_bwd_reduce_kernel(
    const float* __restrict__ part_a, const float* __restrict__ part_b, int P, int N, T* __restrict__ out_a,
    T* __restrict__ out_b) {
  __shared__ float4 buf[2][32][8];
  const int cx = threadIdx.x & 7, sy = threadIdx.x >> 3;
  const int col = (blockIdx.x * 8 + cx) * 4;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
  if (col < N) {
#pragma unroll 8
    for (int p = sy; p < P; p += 32) {
      a += *reinterpret_cast<const float4*>(part_a + static_cast<int64_t>(p) * N + col);
      if constexpr (BOTH) b += *reinterpret_cast<const float4*>(part_b + static_cast<int64_t>(p) * N + col);
    }
  }
  buf[0][sy][cx] = a;
  buf[1][sy][cx] = b;
  __syncthreads();
  if (sy == 0 && col < N) {
#pragma unroll
    for (int i = 1; i < 32; ++i) {
      a += buf[0][i][cx];
      b += buf[1][i][cx];
    }
    // one output at a time: its four values then leave in one store
    auto store = [&](T* out, const float4& sum) {
      const float v[4] = {sum.x, sum.y, sum.z, sum.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) out[col + e] = static_cast<T>(v[e]);
    };
    if (out_a != nullptr) store(out_a, a);
    if constexpr (BOTH) store(out_b, b);
  }
}

// ---- host side -----------------------------------------------------------------------------------------
// Wave size of the kernels to launch on the current device, or 0 to keep the existing kernels. Only
// architectures the kernels were validated on are listed. isGPUArch matches a substring of the device's target
// ID, so "gfx1250" also covers IDs with feature flags such as gfx1250:sramecc+:xnack-. The answer is cached per
// device: this runs on every LayerNorm and RMSNorm call on every ROCm device, and isGPUArch builds strings.
// gfx1250 (MI455, wave32): the wave32 kernels are built for it but stay off until they are validated there.
constexpr bool kEnableGfx1250 = false;

int wave_size() {
  static std::array<std::atomic<int8_t>, C10_COMPILE_TIME_MAX_GPUS> cache{};  // 0: not looked up yet, -1: none
  const c10::DeviceIndex device = c10::cuda::current_device();
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  int w = cache[device].load(std::memory_order_relaxed);
  if (w == 0) {
    const auto& hooks = at::detail::getCUDAHooks();
    if (hooks.isGPUArch({"gfx950"}, device)) {
      w = 64;
    } else if (kEnableGfx1250 && hooks.isGPUArch({"gfx1250"}, device)) {
      w = 32;
    } else {
      w = -1;
    }
    cache[device].store(static_cast<int8_t>(w), std::memory_order_relaxed);
  }
  return w > 0 ? w : 0;
}

// Whether a kernel instantiation can be launched on the current device: its body is in the code object loaded
// for the device, and it does not spill registers to scratch, which would make it several times slower than the
// existing kernels. A stub left by built_for, which is also what a generic target such as gfx9-4-generic gets,
// reports 0 VGPRs (1 when built for gfx1250); a real kernel holds at least one 16-byte vector, so four or more.
// The VGPR limit is 128 for a 1024-thread block and 256 for 512 or fewer, so which configurations fit depends on
// the dtype and the number of accumulators. An instantiation belongs to one wave size, and wave_size() maps a
// wave size to one architecture, so the answer is cached per process. A failed query is not cached.
template <auto Kernel>
bool usable() {
  static std::atomic<int> cached{-1};
  int ok = cached.load(std::memory_order_relaxed);
  if (ok < 0) {
    cudaFuncAttributes attr;
    if (C10_CUDA_ERROR_HANDLED(cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(Kernel))) !=
        cudaSuccess) {
      C10_CUDA_CLEAR_ERROR();
      return false;
    }
    ok = attr.numRegs >= 4 && attr.localSizeBytes == 0;
    cached.store(ok, std::memory_order_relaxed);
  }
  return ok == 1;
}

bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;  // true for nullptr
}

// A launch configuration: G lanes per row group, WPR waves per row, NV vectors per thread.
struct Config {
  int G, WPR, NV;
};
constexpr int kMaxConfigs = 8;  // three packed layouts and five wave counts

// NV values instantiated for whole-wave rows (see launch_nv).
constexpr bool nv_ok(int nv, int vec) {
  switch (nv) {
    case 1: case 2: case 3: case 4: case 6: case 8:
      return true;
    case 12: case 16:
      return vec <= 4;  // 32-bit element types only (NV * VEC would exceed kBwdMaxCols otherwise)
    default:
      return false;
  }
}

// Smallest instantiated NV that holds `need` vectors per thread, or -1.
int round_up_nv(int64_t need, int vec) {
  for (int nv : {1, 2, 3, 4, 6, 8, 12, 16})
    if (need <= nv && nv_ok(nv, vec)) return nv;
  return -1;
}

// Largest accepted ratio of launched vector slots to real vectors per row (tail padding). With few rows the
// padded lanes cannot be hidden behind other blocks, so the backward is stricter for M < 1024.
constexpr double kMaxPad = 1.25, kMaxPadBwdSmallM = 1.1;
constexpr int64_t kPadGuardMinVec = 256;  // narrower rows fit in a wave or two; padding there is cheap

// Candidate configurations in preference order for rows of nvec 16-byte vectors; returns how many were written
// to out[kMaxConfigs]. Packed layouts come first. The wave counts follow, ordered by how close their vectors per
// thread are to `target` (as a ratio), with `tail_penalty` against a row that does not fill its waves. The
// constants passed in by FwdLaunch and BwdLaunch were fitted on MI355X (gfx950).
template <int W>
int make_configs(Config* out, int64_t nvec, int vec, bool packed32, double target, double max_pad,
                 double tail_penalty) {
  int n = 0;
  if (nvec <= 8) out[n++] = {8, 1, 1};
  if (nvec <= 16) out[n++] = {16, 1, 1};
  if (nvec <= 32 && packed32) out[n++] = {16, 1, 2};
  double score[5];
  int scored = 0;
  for (int wpr : {1, 2, 4, 8, 16}) {
    const int64_t tpr = W * wpr;
    const int nv = round_up_nv((nvec + tpr - 1) / tpr, vec);
    if (nv < 0 || (nvec > kPadGuardMinVec && nv * tpr > max_pad * nvec)) continue;  // idle tail lanes
    const double s = std::fabs(std::log(nv / target)) + (nvec % tpr == 0 ? 0.0 : tail_penalty);
    int i = scored++;
    for (; i > 0 && score[i - 1] > s; --i) {  // insertion sort; equal scores keep the smaller wave count first
      score[i] = score[i - 1];
      out[n + i] = out[n + i - 1];
    }
    score[i] = s;
    out[n + i] = {W, wpr, nv};
  }
  return n + scored;
}

// ---- dispatch: runtime configuration -> kernel instantiation -----------------------------------------------
// L is FwdLaunch<T> or BwdLaunch<T>. L::launch<W, RMS, NV, G, WPR, FULL>() launches that instantiation, or
// returns false if it is not usable. The switch tables below are the set of instantiations that gets compiled.
template <int W, bool RMS, int NV, int G, int WPR, typename L>
bool launch_full(const L& l, bool full) {
  return full ? l.template launch<W, RMS, NV, G, WPR, true>() : l.template launch<W, RMS, NV, G, WPR, false>();
}

template <int W, bool RMS, int WPR, typename L>
bool launch_nv(const L& l, int nv, bool full) {
#define LN_ROCM_CASE(n)                                                             \
  case n:                                                                           \
    if constexpr (nv_ok(n, L::VEC)) return launch_full<W, RMS, n, W, WPR>(l, full); \
    else return false;
  switch (nv) {
    LN_ROCM_CASE(1) LN_ROCM_CASE(2) LN_ROCM_CASE(3) LN_ROCM_CASE(4) LN_ROCM_CASE(6) LN_ROCM_CASE(8)
    LN_ROCM_CASE(12) LN_ROCM_CASE(16)
  }
#undef LN_ROCM_CASE
  return false;
}

template <int W, bool RMS, typename L>
bool launch_config(const L& l, const Config& cfg) {
  const bool full = l.N / L::VEC == static_cast<int64_t>(cfg.NV) * cfg.G * cfg.WPR;
  if (cfg.G == 8) return launch_full<W, RMS, 1, 8, 1>(l, full);
  if (cfg.G == 16) {
    return cfg.NV == 1 ? launch_full<W, RMS, 1, 16, 1>(l, full) : launch_full<W, RMS, 2, 16, 1>(l, full);
  }
  switch (cfg.WPR) {
    case 1: return launch_nv<W, RMS, 1>(l, cfg.NV, full);
    case 2: return launch_nv<W, RMS, 2>(l, cfg.NV, full);
    case 4: return launch_nv<W, RMS, 4>(l, cfg.NV, full);
    case 8: return launch_nv<W, RMS, 8>(l, cfg.NV, full);
    case 16: return launch_nv<W, RMS, 16>(l, cfg.NV, full);
  }
  return false;
}

// Launches the first candidate configuration that has a usable kernel.
template <int W, bool RMS, typename L>
bool launch_first(const L& l) {
  Config configs[kMaxConfigs];
  const int n = l.template configs<W>(configs);
  for (int i = 0; i < n; ++i) {
    if (launch_config<W, RMS>(l, configs[i])) return true;
  }
  return false;
}

template <typename L>
bool dispatch(const L& l, bool rms) {
  switch (wave_size()) {
    case 64: return rms ? launch_first<64, true>(l) : launch_first<64, false>(l);
    case 32: return rms ? launch_first<32, true>(l) : launch_first<32, false>(l);
  }
  return false;
}

template <typename T>
struct FwdLaunch {
  static constexpr int VEC = 16 / sizeof(T);
  const T *X, *gamma, *beta;
  T* Y;
  float *mean, *rstd;
  int64_t M, N;
  float eps;

  template <int W>
  int configs(Config* out) const {
    // Wide rows: the fewer rows there are, the fewer vectors per thread (more threads per row).
    return make_configs<W>(out, N / VEC, VEC, M >= 2048, M <= 256 ? 1.0 : (M <= 1024 ? 2.0 : 4.0), kMaxPad, 0.4);
  }

  template <int W, bool RMS, int NV, int G, int WPR, bool FULL>
  bool launch() const {
    if constexpr (!RMS) {
      if (beta != nullptr) return launch_affine<W, RMS, NV, G, WPR, FULL, 2>();
    }
    return gamma != nullptr ? launch_affine<W, RMS, NV, G, WPR, FULL, 1>()
                            : launch_affine<W, RMS, NV, G, WPR, FULL, 0>();
  }

  template <int W, bool RMS, int NV, int G, int WPR, bool FULL, int AFF>
  bool launch_affine() const {
    constexpr int BLOCK = block_size<W, G, WPR>();
    constexpr int ROWS = BLOCK / (G * WPR);
    if (!usable<&ln_fwd_kernel<W, T, RMS, NV, G, WPR, FULL, AFF>>()) return false;
    const int64_t blocks = (M + ROWS - 1) / ROWS;
    // ROCm rejects launches where gridDim.x * blockDim.x exceeds uint32_t max
    if (static_cast<uint64_t>(blocks) * BLOCK > std::numeric_limits<uint32_t>::max()) return false;
    ln_fwd_kernel<W, T, RMS, NV, G, WPR, FULL, AFF>
        <<<dim3(static_cast<unsigned>(blocks)), dim3(BLOCK), 0, at::cuda::getCurrentCUDAStream()>>>(
            X, gamma, beta, Y, mean, rstd, M, static_cast<int>(N), eps, 1.0f / static_cast<float>(N));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }
};

template <typename T>
struct BwdLaunch {
  static constexpr int VEC = 16 / sizeof(T);
  const T *dY, *X;
  const float *mean, *rstd;
  const T* gamma;
  T *dX, *dgamma, *dbeta;
  int64_t M, N;

  // Fitted against a grid over N = 64..16384, M = 256..16384, bf16/f16/f32 on MI355X: geometric mean 1.03x of
  // the best configuration per shape, worst 1.17x.
  template <int W>
  int configs(Config* out) const {
    const int64_t nvec = N / VEC;
    return make_configs<W>(out, nvec, VEC, true, nvec <= 512 ? 6.0 : 3.0, M < 1024 ? kMaxPadBwdSmallM : kMaxPad,
                           0.8);
  }

  template <int W, bool RMS, int NV, int G, int WPR, bool FULL>
  bool launch() const {
    constexpr int BLOCK = block_size<W, G, WPR>();
    constexpr int ROWS = BLOCK / (G * WPR);
    constexpr int CPT = NV * VEC;
    constexpr int LDS = ROWS > 1 ? BLOCK * CPT * static_cast<int>(sizeof(float)) : 0;
    if constexpr (CPT > kBwdMaxCols || LDS > kBwdMaxLds) {
      return false;
    } else {
      if (!usable<&ln_bwd_kernel<W, T, RMS, NV, G, WPR, FULL>>()) return false;
      // persistent blocks: at most `bpc` per CU (fitted), and no more than the rows need
      const int bpc = G == 8 ? 4 : (G == 16 ? (M >= 8192 ? 1 : 2) : (M >= 8192 ? 2 : 1));
      const int64_t cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((M + ROWS - 1) / ROWS, cus * bpc));
      // fp32 partials: one [grid, N] block per requested gradient (dgamma, and dbeta for LayerNorm). The kernels
      // below run on the current stream before anything that reuses the block once it is back in the allocator.
      const bool has_g = RMS || dgamma != nullptr, has_b = !RMS && dbeta != nullptr;
      auto workspace =
          c10::cuda::CUDACachingAllocator::get()->allocate(sizeof(float) * grid * N * (has_g && has_b ? 2 : 1));
      float* const part = static_cast<float*>(workspace.get());
      float* const part_g = has_g ? part : nullptr;
      float* const part_b = has_b ? part + (has_g ? grid * N : 0) : nullptr;
      const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
      ln_bwd_kernel<W, T, RMS, NV, G, WPR, FULL><<<dim3(static_cast<unsigned>(grid)), dim3(BLOCK), 0, stream>>>(
          dY, X, mean, rstd, gamma, dX, part_g, part_b, M, static_cast<int>(N), 1.0f / static_cast<float>(N));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      const dim3 reduce_grid(static_cast<unsigned>((N + 31) / 32));
      if (has_g && has_b) {
        ln_bwd_reduce_kernel<T, true><<<reduce_grid, dim3(256), 0, stream>>>(
            part_g, part_b, static_cast<int>(grid), static_cast<int>(N), dgamma, dbeta);
      } else {  // one gradient: its partials are the whole workspace
        ln_bwd_reduce_kernel<T, false><<<reduce_grid, dim3(256), 0, stream>>>(
            part, nullptr, static_cast<int>(grid), static_cast<int>(N), has_g ? dgamma : dbeta, nullptr);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return true;
    }
  }
};

}  // namespace

// Shape and pointer checks first; dispatch() then asks wave_size() whether the device takes these kernels.
template <typename T>
bool layer_norm_fwd_rocm(const T* X, const T* gamma, const T* beta, T* Y, float* mean, float* rstd, int64_t M,
                         int64_t N, float eps, bool rms) {
  // rows are read and written as 16-byte vectors; there is no kernel for beta without gamma
  if (M <= 0 || N <= 0 || N % FwdLaunch<T>::VEC != 0 || (gamma == nullptr && beta != nullptr) || !aligned16(X) ||
      !aligned16(gamma) || !aligned16(beta) || !aligned16(Y)) {
    return false;
  }
  return dispatch(FwdLaunch<T>{X, gamma, beta, Y, mean, rstd, M, N, eps}, rms);
}

template <typename T>
bool layer_norm_bwd_rocm(const T* dY, const T* X, const float* mean, const float* rstd, const T* gamma, T* dX,
                         T* dgamma, T* dbeta, int64_t M, int64_t N, bool rms) {
  // the kernel always writes dX and needs gamma for it, and at least one of dgamma and dbeta (RMSNorm has no
  // dbeta) has to be wanted; N % VEC == 0 also gives the reduce kernel N % 4 == 0
  if (dX == nullptr || gamma == nullptr || (dgamma == nullptr && (rms || dbeta == nullptr)) || M <= 0 || N <= 0 ||
      N % BwdLaunch<T>::VEC != 0 || !aligned16(dY) || !aligned16(X) || !aligned16(dX) || !aligned16(gamma)) {
    return false;
  }
  return dispatch(BwdLaunch<T>{dY, X, mean, rstd, gamma, dX, dgamma, dbeta, M, N}, rms);
}

#define LN_ROCM_INSTANTIATE(T)                                                                                \
  template bool layer_norm_fwd_rocm(const T*, const T*, const T*, T*, float*, float*, int64_t, int64_t, float, \
                                    bool);                                                                    \
  template bool layer_norm_bwd_rocm(const T*, const T*, const float*, const float*, const T*, T*, T*, T*,      \
                                    int64_t, int64_t, bool);
LN_ROCM_INSTANTIATE(float)
LN_ROCM_INSTANTIATE(at::Half)
LN_ROCM_INSTANTIATE(at::BFloat16)
#undef LN_ROCM_INSTANTIATE

}  // namespace at::native

#endif  // USE_ROCM
