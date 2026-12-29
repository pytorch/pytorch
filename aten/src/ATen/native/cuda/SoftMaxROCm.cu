// Cached-row softmax kernels for ROCm. host_softmax in SoftMax.cu offers every softmax over contiguous rows to the
// entry point at the bottom of this file first; it launches nothing and returns false unless the device is one of
// the architectures in wave_size() and the shape fits, and the caller then runs its existing kernels.
//
// The row is loaded once into registers (NV vectors per thread, all loads in flight together), reduced with
// DPP lane butterflies (plus one LDS slot per wave and one barrier per reduction when a row spans several waves) and
// written from registers. Narrow rows are packed several to a wave (8 or 16 lanes per row) so no lane idles.
//
// Template parameters of the kernel and of the dispatch code:
//   W     wave size the kernel is written for (64: gfx950)
//   In    element type of the input; Out is that of the output (float for half_to_float)
//   G     lanes per row group: 8 or 16 (several rows per wave), or W
//   WPR   waves per row (only with G == W)
//   NV    vectors per thread, of vec_size() elements; a row has at most NV * G * WPR of them
//   ODD   the row length is not a multiple of the elements in a vector
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cuda/SoftMaxROCm.h>

#ifdef USE_ROCM

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAMacros.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>

namespace at::native {

namespace {

// A fat binary holds one code object per --offload-arch. The kernel bodies are compiled only into the code objects
// of the architectures they are written for; everywhere else a kernel is an empty stub, which usable() below
// refuses to launch.
template <int W>
constexpr bool built_for() {
#if defined(__gfx950__)
  return W == 64;
#else
  return false;
#endif
}

// Elements in a vector: 16 bytes of the output type. half_to_float then loads 8 bytes per vector, and adds up a row in
// the same order as the kernel for float input, so softmax(x, dtype=float) and softmax(x.float()) have the same bits.
template <typename Out>
constexpr int vec_size() {
  return 16 / sizeof(Out);
}

// ---- lane reductions --------------------------------------------------------------------------------------
template <int CTRL>
__device__ __forceinline__ float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xF, 0xF, false));
}

template <bool MAX>
__device__ __forceinline__ float combine(float a, float b) {
  return MAX ? fmaxf(a, b) : a + b;
}

// Sum or maximum over the G lanes of a row group; every lane of the group ends with the same bits.
template <bool MAX, int W, int G>
__device__ __forceinline__ float group_reduce(float v) {
  static_assert(W == 64 && (G == 8 || G == 16 || G == W), "unsupported group size");
  v = combine<MAX>(v, dpp<0xB1>(v));                          // quad_perm [1,0,3,2]
  v = combine<MAX>(v, dpp<0x4E>(v));                          // quad_perm [2,3,0,1]
  v = combine<MAX>(v, dpp<0x141>(v));                         // row_half_mirror
  if constexpr (G >= 16) v = combine<MAX>(v, dpp<0x140>(v));  // row_mirror
  if constexpr (G == 64) {
    // the four 16-lane rows -> wave-uniform scalar
    const float a = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    const float b = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    const float c = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 32));
    const float d = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 48));
    v = combine<MAX>(combine<MAX>(a, b), combine<MAX>(c, d));
  }
  return v;
}

// Threads per block; rows per block = block_size / (G * WPR).
template <int W, int G, int WPR>
constexpr int block_size() {
    return G == W && WPR > 1 ? W * WPR : 256;
}

// Reduction over the row: DPP inside the row group, then, for a row of several waves, one LDS cell per wave and a
// single barrier. Successive reductions must use different cells, because a wave can start writing the next one
// while another is still reading this one.
template <bool MAX, int W, int G, int WPR>
__device__ __forceinline__ float row_reduce(float v, float* cells) {
  v = group_reduce<MAX, W, G>(v);
  if constexpr (WPR > 1) {
    if (threadIdx.x % W == 0) cells[threadIdx.x / W] = v;
    __syncthreads();
    v = cells[0];
#pragma unroll
    for (int w = 1; w < WPR; ++w) v = combine<MAX>(v, cells[w]);
  }
  return v;
}

// Y may be X (in-place softmax): a row is stored only after its reductions, which need every load of the row.
template <int W, typename In, typename Out, int NV, int G, int WPR, bool ODD>
__global__ __launch_bounds__((block_size<W, G, WPR>())) void softmax_fwd_kernel(const In* X, Out* Y, int64_t M, int N) {
  if constexpr (built_for<W>()) {
    constexpr int VEC = vec_size<Out>();
    constexpr int TPR = G * WPR;  // threads per row
    constexpr int ROWS = block_size<W, G, WPR>() / TPR;
    static_assert(block_size<W, G, WPR>() % TPR == 0, "block must hold whole rows");
    __shared__ float cells[WPR > 1 ? 2 * WPR : 1];

    const int c = threadIdx.x % TPR;
    int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS + threadIdx.x / TPR;
    const bool row_ok = row < M;
    if (!row_ok) row = M - 1;  // keep every lane of the wave active for the DPP reductions

    // First element of vector v of this thread, and the same moved back so that the vector ends inside the row. Every
    // load is unconditional: a vector past the end of the row reads the row's last vector again, and a vector that
    // straddles the end overlaps the one before it. Reading an element twice does not change the maximum; `counted`
    // keeps it out of the sum; and storing it twice stores the same value.
    auto start = [&](int v) { return (v * TPR + c) * VEC; };
    auto clamped = [&](int v) { return min(start(v), N - VEC); };
    auto inside = [&](int v) { return start(v) < N; };

    // memcpy: rows of any length start at any element, and the target loads a vector from any address.
    struct Vec {
      In val[VEC];
    };
    const In* const x_row = X + row * N;
    Vec x[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) __builtin_memcpy(&x[v], x_row + clamped(v), sizeof(Vec));

    float max_x = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int v = 0; v < NV; ++v) {
#pragma unroll
      for (int e = 0; e < VEC; ++e) max_x = fmaxf(max_x, static_cast<float>(x[v].val[e]));
    }
    max_x = row_reduce<true, W, G, WPR>(max_x, cells);

    // A NaN is not seen by fmaxf but reaches the sum. A row whose maximum is infinite has exp(NaN) in its sum. Both
    // make the whole row NaN, as softmax is defined.
    float exps[NV * VEC];
    float sum = 0.f;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      const int repeated = start(v) - clamped(v);
      float t = sum;
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const float y = __expf(static_cast<float>(x[v].val[e]) - max_x);
        exps[v * VEC + e] = y;
        const bool counted = !ODD || e >= repeated;
        t += counted ? y : 0.f;
      }
      sum = inside(v) ? t : sum;
    }
    sum = row_reduce<false, W, G, WPR>(sum, cells + (WPR > 1 ? WPR : 0));
    const float scale = 1.f / sum;

    if (!row_ok) return;
    Out* const y_row = Y + row * N;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      if (!inside(v)) continue;
      struct OutVec {
        Out val[VEC];
      } out;
#pragma unroll
      for (int e = 0; e < VEC; ++e) out.val[e] = static_cast<Out>(exps[v * VEC + e] * scale);
      __builtin_memcpy(y_row + clamped(v), &out, sizeof(out));
    }
  }
}

// ---- host side -----------------------------------------------------------------------------------------
// Wave size of the kernels to launch on the current device, or 0 to keep the existing kernels. Only architectures the
// kernels were validated on are listed. The answer is cached per device: this runs on every softmax call on every
// ROCm device, and isGPUArch builds strings.
int wave_size() {
  static std::array<std::atomic<int8_t>, C10_COMPILE_TIME_MAX_GPUS> cache{};  // 0: not looked up yet, -1: none
  const c10::DeviceIndex device = c10::cuda::current_device();
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS);
  int w = cache[device].load(std::memory_order_relaxed);
  if (w == 0) {
    w = at::detail::getCUDAHooks().isGPUArch({"gfx950"}, device) ? 64 : -1;
    cache[device].store(static_cast<int8_t>(w), std::memory_order_relaxed);
  }
  return w > 0 ? w : 0;
}

// Whether a kernel instantiation can be launched on the current device: its body is in the code object loaded for the
// device, and it does not spill registers to scratch, which would make it several times slower than the existing
// kernels. A stub left by built_for, which is also what a generic target such as gfx9-4-generic gets, reports 0
// VGPRs; a real kernel holds at least the four floats of a vector. The answer is cached per process, because
// wave_size() maps an instantiation to one architecture. A failed query is not cached.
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

// A launch configuration: G lanes per row group, WPR waves per row, NV vectors per thread.
struct Config {
  int G, WPR, NV;
};

// The configuration for rows of nvec vectors, or NV = 0 for rows that are too wide: as few waves per row as
// hold it in max_nv vectors per thread, and part of a wave for the narrowest rows. Fitted on MI355X (gfx950) over
// N = 32..32768 and M = 64..131072 in fp32, fp16 and bf16: on average 1.5% slower than the best configuration for each
// shape that takes more than 5 us, 12% at worst.
Config choose_config(int64_t nvec, int warp, int widest_nv) {
  if (nvec <= 8) return {8, 1, 1};
  if (nvec <= 16) return {16, 1, 1};
  if (nvec <= 32) return {16, 1, 2};
  if (nvec <= 64) return {16, 1, 4};
  const struct {
    int wpr, max_nv;
  } layouts[] = {{1, 6}, {4, 4}, {8, widest_nv}};
  for (const auto& layout : layouts) {
    const int64_t threads = static_cast<int64_t>(warp) * layout.wpr;
    const int64_t need = (nvec + threads - 1) / threads;
    if (need > layout.max_nv) continue;
    for (int nv : {1, 2, 3, 4, 6, 8, 12, 16}) {
      if (need <= nv) return {warp, layout.wpr, nv};
    }
  }
  return {warp, 1, 0};
}

template <typename In, typename Out>
struct Launch {
  static constexpr int VEC = vec_size<Out>();
  // 64 values per thread in the widest rows, which have 32768 elements
  static constexpr int WIDEST_NV = 64 / VEC;
  const In* X;
  Out* Y;
  int64_t M, N;

  template <int W, int NV, int G, int WPR, bool ODD>
  bool launch() const {
    if (!usable<&softmax_fwd_kernel<W, In, Out, NV, G, WPR, ODD>>()) return false;
    constexpr int BLOCK = block_size<W, G, WPR>();
    constexpr int ROWS = BLOCK / (G * WPR);
    const int64_t blocks = (M + ROWS - 1) / ROWS;
    // ROCm rejects launches where gridDim.x * blockDim.x exceeds uint32_t max
    if (blocks > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / BLOCK) return false;
    softmax_fwd_kernel<W, In, Out, NV, G, WPR, ODD>
        <<<dim3(static_cast<unsigned>(blocks)), dim3(BLOCK), 0, at::cuda::getCurrentCUDAStream()>>>(
            X, Y, M, static_cast<int>(N));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
  }

  template <int W, int NV, int G, int WPR>
  bool launch_width() const {
    return N % VEC != 0 ? launch<W, NV, G, WPR, true>() : launch<W, NV, G, WPR, false>();
  }

  // The switch tables below are the set of instantiations that gets compiled: what choose_config can return.
  template <int W>
  bool launch_config(const Config& cfg) const {
    if (cfg.G == 8) return launch_width<W, 1, 8, 1>();
    if (cfg.G == 16) {
      switch (cfg.NV) {
        case 1: return launch_width<W, 1, 16, 1>();
        case 2: return launch_width<W, 2, 16, 1>();
        case 4: return launch_width<W, 4, 16, 1>();
      }
      return false;
    }
    if (cfg.WPR == 1) {
      switch (cfg.NV) {
        case 2: return launch_width<W, 2, W, 1>();
        case 3: return launch_width<W, 3, W, 1>();
        case 4: return launch_width<W, 4, W, 1>();
        case 6: return launch_width<W, 6, W, 1>();
      }
      return false;
    }
    if (cfg.WPR == 4) {
      switch (cfg.NV) {
        case 2: return launch_width<W, 2, W, 4>();
        case 3: return launch_width<W, 3, W, 4>();
        case 4: return launch_width<W, 4, W, 4>();
      }
      return false;
    }
    switch (cfg.NV) {
      case 3: return launch_width<W, 3, W, 8>();
      case 4: return launch_width<W, 4, W, 8>();
      case 6: return launch_width<W, 6, W, 8>();
      case 8: return launch_width<W, 8, W, 8>();
    }
    if constexpr (WIDEST_NV > 8) {
      switch (cfg.NV) {
        case 12: return launch_width<W, 12, W, 8>();
        case 16: return launch_width<W, 16, W, 8>();
      }
    }
    return false;
  }
};

}  // namespace

template <typename In, typename Out>
bool softmax_fwd_rocm(const In* X, Out* Y, int64_t M, int64_t N) {
  using L = Launch<In, Out>;
  // A row holds at least one vector. choose_config bounds it above.
  if (M <= 0 || N < L::VEC || wave_size() != 64) return false;
  const Config cfg = choose_config((N + L::VEC - 1) / L::VEC, 64, L::WIDEST_NV);
  return cfg.NV > 0 && L{X, Y, M, N}.template launch_config<64>(cfg);
}

template bool softmax_fwd_rocm(const float*, float*, int64_t, int64_t);
template bool softmax_fwd_rocm(const at::Half*, at::Half*, int64_t, int64_t);
template bool softmax_fwd_rocm(const at::BFloat16*, at::BFloat16*, int64_t, int64_t);
template bool softmax_fwd_rocm(const at::Half*, float*, int64_t, int64_t);
template bool softmax_fwd_rocm(const at::BFloat16*, float*, int64_t, int64_t);

}  // namespace at::native

#endif  // USE_ROCM
