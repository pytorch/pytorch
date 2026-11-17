#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>

#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/cpu/int_mm_kernel.h>
#include <ATen/native/cpu/utils.h>
#include <c10/util/Unroll.h>
#include <c10/util/bit_cast.h>
#include <c10/util/irange.h>

#include <algorithm>

#if defined(CPU_CAPABILITY_AVX2)
#include <immintrin.h>
#endif

#if (defined(_WIN32) || defined(_WIN64))
#define RESTRICT __restrict
#else
#define RESTRICT __restrict__
#endif

namespace at::native {

namespace {

#if defined(CPU_CAPABILITY_AVX512) && !defined(_MSC_VER)

constexpr int kVecSize = 16;

// A block : {BLOCK_M, BLOCK_K}, lda = A.stride(0)
// B block : {BLOCK_K, BLOCK_N}, ldb = K
// C block : {BLOCK_M, BLOCK_N}, ldc = N
//
// scales block: {BLOCK_N}
//
template <int BLOCK_M, int BLOCK_N, bool HAS_TAIL>
inline void tinygemm_kernel_impl(
    const BFloat16* RESTRICT A,
    const int8_t* RESTRICT B,
    const BFloat16* RESTRICT scales,
    BFloat16* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {

  constexpr int ROWS = BLOCK_M;
  constexpr int COLS = BLOCK_N;

  const int PREFETCH_SIZE_K = 16 * 4;

  __m512 va;
  __m512 vb[COLS];
  __m512 vc[ROWS * COLS];
  __m512 scale[COLS];

  auto load_scale = [&](int i) {
    float ss = static_cast<float>(scales[i]);
    scale[i] = _mm512_set1_ps(ss);
  };
  c10::ForcedUnroll<COLS>{}(load_scale);

  auto loadc = [&](auto i) {
    vc[i] = _mm512_setzero_ps();
  };
  c10::ForcedUnroll<ROWS * COLS>{}(loadc);

  auto compute = [&](auto i, int k) {
    constexpr int row = i / COLS;
    constexpr int col = i % COLS;

    if constexpr (col == 0) {
      __m256i a16 = _mm256_loadu_si256((const __m256i*)(A + row * lda + k));
      if (k + PREFETCH_SIZE_K < K) {
        _mm_prefetch(A + row * lda + k + PREFETCH_SIZE_K, _MM_HINT_T0);
      }
      vec::cvtbf16_fp32(a16, va);
    }

    if constexpr (row == 0) {
      __m128i b8 = _mm_loadu_si128((const __m128i*)(B + col * ldb + k));
      if (k + PREFETCH_SIZE_K < K) {
        _mm_prefetch(B + col * ldb + k + PREFETCH_SIZE_K, _MM_HINT_T0);
      }
      __m512i b32 = _mm512_cvtepi8_epi32(b8);
      vb[col] = _mm512_cvtepi32_ps(b32);
      vb[col] = _mm512_mul_ps(vb[col], scale[col]);
    }

    constexpr int idx = row * COLS + col;
    vc[idx] = _mm512_fmadd_ps(va, vb[col], vc[idx]);
  };

  const int K_vec = HAS_TAIL ? K / kVecSize * kVecSize : K;
  for (int k = 0; k < K_vec; k += kVecSize) {
    c10::ForcedUnroll<ROWS * COLS>{}(compute, k);
  }

  auto storec = [&](auto i) {
    constexpr int row = i / COLS;
    constexpr int col = i % COLS;
    float sum = _mm512_reduce_add_ps(vc[i]);
    if constexpr (HAS_TAIL) {
      const float scale_val = static_cast<float>(scales[col]);
      for (int k = 0; k < K % kVecSize; ++k) {
        sum += static_cast<float>(A[row * lda + K_vec + k]) *
            (static_cast<float>(B[col * ldb + K_vec + k]) * scale_val);
      }
    }
    C[row * ldc + col] = static_cast<BFloat16>(sum);
  };
  c10::ForcedUnroll<ROWS * COLS>{}(storec);
}

#elif defined(CPU_CAPABILITY_AVX2) && !defined(_MSC_VER)

constexpr int kVecSize = 8;

inline float _mm256_reduce_add_ps(__m256& v) {
  __m256 v1 = _mm256_permute2f128_ps(v, v, 0x1);
  v = _mm256_add_ps(v, v1);
  v1 = _mm256_shuffle_ps(v, v, 0x4E);
  v = _mm256_add_ps(v, v1);
  v1 = _mm256_shuffle_ps(v, v, 0xB1);
  v = _mm256_add_ps(v, v1);
  return _mm256_cvtss_f32(v);
}

template <int BLOCK_M, int BLOCK_N, bool HAS_TAIL>
inline void tinygemm_kernel_impl(
    const BFloat16* RESTRICT A,
    const int8_t* RESTRICT B,
    const BFloat16* RESTRICT scales,
    BFloat16* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {

  constexpr int ROWS = BLOCK_M;
  constexpr int COLS = BLOCK_N;

  const int PREFETCH_SIZE_K = 16 * 4;

  __m256 va;
  __m256 vb[COLS];
  __m256 vc[ROWS * COLS];
  __m256 scale[COLS];

  auto load_scale = [&](int i) {
    float ss = static_cast<float>(scales[i]);
    scale[i] = _mm256_set1_ps(ss);
  };
  c10::ForcedUnroll<COLS>{}(load_scale);

  auto loadc = [&](auto i) {
    vc[i] = _mm256_setzero_ps();
  };
  c10::ForcedUnroll<ROWS * COLS>{}(loadc);

  auto compute = [&](auto i, int k) {
    constexpr int row = i / COLS;
    constexpr int col = i % COLS;

    if constexpr (col == 0) {
      __m128i a16 = _mm_loadu_si128((const __m128i*)(A + row * lda + k));
      if (k + PREFETCH_SIZE_K < K) {
        _mm_prefetch(A + row * lda + k + PREFETCH_SIZE_K, _MM_HINT_T0);
      }
      vec::cvtbf16_fp32(a16, va);
    }

    if constexpr (row == 0) {
       __m128i b8 = _mm_loadu_si64((__m128i*)(B + col * ldb + k));
       if (k + PREFETCH_SIZE_K < K) {
         _mm_prefetch(B + col * ldb + k + PREFETCH_SIZE_K, _MM_HINT_T0);
       }
       __m256i b32 = _mm256_cvtepi8_epi32(b8);
       vb[col] = _mm256_cvtepi32_ps(b32);
       vb[col] = _mm256_mul_ps(vb[col], scale[col]);
     }

     constexpr int idx = row * COLS + col;
     vc[idx] = _mm256_fmadd_ps(va, vb[col], vc[idx]);
  };

  const int K_vec = HAS_TAIL ? K / kVecSize * kVecSize : K;
  for (int k = 0; k < K_vec; k += kVecSize) {
    c10::ForcedUnroll<ROWS * COLS>{}(compute, k);
  }

  auto storec = [&](auto i) {
    constexpr int row = i / COLS;
    constexpr int col = i % COLS;
    float sum = _mm256_reduce_add_ps(vc[i]);
    if constexpr (HAS_TAIL) {
      const float scale_val = static_cast<float>(scales[col]);
      for (int k = 0; k < K % kVecSize; ++k) {
        sum += static_cast<float>(A[row * lda + K_vec + k]) *
            (static_cast<float>(B[col * ldb + K_vec + k]) * scale_val);
      }
    }
    C[row * ldc + col] = static_cast<BFloat16>(sum);
  };
  c10::ForcedUnroll<ROWS * COLS>{}(storec);
}

#endif

#if (defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2)) && !defined(_MSC_VER)
// Keep the tail specialization out of line. Inlining it slowed large GEMMs
// with no K remainder by 2-3% in local benchmarks.
template <int BLOCK_M, int BLOCK_N>
C10_NOINLINE void tinygemm_kernel_tail(
    const BFloat16* RESTRICT A,
    const int8_t* RESTRICT B,
    const BFloat16* RESTRICT scales,
    BFloat16* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {
  tinygemm_kernel_impl<BLOCK_M, BLOCK_N, true>(A, B, scales, C, lda, ldb, ldc, K);
}

template <int BLOCK_M, int BLOCK_N>
inline void tinygemm_kernel(
    const BFloat16* RESTRICT A,
    const int8_t* RESTRICT B,
    const BFloat16* RESTRICT scales,
    BFloat16* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {
  if (K % kVecSize == 0) {
    tinygemm_kernel_impl<BLOCK_M, BLOCK_N, false>(A, B, scales, C, lda, ldb, ldc, K);
  } else {
    tinygemm_kernel_tail<BLOCK_M, BLOCK_N>(A, B, scales, C, lda, ldb, ldc, K);
  }
}
#endif

#if !defined(C10_MOBILE) && defined(__aarch64__)
#include <arm_neon.h>

inline float reduce(float32x4_t x) {
        auto sum = vpaddq_f32(x, x);
        return vgetq_lane_f32(vpaddq_f32(sum, sum), 0);
}

inline float32x4x2_t load_as_float32x4x2(const Half* ptr) {
  float16x8_t f16_val = vld1q_f16(reinterpret_cast<const float16_t *>(ptr));
  auto val_low = vcvt_f32_f16(vget_low_f16(f16_val));
  auto val_high = vcvt_f32_f16(vget_high_f16(f16_val));
  return {val_low, val_high};
}

inline float32x4_t load_as_float32x4(const Half* ptr) {
    return vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(ptr)));
}

inline float32x4x2_t load_as_float32x4x2(const BFloat16* ptr) {
  int32x4_t shift = vdupq_n_s32(16);
  uint16x8_t u16_val = vld1q_u16(reinterpret_cast<const uint16_t *>(ptr));
  uint32x4_t int_low = vmovl_u16(vget_low_u16(u16_val));
  uint32x4_t int_high = vmovl_u16(vget_high_u16(u16_val));
  return {vreinterpretq_f32_u32(vshlq_u32(int_low, shift)), vreinterpretq_f32_u32(vshlq_u32(int_high, shift))};
}

inline float32x4_t load_as_float32x4(const BFloat16* ptr) {
  int32x4_t shift = vdupq_n_s32(16);
  uint32x4_t as_int = vmovl_u16(vld1_u16(reinterpret_cast<const uint16_t *>(ptr)));
  return vreinterpretq_f32_u32(vshlq_u32(as_int, shift));
}

inline float32x4_t load_as_float32x4(const float* ptr) {
  return vld1q_f32(ptr);
}

inline float32x4x2_t load_as_float32x4x2(const float* ptr) {
  return {vld1q_f32(ptr), vld1q_f32(ptr + 4)};
}

template <int BLOCK_M, int BLOCK_N, typename T>
inline void tinygemm_kernel_(
    const T* RESTRICT A,
    const int8_t* RESTRICT B,
    const T* RESTRICT scales,
    T* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {

  for (const auto m : c10::irange(BLOCK_M)) {
    float32x4_t c_val[BLOCK_N];
    c10::ForcedUnroll<BLOCK_N>{}([&](auto i) {
        c_val[i] = vdupq_n_f32(0.0);
    });
    for (int k = 0; k < K; k += 8) {
      auto a_val = load_as_float32x4x2(A + m * lda + k);
      c10::ForcedUnroll<BLOCK_N>{}([&](auto i) {
        int16x8_t b_val = vmovl_s8(vld1_s8(B + i * ldb + k));
        auto b_val_low = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_val)));
        auto b_val_high = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_val)));
        c_val[i] = vfmaq_f32(c_val[i], a_val.val[1], b_val_high);
        c_val[i] = vfmaq_f32(c_val[i], a_val.val[0], b_val_low);
      });
    }

#if __OPTIMIZE__
    float32x4_t scale_val = load_as_float32x4(scales);
    c10::ForcedUnroll<BLOCK_N>{}([&](auto i) {
      C[m * ldc + i] = reduce(c_val[i]) * vgetq_lane_f32(scale_val, i);
    });
#else
    // Workaround GCCs inability to infer lane index at compile time
    // See https://github.com/pytorch/pytorch/issues/126283
    c10::ForcedUnroll<BLOCK_N>{}([&](auto i) {
      C[m * ldc + i] = reduce(c_val[i]) * float(scales[i]);
    });
#endif
  }
}

template <int BLOCK_M, int BLOCK_N>
inline void tinygemm_kernel(
    const Half* RESTRICT A,
    const int8_t* RESTRICT B,
    const Half* RESTRICT scales,
    Half* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {
  tinygemm_kernel_<BLOCK_M, BLOCK_N>(A, B, scales, C, lda, ldb, ldc, K);
}

template <int BLOCK_M, int BLOCK_N>
inline void tinygemm_kernel(
    const BFloat16* RESTRICT A,
    const int8_t* RESTRICT B,
    const BFloat16* RESTRICT scales,
    BFloat16* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {
  tinygemm_kernel_<BLOCK_M, BLOCK_N>(A, B, scales, C, lda, ldb, ldc, K);
}

template <int BLOCK_M, int BLOCK_N>
inline void tinygemm_kernel(
    const float* RESTRICT A,
    const int8_t* RESTRICT B,
    const float* RESTRICT scales,
    float* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {
  tinygemm_kernel_<BLOCK_M, BLOCK_N>(A, B, scales, C, lda, ldb, ldc, K);
}
#else

// non-vectorized version
template <int BLOCK_M, int BLOCK_N, typename T>
inline void tinygemm_kernel(
    const T* RESTRICT A,
    const int8_t* RESTRICT B,
    const T* RESTRICT scales,
    T* RESTRICT C,
    int lda,
    int ldb,
    int ldc,
    int K) {

  for (const auto m : c10::irange(BLOCK_M)) {
    for (const auto n : c10::irange(BLOCK_N)) {
      float c_val = 0;
      float scale_val = static_cast<float>(scales[n]);
      for (const auto k : c10::irange(K)) {
        float a_val = static_cast<float>(A[m * lda + k]);
        float b_val = static_cast<float>(B[n * ldb + k]);
        c_val += a_val * (b_val * scale_val);
      }
      C[m * ldc + n] = c_val;
    }
  }
}
#endif // !defined(C10_MOBILE) && defined(__aarch64__)

#define LAUNCH_TINYGEMM_KERNEL(MB_SIZE, NB_SIZE)                 \
  tinygemm_kernel<MB_SIZE, NB_SIZE>(                             \
      A_ptr, B_ptr, S_ptr, C_ptr,                                \
      lda, K, N, K);

#define LAUNCH_TINYGEMM_NB_SIZE(MB_SIZE)                         \
  switch (nb_size) {                                             \
    case 1:                                                      \
      LAUNCH_TINYGEMM_KERNEL(MB_SIZE, 1);                        \
      break;                                                     \
    case 2:                                                      \
      LAUNCH_TINYGEMM_KERNEL(MB_SIZE, 2);                        \
      break;                                                     \
    case 3:                                                      \
      LAUNCH_TINYGEMM_KERNEL(MB_SIZE, 3);                        \
      break;                                                     \
    case 4:                                                      \
      LAUNCH_TINYGEMM_KERNEL(MB_SIZE, 4);                        \
      break;                                                     \
    default:                                                     \
      TORCH_CHECK(false, "Unsupported n block size: ", nb_size); \
      break;                                                     \
  }

template<typename T>
void int8pack_mm_kernel_(
    const Tensor& C,
    const Tensor& A,
    const Tensor& B,
    const Tensor& scales) {

  const auto* A_data = A.const_data_ptr<T>();
  const auto* B_data = B.const_data_ptr<int8_t>();
  auto* C_data = C.data_ptr<T>();
  const auto* S_data = scales.const_data_ptr<T>();

  int64_t M = A.size(0);
  int64_t N = B.size(0);
  int64_t K = A.size(1);
  int64_t lda = A.stride(0);
  constexpr int64_t BLOCK_M = 4;
  constexpr int64_t BLOCK_N = 4;

  const int64_t MB = (M + BLOCK_M - 1) / BLOCK_M;
  const int64_t NB = (N + BLOCK_N - 1) / BLOCK_N;

  at::parallel_for(0, MB * NB, 0, [&](int64_t begin, int64_t end) {
    int64_t mb{0}, nb{0};
    data_index_init(begin, mb, MB, nb, NB);

    for (const auto i : c10::irange(begin, end)) {
      (void)i;

      int64_t mb_start = mb * BLOCK_M;
      int64_t mb_size = std::min(BLOCK_M, M - mb_start);
      int64_t nb_start = nb * BLOCK_N;
      int64_t nb_size = std::min(BLOCK_N, N - nb_start);

      const auto* A_ptr = A_data + mb_start * lda;
      const auto* B_ptr = B_data + nb_start * K;
      const auto* S_ptr = S_data + nb_start;
      auto* C_ptr = C_data + mb_start * N + nb_start;

      switch (mb_size) {
        case 1:
          LAUNCH_TINYGEMM_NB_SIZE(1);
          break;
        case 2:
          LAUNCH_TINYGEMM_NB_SIZE(2);
          break;
        case 3:
          LAUNCH_TINYGEMM_NB_SIZE(3);
          break;
        case 4:
          LAUNCH_TINYGEMM_NB_SIZE(4);
          break;
        default:
          TORCH_CHECK(false, "Unsupported m block size: ", mb_size);
      }

      // move to the next index
      data_index_step(mb, MB, nb, NB);
    }
  });
}

void int8pack_mm_kernel(
    const Tensor& C,
    const Tensor& A,
    const Tensor& B,
    const Tensor& scales) {
  if (C.dtype() == kHalf) {
    int8pack_mm_kernel_<Half>(C, A, B, scales);
  } else if (C.dtype() == kBFloat16) {
    int8pack_mm_kernel_<BFloat16>(C, A, B, scales);
  } else {
    int8pack_mm_kernel_<float>(C, A, B, scales);
  }
}

#if defined(CPU_CAPABILITY_AVX2)
C10_ALWAYS_INLINE __m256i widen_int8(const int8_t* ptr) {
  return _mm256_cvtepi8_epi16(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
}

C10_ALWAYS_INLINE uint32_t reduce_int_mm_accum(__m256i accum) {
  __m128i sum = _mm_add_epi32(
      _mm256_castsi256_si128(accum), _mm256_extracti128_si256(accum, 1));
  sum = _mm_hadd_epi32(sum, sum);
  sum = _mm_hadd_epi32(sum, sum);
  return static_cast<uint32_t>(_mm_cvtsi128_si32(sum));
}

C10_ALWAYS_INLINE int32_t int_mm_dot_avx2(
    const int8_t* a,
    const int8_t* b,
    int64_t k) {
  __m256i accum = _mm256_setzero_si256();
  int64_t j = 0;
  for (; j + 16 <= k; j += 16) {
    accum = _mm256_add_epi32(
        accum, _mm256_madd_epi16(widen_int8(a + j), widen_int8(b + j)));
  }
  // Use the same modulo-2^32 arithmetic for the vector and scalar sums.
  uint32_t value = reduce_int_mm_accum(accum);
  for (; j < k; ++j) {
    value += static_cast<int32_t>(a[j]) * static_cast<int32_t>(b[j]);
  }
  return c10::bit_cast<int32_t>(value);
}

C10_ALWAYS_INLINE void int_mm_four_rows_avx2(
    const int8_t* x0,
    const int8_t* y,
    int32_t* out,
    int64_t k,
    int64_t lda,
    int64_t ldc) {
  const auto* x1 = x0 + lda;
  const auto* x2 = x1 + lda;
  const auto* x3 = x2 + lda;
  __m256i a0 = _mm256_setzero_si256();
  __m256i a1 = a0, a2 = a0, a3 = a0;
  int64_t j = 0;
  for (; j + 16 <= k; j += 16) {
    const auto w = widen_int8(y + j);
    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(widen_int8(x0 + j), w));
    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(widen_int8(x1 + j), w));
    a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(widen_int8(x2 + j), w));
    a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(widen_int8(x3 + j), w));
  }
  uint32_t v0 = reduce_int_mm_accum(a0), v1 = reduce_int_mm_accum(a1);
  uint32_t v2 = reduce_int_mm_accum(a2), v3 = reduce_int_mm_accum(a3);
  for (; j < k; ++j) {
    const int32_t w = y[j];
    v0 += static_cast<int32_t>(x0[j]) * w;
    v1 += static_cast<int32_t>(x1[j]) * w;
    v2 += static_cast<int32_t>(x2[j]) * w;
    v3 += static_cast<int32_t>(x3[j]) * w;
  }
  out[0] = c10::bit_cast<int32_t>(v0);
  out[ldc] = c10::bit_cast<int32_t>(v1);
  out[2 * ldc] = c10::bit_cast<int32_t>(v2);
  out[3 * ldc] = c10::bit_cast<int32_t>(v3);
}
#endif

bool int_mm_fallback_kernel(const Tensor& a, const Tensor& b, Tensor& out) {
#if defined(CPU_CAPABILITY_AVX2)
  const auto* a_data = a.const_data_ptr<int8_t>();
  const auto* b_data = b.const_data_ptr<int8_t>();
  auto* c_data = out.data_ptr<int32_t>();
  const int64_t m = a.size(0);
  const int64_t k = a.size(1);
  const int64_t n = b.size(1);
  const int64_t lda = a.stride(0);
  const int64_t ldb = b.stride(1);
  const int64_t full_groups = m / 4;
  const int64_t groups = full_groups + m % 4;

  if (m >= 32 && n >= 64 && k >= 256) {
    // Reuse a panel of B across up to eight row groups.
    constexpr int64_t group_tile = 8;
    constexpr int64_t weight_panel_bytes = 128 * 1024;
    const int64_t col_tile = std::clamp<int64_t>(weight_panel_bytes / k, 1, 32);
    const int64_t row_tiles = 1 + (groups - 1) / group_tile;
    const int64_t col_tiles = 1 + (n - 1) / col_tile;
    const int64_t tiles = row_tiles * col_tiles;
    // Partial row or column tiles can carry much less work than full tiles.
    const int64_t full_tiles = (m / (4 * group_tile)) * (n / col_tile);
    const bool partial_row_tile = m % (4 * group_tile) != 0;
    const bool partial_col_tile = n % col_tile != 0;
    // With tails on both axes, use the finer-grained schedule so a contiguous
    // worker range is not left with mostly narrow column tiles.
    if (!(partial_row_tile && partial_col_tile) &&
        full_tiles / at::get_num_threads() >= 2) {
      // Cycle through row tiles within each column panel when one row tile is
      // partial, so contiguous worker ranges mix full tiles and tail tiles.
      const int64_t minor_tiles = partial_row_tile ? row_tiles : col_tiles;
      at::parallel_for(
          0, tiles, 1,
          [&](int64_t begin, int64_t end) {
            for (int64_t tile = begin; tile < end; ++tile) {
              const int64_t major = tile / minor_tiles;
              const int64_t minor = tile % minor_tiles;
              const int64_t first_group =
                  (partial_row_tile ? minor : major) * group_tile;
              const int64_t first_col =
                  (partial_row_tile ? major : minor) * col_tile;
              const int64_t last_group = std::min(first_group + group_tile, groups);
              const int64_t last_col = std::min(first_col + col_tile, n);
              for (int64_t group = first_group; group < last_group; ++group) {
                if (group < full_groups) {
                  const int64_t row = 4 * group;
                  for (int64_t col = first_col; col < last_col; ++col) {
                    int_mm_four_rows_avx2(
                        a_data + row * lda, b_data + col * ldb,
                        c_data + row * n + col, k, lda, n);
                  }
                } else {
                  const int64_t row = 3 * full_groups + group;
                  for (int64_t col = first_col; col < last_col; ++col) {
                    c_data[row * n + col] = int_mm_dot_avx2(
                        a_data + row * lda, b_data + col * ldb, k);
                  }
                }
              }
            }
          });
      return true;
    }
  }

  at::parallel_for(0, groups * n, 1, [&](int64_t begin, int64_t end) {
    int64_t group = begin / n;
    int64_t first_col = begin % n;
    // A worker may start or end partway through a row group.
    while (begin < end) {
      const int64_t span = std::min(n - first_col, end - begin);
      const int64_t last_col = first_col + span;
      if (group < full_groups) {
        const int64_t row = 4 * group;
        const auto* a_row = a_data + row * lda;
        auto* c_row = c_data + row * n;
        for (int64_t col = first_col; col < last_col; ++col) {
          int_mm_four_rows_avx2(
              a_row, b_data + col * ldb, c_row + col, k, lda, n);
        }
      } else {
        const int64_t row = 3 * full_groups + group;
        const auto* a_row = a_data + row * lda;
        auto* c_row = c_data + row * n;
        for (int64_t col = first_col; col < last_col; ++col) {
          c_row[col] = int_mm_dot_avx2(a_row, b_data + col * ldb, k);
        }
      }
      begin += span;
      first_col = 0;
      ++group;
    }
  });
  return true;
#else
  (void)a;
  (void)b;
  (void)out;
  return false;
#endif
}

} // anonymous namespace

ALSO_REGISTER_AVX512_DISPATCH(int8pack_mm_stub, &int8pack_mm_kernel)
REGISTER_DISPATCH(int_mm_fallback_stub, &int_mm_fallback_kernel)

} // at::native
