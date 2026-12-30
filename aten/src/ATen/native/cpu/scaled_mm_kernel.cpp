#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/cpu/scaled_mm_kernel.h>

#include <ATen/Parallel.h>
#include <ATen/core/Tensor.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/util/Unroll.h>
#include <c10/util/env.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <type_traits>

#if (defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2)) && \
    !defined(_MSC_VER) && (defined(__x86_64__) || defined(_M_X64))
#define TORCH_NVFP4_X86_SIMD 1
#include <immintrin.h>
#if defined(CPU_CAPABILITY_AVX512)
#include <cpuinfo.h>
#endif
#endif

namespace at::native {
inline namespace CPU_CAPABILITY {
namespace {

constexpr int64_t kNvfp4PackedBlockBytes = 8;
#if defined(TORCH_NVFP4_X86_SIMD)
#if defined(CPU_CAPABILITY_AVX512)
constexpr int64_t kVecBlockGroup = 8;
#else
constexpr int64_t kVecBlockGroup = 4;
#endif
#else
constexpr int64_t kVecBlockGroup = 1;
#endif
alignas(64) constexpr int8_t kE2M1Int2[16] =
    {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

struct Fp8E4M3Lut {
  alignas(64) uint8_t lo[2][64], hi[2][64];
  alignas(64) uint32_t c80[16];
  alignas(64) uint16_t bf16[256];
};

constexpr Fp8E4M3Lut make_fp8_e4m3_lut() {
  Fp8E4M3Lut lut{};
  constexpr uint16_t kSub[8] = {
      0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u};
  for (int i = 0; i < 16; ++i) {
    lut.c80[i] = 0x80808080u;
  }
  for (int a = 0; a < 128; ++a) {
    uint16_t bf = (a < 8)
        ? kSub[a]
        : ((a == 0x7F) ? 0x7FC0u : static_cast<uint16_t>((a << 4) + 0x3C00u));
    lut.lo[a >> 6][a & 63] = static_cast<uint8_t>(bf & 0xFFu);
    lut.hi[a >> 6][a & 63] = static_cast<uint8_t>(bf >> 8);
    lut.bf16[a] = bf;
    lut.bf16[a | 0x80] = static_cast<uint16_t>(bf | 0x8000u);
  }
  return lut;
}
alignas(64) constexpr Fp8E4M3Lut kFp8E4M3Lut = make_fp8_e4m3_lut();

inline float e4m3fn_to_f32_scalar(uint8_t b) {
  uint32_t bits32 = static_cast<uint32_t>(kFp8E4M3Lut.bf16[b]) << 16;
  float v = 0.0f;
  std::memcpy(&v, &bits32, sizeof(v));
  return v;
}

// Unified scale-row cursor: group_stride is 4 (NO_SWIZZLE) or 512
// (SWIZZLE_32_4_4).
struct ScaleRow {
  const uint8_t* base;
  int64_t group_stride;
  static inline ScaleRow make(
      const uint8_t* s,
      int64_t r,
      int64_t nb,
      int64_t ncb,
      bool swz) {
    if (!swz) {
      return {s + r * nb, 4};
    }
    int64_t off = ((r >> 7) * ncb * 32 + (r & 31)) * 16 + ((r >> 5) & 3) * 4;
    return {s + off, 512};
  }
  // Loads 8 consecutive block scales starting at b (requires b % 8 == 0).
  inline uint64_t load8(int64_t b) const {
    const int64_t cb = b >> 2;
    uint32_t lo = 0, hi = 0;
    std::memcpy(&lo, base + cb * group_stride, 4);
    std::memcpy(&hi, base + (cb + 1) * group_stride, 4);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
  }
  // Loads 4 consecutive block scales starting at b (requires b % 4 == 0).
  inline uint32_t load4(int64_t b) const {
    uint32_t lo = 0;
    std::memcpy(&lo, base + (b >> 2) * group_stride, 4);
    return lo;
  }
  inline uint8_t load1(int64_t b) const {
    return base[(b >> 2) * group_stride + (b & 3)];
  }
};

struct Nvfp4Params {
  const uint8_t *a, *as, *b, *bs;
  int64_t a_stride, b_stride, M, N, K_packed, nb, nb_main, n_col_blocks;
  bool swizzle_a, swizzle_b, has_global_scale;
  float global_scale;
  const float* bias;
  inline ScaleRow scale_a(int64_t m) const {
    return ScaleRow::make(as, m, nb, n_col_blocks, swizzle_a);
  }
  inline ScaleRow scale_b(int64_t n) const {
    return ScaleRow::make(bs, n, nb, n_col_blocks, swizzle_b);
  }
};

template <typename OutT>
struct OutView {
  OutT* ptr;
  int64_t rs, cs;
  inline void store(int64_t m, int64_t n, float v, const Nvfp4Params& p) const {
    if (p.has_global_scale) {
      v *= p.global_scale;
    }
    if (p.bias != nullptr) {
      v += p.bias[n];
    }
    ptr[m * rs + n * cs] = static_cast<OutT>(v);
  }
};

inline float dot_blocks_scalar(
    const Nvfp4Params& p,
    int64_t m,
    int64_t n,
    int64_t b0,
    int64_t b1) {
  const uint8_t *ap = p.a + m * p.a_stride, *bp = p.b + n * p.b_stride;
  const auto arow = p.scale_a(m), brow = p.scale_b(n);
  const int64_t full_end = std::min(b1, p.K_packed / kNvfp4PackedBlockBytes);
  float acc = 0.0f;
  int64_t b = b0;
  for (; b < full_end; ++b) {
    const float sc = 0.25f * e4m3fn_to_f32_scalar(arow.load1(b)) *
        e4m3fn_to_f32_scalar(brow.load1(b));
    const uint8_t *ab = ap + 8 * b, *bb = bp + 8 * b;
    int32_t dot4 = 0;
    for (int j = 0; j < 8; ++j) {
      dot4 += static_cast<int32_t>(kE2M1Int2[ab[j] & 0x0Fu]) *
              static_cast<int32_t>(kE2M1Int2[bb[j] & 0x0Fu]) +
          static_cast<int32_t>(kE2M1Int2[ab[j] >> 4]) *
              static_cast<int32_t>(kE2M1Int2[bb[j] >> 4]);
    }
    acc += static_cast<float>(dot4) * sc;
  }
  for (; b < b1; ++b) {
    const float sc = 0.25f * e4m3fn_to_f32_scalar(arow.load1(b)) *
        e4m3fn_to_f32_scalar(brow.load1(b));
    const int64_t j1 = std::min((b + 1) * 8, p.K_packed);
    int32_t dot4 = 0;
    for (int64_t j = b * 8; j < j1; ++j) {
      dot4 += static_cast<int32_t>(kE2M1Int2[ap[j] & 0x0Fu]) *
              static_cast<int32_t>(kE2M1Int2[bp[j] & 0x0Fu]) +
          static_cast<int32_t>(kE2M1Int2[ap[j] >> 4]) *
              static_cast<int32_t>(kE2M1Int2[bp[j] >> 4]);
    }
    acc += static_cast<float>(dot4) * sc;
  }
  return acc;
}

template <typename OutT>
void nvfp4_scaled_mm_scalar_impl(const Nvfp4Params& p, OutView<OutT> out) {
  at::parallel_for(0, p.M * p.N, 64, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t m = idx / p.N, n = idx % p.N;
      out.store(m, n, dot_blocks_scalar(p, m, n, 0, p.nb), p);
    }
  });
}

#if defined(TORCH_NVFP4_X86_SIMD)

alignas(64) constexpr uint8_t kE2M1Bias12[16] =
    {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

constexpr size_t kMaxTlsWorkspaceBytes = 2u * 1024u * 1024u;

struct Aligned64Deleter {
  void operator()(void* ptr) const {
    ::operator delete(ptr, std::align_val_t{64});
  }
};

struct ThreadLocalAlignedBuf {
  void* ptr = nullptr;
  size_t cap = 0;

  ThreadLocalAlignedBuf() = default;
  ~ThreadLocalAlignedBuf() {
    ::operator delete(ptr, std::align_val_t{64});
  }
  ThreadLocalAlignedBuf(const ThreadLocalAlignedBuf&) = delete;
  ThreadLocalAlignedBuf& operator=(const ThreadLocalAlignedBuf&) = delete;

  uint8_t* acquire(size_t bytes) {
    if (bytes > cap) {
      void* fresh = ::operator new(bytes, std::align_val_t{64});
      ::operator delete(ptr, std::align_val_t{64});
      ptr = fresh;
      cap = bytes;
    }
    return static_cast<uint8_t*>(ptr);
  }
};

struct AlignedByteWorkspace {
  std::unique_ptr<uint8_t, Aligned64Deleter> heap_buf;
  uint8_t* data = nullptr;

  explicit AlignedByteWorkspace(size_t bytes) {
    const size_t aligned_bytes = (bytes + 63u) & ~size_t(63u);
    if (aligned_bytes <= kMaxTlsWorkspaceBytes) {
      thread_local ThreadLocalAlignedBuf tls;
      data = tls.acquire(aligned_bytes);
      return;
    }
    heap_buf.reset(static_cast<uint8_t*>(
        ::operator new(aligned_bytes, std::align_val_t{64})));
    data = heap_buf.get();
  }

  AlignedByteWorkspace(const AlignedByteWorkspace&) = delete;
  AlignedByteWorkspace& operator=(const AlignedByteWorkspace&) = delete;
};

struct ActWorkspace {
  int8_t* q_buf;
  int32_t* nb_buf;
  float* da_buf;
  int64_t q_stride, s_stride, m_blk;
};

constexpr int64_t kMaxMChunk = 64;
constexpr int64_t kParallelMChunk = 8;

inline bool should_use_m_parallel(
    int64_t M,
    int64_t K_packed,
    int64_t num_n_tiles,
    int64_t n_threads) {
  const int64_t num_m_chunks = (M + kParallelMChunk - 1) / kParallelMChunk;
  return !at::in_parallel_region() && n_threads > 1 &&
      num_n_tiles * 2 <= n_threads && num_m_chunks > num_n_tiles &&
      (M >= 8192 || K_packed >= 8192 || M * K_packed >= 8192);
}

template <typename OutT, typename UnpackFn, typename TileFn>
void nvfp4_scaled_mm_simd_driver(
    const Nvfp4Params& p,
    OutView<OutT> out,
    UnpackFn&& unpack,
    TileFn&& tile) {
  constexpr int64_t n_tile = 8;
  const int64_t q_stride = p.nb_main * 16, s_stride = p.nb_main * 2;
  const int64_t n_threads = at::get_num_threads();
  const int64_t num_tiles = (p.N + n_tile - 1) / n_tile;
  auto ws_bytes = [&](int64_t m_cap) {
    const size_t q_bytes = static_cast<size_t>(m_cap * q_stride);
    const size_t s_bytes = static_cast<size_t>(m_cap * s_stride) * 4;
    return q_bytes + s_bytes * 2;
  };
  auto make_ws = [&](uint8_t* raw, int64_t m_cap) {
    const size_t q_bytes = static_cast<size_t>(m_cap * q_stride);
    const size_t s_bytes = static_cast<size_t>(m_cap * s_stride) * 4;
    return ActWorkspace{
        reinterpret_cast<int8_t*>(raw),
        reinterpret_cast<int32_t*>(raw + q_bytes),
        reinterpret_cast<float*>(raw + q_bytes + s_bytes),
        q_stride,
        s_stride,
        0};
  };

  if (should_use_m_parallel(p.M, p.K_packed, num_tiles, n_threads)) {
    const int64_t num_m_chunks = (p.M + kParallelMChunk - 1) / kParallelMChunk;
    const int64_t max_workers = std::min(n_threads, num_m_chunks);
    const int64_t chunks_per_thread =
        (num_m_chunks + max_workers - 1) / max_workers;
    constexpr size_t kWorkerL2BudgetBytes = 512u * 1024u;
    const size_t chunk_bytes = ws_bytes(kParallelMChunk);
    const int64_t l2_max_chunks = std::max<int64_t>(
        1, static_cast<int64_t>(kWorkerL2BudgetBytes / chunk_bytes));
    const int64_t worker_m_cap = std::min(
        kMaxMChunk,
        std::min(chunks_per_thread, l2_max_chunks) * kParallelMChunk);
    const size_t per_thread_bytes = ws_bytes(worker_m_cap);
    // Caller-owned scratch sliced per active worker (no per-worker TLS
    // retention).
    AlignedByteWorkspace buf(
        static_cast<size_t>(max_workers) * per_thread_bytes);
    at::parallel_for(0, num_m_chunks, 1, [&](int64_t cb, int64_t ce) {
      const int64_t tid = at::get_thread_num();
      TORCH_INTERNAL_ASSERT(tid >= 0 && tid < max_workers);
      ActWorkspace ws =
          make_ws(buf.data + tid * per_thread_bytes, worker_m_cap);
      const int64_t m_start = cb * kParallelMChunk;
      const int64_t m_end = std::min(p.M, ce * kParallelMChunk);
      for (int64_t m_blk = m_start; m_blk < m_end; m_blk += worker_m_cap) {
        ws.m_blk = m_blk;
        const int64_t m_len = std::min(worker_m_cap, m_end - m_blk);
        unpack(p, ws, 0, m_len);
        tile(p, ws, out, m_len, 0, p.N);
      }
    });
    return;
  }

  const int64_t m_cap = std::min(p.M, kMaxMChunk);
  AlignedByteWorkspace buf(ws_bytes(m_cap));
  ActWorkspace ws = make_ws(buf.data, m_cap);
  for (int64_t m_blk = 0; m_blk < p.M; m_blk += kMaxMChunk) {
    ws.m_blk = m_blk;
    const int64_t m_len = std::min(kMaxMChunk, p.M - m_blk);
    if (m_len == 1 || m_len * p.K_packed <= 32768) {
      unpack(p, ws, 0, m_len);
    } else {
      at::parallel_for(
          0, m_len, 1, [&](int64_t mb, int64_t me) { unpack(p, ws, mb, me); });
    }
    at::parallel_for(0, num_tiles, 1, [&](int64_t tb, int64_t te) {
      tile(p, ws, out, m_len, tb * n_tile, std::min(p.N, te * n_tile));
    });
  }
}

#if defined(CPU_CAPABILITY_AVX512)

alignas(64) constexpr int16_t kPermScale8Row[32] = {
    0, 4, 8,  12, 16, 20, 24, 28, 1, 5, 9,  13, 17, 21, 25, 29,
    2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31};
alignas(64) constexpr int32_t
    kIdxScaleDup16[16] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};

bool cpu_has_avx512_base() {
  static const bool supported = cpuinfo_initialize() &&
      cpuinfo_has_x86_avx512f() && cpuinfo_has_x86_avx512bw() &&
      cpuinfo_has_x86_avx512vl() && cpuinfo_has_x86_avx512dq();
  return supported;
}

bool cpu_has_avx512_vnni_vbmi() {
#if defined(__GNUC__) || defined(__clang__)
  static const bool supported = cpu_has_avx512_base() &&
      cpuinfo_has_x86_avx512vnni() && cpuinfo_has_x86_avx512vbmi();
  return supported;
#else
  return false;
#endif
}

inline __m512i ld512(const void* p) {
  return _mm512_load_si512(static_cast<const __m512i*>(p));
}
inline __m512i ld512u(const void* p) {
  return _mm512_loadu_si512(static_cast<const __m512i*>(p));
}
inline void st512(void* p, __m512i v) {
  _mm512_store_si512(static_cast<__m512i*>(p), v);
}
inline __m512i bcast128(const void* p) {
  return _mm512_broadcast_i32x4(_mm_load_si128(static_cast<const __m128i*>(p)));
}
inline void unpack128_nvfp4_eo(
    const uint8_t* src,
    __m512i lut,
    __m512i m0f,
    __m512i& ev,
    __m512i& od) {
  __m512i raw = ld512u(src);
  ev = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw, m0f));
  od = _mm512_shuffle_epi8(
      lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f));
}

// Skylake-X baseline AVX-512F + BW + VL + DQ path (zero VNNI/VBMI).
inline __m512i dpbusd_epi32_base(__m512i acc, __m512i a_u8, __m512i b_s8) {
  // a_u8 in [0, 24], b_s8 in [-12, 12] -> pairwise sums never saturate int16.
  __m512i prod16 = _mm512_maddubs_epi16(a_u8, b_s8);
  return _mm512_add_epi32(acc, _mm512_madd_epi16(prod16, _mm512_set1_epi16(1)));
}

inline __m256 decode_e4m3_1row_f8_base(uint64_t u0) {
  alignas(16) uint16_t bf[8];
  for (int i = 0; i < 8; ++i) {
    bf[i] = kFp8E4M3Lut.bf16[(u0 >> (i * 8)) & 0xFFu];
  }
  __m128i bf8 = _mm_load_si128(reinterpret_cast<const __m128i*>(bf));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
}

__attribute__((noinline)) void unpack_act_range_base(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t mb,
    int64_t me) {
  const __m512i lut = bcast128(kE2M1Int2), m0f = _mm512_set1_epi8(0x0F);
  const __m512i c12 = _mm512_set1_epi8(12), zero = _mm512_setzero_si512();
  const __m512i dup16 = ld512(kIdxScaleDup16);
  const __m256 vq = _mm256_set1_ps(0.25f);
  for (int64_t m = mb; m < me; ++m) {
    const uint8_t* a_row = p.a + (ws.m_blk + m) * p.a_stride;
    const int64_t qo = m * ws.q_stride, so = m * ws.s_stride;
    const auto sr = p.scale_a(ws.m_blk + m);
    for (int64_t b = 0; b < p.nb_main; b += 8) {
      __m512i ev, od;
      unpack128_nvfp4_eo(a_row + 8 * b, lut, m0f, ev, od);
      st512(ws.q_buf + qo + 16 * b, ev);
      st512(ws.q_buf + qo + 16 * b + 64, od);
      __m512i pos =
          dpbusd_epi32_base(dpbusd_epi32_base(zero, c12, ev), c12, od);
      st512(ws.nb_buf + so + 2 * b, _mm512_sub_epi32(zero, pos));
      __m512 sa8 = _mm512_castps256_ps512(
          _mm256_mul_ps(decode_e4m3_1row_f8_base(sr.load8(b)), vq));
      _mm512_store_ps(
          ws.da_buf + so + 2 * b, _mm512_permutexvar_ps(dup16, sa8));
    }
  }
}

template <int MT>
__attribute__((noinline)) void ker_1row_mt_base(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t m0,
    int64_t n,
    float out[MT]) {
  const uint8_t* bp = p.b + n * p.b_stride;
  const auto sr = p.scale_b(n);
  const int64_t nb_main = p.nb_main, q_st = ws.q_stride, s_st = ws.s_stride;
  const int8_t* q_base = ws.q_buf + m0 * q_st;
  const int32_t* nb_base = ws.nb_buf + m0 * s_st;
  const float* da_base = ws.da_buf + m0 * s_st;
  const __m512i lut = bcast128(kE2M1Bias12), m0f = _mm512_set1_epi8(0x0F);
  const __m512i dup16 = ld512(kIdxScaleDup16);
  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}([&](auto t) { acc[t] = _mm512_setzero_ps(); });
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ce, co;
    unpack128_nvfp4_eo(bp + 8 * b, lut, m0f, ce, co);
    __m512 ws8 = _mm512_castps256_ps512(decode_e4m3_1row_f8_base(sr.load8(b)));
    __m512 ws16 = _mm512_permutexvar_ps(dup16, ws8);
    c10::ForcedUnroll<MT>{}([&](auto t) {
      const int64_t so = t * s_st + 2 * b;
      const int8_t* qa = q_base + t * q_st + 16 * b;
      __m512i r = dpbusd_epi32_base(
          dpbusd_epi32_base(ld512(nb_base + so), ce, ld512(qa)),
          co,
          ld512(qa + 64));
      __m512 sc = _mm512_mul_ps(ws16, _mm512_load_ps(da_base + so));
      acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), sc, acc[t]);
    });
  }
  c10::ForcedUnroll<MT>{}(
      [&](auto t) { out[t] = _mm512_reduce_add_ps(acc[t]); });
  if (nb_main < p.nb) {
    for (int t = 0; t < MT; ++t) {
      out[t] += dot_blocks_scalar(p, ws.m_blk + m0 + t, n, nb_main, p.nb);
    }
  }
}

// Ice Lake / Zen 4+ AVX-512 VNNI + VBMI fast path (target-attributed region).
#if defined(__clang__)
#pragma clang attribute push(                                                 \
    __attribute__((                                                           \
        target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi")
#endif

struct Fp8VbmiRegs {
  __m512i lo0, lo1, hi0, hi1, c80;
  static inline Fp8VbmiRegs load() {
    const auto& l = kFp8E4M3Lut;
    return {
        ld512(l.lo[0]),
        ld512(l.lo[1]),
        ld512(l.hi[0]),
        ld512(l.hi[1]),
        ld512(l.c80)};
  }
};

inline __m256 decode_e4m3_1row_f8_vnni_vbmi(uint64_t u0, const Fp8VbmiRegs& v) {
  __m512i s =
      _mm512_zextsi128_si512(_mm_cvtsi64_si128(static_cast<int64_t>(u0)));
  __m512i lo = _mm512_permutex2var_epi8(v.lo0, s, v.lo1);
  __m512i hi = _mm512_ternarylogic_epi32(
      _mm512_permutex2var_epi8(v.hi0, s, v.hi1), s, v.c80, 0xF8);
  __m128i bf8 =
      _mm_unpacklo_epi8(_mm512_castsi512_si128(lo), _mm512_castsi512_si128(hi));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf8), 16));
}

__attribute__((noinline)) void unpack_act_range_vnni_vbmi(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t mb,
    int64_t me) {
  const __m512i lut = bcast128(kE2M1Int2), m0f = _mm512_set1_epi8(0x0F);
  const __m512i c12 = _mm512_set1_epi8(12), zero = _mm512_setzero_si512();
  const __m512i dup16 = ld512(kIdxScaleDup16);
  const __m256 vq = _mm256_set1_ps(0.25f);
  const Fp8VbmiRegs vbmi = Fp8VbmiRegs::load();
  for (int64_t m = mb; m < me; ++m) {
    const uint8_t* a_row = p.a + (ws.m_blk + m) * p.a_stride;
    const int64_t qo = m * ws.q_stride, so = m * ws.s_stride;
    const auto sr = p.scale_a(ws.m_blk + m);
    for (int64_t b = 0; b < p.nb_main; b += 8) {
      __m512i ev, od;
      unpack128_nvfp4_eo(a_row + 8 * b, lut, m0f, ev, od);
      st512(ws.q_buf + qo + 16 * b, ev);
      st512(ws.q_buf + qo + 16 * b + 64, od);
      __m512i pos =
          _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, c12, ev), c12, od);
      st512(ws.nb_buf + so + 2 * b, _mm512_sub_epi32(zero, pos));
      __m512 sa8 = _mm512_castps256_ps512(
          _mm256_mul_ps(decode_e4m3_1row_f8_vnni_vbmi(sr.load8(b), vbmi), vq));
      _mm512_store_ps(
          ws.da_buf + so + 2 * b, _mm512_permutexvar_ps(dup16, sa8));
    }
  }
}

__attribute__((noinline)) void ker_8row_mt1_vnni_vbmi(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t n0,
    float out8[8]) {
  const __m512i lut = bcast128(kE2M1Bias12), m0f = _mm512_set1_epi8(0x0F);
  const __m512i perm_s64 = ld512(kPermScale8Row),
                zero_i = _mm512_setzero_si512();
  const Fp8VbmiRegs vbmi = Fp8VbmiRegs::load();
  const int64_t b_st = p.b_stride, nb_main = p.nb_main, k_pk = p.K_packed;
  const int8_t* q_buf = ws.q_buf;
  const int32_t* nb_buf = ws.nb_buf;
  const float* da_buf = ws.da_buf;
  const uint8_t *bp0 = p.b + n0 * b_st, *bp1 = bp0 + b_st, *bp2 = bp1 + b_st,
                *bp3 = bp2 + b_st, *bp4 = bp3 + b_st, *bp5 = bp4 + b_st,
                *bp6 = bp5 + b_st, *bp7 = bp6 + b_st;
  const ScaleRow sr0 = p.scale_b(n0 + 0), sr1 = p.scale_b(n0 + 1),
                 sr2 = p.scale_b(n0 + 2), sr3 = p.scale_b(n0 + 3),
                 sr4 = p.scale_b(n0 + 4), sr5 = p.scale_b(n0 + 5),
                 sr6 = p.scale_b(n0 + 6), sr7 = p.scale_b(n0 + 7);
  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(),
         acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps(),
         acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(),
         acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
  for (int64_t b = 0; b < nb_main; b += 8) {
    if (8 * b + 256 < k_pk) {
      _mm_prefetch(
          reinterpret_cast<const char*>(bp0 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp2 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp4 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp6 + 8 * b + 256), _MM_HINT_T0);
    }
    __m512i q_ev = ld512(q_buf + 16 * b), q_od = ld512(q_buf + 16 * b + 64);
    __m512i nb16 = ld512(nb_buf + 2 * b);
    __m512 da_pair = _mm512_permute_ps(_mm512_load_ps(da_buf + 2 * b), 0x88);
    __m512i raw = _mm512_setr_epi64(
        static_cast<int64_t>(sr0.load8(b)),
        static_cast<int64_t>(sr1.load8(b)),
        static_cast<int64_t>(sr2.load8(b)),
        static_cast<int64_t>(sr3.load8(b)),
        static_cast<int64_t>(sr4.load8(b)),
        static_cast<int64_t>(sr5.load8(b)),
        static_cast<int64_t>(sr6.load8(b)),
        static_cast<int64_t>(sr7.load8(b)));
    __m512i s64 = _mm512_permutexvar_epi16(perm_s64, raw);
    __m512i lo64 = _mm512_permutex2var_epi8(vbmi.lo0, s64, vbmi.lo1);
    __m512i hi64 = _mm512_ternarylogic_epi32(
        _mm512_permutex2var_epi8(vbmi.hi0, s64, vbmi.hi1), s64, vbmi.c80, 0xF8);
    __m512i bf_0123 = _mm512_unpacklo_epi8(lo64, hi64);
    __m512i bf_4567 = _mm512_unpackhi_epi8(lo64, hi64);
    auto step_pair = [&](const uint8_t* bpa,
                         __m512& acca,
                         const uint8_t* bpb,
                         __m512& accb,
                         __m512i bf_pair) {
      __m512 sc = _mm512_mul_ps(_mm512_castsi512_ps(bf_pair), da_pair);
      __m512i cea, coa, ceb, cob;
      unpack128_nvfp4_eo(bpa + 8 * b, lut, m0f, cea, coa);
      unpack128_nvfp4_eo(bpb + 8 * b, lut, m0f, ceb, cob);
      __m512i da =
          _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb16, cea, q_ev), coa, q_od);
      acca = _mm512_fmadd_ps(
          _mm512_cvtepi32_ps(da), _mm512_permute_ps(sc, 0x50), acca);
      __m512i db =
          _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb16, ceb, q_ev), cob, q_od);
      accb = _mm512_fmadd_ps(
          _mm512_cvtepi32_ps(db), _mm512_permute_ps(sc, 0xFA), accb);
    };
    step_pair(bp0, acc0, bp1, acc1, _mm512_unpacklo_epi16(zero_i, bf_0123));
    step_pair(bp2, acc2, bp3, acc3, _mm512_unpackhi_epi16(zero_i, bf_0123));
    step_pair(bp4, acc4, bp5, acc5, _mm512_unpacklo_epi16(zero_i, bf_4567));
    step_pair(bp6, acc6, bp7, acc7, _mm512_unpackhi_epi16(zero_i, bf_4567));
  }
  out8[0] = _mm512_reduce_add_ps(acc0);
  out8[1] = _mm512_reduce_add_ps(acc1);
  out8[2] = _mm512_reduce_add_ps(acc2);
  out8[3] = _mm512_reduce_add_ps(acc3);
  out8[4] = _mm512_reduce_add_ps(acc4);
  out8[5] = _mm512_reduce_add_ps(acc5);
  out8[6] = _mm512_reduce_add_ps(acc6);
  out8[7] = _mm512_reduce_add_ps(acc7);
  if (nb_main < p.nb) {
    for (int r = 0; r < 8; ++r) {
      out8[r] += dot_blocks_scalar(p, ws.m_blk, n0 + r, nb_main, p.nb);
    }
  }
}

template <int MT>
__attribute__((noinline)) void ker_1row_mt_vnni_vbmi(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t m0,
    int64_t n,
    float out[MT]) {
  const uint8_t* bp = p.b + n * p.b_stride;
  const auto sr = p.scale_b(n);
  const int64_t nb_main = p.nb_main, q_st = ws.q_stride, s_st = ws.s_stride;
  const int8_t* q_base = ws.q_buf + m0 * q_st;
  const int32_t* nb_base = ws.nb_buf + m0 * s_st;
  const float* da_base = ws.da_buf + m0 * s_st;
  const __m512i lut = bcast128(kE2M1Bias12), m0f = _mm512_set1_epi8(0x0F);
  const __m512i dup16 = ld512(kIdxScaleDup16);
  const Fp8VbmiRegs vbmi = Fp8VbmiRegs::load();
  __m512 acc[MT];
  c10::ForcedUnroll<MT>{}([&](auto t) { acc[t] = _mm512_setzero_ps(); });
  for (int64_t b = 0; b < nb_main; b += 8) {
    __m512i ce, co;
    unpack128_nvfp4_eo(bp + 8 * b, lut, m0f, ce, co);
    __m512 ws8 = _mm512_castps256_ps512(
        decode_e4m3_1row_f8_vnni_vbmi(sr.load8(b), vbmi));
    __m512 ws16 = _mm512_permutexvar_ps(dup16, ws8);
    c10::ForcedUnroll<MT>{}([&](auto t) {
      const int64_t so = t * s_st + 2 * b;
      const int8_t* qa = q_base + t * q_st + 16 * b;
      __m512i r = _mm512_dpbusd_epi32(
          _mm512_dpbusd_epi32(ld512(nb_base + so), ce, ld512(qa)),
          co,
          ld512(qa + 64));
      __m512 sc = _mm512_mul_ps(ws16, _mm512_load_ps(da_base + so));
      acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(r), sc, acc[t]);
    });
  }
  c10::ForcedUnroll<MT>{}(
      [&](auto t) { out[t] = _mm512_reduce_add_ps(acc[t]); });
  if (nb_main < p.nb) {
    for (int t = 0; t < MT; ++t) {
      out[t] += dot_blocks_scalar(p, ws.m_blk + m0 + t, n, nb_main, p.nb);
    }
  }
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

// Shared tile driver compiled under baseline Skylake-X AVX-512 flags.
template <typename OutT>
void tile_range(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    OutView<OutT> out,
    int64_t m_len,
    int64_t n0,
    int64_t n1,
    bool vnni) {
  if (m_len == 1 && vnni) {
    int64_t n = n0;
    for (; n + 8 <= n1; n += 8) {
      float res8[8];
      ker_8row_mt1_vnni_vbmi(p, ws, n, res8);
      for (int r = 0; r < 8; ++r) {
        out.store(ws.m_blk, n + r, res8[r], p);
      }
    }
    for (; n < n1; ++n) {
      float res1[1];
      ker_1row_mt_vnni_vbmi<1>(p, ws, 0, n, res1);
      out.store(ws.m_blk, n, res1[0], p);
    }
    return;
  }
  for (int64_t n = n0; n < n1; ++n) {
    int64_t m = 0;
    auto run_mt = [&](auto tag) {
      constexpr int MT = decltype(tag)::value;
      while (m + MT <= m_len) {
        float res[MT];
        vnni ? ker_1row_mt_vnni_vbmi<MT>(p, ws, m, n, res)
             : ker_1row_mt_base<MT>(p, ws, m, n, res);
        for (int t = 0; t < MT; ++t) {
          out.store(ws.m_blk + m + t, n, res[t], p);
        }
        m += MT;
      }
    };
    run_mt(std::integral_constant<int, 8>{});
    run_mt(std::integral_constant<int, 4>{});
    run_mt(std::integral_constant<int, 2>{});
    run_mt(std::integral_constant<int, 1>{});
  }
}

template <typename OutT>
void nvfp4_scaled_mm_avx512_impl(
    const Nvfp4Params& p,
    OutView<OutT> out,
    bool vnni) {
  auto unpack = vnni ? &unpack_act_range_vnni_vbmi : &unpack_act_range_base;
  nvfp4_scaled_mm_simd_driver(
      p,
      out,
      unpack,
      [vnni](
          const Nvfp4Params& params,
          const ActWorkspace& ws,
          OutView<OutT> dst,
          int64_t m_len,
          int64_t n0,
          int64_t n1) { tile_range(params, ws, dst, m_len, n0, n1, vnni); });
}

#elif defined(CPU_CAPABILITY_AVX2)

inline __m256i ld256(const void* p) {
  return _mm256_load_si256(static_cast<const __m256i*>(p));
}
inline __m256i ld256u(const void* p) {
  return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
inline void st256(void* p, __m256i v) {
  _mm256_store_si256(static_cast<__m256i*>(p), v);
}
inline __m256i bcast128_256(const void* p) {
  return _mm256_broadcastsi128_si256(
      _mm_load_si128(static_cast<const __m128i*>(p)));
}

inline float hsum8_avx2(__m256 v) {
  __m128 sum4 =
      _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  __m128 sum2 = _mm_add_ps(sum4, _mm_movehl_ps(sum4, sum4));
  __m128 sum1 = _mm_add_ss(sum2, _mm_shuffle_ps(sum2, sum2, 1));
  return _mm_cvtss_f32(sum1);
}

inline __m256i dpbusd_epi32_avx2(
    __m256i acc,
    __m256i a_u8,
    __m256i b_s8,
    __m256i ones16) {
  // a_u8 in [0, 24], b_s8 in [-12, 12] -> pairwise sums never saturate int16.
  __m256i prod16 = _mm256_maddubs_epi16(a_u8, b_s8);
  return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones16));
}

inline void unpack64_nvfp4_eo_avx2(
    const uint8_t* src,
    __m256i lut,
    __m256i m0f,
    __m256i& ev,
    __m256i& od) {
  __m256i raw = ld256u(src);
  ev = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m0f));
  od = _mm256_shuffle_epi8(
      lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f));
}

inline __m256 decode_e4m3_4_dup8_avx2(uint32_t u4) {
  const __m128i bits = _mm_setr_epi32(
      static_cast<int32_t>(
          static_cast<uint32_t>(kFp8E4M3Lut.bf16[u4 & 0xFFu]) << 16),
      static_cast<int32_t>(
          static_cast<uint32_t>(kFp8E4M3Lut.bf16[(u4 >> 8) & 0xFFu]) << 16),
      static_cast<int32_t>(
          static_cast<uint32_t>(kFp8E4M3Lut.bf16[(u4 >> 16) & 0xFFu]) << 16),
      static_cast<int32_t>(
          static_cast<uint32_t>(kFp8E4M3Lut.bf16[u4 >> 24]) << 16));
  const __m128 f4 = _mm_castsi128_ps(bits);
  return _mm256_insertf128_ps(
      _mm256_castps128_ps256(_mm_unpacklo_ps(f4, f4)),
      _mm_unpackhi_ps(f4, f4),
      1);
}

__attribute__((noinline)) void unpack_act_range_avx2(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t mb,
    int64_t me) {
  const __m256i lut = bcast128_256(kE2M1Int2);
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  const __m256i c12 = _mm256_set1_epi8(12);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i zero = _mm256_setzero_si256();
  const __m256 vq = _mm256_set1_ps(0.25f);
  for (int64_t m = mb; m < me; ++m) {
    const uint8_t* a_row = p.a + (ws.m_blk + m) * p.a_stride;
    const int64_t qo = m * ws.q_stride, so = m * ws.s_stride;
    const auto sr = p.scale_a(ws.m_blk + m);
    for (int64_t b = 0; b < p.nb_main; b += 4) {
      __m256i ev, od;
      unpack64_nvfp4_eo_avx2(a_row + 8 * b, lut, m0f, ev, od);
      st256(ws.q_buf + qo + 16 * b, ev);
      st256(ws.q_buf + qo + 16 * b + 32, od);
      __m256i pos = dpbusd_epi32_avx2(
          dpbusd_epi32_avx2(zero, c12, ev, ones16), c12, od, ones16);
      st256(ws.nb_buf + so + 2 * b, _mm256_sub_epi32(zero, pos));
      _mm256_store_ps(
          ws.da_buf + so + 2 * b,
          _mm256_mul_ps(decode_e4m3_4_dup8_avx2(sr.load4(b)), vq));
    }
  }
}

__attribute__((noinline)) void ker_4row_mt1_avx2(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t n0,
    float out4[4]) {
  const __m256i lut = bcast128_256(kE2M1Bias12);
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int64_t b_st = p.b_stride, nb_main = p.nb_main, k_pk = p.K_packed;
  const int8_t* q_buf = ws.q_buf;
  const int32_t* nb_buf = ws.nb_buf;
  const float* da_buf = ws.da_buf;
  const uint8_t *bp0 = p.b + n0 * b_st, *bp1 = bp0 + b_st, *bp2 = bp1 + b_st,
                *bp3 = bp2 + b_st;
  const ScaleRow sr0 = p.scale_b(n0 + 0), sr1 = p.scale_b(n0 + 1),
                 sr2 = p.scale_b(n0 + 2), sr3 = p.scale_b(n0 + 3);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(),
         acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
  for (int64_t b = 0; b < nb_main; b += 4) {
    if (8 * b + 256 < k_pk) {
      _mm_prefetch(
          reinterpret_cast<const char*>(bp0 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp1 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp2 + 8 * b + 256), _MM_HINT_T0);
      _mm_prefetch(
          reinterpret_cast<const char*>(bp3 + 8 * b + 256), _MM_HINT_T0);
    }
    __m256i q_ev = ld256(q_buf + 16 * b), q_od = ld256(q_buf + 16 * b + 32);
    __m256i nb8 = ld256(nb_buf + 2 * b);
    __m256 da8 = _mm256_load_ps(da_buf + 2 * b);
    auto step = [&](const uint8_t* bp, const ScaleRow& sr, __m256& acc) {
      __m256i ce, co;
      unpack64_nvfp4_eo_avx2(bp + 8 * b, lut, m0f, ce, co);
      __m256i r = dpbusd_epi32_avx2(
          dpbusd_epi32_avx2(nb8, ce, q_ev, ones16), co, q_od, ones16);
      __m256 sc = _mm256_mul_ps(decode_e4m3_4_dup8_avx2(sr.load4(b)), da8);
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r), sc, acc);
    };
    step(bp0, sr0, acc0);
    step(bp1, sr1, acc1);
    step(bp2, sr2, acc2);
    step(bp3, sr3, acc3);
  }
  out4[0] = hsum8_avx2(acc0);
  out4[1] = hsum8_avx2(acc1);
  out4[2] = hsum8_avx2(acc2);
  out4[3] = hsum8_avx2(acc3);
  if (nb_main < p.nb) {
    for (int r = 0; r < 4; ++r) {
      out4[r] += dot_blocks_scalar(p, ws.m_blk, n0 + r, nb_main, p.nb);
    }
  }
}

template <int MT>
__attribute__((noinline)) void ker_1row_mt_avx2(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    int64_t m0,
    int64_t n,
    float out[MT]) {
  const uint8_t* bp = p.b + n * p.b_stride;
  const auto sr = p.scale_b(n);
  const int64_t nb_main = p.nb_main, q_st = ws.q_stride, s_st = ws.s_stride;
  const int8_t* q_base = ws.q_buf + m0 * q_st;
  const int32_t* nb_base = ws.nb_buf + m0 * s_st;
  const float* da_base = ws.da_buf + m0 * s_st;
  const __m256i lut = bcast128_256(kE2M1Bias12);
  const __m256i m0f = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256 acc[MT];
  c10::ForcedUnroll<MT>{}([&](auto t) { acc[t] = _mm256_setzero_ps(); });
  for (int64_t b = 0; b < nb_main; b += 4) {
    __m256i ce, co;
    unpack64_nvfp4_eo_avx2(bp + 8 * b, lut, m0f, ce, co);
    __m256 ws8 = decode_e4m3_4_dup8_avx2(sr.load4(b));
    c10::ForcedUnroll<MT>{}([&](auto t) {
      const int64_t so = t * s_st + 2 * b;
      const int8_t* qa = q_base + t * q_st + 16 * b;
      __m256i r = dpbusd_epi32_avx2(
          dpbusd_epi32_avx2(ld256(nb_base + so), ce, ld256(qa), ones16),
          co,
          ld256(qa + 32),
          ones16);
      __m256 sc = _mm256_mul_ps(ws8, _mm256_load_ps(da_base + so));
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r), sc, acc[t]);
    });
  }
  c10::ForcedUnroll<MT>{}([&](auto t) { out[t] = hsum8_avx2(acc[t]); });
  if (nb_main < p.nb) {
    for (int t = 0; t < MT; ++t) {
      out[t] += dot_blocks_scalar(p, ws.m_blk + m0 + t, n, nb_main, p.nb);
    }
  }
}

template <typename OutT>
void tile_range_avx2(
    const Nvfp4Params& p,
    const ActWorkspace& ws,
    OutView<OutT> out,
    int64_t m_len,
    int64_t n0,
    int64_t n1) {
  if (m_len == 1) {
    int64_t n = n0;
    for (; n + 4 <= n1; n += 4) {
      float res4[4];
      ker_4row_mt1_avx2(p, ws, n, res4);
      for (int r = 0; r < 4; ++r) {
        out.store(ws.m_blk, n + r, res4[r], p);
      }
    }
    for (; n < n1; ++n) {
      float res1[1];
      ker_1row_mt_avx2<1>(p, ws, 0, n, res1);
      out.store(ws.m_blk, n, res1[0], p);
    }
    return;
  }
  for (int64_t n = n0; n < n1; ++n) {
    int64_t m = 0;
    auto run_mt = [&](auto tag) {
      constexpr int MT = decltype(tag)::value;
      while (m + MT <= m_len) {
        float res[MT];
        ker_1row_mt_avx2<MT>(p, ws, m, n, res);
        for (int t = 0; t < MT; ++t) {
          out.store(ws.m_blk + m + t, n, res[t], p);
        }
        m += MT;
      }
    };
    run_mt(std::integral_constant<int, 4>{});
    run_mt(std::integral_constant<int, 2>{});
    run_mt(std::integral_constant<int, 1>{});
  }
}

template <typename OutT>
void nvfp4_scaled_mm_avx2_impl(const Nvfp4Params& p, OutView<OutT> out) {
  nvfp4_scaled_mm_simd_driver(
      p,
      out,
      &unpack_act_range_avx2,
      [](const Nvfp4Params& params,
         const ActWorkspace& ws,
         OutView<OutT> dst,
         int64_t m_len,
         int64_t n0,
         int64_t n1) { tile_range_avx2(params, ws, dst, m_len, n0, n1); });
}

#endif // CPU_CAPABILITY_AVX512 / CPU_CAPABILITY_AVX2

#endif // TORCH_NVFP4_X86_SIMD

enum class ForcedTier { kAuto, kScalar, kBase, kVbmi };

ForcedTier parse_forced_tier() {
  const auto env = c10::utils::get_env("TORCH_CPU_NVFP4_FORCE_TIER");
  if (!env.has_value() || env->empty() || *env == "auto") {
    return ForcedTier::kAuto;
  }
  if (*env == "scalar") {
    return ForcedTier::kScalar;
  }
  ForcedTier tier = ForcedTier::kAuto;
  if (*env == "base") {
    tier = ForcedTier::kBase;
  } else if (*env == "vbmi") {
    tier = ForcedTier::kVbmi;
  } else {
    TORCH_CHECK_VALUE(
        false,
        "TORCH_CPU_NVFP4_FORCE_TIER: unknown tier '",
        *env,
        "' (expected auto, scalar, base, or vbmi)");
  }
#if defined(CPU_CAPABILITY_AVX512) && !defined(_MSC_VER) && \
    (defined(__x86_64__) || defined(_M_X64))
  const bool ok = (tier == ForcedTier::kBase) ? cpu_has_avx512_base()
                                              : cpu_has_avx512_vnni_vbmi();
#else
  const bool ok = false;
#endif
  TORCH_CHECK_VALUE(
      ok,
      "TORCH_CPU_NVFP4_FORCE_TIER: tier '",
      *env,
      "' is not supported on this CPU");
  return tier;
}

ForcedTier get_forced_tier() {
  static const ForcedTier forced = parse_forced_tier();
  return forced;
}

template <typename OutT>
void run_nvfp4_scaled_mm(const Nvfp4Params& p, Tensor& out) {
  OutView<OutT> view{
      out.mutable_data_ptr<OutT>(), out.stride(0), out.stride(1)};
  [[maybe_unused]] const ForcedTier forced = get_forced_tier();
#if defined(TORCH_NVFP4_X86_SIMD)
  if (forced != ForcedTier::kScalar &&
      p.K_packed % kNvfp4PackedBlockBytes == 0 &&
      p.K_packed >= kVecBlockGroup * kNvfp4PackedBlockBytes) {
#if defined(CPU_CAPABILITY_AVX512)
    const bool vnni = (forced == ForcedTier::kAuto)
        ? cpu_has_avx512_vnni_vbmi()
        : (forced == ForcedTier::kVbmi);
    nvfp4_scaled_mm_avx512_impl(p, view, vnni);
#else
    nvfp4_scaled_mm_avx2_impl(p, view);
#endif
    return;
  }
#endif
  nvfp4_scaled_mm_scalar_impl(p, view);
}

void scaled_mm_nvfp4_kernel(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& global_scale_a,
    const std::optional<Tensor>& global_scale_b,
    bool swizzle_a,
    bool swizzle_b,
    const std::optional<Tensor>& bias,
    Tensor& out) {
  const int64_t M = mat_a.size(0), K_packed = mat_a.size(1), N = mat_b.size(1);
  if (M == 0 || N == 0) {
    return;
  }
  if (K_packed == 0) {
    out.zero_();
    return;
  }
  const bool has_gs = global_scale_a.has_value();
  float gs = 1.0f;
  if (has_gs) {
    TORCH_INTERNAL_ASSERT(global_scale_b.has_value());
    gs = *global_scale_a->const_data_ptr<float>() *
        *global_scale_b->const_data_ptr<float>();
  }
  Tensor bias_f32;
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    bias_f32 = (bias->scalar_type() == at::kFloat && bias->is_contiguous())
        ? *bias
        : bias->to(at::kFloat).contiguous();
    bias_ptr = bias_f32.const_data_ptr<float>();
  }
  const int64_t nb =
      (K_packed + kNvfp4PackedBlockBytes - 1) / kNvfp4PackedBlockBytes;
  const Nvfp4Params p{
      static_cast<const uint8_t*>(mat_a.const_data_ptr()),
      static_cast<const uint8_t*>(scale_a.const_data_ptr()),
      static_cast<const uint8_t*>(mat_b.const_data_ptr()),
      static_cast<const uint8_t*>(scale_b.const_data_ptr()),
      mat_a.stride(0),
      mat_b.stride(1),
      M,
      N,
      K_packed,
      nb,
      nb & ~(kVecBlockGroup - 1),
      (nb + 3) / 4,
      swizzle_a,
      swizzle_b,
      has_gs,
      gs,
      bias_ptr};
  switch (out.scalar_type()) {
    case at::kBFloat16:
      run_nvfp4_scaled_mm<c10::BFloat16>(p, out);
      break;
    case at::kHalf:
      run_nvfp4_scaled_mm<c10::Half>(p, out);
      break;
    case at::kFloat:
      run_nvfp4_scaled_mm<float>(p, out);
      break;
    default:
      TORCH_CHECK_VALUE(
          false,
          "CPU NVFP4 scaled_mm only supports BFloat16, Half, or Float output "
          "dtype, got ",
          out.scalar_type());
  }
}

} // namespace
} // namespace CPU_CAPABILITY

ALSO_REGISTER_AVX512_DISPATCH(scaled_mm_nvfp4_stub, &scaled_mm_nvfp4_kernel)

} // namespace at::native
