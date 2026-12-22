#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <ATen/TensorIterator.h>
#include <ATen/cpu/vec/functional.h>
#include <ATen/native/CPUBlas.h>
#include <ATen/native/cpu/zmath.h>
#include <ATen/native/cpu/ReducedPrecisionFloatGemvFastPathKernel.h>
#include <c10/core/CPUAllocator.h>
#include <c10/util/irange.h>
#include <c10/util/Unroll.h>

#if !defined(C10_MOBILE)
namespace at::native::blas_impl {
void fp16_gemv_trans(
    const int m,
    const int n,
    const float alpha,
    const Half* a,
    const int lda,
    const Half* x,
    const int incx,
    const float beta,
    Half* y,
    const int incy);

float fp16_dot_with_fp32_arith(
  const Half* x,
  const Half* a,
  int64_t len);

float bf16_dot_with_fp32_arith(
  const at::BFloat16* x,
  const at::BFloat16* a,
  int64_t len);
} // namespace at::native::blas_impl
#endif
#if defined(__aarch64__) && !defined(C10_MOBILE)
#include <arm_neon.h>

namespace at::native::blas_impl {
void fp16_gemv_notrans(
    const int m,
    const int n,
    const float alpha,
    const Half* a,
    const int lda,
    const Half* x,
    const int incx,
    const float beta,
    Half* y,
    const int incy);
} // namespace at::native::blas_impl
#endif

namespace at::native {
namespace cpublas {
namespace {

template <typename scalar_t, typename opmath_t>
void scale_(int64_t m, int64_t n, opmath_t alpha, scalar_t *a, int64_t lda) {
  if (alpha == opmath_t(1)) {
    return;  // identity
  }

  if (alpha == opmath_t(0)) {
    for (const auto j : c10::irange(n)) {
      for (const auto i : c10::irange(m)) {
        a[j * lda + i] = scalar_t(0);
      }
    }
    return;
  }

  for (const auto j : c10::irange(n)) {
    for (const auto i : c10::irange(m)) {
      a[j * lda + i] *= alpha;
    }
  }
}

template <typename Func>
auto sum(int64_t N, Func f) {
  constexpr int ilp_factor = 4;
  using acc_t = decltype(f(0));

  // Calculate independent partial sums then add together at the end
  std::array<acc_t, ilp_factor> partial_sums{};

  int64_t i = 0;
  for (; i + ilp_factor <= N; i += ilp_factor) {
    c10::ForcedUnroll<ilp_factor>{}([&](int k) {
      partial_sums[k] += f(i + k);
    });
  }
  for (; i < N; ++i) {
    partial_sums[0] += f(i);
  }
  for (int k = 1; k < ilp_factor; ++k) {
    partial_sums[0] += partial_sums[k];
  }
  return partial_sums[0];
}

// Half and BFloat16 have vectorized fp32-accumulating dot kernels (compute_dot
// below), and gemm_core_ serves every layout of their gemm through gemm_transa_
#if defined(C10_MOBILE)
template <typename scalar_t>
constexpr bool has_xf16_dot_kernel = false;
#else
template <typename scalar_t>
constexpr bool has_xf16_dot_kernel =
    std::is_same_v<scalar_t, at::Half> || std::is_same_v<scalar_t, at::BFloat16>;
#endif

template <typename scalar_t, typename opmath_t, typename out_t>
__ubsan_ignore_signed_int_overflow__
std::enable_if_t<std::is_same_v<scalar_t, opmath_t>, void>
gemm_notrans_(
    int64_t m,
    int64_t n,
    int64_t k,
    opmath_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    opmath_t beta,
    out_t* c,
    int64_t ldc) {
  // c *= beta
  scale_(m, n, beta, c, ldc);

  // c += alpha * (a @ b)
  const uint64_t unsigned_m = m;
  const uint64_t i_m = unsigned_m / 4;
  for (const uint64_t l : c10::irange(k)) {
    for (const uint64_t j : c10::irange(n)) {
      opmath_t val = b[l + j * ldb] * alpha;
      for (const auto i_i : c10::irange(i_m)) {
        c[j * ldc + i_i * 4 + 0] += a[i_i * 4 + 0 + l * lda] * val;
        c[j * ldc + i_i * 4 + 1] += a[i_i * 4 + 1 + l * lda] * val;
        c[j * ldc + i_i * 4 + 2] += a[i_i * 4 + 2 + l * lda] * val;
        c[j * ldc + i_i * 4 + 3] += a[i_i * 4 + 3 + l * lda] * val;
      }
      uint64_t i = i_m * 4;
      for (; i < unsigned_m; i++)
        c[j * ldc + i] += a[i + l * lda] * val;
    }
  }
}

template <typename scalar_t, typename opmath_t, typename out_t>
std::enable_if_t<!std::is_same_v<scalar_t, opmath_t>, void>
gemm_notrans_(
    int64_t m,
    int64_t n,
    int64_t k,
    opmath_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    opmath_t beta,
    out_t* c,
    int64_t ldc) {
  // c += alpha * (a @ b)
  for (const auto i : c10::irange(m)) {
    for (const auto j : c10::irange(n)) {
      const auto dot = sum(k, [&](int64_t l) -> opmath_t {
        return static_cast<opmath_t>(a[l * lda + i]) *
            static_cast<opmath_t>(b[j * ldb + l]);
      });
      if (beta == opmath_t(0)) {
        c[j * ldc + i] = alpha * dot;
      } else {
        c[j * ldc + i] = beta * c[j * ldc + i] + alpha * dot;
      }
    }
  }
}

template <typename scalar_t, typename opmath_t, typename out_t>
std::enable_if_t<!has_xf16_dot_kernel<scalar_t>, void>
gemm_transa_(
    TransposeType transa,
    int64_t m, int64_t n, int64_t k,
    opmath_t alpha,
    const scalar_t *a, int64_t lda,
    const scalar_t *b, int64_t ldb,
    opmath_t beta,
    out_t *c, int64_t ldc) {
  // c = alpha * (a.T @ b) + beta * c
  const scalar_t *a_ = a;
  for (const auto i : c10::irange(m)) {
    const scalar_t *b_ = b;
    for (const auto j : c10::irange(n)) {
      const auto dot = sum(k, [&](int64_t l) -> opmath_t {
        return static_cast<opmath_t>(transa == TransposeType::ConjTranspose ? conj_impl(a_[l]) : a_[l]) * static_cast<opmath_t>(b_[l]);
      });
      b_ += ldb;
      if (beta == opmath_t(0)) {
        c[j*ldc+i] = alpha*dot;
      } else {
        c[j*ldc+i] = beta*c[j*ldc+i]+alpha*dot;
      }
    }
    a_ += lda;
  }
}

template <typename scalar_t, typename opmath_t>
void gemm_transb_impl(
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    opmath_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    /* we expect pre-applied beta */
    opmath_t* c,
    int64_t ldc) {
  // c += alpha * (a @ b.T)
  for (const auto l : c10::irange(k)) {
    for (const auto j : c10::irange(n)) {
      opmath_t val = (transb == TransposeType::ConjTranspose ? conj_impl(b[j + l * ldb]) : b[j + l * ldb]) * alpha;
      int64_t i_m = m / 4;
      for (const auto i_i : c10::irange(i_m)) {
        c[j * ldc + i_i * 4 + 0] += a[i_i * 4 + 0 + l * lda] * val;
        c[j * ldc + i_i * 4 + 1] += a[i_i * 4 + 1 + l * lda] * val;
        c[j * ldc + i_i * 4 + 2] += a[i_i * 4 + 2 + l * lda] * val;
        c[j * ldc + i_i * 4 + 3] += a[i_i * 4 + 3 + l * lda] * val;
      }
      int64_t i = i_m * 4;
      for (; i < m; i++)
        c[j * ldc + i] += a[i + l * lda] * val;
    }
  }
}

// in this case, scalar_t == opmath_t == out_t so out_t template param is not needed
template <typename scalar_t, typename opmath_t>
std::enable_if_t<std::is_same_v<scalar_t, opmath_t>, void>
gemm_transb_(
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    opmath_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    opmath_t beta,
    scalar_t* c,
    int64_t ldc) {
  // c *= beta
  scale_(m, n, beta, c, ldc);

  gemm_transb_impl(transb, m, n, k, alpha, a, lda, b, ldb, c, ldc);
}

// Reduced-precision types without a dot kernel (see has_xf16_dot_kernel).
template <typename scalar_t, typename opmath_t, typename out_t>
std::enable_if_t<!std::is_same_v<scalar_t, opmath_t>, void>
gemm_transb_(
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    opmath_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    opmath_t beta,
    out_t* c,
    int64_t ldc) {
  // We need to calculate full-precision dot products for correctness;
  // users notice error accumulation with reduced-width types (e.g.,
  // https://github.com/pytorch/pytorch/issues/95125 and
  // https://github.com/pytorch/pytorch/issues/83863, which were filed
  // when we used gemm_transb_impl naively, accumulating into
  // float16/bfloat16). The straightforward way to do this is to use
  // the vector dot column algorithm anyway, but this gives terrible
  // performance because of the non-contiguous matrix
  // access. Therefore, we instead elect to allocate temporary space
  // to hold the output at higher-precision so that we can accumulate
  // into it using the above cache-friendly "load one vector element,
  // FMA it with an entire matrix row into the entire result vector"
  // algorithm instead.
  const auto c_size = m * n;
  auto c_accum = std::make_unique<opmath_t[]>(c_size);
  if (beta == 1) {
    for (const auto j : c10::irange(n)) {
      for (const auto i : c10::irange(m)) {
        c_accum[j * m + i] = c[j * ldc + i];
      }
    }
  } else if (beta == 0) {
    for (const auto j : c10::irange(n)) {
      for (const auto i : c10::irange(m)) {
        c_accum[j * m + i] = 0;
      }
    }
  } else {
    for (const auto j : c10::irange(n)) {
      for (const auto i : c10::irange(m)) {
        c_accum[j * m + i] = beta * c[j * ldc + i];
      }
    }
  }
  gemm_transb_impl(transb, m, n, k, alpha, a, lda, b, ldb, c_accum.get(), m);
  for (const auto j : c10::irange(n)) {
    for (const auto i : c10::irange(m)) {
      c[j * ldc + i] = c_accum[j * m + i];
    }
  }
}

template <typename scalar_t, typename opmath_t, typename out_t>
void gemm_transab_(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    opmath_t alpha,
    const scalar_t *a, int64_t lda,
    const scalar_t *b, int64_t ldb,
    opmath_t beta,
    out_t *c, int64_t ldc) {
  // c = beta * c + alpha * (a.T @ b.T)
  for (const auto i : c10::irange(m)) {
    for (const auto j : c10::irange(n)) {
      const auto dot = sum(k, [&](int64_t l) -> opmath_t {
        return static_cast<opmath_t>(transa == TransposeType::ConjTranspose ? conj_impl(a[i * lda + l]) : a[i * lda + l]) *
            static_cast<opmath_t>(transb == TransposeType::ConjTranspose ? conj_impl(b[l * ldb + j]) : b[l * ldb + j]);
      });

      if (beta == opmath_t(0)) {
        c[j * ldc + i] = alpha * dot;
      } else {
        c[j * ldc + i] = beta * c[j * ldc + i] + alpha * dot;
      }
    }
  }
}

#if !defined(C10_MOBILE)
float compute_dot(const at::Half* a, const at::Half* b, int64_t len) {
  return at::native::CPU_CAPABILITY::fp16_dot_with_fp32_arith(
      a, b, len);
}

float compute_dot(const at::BFloat16* a, const at::BFloat16* b, int64_t len) {
  return at::native::CPU_CAPABILITY::bf16_dot_with_fp32_arith(a, b, len);
}

template <typename scalar_t, typename opmath_t, typename out_t>
std::enable_if_t<has_xf16_dot_kernel<scalar_t>, void>
gemm_transa_(
    TransposeType transa,
    int64_t m, int64_t n, int64_t k,
    opmath_t alpha,
    const scalar_t *a, int64_t lda,
    const scalar_t *b, int64_t ldb,
    opmath_t beta,
    out_t *c, int64_t ldc) {
  // c = alpha * (a.T @ b) + beta * c
  if constexpr (std::is_same_v<scalar_t, at::Half> && std::is_same_v<out_t, at::Half>) {
    if (n == 1 && alpha == 1.0) {
      at::native::blas_impl::fp16_gemv_trans(k, m, 1.0, a, lda, b, 1, beta, c, 1);
      return;
    }
  }
  auto store = [&](int64_t i, int64_t j, opmath_t dot) C10_ALWAYS_INLINE_ATTRIBUTE {
    if (beta == 0) {
      c[j*ldc+i] = alpha*dot;
    } else {
      c[j*ldc+i] = beta*c[j*ldc+i]+alpha*dot;
    }
  };
  // Split the longer side of c across threads with grain size. c is column-major, so splitting
  // rows when m is small has threads write interleaved bytes of the same cache lines
  if (n >= m) {
    const int64_t grain = std::max<int64_t>(1, at::internal::GRAIN_SIZE / std::max<int64_t>(1, m * k));
    parallel_for(0, n, grain, [&](int64_t begin, int64_t end) {
      const auto *b_ = b + begin * ldb;
      for (const auto j : c10::irange(begin, end)) {
        const auto *a_ = a;
        for (const auto i : c10::irange(m)) {
          store(i, j, compute_dot(a_, b_, k));
          a_ += lda;
        }
        b_ += ldb;
      }
    });
    return;
  }
  const int64_t grain = std::max<int64_t>(1, at::internal::GRAIN_SIZE / std::max<int64_t>(1, n * k));
  parallel_for(0, m, grain, [&](int64_t begin, int64_t end) {
    const auto *a_ = a + begin * lda;
    for (const auto i : c10::irange(begin, end)) {
      const auto *b_ = b;
      for (const auto j : c10::irange(n)) {
        store(i, j, compute_dot(a_, b_, k));
        b_ += ldb;
      }
      a_ += lda;
    }
  });
}

// Prefetch into L2: the columns of a sit a leading dimension apart
#if defined(__GNUC__) || defined(__clang__)
#define XF16_PREFETCH(ptr) __builtin_prefetch(ptr, 0, 2)
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#define XF16_PREFETCH(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T1)
#else
#define XF16_PREFETCH(ptr) (void)(ptr)
#endif

// Output columns per pass of gemm_notransa_: 8 with the 32 vector registers of AVX512, 4 with the
// 16 of AVX2, so that a tile's 2 * kPassCols fp32 accumulators stay in registers
constexpr int kPassCols = at::vec::Vectorized<float>::size() >= 16 ? 8 : 4;

template <typename out_t>
C10_ALWAYS_INLINE std::tuple<at::vec::Vectorized<float>, at::vec::Vectorized<float>> load_c_fp32(const out_t* c, int64_t cnt) {
  using fVec = at::vec::Vectorized<float>;
  if constexpr (std::is_same_v<out_t, float>) {
    const int64_t cnt1 = std::max<int64_t>(0, cnt - fVec::size());
    return {fVec::loadu(c, std::min<int64_t>(cnt, fVec::size())), fVec::loadu(c + fVec::size(), cnt1)};
  } else {
    return at::vec::convert_to_float<out_t>(at::vec::Vectorized<out_t>::loadu(c, cnt));
  }
}

template <typename out_t>
C10_ALWAYS_INLINE void store_c_fp32(at::vec::Vectorized<float> v0, at::vec::Vectorized<float> v1, out_t* c, int64_t cnt) {
  using fVec = at::vec::Vectorized<float>;
  if constexpr (std::is_same_v<out_t, float>) {
    v0.store(c, std::min<int64_t>(cnt, fVec::size()));
    if (cnt > fVec::size()) {
      v1.store(c + fVec::size(), cnt - fVec::size());
    }
  } else {
    at::vec::convert_from_float<out_t>(v0, v1).store(c, cnt);
  }
}

// One register tile of gemm_notransa_: kN vector pairs of rows times kN columns over the k range [l0, l1),
// with the fp32 accumulators in registers and parked in acc_mem between k blocks. b32 holds this pass's b
// block as fp32, kPassCols per l, and the result goes to c[i * ci + j * cj].
template <typename scalar_t, typename out_t, int kN>
C10_NOINLINE void gemm_notransa_tile(
    int64_t rows, int64_t l0, int64_t l1, int64_t k,
    float alpha,
    const scalar_t* a, int64_t lda,
    const float* b32,
    float beta,
    out_t* c, int64_t ci, int64_t cj,
    float* acc_mem) {
  using fVec = at::vec::Vectorized<float>;
  using bVec = at::vec::Vectorized<scalar_t>;
  static_assert(bVec::size() == 2 * fVec::size());
  constexpr int kP = kPassCols / kN;
  constexpr int kAcc = 2 * kP * kN;
  constexpr int64_t kPrefetchColumns = 32 / kP;  // 32 lines in flight per tile
  fVec acc[kAcc];
  if (l0 == 0) {
    c10::ForcedUnroll<kAcc>{}([&](auto idx) C10_ALWAYS_INLINE_ATTRIBUTE { acc[idx] = fVec(0.f); });
  } else {
    c10::ForcedUnroll<kAcc>{}([&](auto idx) C10_ALWAYS_INLINE_ATTRIBUTE { acc[idx] = fVec::loadu(acc_mem + idx * fVec::size()); });
  }
  // The k loop is instantiated separately for full and partial tiles: a load path that branches
  // on the row count inside the loop makes the compiler keep acc in memory
  auto sweep = [&](auto full) C10_ALWAYS_INLINE_ATTRIBUTE {
    for (const auto l : c10::irange(l0, l1)) {
      const scalar_t* a_l = a + l * lda;
      const float* b_l = b32 + (l - l0) * kPassCols;
      c10::ForcedUnroll<kP>{}([&](auto p) C10_ALWAYS_INLINE_ATTRIBUTE {
        XF16_PREFETCH(a_l + kPrefetchColumns * lda + p * bVec::size());
        fVec a0, a1;
        if constexpr (decltype(full)::value) {
          at::vec::load_to_float<scalar_t>(a_l + p * bVec::size(), a0, a1);
        } else {
          const int64_t cnt = rows - p * bVec::size();
          if (cnt <= 0) {
            return;
          }
          auto [x0, x1] = at::vec::convert_to_float<scalar_t>(bVec::loadu(a_l + p * bVec::size(), std::min<int64_t>(cnt, bVec::size())));
          a0 = x0;
          a1 = x1;
        }
        c10::ForcedUnroll<kN>{}([&](auto j) C10_ALWAYS_INLINE_ATTRIBUTE {
          const fVec b_lj(b_l[j]);
          acc[(p * kN + j) * 2] = at::vec::fmadd(a0, b_lj, acc[(p * kN + j) * 2]);
          acc[(p * kN + j) * 2 + 1] = at::vec::fmadd(a1, b_lj, acc[(p * kN + j) * 2 + 1]);
        });
      });
    }
  };
  if (rows >= kP * bVec::size()) {
    sweep(std::true_type{});
  } else {
    sweep(std::false_type{});
  }
  if (l1 < k) {
    c10::ForcedUnroll<kAcc>{}([&](auto idx) C10_ALWAYS_INLINE_ATTRIBUTE { acc[idx].store(acc_mem + idx * fVec::size()); });
    return;
  }
  c10::ForcedUnroll<kP>{}([&](auto p) C10_ALWAYS_INLINE_ATTRIBUTE {
    const int64_t cnt = std::min<int64_t>(bVec::size(), rows - p * bVec::size());
    if (cnt <= 0) {
      return;
    }
    c10::ForcedUnroll<kN>{}([&](auto j) C10_ALWAYS_INLINE_ATTRIBUTE {
      fVec v0 = acc[(p * kN + j) * 2] * fVec(alpha);
      fVec v1 = acc[(p * kN + j) * 2 + 1] * fVec(alpha);
      out_t* c_pj = c + p * bVec::size() * ci + j * cj;
      if (ci == 1) {
        if (beta != 0.f) {
          auto [c0, c1] = load_c_fp32(c_pj, cnt);
          v0 = at::vec::fmadd(c0, fVec(beta), v0);
          v1 = at::vec::fmadd(c1, fVec(beta), v1);
        }
        store_c_fp32(v0, v1, c_pj, cnt);
        return;
      }
      alignas(64) float tmp[bVec::size()];
      v0.store(tmp);
      v1.store(tmp + fVec::size());
      for (const auto i : c10::irange(cnt)) {
        c_pj[i * ci] = beta == 0.f ? tmp[i] : beta * c_pj[i * ci] + tmp[i];
      }
    });
  });
}
#undef XF16_PREFETCH

// Kernel for column-major (i.e. k-strided) a, which the dot kernel of gemm_transa_ cannot read.
// Each column of a is streamed once per pass of kPassCols output columns into register accumulators.
// This beats repacking a for the dot kernel at most sizes: the repack is expensive for small n,
// and the dot kernel's per-output reduction dominates for small k.
template <typename scalar_t, typename opmath_t, typename out_t>
void gemm_notransa_(
    TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    opmath_t alpha,
    const scalar_t* a, int64_t lda,
    const scalar_t* b, int64_t ldb,
    opmath_t beta,
    out_t* c, int64_t ldc, bool c_transposed) {
  constexpr int64_t kVec = at::vec::Vectorized<scalar_t>::size();
  constexpr int64_t kAccFloats = 2 * kPassCols * at::vec::Vectorized<float>::size();  // per task
  constexpr int64_t kColumnBlock = 128;
  const int64_t ci = c_transposed ? ldc : 1;
  const int64_t cj = c_transposed ? 1 : ldc;
  const int64_t bs_l = transb == TransposeType::NoTranspose ? 1 : ldb;
  const int64_t bs_j = transb == TransposeType::NoTranspose ? ldb : 1;
  // A task is one pass of kPassCols columns over one row tile; fewer columns than a pass get
  // proportionally more rows per tile. Task numbers run over the tiles of one column pass so
  // that a thread converts the b block to fp32 and reuses it across its tiles.
  const int64_t tile_rows = kVec * (kPassCols / std::min<int64_t>(n, kPassCols));
  const int64_t tiles = divup(m, tile_rows);
  const int64_t tasks = divup(n, kPassCols) * tiles;
  const int64_t grain = std::max<int64_t>(1, at::internal::GRAIN_SIZE / (kPassCols * kVec * std::max<int64_t>(1, k)));
  parallel_for(0, tasks, grain, [&](int64_t begin, int64_t end) {
    // k goes in blocks with the tasks inside: the b block stays in L1 across the tiles and the accumulators
    // of a task are parked in acc_mem between blocks
    const int64_t acc_floats = k > kColumnBlock ? (end - begin) * kAccFloats : 0;
    at::DataPtr buf = c10::GetCPUAllocator()->allocate((acc_floats + kColumnBlock * kPassCols) * sizeof(float));
    float* acc_mem = static_cast<float*>(buf.get());
    float* b32 = acc_mem + acc_floats;
    for (int64_t l0 = 0; l0 < k; l0 += kColumnBlock) {
      const int64_t l1 = std::min(k, l0 + kColumnBlock);
      int64_t b32_pass = -1;
      for (const auto task : c10::irange(begin, end)) {
        const int64_t pass = task / tiles;
        const int64_t j0 = pass * kPassCols;
        const int64_t cols = std::min<int64_t>(n - j0, kPassCols);
        if (pass != b32_pass) {
          b32_pass = pass;
          for (const auto l : c10::irange(l0, l1)) {
            for (const auto j : c10::irange(cols)) {
              b32[(l - l0) * kPassCols + j] = b[l * bs_l + (j0 + j) * bs_j];
            }
          }
        }
        const int64_t i0 = task % tiles * tile_rows;
        const int64_t rows = std::min(tile_rows, m - i0);
        float* acc = acc_mem + (task - begin) * kAccFloats;
        auto tile = [&](auto kn) {
          if constexpr (decltype(kn)::value <= kPassCols) {
            gemm_notransa_tile<scalar_t, out_t, decltype(kn)::value>(
                rows, l0, l1, k, alpha, a + i0, lda, b32, beta, c + i0 * ci + j0 * cj, ci, cj, acc);
          }
        };
        switch (cols) {
          case 1: tile(std::integral_constant<int, 1>{}); break;
          case 2: tile(std::integral_constant<int, 2>{}); break;
          case 3: tile(std::integral_constant<int, 3>{}); break;
          case 4: tile(std::integral_constant<int, 4>{}); break;
          case 5: tile(std::integral_constant<int, 5>{}); break;
          case 6: tile(std::integral_constant<int, 6>{}); break;
          case 7: tile(std::integral_constant<int, 7>{}); break;
          default: tile(std::integral_constant<int, 8>{}); break;
        }
      }
    }
  });
}

// lay out a column-major (rows x k, leading dimension ld) operand so that gemm_transa_ can read
template <typename scalar_t>
at::DataPtr pack_k_contiguous(int64_t rows, int64_t k, const scalar_t* src, int64_t ld) {
  at::DataPtr buf = c10::GetCPUAllocator()->allocate(rows * k * sizeof(scalar_t));
  auto* dst = static_cast<scalar_t*>(buf.get());
  constexpr int64_t kBlock = 32;
  const int64_t grain = std::max<int64_t>(kBlock, at::internal::GRAIN_SIZE / std::max<int64_t>(1, k));
  parallel_for(0, rows, grain, [&](int64_t begin, int64_t end) {
    for (int64_t l0 = 0; l0 < k; l0 += kBlock) {
      const int64_t l1 = std::min(k, l0 + kBlock);
      for (const auto r : c10::irange(begin, end)) {
        for (const auto l : c10::irange(l0, l1)) {
          dst[r * k + l] = src[r + l * ld];
        }
      }
    }
  });
  return buf;
}
#endif // !defined(C10_MOBILE)

template <typename scalar_t, typename opmath_t, typename out_t>
void gemm_core_(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    opmath_t alpha,
    const scalar_t *a, int64_t lda,
    const scalar_t *b, int64_t ldb,
    opmath_t beta,
    out_t *c, int64_t ldc) {
  if constexpr (has_xf16_dot_kernel<scalar_t>) {
#if defined(__aarch64__)
    if constexpr (std::is_same_v<scalar_t, at::Half> && std::is_same_v<out_t, at::Half>) {
      if (transa == TransposeType::NoTranspose && transb == TransposeType::NoTranspose &&
          n == 1 && beta == 0.0 && alpha == 1.0) {
        at::native::blas_impl::fp16_gemv_notrans(m, k, 1.0, a, lda, b, 1, 0.0, c, 1);
        return;
      }
    }
#endif
    // gemm_transa_ reads k-contiguous operands with the dot kernel; gemm_notransa_ streams a
    // k-strided one, for a directly and for b with the problem transposed. Leave tiny problems
    // to the naive loops.
    if (m * n * k > 16 * 16 * 16) {
      // Stream the k-strided operand when its row count is a multiple of the vector width or
      // at least twice it, otherwise it is cheaper to repack for the dot kernel due to the cost
      // of lone partial tile
      constexpr int64_t kVec = at::vec::Vectorized<scalar_t>::size();
      auto streamable = [](int64_t rows) { return rows >= kVec && (rows % kVec == 0 || rows >= 2 * kVec); };
      const int64_t rows_a = transa == TransposeType::NoTranspose ? m : 0;
      const int64_t rows_b = transb != TransposeType::NoTranspose ? n : 0;
      const bool stream_a = streamable(rows_a);
      const bool stream_b = streamable(rows_b);
      if (stream_a && (!stream_b || rows_a >= rows_b)) {
        return gemm_notransa_(transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, false);
      }
      if (stream_b) {
        const auto a_as_b = transa == TransposeType::NoTranspose ? TransposeType::Transpose : TransposeType::NoTranspose;
        return gemm_notransa_(a_as_b, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc, true);
      }
      at::DataPtr a_packed, b_packed;
      if (rows_a > 0) {
        a_packed = pack_k_contiguous(m, k, a, lda);
        a = static_cast<const scalar_t*>(a_packed.get());
        lda = k;
      }
      if (rows_b > 0) {
        b_packed = pack_k_contiguous(n, k, b, ldb);
        b = static_cast<const scalar_t*>(b_packed.get());
        ldb = k;
      }
      return gemm_transa_(TransposeType::Transpose, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
  }
  if (transa == TransposeType::NoTranspose &&
      transb == TransposeType::NoTranspose) {
    return gemm_notrans_(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  } else if (
      transa != TransposeType::NoTranspose &&
      transb == TransposeType::NoTranspose) {
    gemm_transa_(transa, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  } else if (
      transa == TransposeType::NoTranspose &&
      transb != TransposeType::NoTranspose) {
    gemm_transb_(transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  } else {
    gemm_transab_(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }
}

#if !defined(C10_MOBILE)
#define _AT_DISPATCH_GEMM_TYPES(TYPE, NAME, ...)                                                \
        AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND6(                                                 \
            kHalf, kBFloat16, kFloat8_e5m2, kFloat8_e4m3fn, kFloat8_e5m2fnuz, kFloat8_e4m3fnuz, \
            TYPE, NAME, __VA_ARGS__)
#else
#define _AT_DISPATCH_GEMM_TYPES(TYPE, NAME, ...)         \
        AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(          \
            kHalf, kBFloat16,                            \
            TYPE, NAME, __VA_ARGS__)
#endif
void cpublas_gemm_impl(
    at::ScalarType type,
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const Scalar& alpha,
    const void *a, int64_t lda,
    const void *b, int64_t ldb,
    const Scalar& beta,
    void *c, int64_t ldc) {
  _AT_DISPATCH_GEMM_TYPES(type, "cpublas_gemm_impl", [&]{
        using opmath_t = at::opmath_type<scalar_t>;
        gemm_core_(
            transa, transb, m, n, k,
            alpha.to<opmath_t>(),
            static_cast<const scalar_t *>(a), lda,
            static_cast<const scalar_t *>(b), ldb,
            beta.to<opmath_t>(),
            static_cast<scalar_t *>(c), ldc);
      });
}

void cpublas_gemm_no_downcast_impl(
  at::ScalarType type,
  TransposeType transa, TransposeType transb,
  int64_t m, int64_t n, int64_t k,
  const Scalar& alpha,
  const void *a, int64_t lda,
  const void *b, int64_t ldb,
  const Scalar& beta,
  void *c, int64_t ldc) {
_AT_DISPATCH_GEMM_TYPES(type, "cpublas_gemm_no_downcast_impl", [&]{
      using opmath_t = at::opmath_type<scalar_t>;
      gemm_core_(
          transa, transb, m, n, k,
          alpha.to<opmath_t>(),
          static_cast<const scalar_t *>(a), lda,
          static_cast<const scalar_t *>(b), ldb,
          beta.to<opmath_t>(),
          static_cast<opmath_t *>(c), ldc);
    });
}

void cpublas_axpy_impl(at::ScalarType type, int64_t n, const Scalar& _a, const void *_x, int64_t incx, void *_y, int64_t incy){
  if (type == at::kBool) {
      auto a = _a.to<bool>();
      auto x = static_cast<const bool *>(_x);
      auto y = static_cast<bool *>(_y);
      int64_t i;
      for(i = 0; i < n; i++)
        y[i*incy] |= a & x[i*incx];
  } else {
    AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(at::kHalf, at::kBFloat16, type, "cpublas_axpy_impl",
      [&] {
        using opmath_t = at::opmath_type<scalar_t>;
        auto a = _a.to<opmath_t>();
        auto x = static_cast<const scalar_t *>(_x);
        auto y = static_cast<scalar_t *>(_y);
        int64_t i;
        for(i = 0; i < n; i++)
          y[i*incy] += a*x[i*incx];
      });
  }
}

void cpublas_copy_impl(at::ScalarType type, int64_t n, const void *_x, int64_t incx, void *_y, int64_t incy){
  AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4(at::kComplexHalf, at::kHalf, at::kBFloat16, at::kBool, type, "cpublas_copy_impl",
    [&] {
      auto x = static_cast<const scalar_t *>(_x);
      auto y = static_cast<scalar_t *>(_y);
      int64_t i;
      for(i = 0; i < n; i++)
        y[i*incy] = x[i*incx];
    });
}

}}  // namespace cpublas::(anonymous)


REGISTER_DISPATCH(cpublas::gemm_stub, &cpublas::cpublas_gemm_impl)
REGISTER_DISPATCH(cpublas::gemm_no_downcast_stub, &cpublas::cpublas_gemm_no_downcast_impl)
REGISTER_DISPATCH(cpublas::axpy_stub, &cpublas::cpublas_axpy_impl)
REGISTER_DISPATCH(cpublas::copy_stub, &cpublas::cpublas_copy_impl)

}  // namespace at::native
