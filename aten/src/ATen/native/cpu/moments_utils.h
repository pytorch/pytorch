#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include <ATen/Parallel.h>
#include <ATen/OpMathType.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/cpu/utils.h>
#include <c10/util/SmallBuffer.h>
#include <c10/util/irange.h>

namespace at::native {
inline namespace CPU_CAPABILITY {

template<typename T> using opmath_t = at::opmath_type<T>;

constexpr int64_t kChunkSize = 16;

// Vector step of CPU kernels whose NEON results must match AVX2, in registers
// and in scalars of T: a register pair on NEON, whose registers are half as wide
// as AVX2's, and a single register elsewhere.
#if defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256)
constexpr int kParityVecRegs = 2;
#else
constexpr int kParityVecRegs = 1;
#endif

template <typename T>
constexpr int64_t kParityVecSize = vec::Vectorized<T>::size() * kParityVecRegs;

// Each Welford accumulator spans one parity step.
template <typename T>
using MomentsVec = std::conditional_t<
    kParityVecRegs == 1,
    vec::Vectorized<opmath_t<T>>,
    vec::VectorizedN<opmath_t<T>, kParityVecRegs>>;

template <typename T>
void AddMoments(
    int64_t m0_add,
    const T& m1_add,
    const T& m2_add,
    int64_t& m0,
    T& m1,
    T& m2) {
  // As in WelfordOps::combine, an empty side is skipped: merging it computes 0 * delta and
  // delta * delta * 0, which are NaN when delta is infinite or its square overflows.
  if (m0_add == 0) {
    return;
  }
  if (m0 == 0) {
    m0 = m0_add;
    m1 = m1_add;
    m2 = m2_add;
    return;
  }
  const int64_t n = m0 + m0_add;
  const T c = n == 0 ? static_cast<T>(0) : static_cast<T>(m0_add) / static_cast<T>(n);
  const T delta = m1_add - m1;
  m1 += c * delta;
  m2 += m2_add + delta * delta * c * static_cast<T>(m0);
  m0 = n;
}

template <typename Vec>
C10_ALWAYS_INLINE void AddMomentsVec(
    int64_t m0_add,
    const Vec& m1_add,
    const Vec& m2_add,
    int64_t& m0,
    Vec& m1,
    Vec& m2) {
  using T = typename Vec::value_type;
  const int64_t n = m0 + m0_add;
  const T c = n == 0 ? static_cast<T>(0) : static_cast<T>(m0_add) / static_cast<T>(n);
  const Vec c_vec(c);
  const Vec delta = m1_add - m1;
  const Vec m2_tmp = m2 + m2_add;
  const Vec c_vec_delta = c_vec * delta;
  const Vec m0_delta = delta * Vec(static_cast<T>(m0));
  m1 = m1 + c_vec_delta;
  m2 = fmadd(m0_delta, c_vec_delta, m2_tmp);
  m0 = n;
}

template <typename T, typename acc_t = opmath_t<T>>
inline std::enable_if_t<std::is_same_v<T, acc_t>, void>
UpdateMomentsVec(
    int64_t m0,
    const T* X_ptr,
    const std::array<MomentsVec<acc_t>, kChunkSize>& c_vecs,
    int64_t& m0_stk0,
    MomentsVec<acc_t>& m1_stk0,
    MomentsVec<acc_t>& m2_stk0) {
  using Vec = MomentsVec<acc_t>;
  Vec m1_vec(0);
  Vec m2_vec(0);
  for (const auto j : c10::irange(m0)) {
    const Vec x_vec = Vec::loadu(X_ptr + j * Vec::size());
    const Vec tmpVec = c_vecs[j];
    const Vec delta_vec = x_vec - m1_vec;
    m1_vec = fmadd(tmpVec, delta_vec, m1_vec);
    const Vec tmpVec2 = x_vec - m1_vec;
    m2_vec = fmadd(delta_vec, tmpVec2, m2_vec);
  }
  AddMomentsVec(m0, m1_vec, m2_vec, m0_stk0, m1_stk0, m2_stk0);
}

template <typename T, typename acc_t>
constexpr int64_t kMomentsVecs = kParityVecSize<T> / MomentsVec<acc_t>::size();

// Loads kParityVecSize<T> scalars widened to acc_t, in order across the returned vectors.
template <typename T, typename acc_t = opmath_t<T>>
inline std::array<MomentsVec<acc_t>, kMomentsVecs<T, acc_t>> LoadMomentsVec(const T* ptr) {
  using fVec = vec::Vectorized<float>;
  using aVec = vec::Vectorized<acc_t>;
  constexpr int64_t kFloatRegs{kParityVecSize<T> / fVec::size()};
  constexpr int64_t kAccRegs{kParityVecSize<T> / aVec::size()};
  if constexpr (std::is_same_v<T, acc_t>) {
    return {MomentsVec<acc_t>::loadu(ptr)};
  } else {
    std::array<fVec, kFloatRegs> f{};
    if constexpr (std::is_same_v<T, float>) {
      for (const auto r : c10::irange(kFloatRegs)) {
        f[r] = fVec::loadu(ptr + r * fVec::size());
      }
    } else {
      using Vec = vec::Vectorized<T>;
      for (const auto r : c10::irange(kParityVecRegs)) {
        std::tie(f[2 * r], f[2 * r + 1]) = convert_to_float<T>(Vec::loadu(ptr + r * Vec::size()));
      }
    }

    std::array<aVec, kAccRegs> a{};
    if constexpr (std::is_same_v<acc_t, float>) {
      a = f;
    } else {
      for (const auto r : c10::irange(kFloatRegs)) {
        const auto wide{vec::convert<double, 2, float, 1>(vec::VectorizedN<float, 1>{f[r]})};
        a[2 * r] = wide[0];
        a[2 * r + 1] = wide[1];
      }
    }

    if constexpr (kParityVecRegs == 1) {
      return a;
    } else {
      std::array<MomentsVec<acc_t>, kMomentsVecs<T, acc_t>> out{};
      for (const auto k : c10::irange(kMomentsVecs<T, acc_t>)) {
        out[k] = MomentsVec<acc_t>(a[2 * k], a[2 * k + 1]);
      }
      return out;
    }
  }
}

// Vectors of T will be widened into kMomentsVecs<T, acc_t> acc_t vectors,
// and accumulated successively on m1_stk0/m2_stk0.
template <typename T, typename acc_t = opmath_t<T>>
inline std::enable_if_t<!std::is_same_v<T, acc_t>, void>
UpdateMomentsVec(
    int64_t m0,
    const T* X_ptr,
    const std::array<MomentsVec<acc_t>, kChunkSize>& c_vecs,
    int64_t& m0_stk0,
    MomentsVec<acc_t>& m1_stk0,
    MomentsVec<acc_t>& m2_stk0) {
  using fVec = MomentsVec<acc_t>;
  constexpr int64_t K{kMomentsVecs<T, acc_t>};
  std::array<fVec, K> m1_fvec{};
  std::array<fVec, K> m2_fvec{};
  m1_fvec.fill(fVec(0));
  m2_fvec.fill(fVec(0));
  for (const auto j : c10::irange(m0)) {
    const fVec tmpVec = c_vecs[j];
    const auto x_fvec{LoadMomentsVec<T, acc_t>(X_ptr + j * kParityVecSize<T>)};
    for (const auto k : c10::irange(K)) {
      const fVec delta_fvec = x_fvec[k] - m1_fvec[k];
      m1_fvec[k] = fmadd(delta_fvec, tmpVec, m1_fvec[k]);
      m2_fvec[k] = fmadd(delta_fvec, x_fvec[k] - m1_fvec[k], m2_fvec[k]);
    }
  }
  for (const auto k : c10::irange(K)) {
    AddMomentsVec(m0, m1_fvec[k], m2_fvec[k], m0_stk0, m1_stk0, m2_stk0);
  }
}

// Compute rowwise moments by Welford algorithm and cascade sum to improve
// numerical stability.
// https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
// https://en.wikipedia.org/wiki/Pairwise_summation
template <typename T, int64_t kMaxDepth, typename acc_t>
std::pair<acc_t, acc_t> RowwiseMomentsImpl(const T* X, int64_t N) {
  using Vec = MomentsVec<acc_t>;
  constexpr int64_t kVecSize = kParityVecSize<T>;
  constexpr int64_t kAccVecSize = Vec::size();
  const int64_t n = N / kVecSize;
  const int64_t m = divup(n, kChunkSize);
  const int64_t depth = utils::CeilLog2(m);

  const Vec kZeroVec(acc_t(0));
  std::array<int64_t, kMaxDepth> m0_stk = {{0}};
  std::array<Vec, kMaxDepth> m1_stk;
  m1_stk.fill(kZeroVec);
  std::array<Vec, kMaxDepth> m2_stk;
  m2_stk.fill(kZeroVec);

  for (const auto i : c10::irange(m)) {
    const T* X_ptr = X + i * kChunkSize * kVecSize;
    const int64_t m0 = std::min(kChunkSize, n - i * kChunkSize);
    static std::array<Vec, kChunkSize> c_vecs = ([]() {
      std::array<Vec, kChunkSize> result;
      for (const auto i : c10::irange(kChunkSize)) {
        result[i] = Vec(acc_t(1) / static_cast<acc_t>(i + 1));
      }
      return result;
    })();
    UpdateMomentsVec<T, acc_t>(m0, X_ptr, c_vecs, m0_stk[0], m1_stk[0], m2_stk[0]);

    int64_t mask = i + 1;
    for (int64_t j = 1; j < depth && (mask & 1) == 0; ++j) {
      AddMomentsVec(
          m0_stk[j - 1],
          m1_stk[j - 1],
          m2_stk[j - 1],
          m0_stk[j],
          m1_stk[j],
          m2_stk[j]);
      m0_stk[j - 1] = 0;
      m1_stk[j - 1] = kZeroVec;
      m2_stk[j - 1] = kZeroVec;
      mask >>= 1;
    }
  }
  // An empty level is skipped, as in AddMoments: merging it multiplies delta * m0 by c = 0,
  // which is NaN once delta * m0 overflows.
  for (const auto i : c10::irange(1, depth)) {
    if (m0_stk[i] > 0) {
      AddMomentsVec(
          m0_stk[i], m1_stk[i], m2_stk[i], m0_stk[0], m1_stk[0], m2_stk[0]);
    }
  }

  std::array<acc_t, kAccVecSize> m1_arr{};
  std::array<acc_t, kAccVecSize> m2_arr{};
  m1_stk[0].store(m1_arr.data());
  m2_stk[0].store(m2_arr.data());

  int64_t m0 = 0;
  acc_t m1 = 0;
  acc_t m2 = 0;
  for (int64_t i = n * kVecSize; i < N; ++i) {
    acc_t x = static_cast<acc_t>(X[i]);
    const acc_t delta = x - m1;
    ++m0;
    m1 += delta / static_cast<acc_t>(m0);
    m2 += delta * (x - m1);
  }
  // When T is widened to acc_t, each lane in m1_arr/m2_arr holds 2*n accumulated results
  const int64_t m0_add{n * kVecSize / kAccVecSize};
  for (const auto i : c10::irange(kAccVecSize)) {
    AddMoments(m0_add, m1_arr[i], m2_arr[i], m0, m1, m2);
  }

  return std::make_pair(m1, m2);
}

// Mean and M2 (sum of squared deviations from the mean) of X[0, N), accumulated in acc_t.
template <typename T, typename acc_t = opmath_t<T>>
std::pair<acc_t, acc_t> RowwiseMeanM2(const T* X, int64_t N) {
  constexpr int64_t kVecSize = kParityVecSize<T>;
  const int64_t n = N / kVecSize;
  const int64_t m = divup(n, kChunkSize);
  const int64_t depth = utils::CeilLog2(m);
  if (depth <= 4) {
    return RowwiseMomentsImpl<T, 4, acc_t>(X, N);
  } else if (depth <= 8) {
    return RowwiseMomentsImpl<T, 8, acc_t>(X, N);
  } else if (depth <= 16) {
    return RowwiseMomentsImpl<T, 16, acc_t>(X, N);
  } else if (depth <= 32) {
    return RowwiseMomentsImpl<T, 32, acc_t>(X, N);
  } else {
    return RowwiseMomentsImpl<T, 64, acc_t>(X, N);
  }
}

template <typename T>
std::pair<opmath_t<T>, opmath_t<T>> RowwiseMoments(const T* X, int64_t N, int64_t ddof = 0) {
  const auto [mean, m2]{RowwiseMeanM2(X, N)};
  return std::make_pair(mean, m2 / static_cast<opmath_t<T>>(N - ddof));
}

// Wide blocks read long runs of each row, which keeps the prefetcher useful when rows are far apart.
constexpr int64_t kColumnBlock{256};

// Skips an empty side, as WelfordOps::combine does: merging it gives 0 * inf once delta * n overflows.
template <typename acc_t>
C10_ALWAYS_INLINE void MergeColumnMoments(
    int64_t n_add,
    const acc_t* m1_add,
    const acc_t* m2_add,
    int64_t& n,
    acc_t* m1,
    acc_t* m2,
    int64_t cols) {

  if (n_add == 0) {
    return;
  }

  using Vec = vec::Vectorized<acc_t>;

  for (int64_t c{0}; c < cols; c += Vec::size()) {
    Vec v1{Vec::loadu(m1_add + c)};
    Vec v2{Vec::loadu(m2_add + c)};

    if (n > 0) {
      int64_t n_vec{n};  // AddMomentsVec advances its count on every call
      Vec b1{Vec::loadu(m1 + c)};
      Vec b2{Vec::loadu(m2 + c)};

      AddMomentsVec(n_add, v1, v2, n_vec, b1, b2);

      v1 = b1;
      v2 = b2;
    }

    v1.store(m1 + c);
    v2.store(m2 + c);
  }
  n += n_add;
}

// The fixed trip count keeps the copy inline instead of a memmove call per row.
template <typename T>
C10_ALWAYS_INLINE void CopyTailColumns(const T* src, int64_t n, T* dst) {
  for (int64_t k{0}; k < kParityVecSize<T>; ++k) {
    if (k < n) {
      dst[k] = src[k];
    }
  }
}

// Welford moments of m0 /leq kChunkSize rows for the kParityVecSize<T> columns at X, as
// UpdateMomentsVec computes them per lane.
template <typename T, typename acc_t>
C10_ALWAYS_INLINE void ColumnChunkMoments(const T* X, int64_t m0, int64_t row_stride, acc_t* m1, acc_t* m2) {
  using Vec = MomentsVec<acc_t>;

  static constexpr std::array<acc_t, kChunkSize> kCoef{[] {
    std::array<acc_t, kChunkSize> c{};
    for (int64_t j{0}; j < kChunkSize; ++j) {
      c[j] = acc_t{1} / static_cast<acc_t>(j + 1);
    }
    return c;
  }()};
  constexpr int64_t K{kMomentsVecs<T, acc_t>};

  std::array<Vec, K> a1{};
  std::array<Vec, K> a2{};

  a1.fill(Vec{acc_t{0}});
  a2.fill(Vec{acc_t{0}});

  for (const auto j : c10::irange(m0)) {
    const Vec c{kCoef[j]};
    const auto x{LoadMomentsVec<T, acc_t>(X + j * row_stride)};

    for (const auto k : c10::irange(K)) {
      const Vec delta{x[k] - a1[k]};

      a1[k] = fmadd(c, delta, a1[k]);
      a2[k] = fmadd(delta, x[k] - a1[k], a2[k]);
    }
  }

  for (const auto k : c10::irange(K)) {
    a1[k].store(m1 + k * Vec::size());
    a2[k].store(m2 + k * Vec::size());
  }
}

template <typename acc_t>
struct ColumnBlockMeanM2 {
  std::array<acc_t, kColumnBlock> mean;
  std::array<acc_t, kColumnBlock> m2;
};

// Mean and M2 of each column of the N x C block at X, each computed as one RowwiseMomentsImpl lane.
// Tail columns run on a zero-padded copy, so a column's result depends on neither C nor its position.
template <typename T, typename acc_t = opmath_t<T>>
ColumnBlockMeanM2<acc_t> ColumnwiseMeanM2(const T* X, int64_t N, int64_t C, int64_t row_stride) {
  constexpr int64_t kStep{kParityVecSize<T>};

  static_assert(kColumnBlock % kStep == 0);

  const int64_t full{C / kStep * kStep};
  const int64_t cols{divup(C, kStep) * kStep};
  const int64_t chunks{divup(N, kChunkSize)};
  const int64_t depth{utils::CeilLog2(chunks)};  // at least 1, so level 0 exists

  // An empty level (cnt[l] == 0) is overwritten by its next merge, so levels are not zeroed.
  std::array<int64_t, 64> cnt{};
  c10::SmallBuffer<acc_t, 8 * kColumnBlock> s1(depth * cols);
  c10::SmallBuffer<acc_t, 8 * kColumnBlock> s2(depth * cols);

  const auto level{[cols](auto& s, int64_t l) { return s.data() + l * cols; }};

  std::array<acc_t, kColumnBlock> a1;
  std::array<acc_t, kColumnBlock> a2;
  std::array<T, kChunkSize * kStep> tail{};

  for (const auto i : c10::irange(chunks)) {
    const T* rows{X + i * kChunkSize * row_stride};
    const int64_t m0{std::min(kChunkSize, N - i * kChunkSize)};

    for (int64_t g{0}; g < full; g += kStep) {
      ColumnChunkMoments<T, acc_t>(rows + g, m0, row_stride, a1.data() + g, a2.data() + g);
    }

    if (full < C) {
      for (const auto j : c10::irange(m0)) {
        CopyTailColumns(rows + j * row_stride + full, C - full, tail.data() + j * kStep);
      }
      ColumnChunkMoments<T, acc_t>(tail.data(), m0, kStep, a1.data() + full, a2.data() + full);
    }

    MergeColumnMoments(m0, a1.data(), a2.data(), cnt[0], level(s1, 0), level(s2, 0), cols);
    int64_t mask{i + 1};
    for (int64_t l{1}; l < depth && (mask & 1) == 0; ++l) {
      MergeColumnMoments(cnt[l - 1], level(s1, l - 1), level(s2, l - 1), cnt[l], level(s1, l), level(s2, l), cols);
      cnt[l - 1] = 0;
      mask >>= 1;
    }
  }

  for (const auto l : c10::irange(1, depth)) {
    MergeColumnMoments(cnt[l], level(s1, l), level(s2, l), cnt[0], level(s1, 0), level(s2, 0), cols);
  }

  ColumnBlockMeanM2<acc_t> out{};
  std::copy_n(level(s1, 0), C, out.mean.data());
  std::copy_n(level(s2, 0), C, out.m2.data());
  return out;
}

} // namespace CPU_CAPABILITY
} // namespace at::native
