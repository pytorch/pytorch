#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <ATen/native/mps/kernels/SVD.h>
#include <c10/metal/reduction_utils.h>
#include <metal_stdlib>

using namespace metal;

// Slot that pair k occupies in the given round of the round-robin schedule
// over ne slots. k - 1 + round < 2 (ne - 1), so a subtraction replaces %.
inline uint32_t round_robin_slot(uint32_t k, uint32_t round, uint32_t ne) {
  if (k == 0) {
    return 0;
  }
  const uint32_t i = k - 1 + round;
  return (i >= ne - 1 ? i - (ne - 1) : i) + 1;
}

// Rotation that zeroes a_pq of a Hermitian matrix, skipped if a_pq is
// negligible relative to app, aqq and the largest entry gscale
template <typename T>
inline bool jacobi_rotation(
    float app,
    float aqq,
    T apq,
    float tol,
    float gscale,
    thread float& c,
    thread T& s) {
  c = 1.0f;
  s = T(0);
  const float apq_abs = precise::sqrt(svd_abs2(apq));
  const float off = precise::sqrt(::metal::fabs(app * aqq));
  // Written so that NaN never rotates
  if (!(apq_abs > max(tol * off, tol * gscale) + 1e-30f)) {
    return false;
  }
  const T phi = apq * (1.0f / apq_abs);
  const float tau = (aqq - app) / (2.0f * apq_abs);
  const float t =
      (tau >= 0 ? 1.0f : -1.0f) / (fabs(tau) + precise::sqrt(1.0f + tau * tau));
  c = 1.0f / precise::sqrt(1.0f + t * t);
  s = svd_mul(phi, svd_from_real(T(0), c * t));
  return true;
}

// Largest |re| or |im|; unlike |a|^2 it cannot overflow. The max reductions
// over it use the c10::metal versions, since ::metal::max drops NaN
inline float eigh_max_abs(float v) {
  return ::metal::fabs(v);
}
inline float eigh_max_abs(float2 v) {
  return c10::metal::max(::metal::fabs(v.x), ::metal::fabs(v.y));
}

// Exponent e such that A * 2^-e has its largest entry amax near 1, so |a|^2
// and the products in jacobi_rotation neither overflow nor flush to zero
inline int eigh_scale_exp(float amax) {
  return amax > 0 && isfinite(amax) ? clamp(ilogb(amax), -126, 126) : 0;
}

// Two-sided cyclic Jacobi with A and Q in threadgroup memory
template <typename T>
kernel void eigh_jacobi(
    device T* A [[buffer(0)]],
    device svd_real_t<T>* W [[buffer(1)]],
    device T* Q [[buffer(2)]],
    device int* info [[buffer(3)]],
    constant EighParams& params [[buffer(4)]],
    threadgroup T* Aw [[threadgroup(0)]],
    threadgroup T* Qw [[threadgroup(1)]],
    uint3 thread_pos [[thread_position_in_threadgroup]],
    uint3 tpg [[threads_per_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint32_t tid = thread_pos.x;
  const uint32_t group_size = tpg.x;
  const uint32_t n = params.n;
  const uint32_t batch_idx = tg_pos.x;
  const uint32_t kSimd = c10::metal::simdgroup_size;
  const uint32_t num_sg = group_size / kSimd;
  const bool compute_v = params.compute_v;

  const ulong mat = static_cast<ulong>(batch_idx) * n * n;
  device T* A_b = A + mat;
  device T* Q_b = Q + mat;

  // Copy A into Aw, symmetrizing from the selected UPLO triangle (input may be
  // non-Hermitian otherwise); two-sided Jacobi needs an exactly Hermitian
  // matrix.
  const bool upper = params.upper;
  for (uint32_t i = tid; i < n * n; i += group_size) {
    uint32_t row = i % n, col = i / n;
    if (row == col) {
      Aw[i] = svd_from_real(T(0), svd_real_part(A_b[i]));
    } else {
      bool in_upper = row < col;
      if (in_upper == upper) {
        Aw[i] = A_b[i];
      } else {
        Aw[i] = svd_conj(A_b[col + row * n]);
      }
    }
  }
  if (compute_v) {
    for (uint32_t i = tid; i < n * n; i += group_size) {
      uint32_t row = i % n, col = i / n;
      Qw[i] = (row == col) ? svd_one(T(0)) : T(0);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  const uint32_t ne = n + (n & 1u);
  const uint32_t n_pairs = ne / 2;

  threadgroup float cbuf[kEighMaxStagedN / 2];
  threadgroup T sbuf[kEighMaxStagedN / 2];
  threadgroup uint32_t pbuf[kEighMaxStagedN / 2], qbuf[kEighMaxStagedN / 2];
  // Concurrent SIMD-groups flag "I rotated"; a plain flag races, so use an
  // atomic.
  threadgroup atomic_uint any_rotation;

  threadgroup float red_diag[kEighMaxSimdGroups];
  threadgroup float red_off[kEighMaxSimdGroups];

  float amax = 0.0f;
  for (uint32_t i = tid; i < n * n; i += group_size) {
    amax = c10::metal::max(amax, eigh_max_abs(Aw[i]));
  }
  amax = c10::metal::simd_max(amax);
  if (simd_lane == 0) {
    red_diag[simd_group] = amax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t s = 0; s < num_sg; ++s) {
    amax = c10::metal::max(amax, red_diag[s]);
  }
  // A NaN or Inf entry fails the matrix rather than returning garbage
  const bool finite = isfinite(amax);
  const int scale_exp = eigh_scale_exp(amax);
  const float scale = ldexp(1.0f, -scale_exp);
  for (uint32_t i = tid; i < n * n; i += group_size) {
    Aw[i] = Aw[i] * scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint32_t sweep = 0;
  for (; finite && sweep < params.max_sweeps; ++sweep) {
    if (tid == 0) {
      atomic_store_explicit(&any_rotation, 0u, memory_order_relaxed);
    }
    {
      float ld = 0.0f;
      float lo = 0.0f;
      for (uint32_t i = tid; i < n * n; i += group_size) {
        uint32_t row = i % n, col = i / n;
        float a2 = svd_abs2(Aw[i]);
        if (row == col) {
          ld = max(ld, a2);
        } else {
          lo = max(lo, a2);
        }
      }
      ld = c10::metal::simd_max(ld);
      lo = c10::metal::simd_max(lo);
      if (simd_lane == 0) {
        red_diag[simd_group] = ld;
        red_off[simd_group] = lo;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g2 = 0.0f;
    float o2 = 0.0f;
    for (uint32_t s = 0; s < num_sg; ++s) {
      g2 = max(g2, red_diag[s]);
      o2 = max(o2, red_off[s]);
    }
    const float gscale = precise::sqrt(g2);
    if (o2 <= params.tol * params.tol * g2) {
      break;
    }

    for (uint32_t round = 0; round < ne - 1; ++round) {
      for (uint32_t k = simd_group; k < n_pairs; k += num_sg) {
        uint32_t p = round_robin_slot(k, round, ne);
        uint32_t q = round_robin_slot(ne - 1 - k, round, ne);
        bool act = !(p >= n || q >= n || p == q);
        if (act && p > q) {
          uint32_t t = p;
          p = q;
          q = t;
        }
        if (!act) {
          if (simd_lane == 0) {
            pbuf[k] = n;
            qbuf[k] = n;
          }
          continue;
        }
        float c;
        T s;
        const bool rotate = jacobi_rotation(
            svd_real_part(Aw[p * n + p]),
            svd_real_part(Aw[q * n + q]),
            Aw[q * n + p],
            params.tol,
            gscale,
            c,
            s);
        if (rotate && simd_lane == 0) {
          atomic_store_explicit(&any_rotation, 1u, memory_order_relaxed);
        }
        if (simd_lane == 0) {
          cbuf[k] = c;
          sbuf[k] = s;
          pbuf[k] = rotate ? p : n;
          qbuf[k] = q;
        }
        if (!rotate) {
          continue;
        }
        T cs = svd_conj(s);
        auto colP = Aw + p * n;
        auto colQ = Aw + q * n;
        for (uint32_t i = simd_lane; i < n; i += kSimd) {
          T ap = colP[i], aq = colQ[i];
          colP[i] = c * ap - svd_mul(cs, aq);
          colQ[i] = svd_mul(s, ap) + c * aq;
        }
        if (compute_v) {
          auto qP = Qw + p * n;
          auto qQ = Qw + q * n;
          for (uint32_t i = simd_lane; i < n; i += kSimd) {
            T qp = qP[i], qq = qQ[i];
            qP[i] = c * qp - svd_mul(cs, qq);
            qQ[i] = svd_mul(s, qp) + c * qq;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint32_t k = simd_group; k < n_pairs; k += num_sg) {
        uint32_t p = pbuf[k], q = qbuf[k];
        if (p >= n) {
          continue;
        }
        float c = cbuf[k];
        T s = sbuf[k];
        T cs = svd_conj(s);
        for (uint32_t col = simd_lane; col < n; col += kSimd) {
          T ap = Aw[col * n + p], aq = Aw[col * n + q];
          Aw[col * n + p] = c * ap - svd_mul(s, aq);
          Aw[col * n + q] = svd_mul(cs, ap) + c * aq;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (atomic_load_explicit(&any_rotation, memory_order_relaxed) == 0u) {
      break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float wv[kEighMaxStagedN];
  threadgroup uint32_t ord[kEighMaxStagedN];
  for (uint32_t j = simd_group; j < n; j += num_sg) {
    if (simd_lane == 0) {
      wv[j] = ldexp(svd_real_part(Aw[j * n + j]), scale_exp);
      ord[j] = j;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t j = simd_group; j < n; j += num_sg) {
    float vj = wv[j];
    uint32_t cnt = 0;
    for (uint32_t k = simd_lane; k < n; k += kSimd) {
      float vk = wv[k];
      cnt += (vk < vj || (vk == vj && k < j)) ? 1u : 0u;
    }
    cnt = c10::metal::simd_sum(cnt);
    if (simd_lane == 0) {
      ord[cnt] = j;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t j = simd_group; j < n; j += num_sg) {
    uint32_t src = ord[j];
    if (simd_lane == 0) {
      W[static_cast<ulong>(batch_idx) * n + j] = wv[src];
    }
    if (compute_v) {
      auto qs = Qw + src * n;
      for (uint32_t i = simd_lane; i < n; i += kSimd) {
        Q_b[j * n + i] = qs[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (tid == 0) {
    bool nonfinite = !finite;
    for (uint32_t j = 0; j < n; ++j) {
      if (!isfinite(wv[j])) {
        nonfinite = true;
        break;
      }
    }
    info[batch_idx] = (nonfinite || sweep >= params.max_sweeps)
        ? static_cast<int>(sweep + 1)
        : 0;
  }
}

#define REGISTER_EIGH_JACOBI(T)                            \
  template [[host_name("eigh_jacobi_" #T)]]                \
  kernel void eigh_jacobi<T>(                              \
      device T * A [[buffer(0)]],                          \
      device svd_real_t<T> * W [[buffer(1)]],              \
      device T * Q [[buffer(2)]],                          \
      device int* info [[buffer(3)]],                      \
      constant EighParams& params [[buffer(4)]],           \
      threadgroup T* Aw [[threadgroup(0)]],                \
      threadgroup T* Qw [[threadgroup(1)]],                \
      uint3 thread_pos [[thread_position_in_threadgroup]], \
      uint3 tpg [[threads_per_threadgroup]],               \
      uint3 tg_pos [[threadgroup_position_in_grid]],       \
      uint simd_lane [[thread_index_in_simdgroup]],        \
      uint simd_group [[simdgroup_index_in_threadgroup]]);

REGISTER_EIGH_JACOBI(float);
REGISTER_EIGH_JACOBI(float2);

// Blocked two-sided Jacobi for matrices too large for eigh_jacobi's
// threadgroup memory. The (zero padded) ld x ld matrix is split into nb blocks
// of kEighBlock columns, paired round-robin. Each round, eigh_block_solve
// diagonalizes the 2 * kEighBlock square of every block pair in threadgroup
// memory, then eigh_block_update_a applies the rotations to the off-diagonal
// tiles as small matrix products and eigh_block_update_q accumulates them into
// Q. state is laid out as described at kEighBlockStateSize; the host sorts the
// eigenvalues afterwards.

constant constexpr uint32_t kEighPair = 2 * kEighBlock;

// Global row of local row i of the tile of blocks p and q
inline uint32_t block_row(uint32_t i, uint32_t p, uint32_t q) {
  return i < kEighBlock ? p * kEighBlock + i : q * kEighBlock + i - kEighBlock;
}

template <typename T>
kernel void eigh_block_init(
    device T* A [[buffer(0)]],
    device T* Aw [[buffer(1)]],
    device T* Qw [[buffer(2)]],
    device atomic_uint* state [[buffer(3)]],
    constant EighBlockParams& params [[buffer(4)]],
    uint2 pos [[thread_position_in_grid]]) {
  const uint32_t n = params.n, ld = params.ld;
  const uint32_t r = pos.x % ld, c = pos.x / ld;
  device T* A_b = A + static_cast<ulong>(pos.y) * n * n;
  T v = T(0);
  if (r < n && c < n) {
    if (r == c) {
      v = svd_from_real(T(0), svd_real_part(A_b[c * n + r]));
    } else if ((r < c) == params.upper) {
      v = A_b[c * n + r];
    } else {
      v = svd_conj(A_b[r * n + c]);
    }
  }
  const ulong off = static_cast<ulong>(pos.y) * ld * ld + pos.x;
  Aw[off] = v;
  if (params.compute_v) {
    Qw[off] = r == c ? svd_one(T(0)) : T(0);
  }
  // Non-negative floats order like their bits, with Inf and then NaN last
  const float amax = c10::metal::simd_max(eigh_max_abs(v));
  if (simd_is_first()) {
    atomic_fetch_max_explicit(
        &state[kEighBlockStateSize * pos.y],
        as_type<uint>(amax),
        memory_order_relaxed);
  }
  if (pos.x == 0) {
    // Keeps the first eigh_block_sweep from marking the matrix converged
    atomic_store_explicit(
        &state[kEighBlockStateSize * pos.y + 1], 1u, memory_order_relaxed);
  }
}

// Called by one threadgroup before every sweep: a matrix whose previous sweep
// made no rotation is converged and its solve threadgroups return early. Once
// the whole batch converged, it zeroes the indirect dispatch arguments of the
// solve and update kernels so the remaining sweeps launch nothing
kernel void eigh_block_sweep(
    device uint* state [[buffer(0)]],
    device uint* args [[buffer(1)]],
    constant EighBlockParams& params [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]) {
  threadgroup atomic_uint active;
  if (tid == 0) {
    atomic_store_explicit(&active, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < batch; b += tpg) {
    device uint* s = state + kEighBlockStateSize * b;
    if (s[1] == 0) {
      s[2] = 1;
    }
    s[1] = 0;
    if (s[2] == 0) {
      atomic_store_explicit(&active, 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const bool any = atomic_load_explicit(&active, memory_order_relaxed) != 0;
    const uint pairs = any ? params.nb / 2 : 0;
    // MTLDispatchThreadgroupsIndirectArguments for solve, then the updates
    args[0] = pairs;
    args[1] = batch;
    args[2] = 1;
    args[3] = pairs;
    args[4] = pairs;
    args[5] = batch;
  }
}

// One threadgroup of kEighBlock SIMD-groups per block pair; the lanes of a
// SIMD-group cover the kEighPair rows of the tile
static_assert(kEighPair == c10::metal::simdgroup_size, "one lane per tile row");
template <typename T>
kernel void eigh_block_solve(
    device T* Aw [[buffer(0)]],
    device T* Vb [[buffer(1)]],
    device uint* rot [[buffer(2)]],
    device atomic_uint* state [[buffer(3)]],
    constant EighBlockParams& params [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint32_t m = kEighPair;
  constexpr uint32_t kThreads = kEighBlock * c10::metal::simdgroup_size;
  const uint32_t ld = params.ld, nb = params.nb;
  const uint32_t k = tg_pos.x, b = tg_pos.y;
  const uint32_t p = round_robin_slot(k, params.round, nb);
  const uint32_t q = round_robin_slot(nb - 1 - k, params.round, nb);
  device T* A = Aw + static_cast<ulong>(b) * ld * ld;
  device atomic_uint* state_b = state + kEighBlockStateSize * b;
  if (atomic_load_explicit(&state_b[2], memory_order_relaxed) != 0u) {
    if (tid == 0) {
      rot[b * (nb / 2) + k] = 0u;
    }
    return;
  }

  threadgroup T As[m * m];
  threadgroup T Vs[m * m];
  threadgroup atomic_uint any_rotation;

  const float amax =
      as_type<float>(atomic_load_explicit(&state_b[0], memory_order_relaxed));
  const int scale_exp = eigh_scale_exp(amax);
  const float scale = ldexp(1.0f, -scale_exp);
  const float gscale = amax * scale;
  // Read one triangle so the tile is exactly Hermitian
  for (uint32_t idx = tid; idx < m * m; idx += kThreads) {
    const uint32_t i = idx % m, j = idx / m;
    const uint32_t gi = block_row(i, p, q), gj = block_row(j, p, q);
    T v;
    if (i == j) {
      v = svd_from_real(T(0), svd_real_part(A[gj * ld + gi]));
    } else if (i < j) {
      v = A[gj * ld + gi];
    } else {
      v = svd_conj(A[gi * ld + gj]);
    }
    As[idx] = v * scale;
    Vs[idx] = i == j ? svd_one(T(0)) : T(0);
  }
  const float tol = params.tol;

  // One sweep per block pair: more sweeps were slower and no more accurate,
  // since the outer sweeps revisit every pair anyway
  if (tid == 0) {
    atomic_store_explicit(&any_rotation, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t round = 0; round < m - 1; ++round) {
    const uint32_t kk = simd_group;
    uint32_t pp = round_robin_slot(kk, round, m);
    uint32_t qq = round_robin_slot(m - 1 - kk, round, m);
    if (pp > qq) {
      const uint32_t t = pp;
      pp = qq;
      qq = t;
    }
    float c;
    T s;
    const bool rotate = jacobi_rotation(
        svd_real_part(As[pp * m + pp]),
        svd_real_part(As[qq * m + qq]),
        As[qq * m + pp],
        tol,
        gscale,
        c,
        s);
    if (rotate) {
      const T cs = svd_conj(s);
      const uint32_t i = simd_lane;
      T ap = As[pp * m + i], aq = As[qq * m + i];
      As[pp * m + i] = c * ap - svd_mul(cs, aq);
      As[qq * m + i] = svd_mul(s, ap) + c * aq;
      ap = Vs[pp * m + i];
      aq = Vs[qq * m + i];
      Vs[pp * m + i] = c * ap - svd_mul(cs, aq);
      Vs[qq * m + i] = svd_mul(s, ap) + c * aq;
    }
    if (rotate && simd_lane == 0) {
      atomic_store_explicit(&any_rotation, 1u, memory_order_relaxed);
    }
    // Columns may only be rotated once every SIMD-group has rotated its rows
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rotate) {
      const uint32_t col = simd_lane;
      const T ap = As[col * m + pp], aq = As[col * m + qq];
      As[col * m + pp] = c * ap - svd_mul(s, aq);
      As[col * m + qq] = svd_mul(svd_conj(s), ap) + c * aq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const bool rotated =
      atomic_load_explicit(&any_rotation, memory_order_relaxed) != 0u;

  if (tid == 0) {
    rot[b * (nb / 2) + k] = rotated ? 1u : 0u;
    if (rotated) {
      atomic_store_explicit(&state_b[1], 1u, memory_order_relaxed);
    }
  }
  if (!rotated) {
    return;
  }
  device T* V = Vb + (static_cast<ulong>(b) * (nb / 2) + k) * m * m;
  for (uint32_t idx = tid; idx < m * m; idx += kThreads) {
    const uint32_t i = idx % m, j = idx / m;
    A[block_row(j, p, q) * ld + block_row(i, p, q)] =
        As[idx] * ldexp(1.0f, scale_exp);
    V[idx] = Vs[idx];
  }
}

// Helpers for the update kernels: kEighPair-square column-major tiles in
// threadgroup memory, 256 threads per threadgroup. A column-major tile is the
// row-major view of its transpose, which is what simdgroup_load expects.
static_assert(kEighPair == 32, "simdgroup tiling assumes 32 x 32 tiles");

// C = op(A) op(B) for row-major 32 x 32 tiles
inline void mm32(
    threadgroup float* C,
    const threadgroup float* A,
    bool ta,
    const threadgroup float* B,
    bool tb,
    uint simd_group) {
  for (uint32_t blk = simd_group; blk < 16;
       blk += kEighUpdateThreads / c10::metal::simdgroup_size) {
    const uint32_t bi = blk / 4, bj = blk % 4;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint32_t k = 0; k < 4; ++k) {
      simdgroup_float8x8 a, b;
      simdgroup_load(
          a, A, 32, ta ? ulong2(bi * 8, k * 8) : ulong2(k * 8, bi * 8), ta);
      simdgroup_load(
          b, B, 32, tb ? ulong2(k * 8, bj * 8) : ulong2(bj * 8, k * 8), tb);
      simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, C, 32, ulong2(bj * 8, bi * 8));
  }
}

// Elements idx = tid + t * kEighUpdateThreads of Q VP, into x[t]
constant constexpr uint32_t kEighTileElems =
    kEighPair * kEighPair / kEighUpdateThreads;

inline void tile_right(
    thread float* x,
    threadgroup float* Q,
    threadgroup float* VP,
    threadgroup float* X,
    uint tid,
    uint simd_group) {
  // In row-major views: X = (Q VP)^T = VP^T Q^T
  mm32(X, VP, false, Q, false, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    x[t] = X[tid + t * kEighUpdateThreads];
  }
}

inline void tile_right(
    thread float2* x,
    threadgroup float2* Q,
    threadgroup float2* VP,
    threadgroup float2*,
    uint tid,
    uint) {
  constexpr uint32_t m = kEighPair;
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    const uint32_t idx = tid + t * kEighUpdateThreads;
    const uint32_t i = idx % m, j = idx / m;
    float2 acc = 0;
    for (uint32_t k = 0; k < m; ++k) {
      acc += svd_mul(Q[k * m + i], VP[j * m + k]);
    }
    x[t] = acc;
  }
}

// T = VP^H T VQ
inline void tile_two_sided(
    threadgroup float* T,
    threadgroup float* VP,
    threadgroup float* VQ,
    threadgroup float* X,
    uint,
    uint simd_group) {
  // In row-major views: X = (T VQ)^T = VQ^T T^T, then T = X VP = (VP^T T VQ)^T
  mm32(X, VQ, false, T, false, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mm32(T, X, false, VP, true, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tile_two_sided(
    threadgroup float2* T,
    threadgroup float2* VP,
    threadgroup float2* VQ,
    threadgroup float2* X,
    uint tid,
    uint simd_group) {
  constexpr uint32_t m = kEighPair;
  float2 x[kEighTileElems];
  tile_right(x, T, VQ, X, tid, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    T[tid + t * kEighUpdateThreads] = x[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    const uint32_t idx = tid + t * kEighUpdateThreads;
    const uint32_t i = idx % m, j = idx / m;
    float2 acc = 0;
    for (uint32_t k = 0; k < m; ++k) {
      acc += svd_conjmul(VP[i * m + k], T[j * m + k]);
    }
    x[t] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    T[tid + t * kEighUpdateThreads] = x[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Tile (P, Q) of A, with rows from block pair P and columns from block pair Q,
// becomes V_P^H A_PQ V_Q; the (Q, P) tile gets its conjugate transpose
template <typename T>
kernel void eigh_block_update_a(
    device T* Aw [[buffer(0)]],
    device T* Vb [[buffer(1)]],
    device uint* rot [[buffer(2)]],
    constant EighBlockParams& params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint32_t m = kEighPair;
  const uint32_t P = tg_pos.x, Q = tg_pos.y, b = tg_pos.z;
  const uint32_t ld = params.ld, nb = params.nb, n_pairs = nb / 2;
  if (P >= Q) {
    return;
  }
  const bool rp = rot[b * n_pairs + P] != 0, rq = rot[b * n_pairs + Q] != 0;
  if (!rp && !rq) {
    return;
  }
  const uint32_t pP = round_robin_slot(P, params.round, nb);
  const uint32_t qP = round_robin_slot(nb - 1 - P, params.round, nb);
  const uint32_t pQ = round_robin_slot(Q, params.round, nb);
  const uint32_t qQ = round_robin_slot(nb - 1 - Q, params.round, nb);
  device T* A = Aw + static_cast<ulong>(b) * ld * ld;
  device T* VP = Vb + (static_cast<ulong>(b) * n_pairs + P) * m * m;
  device T* VQ = Vb + (static_cast<ulong>(b) * n_pairs + Q) * m * m;

  threadgroup T Ts[m * m];
  threadgroup T VPs[m * m];
  threadgroup T VQs[m * m];
  threadgroup T Xs[sizeof(T) == sizeof(float) ? m * m : 1];
  for (uint32_t idx = tid; idx < m * m; idx += kEighUpdateThreads) {
    const uint32_t i = idx % m, j = idx / m;
    const T eye = i == j ? svd_one(T(0)) : T(0);
    Ts[idx] = A[block_row(j, pQ, qQ) * ld + block_row(i, pP, qP)];
    VPs[idx] = rp ? VP[idx] : eye;
    VQs[idx] = rq ? VQ[idx] : eye;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tile_two_sided(Ts, VPs, VQs, Xs, tid, simd_group);
  for (uint32_t idx = tid; idx < m * m; idx += kEighUpdateThreads) {
    const uint32_t i = idx % m, j = idx / m;
    const uint32_t gi = block_row(i, pP, qP), gj = block_row(j, pQ, qQ);
    A[gj * ld + gi] = Ts[idx];
    A[gi * ld + gj] = svd_conj(Ts[idx]);
  }
}

// Rows [R * kEighPair, (R + 1) * kEighPair) of Q[:, pair P] become Q V_P
template <typename T>
kernel void eigh_block_update_q(
    device T* Qw [[buffer(0)]],
    device T* Vb [[buffer(1)]],
    device uint* rot [[buffer(2)]],
    constant EighBlockParams& params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint32_t m = kEighPair;
  const uint32_t R = tg_pos.x, P = tg_pos.y, b = tg_pos.z;
  const uint32_t ld = params.ld, nb = params.nb, n_pairs = nb / 2;
  if (rot[b * n_pairs + P] == 0) {
    return;
  }
  const uint32_t pP = round_robin_slot(P, params.round, nb);
  const uint32_t qP = round_robin_slot(nb - 1 - P, params.round, nb);
  device T* Q = Qw + static_cast<ulong>(b) * ld * ld;
  device T* VP = Vb + (static_cast<ulong>(b) * n_pairs + P) * m * m;

  threadgroup T Qs[m * m];
  threadgroup T VPs[m * m];
  threadgroup T Xs[sizeof(T) == sizeof(float) ? m * m : 1];
  for (uint32_t idx = tid; idx < m * m; idx += kEighUpdateThreads) {
    const uint32_t i = idx % m, j = idx / m;
    Qs[idx] = Q[block_row(j, pP, qP) * ld + R * m + i];
    VPs[idx] = VP[idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  T x[kEighTileElems];
  tile_right(x, Qs, VPs, Xs, tid, simd_group);
  for (uint32_t t = 0; t < kEighTileElems; ++t) {
    const uint32_t idx = tid + t * kEighUpdateThreads;
    const uint32_t i = idx % m, j = idx / m;
    Q[block_row(j, pP, qP) * ld + R * m + i] = x[t];
  }
}

#define REGISTER_EIGH_BLOCK(T)                                  \
  template [[host_name("eigh_block_init_" #T)]] kernel void     \
  eigh_block_init<T>(                                           \
      device T * A [[buffer(0)]],                               \
      device T * Aw [[buffer(1)]],                              \
      device T * Qw [[buffer(2)]],                              \
      device atomic_uint * state [[buffer(3)]],                 \
      constant EighBlockParams & params [[buffer(4)]],          \
      uint2 pos [[thread_position_in_grid]]);                   \
  template [[host_name("eigh_block_solve_" #T)]] kernel void    \
  eigh_block_solve<T>(                                          \
      device T * Aw [[buffer(0)]],                              \
      device T * Vb [[buffer(1)]],                              \
      device uint * rot [[buffer(2)]],                          \
      device atomic_uint * state [[buffer(3)]],                 \
      constant EighBlockParams & params [[buffer(4)]],          \
      uint2 tg_pos [[threadgroup_position_in_grid]],            \
      uint tid [[thread_index_in_threadgroup]],                 \
      uint simd_lane [[thread_index_in_simdgroup]],             \
      uint simd_group [[simdgroup_index_in_threadgroup]]);      \
  template [[host_name("eigh_block_update_a_" #T)]] kernel void \
  eigh_block_update_a<T>(                                       \
      device T * Aw [[buffer(0)]],                              \
      device T * Vb [[buffer(1)]],                              \
      device uint * rot [[buffer(2)]],                          \
      constant EighBlockParams & params [[buffer(3)]],          \
      uint3 tg_pos [[threadgroup_position_in_grid]],            \
      uint tid [[thread_index_in_threadgroup]],                 \
      uint simd_group [[simdgroup_index_in_threadgroup]]);      \
  template [[host_name("eigh_block_update_q_" #T)]] kernel void \
  eigh_block_update_q<T>(                                       \
      device T * Qw [[buffer(0)]],                              \
      device T * Vb [[buffer(1)]],                              \
      device uint * rot [[buffer(2)]],                          \
      constant EighBlockParams & params [[buffer(3)]],          \
      uint3 tg_pos [[threadgroup_position_in_grid]],            \
      uint tid [[thread_index_in_threadgroup]],                 \
      uint simd_group [[simdgroup_index_in_threadgroup]]);

REGISTER_EIGH_BLOCK(float);
REGISTER_EIGH_BLOCK(float2);
