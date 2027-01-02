#include <ATen/native/mps/kernels/Distance.h>
#include <c10/metal/common.h>
#include <c10/metal/reduction_utils.h>
#include <c10/metal/utils.h>
#include <metal_stdlib>

using namespace metal;

// P_KIND: 0 = p==0, 1 = p==1, 2 = p==2, 3 = p==inf, 4 = generic.
template <int P_KIND>
inline float pdist_forward_step(float acc, float a, float b, float p) {
  (void)p;
  if IF_CONSTEXPR (P_KIND == 0) {
    const float diff = ::metal::abs(a - b);
    if (::metal::isnan(diff)) {
      return NAN;
    }
    return acc + (diff != 0.0f ? 1.0f : 0.0f);
  } else if IF_CONSTEXPR (P_KIND == 1) {
    return acc + ::metal::abs(a - b);
  } else if IF_CONSTEXPR (P_KIND == 2) {
    const float diff = a - b;
    return acc + diff * diff;
  } else if IF_CONSTEXPR (P_KIND == 3) {
    return c10::metal::max(acc, ::metal::abs(a - b));
  } else {
    return acc + ::metal::precise::pow(::metal::abs(a - b), p);
  }
}

template <int P_KIND>
inline float pdist_forward_finish(float acc, float p) {
  (void)p;
  if IF_CONSTEXPR (P_KIND == 2) {
    return ::metal::precise::sqrt(acc);
  } else if IF_CONSTEXPR (P_KIND == 4) {
    return ::metal::precise::pow(acc, 1.0f / p);
  } else {
    return acc;
  }
}

// 2D upper-triangular tiled pdist forward (16x16 output tile per TG).
// Reuses rows from threadgroup memory across 16 pairs with coalesced
// reads/writes.
template <typename T, int P_KIND>
kernel void pdist_forward_tiled(
    device const T* self [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant PdistFwdParams& params [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]) {
  constexpr uint TILE = 16u;
  const uint N = params.N;
  const uint M = params.M;
  const uint num_tiles = params.num_tiles;
  const uint T_odd = num_tiles | 1u;

  uint bi = tgid.y;
  uint bj = tgid.x;
  if (bj < bi) {
    bi = T_odd - tgid.y;
    bj = T_odd - 1u - tgid.x;
  }
  if (bj >= num_tiles) {
    return;
  }

  const uint ti = ltid.y;
  const uint tj = ltid.x;
  const uint i_base = bi * TILE;
  const uint j_base = bj * TILE;
  const uint i = i_base + ti;
  const uint j = j_base + tj;
  const bool active = (i < j) && (j < N);
  const float p = params.p;

  threadgroup float sA[TILE][TILE + 1];
  threadgroup float sB_T[TILE][TILE + 1];

  float acc = 0.0f;
  for (uint k_base = 0u; k_base < M; k_base += TILE) {
    const uint k_col = k_base + tj;
    const bool k_valid = k_col < M;
    const float valA = (i < N && k_valid)
        ? static_cast<float>(self[static_cast<ulong>(i) * M + k_col])
        : 0.0f;
    sA[ti][tj] = valA;
    if (bi == bj) {
      sB_T[tj][ti] = valA;
    } else {
      const uint j_row = j_base + ti;
      sB_T[tj][ti] = (j_row < N && k_valid)
          ? static_cast<float>(self[static_cast<ulong>(j_row) * M + k_col])
          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      const uint k_end = min(TILE, M - k_base);
      if (k_end == TILE) {
        for (uint kk = 0u; kk < TILE; ++kk) {
          acc = pdist_forward_step<P_KIND>(acc, sA[ti][kk], sB_T[kk][tj], p);
        }
      } else {
        for (uint kk = 0u; kk < k_end; ++kk) {
          acc = pdist_forward_step<P_KIND>(acc, sA[ti][kk], sB_T[kk][tj], p);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (active) {
    const ulong k_out =
        static_cast<ulong>(i) * (2 * static_cast<ulong>(N) - 1 - i) / 2 +
        (j - i - 1);
    out[k_out] = static_cast<T>(pdist_forward_finish<P_KIND>(acc, p));
  }
}

// One threadgroup per pair, used only for small N (<= 16) with large M (> 256).
template <typename T, int P_KIND>
kernel void pdist_forward_tg(
    device const T* self [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant PdistFwdParams& params [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ltid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
  const uint N = params.N;
  const uint M = params.M;
  const float p = params.p;

  uint rem = tgid;
  uint i = 0u;
  while (rem >= N - 1u - i) {
    rem -= N - 1u - i;
    ++i;
  }
  const uint j = i + 1u + rem;

  threadgroup float
      shared[c10::metal::max_threadgroup_size / c10::metal::simdgroup_size];

  const ulong row_i = static_cast<ulong>(i) * M;
  const ulong row_j = static_cast<ulong>(j) * M;
  float acc = 0.0f;
  for (uint c = ltid; c < M; c += tg_size) {
    acc = pdist_forward_step<P_KIND>(
        acc,
        static_cast<float>(self[row_i + c]),
        static_cast<float>(self[row_j + c]),
        p);
  }
  if IF_CONSTEXPR (P_KIND == 3) {
    acc = c10::metal::threadgroup_max(shared, acc, ltid, tg_size);
  } else {
    acc = c10::metal::threadgroup_sum(shared, acc, ltid, tg_size);
  }
  if (ltid == 0u) {
    out[tgid] = static_cast<T>(pdist_forward_finish<P_KIND>(acc, p));
  }
}

// P_KIND: 0 = p==1, 1 = p==inf, 2 = p==2, 3 = generic.
// Each thread computes out[i, c] by tiling over j != i without an O(N^2 * M)
// temporary buffer.
template <typename T, int P_KIND, uint TG_C>
kernel void pdist_backward(
    device const T* self [[buffer(0)]],
    device const T* grad [[buffer(1)]],
    device const float* dist [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant PdistBwdParams& params [[buffer(4)]],
    uint3 tid [[thread_position_in_grid]],
    uint3 ltid3 [[thread_position_in_threadgroup]]) {
  (void)dist;
  const uint ltid = ltid3.x;

  const uint N = params.N;
  const uint M = params.M;
  const long grad_stride = params.grad_stride;
  const float pm1 = params.p_minus_1;
  (void)pm1;

  const uint c = tid.x;
  const uint i = tid.y;
  const bool active = c < M;

  threadgroup float s_reducer[TG_C];
  threadgroup float s_dist[(P_KIND == 1) ? TG_C : 1];

  const ulong xi_off = static_cast<ulong>(i) * M + c;
  const float xic = active ? static_cast<float>(self[xi_off]) : 0.0f;
  float acc = 0.0f;

  for (uint j_base = 0u; j_base < N; j_base += TG_C) {
    const uint tile_size = min(TG_C, N - j_base);
    if (ltid < tile_size) {
      const uint j = j_base + ltid;
      if (j == i) {
        s_reducer[ltid] = 0.0f;
        if IF_CONSTEXPR (P_KIND == 1) {
          s_dist[ltid] = 0.0f;
        }
      } else {
        const ulong lo = static_cast<ulong>(min(i, j));
        const ulong hi = static_cast<ulong>(max(i, j));
        const ulong k =
            lo * (2 * static_cast<ulong>(N) - 1 - lo) / 2 + (hi - lo - 1);
        const float g_val =
            static_cast<float>(grad[static_cast<long>(k) * grad_stride]);
        if IF_CONSTEXPR (P_KIND == 0) {
          s_reducer[ltid] = g_val;
        } else if IF_CONSTEXPR (P_KIND == 1) {
          s_reducer[ltid] = g_val;
          s_dist[ltid] = dist[k];
        } else if IF_CONSTEXPR (P_KIND == 2) {
          const float d_val = dist[k];
          s_reducer[ltid] = (d_val == 0.0f) ? 0.0f : g_val / d_val;
        } else {
          const float d_val = dist[k];
          s_reducer[ltid] = (d_val == 0.0f)
              ? 0.0f
              : g_val / ::metal::precise::pow(d_val, pm1);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      const ulong xj_base = static_cast<ulong>(j_base) * M + c;
      for (uint t_off = 0u; t_off < tile_size; ++t_off) {
        if (j_base + t_off == i) {
          continue;
        }
        const float xjc =
            static_cast<float>(self[xj_base + static_cast<ulong>(t_off) * M]);
        const float dij = xic - xjc;
        if (dij == 0.0f) {
          continue;
        }
        const float r = s_reducer[t_off];
        if IF_CONSTEXPR (P_KIND == 2) {
          acc += r * dij;
        } else {
          const float sij = (dij > 0.0f) ? 1.0f : ((dij < 0.0f) ? -1.0f : 0.0f);
          if IF_CONSTEXPR (P_KIND == 0) {
            acc += r * sij;
          } else if IF_CONSTEXPR (P_KIND == 1) {
            if (::metal::precise::abs(dij) == s_dist[t_off]) {
              acc += r * sij;
            }
          } else {
            acc += r * sij *
                ::metal::precise::pow(::metal::precise::abs(dij), pm1);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (active) {
    out[xi_off] = static_cast<T>(acc);
  }
}

#define REGISTER_PDIST_FORWARD(T, P_KIND)                        \
  template [[host_name("pdist_forward_tiled_" #T "_p" #P_KIND)]] \
  kernel void pdist_forward_tiled<T, P_KIND>(                    \
      device const T* self [[buffer(0)]],                        \
      device T* out [[buffer(1)]],                               \
      constant PdistFwdParams& params [[buffer(2)]],             \
      uint2 tgid [[threadgroup_position_in_grid]],               \
      uint2 ltid [[thread_position_in_threadgroup]]);            \
  template [[host_name("pdist_forward_tg_" #T "_p" #P_KIND)]]    \
  kernel void pdist_forward_tg<T, P_KIND>(                       \
      device const T* self [[buffer(0)]],                        \
      device T* out [[buffer(1)]],                               \
      constant PdistFwdParams& params [[buffer(2)]],             \
      uint tgid [[threadgroup_position_in_grid]],                \
      uint ltid [[thread_position_in_threadgroup]],              \
      uint tg_size [[threads_per_threadgroup]]);

#define REGISTER_PDIST_FORWARD_FOR_TYPE(T) \
  REGISTER_PDIST_FORWARD(T, 0)             \
  REGISTER_PDIST_FORWARD(T, 1)             \
  REGISTER_PDIST_FORWARD(T, 2)             \
  REGISTER_PDIST_FORWARD(T, 3)             \
  REGISTER_PDIST_FORWARD(T, 4)

REGISTER_PDIST_FORWARD_FOR_TYPE(float)
REGISTER_PDIST_FORWARD_FOR_TYPE(half)
REGISTER_PDIST_FORWARD_FOR_TYPE(bfloat)

#define REGISTER_PDIST_BACKWARD(T, P_KIND, TG_C)                        \
  template [[host_name("pdist_backward_" #T "_p" #P_KIND "_tg" #TG_C)]] \
  kernel void pdist_backward<T, P_KIND, TG_C>(                          \
      device const T* self [[buffer(0)]],                               \
      device const T* grad [[buffer(1)]],                               \
      device const float* dist [[buffer(2)]],                           \
      device T* out [[buffer(3)]],                                      \
      constant PdistBwdParams& params [[buffer(4)]],                    \
      uint3 tid [[thread_position_in_grid]],                            \
      uint3 ltid3 [[thread_position_in_threadgroup]]);

#define REGISTER_PDIST_BACKWARD_FOR_TYPE(T) \
  REGISTER_PDIST_BACKWARD(T, 0, 32)         \
  REGISTER_PDIST_BACKWARD(T, 0, 128)        \
  REGISTER_PDIST_BACKWARD(T, 1, 32)         \
  REGISTER_PDIST_BACKWARD(T, 1, 128)        \
  REGISTER_PDIST_BACKWARD(T, 2, 32)         \
  REGISTER_PDIST_BACKWARD(T, 2, 128)        \
  REGISTER_PDIST_BACKWARD(T, 3, 32)         \
  REGISTER_PDIST_BACKWARD(T, 3, 128)

REGISTER_PDIST_BACKWARD_FOR_TYPE(float)
REGISTER_PDIST_BACKWARD_FOR_TYPE(half)
REGISTER_PDIST_BACKWARD_FOR_TYPE(bfloat)

// P_KIND: 0 = p==1, 1 = p==inf, 2 = generic. The TG precomputes
// `grad / cdist^(p-1)` per (b, i, j) into `s_reducer`, shared across c-threads.
template <typename T, int P_KIND, uint TG_C>
kernel void cdist_backward(
    device const T* x1 [[buffer(0)]],
    device const T* x2 [[buffer(1)]],
    device const T* grad [[buffer(2)]],
    device const float* cdist [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant CdistBwdParams& params [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]],
    uint3 ltid3 [[thread_position_in_threadgroup]]) {
  const uint ltid = ltid3.x;

  const long D = params.D;
  const long P = params.P;
  const long R = params.R;
  const float pm1 = params.p_minus_1;

  const long c = static_cast<long>(tid.x);
  const long i = static_cast<long>(tid.y);
  const long b = static_cast<long>(tid.z);
  // Padding threads (c >= D) still participate in the cooperative load.
  const bool active = c < D;

  threadgroup float s_reducer[TG_C];
  // Only the p == inf exact-match test needs cdist in TG memory.
  threadgroup float s_cdist[(P_KIND == 1) ? TG_C : 1];

  const ulong x1_off =
      static_cast<ulong>(b) * static_cast<ulong>(P) * static_cast<ulong>(D) +
      static_cast<ulong>(i) * static_cast<ulong>(D) + static_cast<ulong>(c);
  const ulong x2_row =
      static_cast<ulong>(b) * static_cast<ulong>(R) * static_cast<ulong>(D);
  const ulong gr_row =
      static_cast<ulong>(b) * static_cast<ulong>(P) * static_cast<ulong>(R) +
      static_cast<ulong>(i) * static_cast<ulong>(R);

  const float x1ic = active ? static_cast<float>(x1[x1_off]) : 0.0f;
  float acc = 0.0f;

  for (long j_base = 0; j_base < R; j_base += TG_C) {
    const long tile_size = min(static_cast<long>(TG_C), R - j_base);

    // Tile size = TG_C: each thread loads at most one j per tile.
    const long t = static_cast<long>(ltid);
    if (t < tile_size) {
      const ulong g_idx = gr_row + static_cast<ulong>(j_base + t);
      const float g_val = static_cast<float>(grad[g_idx]);
      if IF_CONSTEXPR (P_KIND == 0) {
        s_reducer[t] = g_val;
      } else if IF_CONSTEXPR (P_KIND == 1) {
        s_reducer[t] = g_val;
        s_cdist[t] = cdist[g_idx];
      } else {
        const float c_val = cdist[g_idx];
        s_reducer[t] =
            (c_val == 0.0f) ? 0.0f : g_val / ::metal::precise::pow(c_val, pm1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      const ulong x2_off = x2_row +
          static_cast<ulong>(j_base) * static_cast<ulong>(D) +
          static_cast<ulong>(c);
      for (long t_off = 0; t_off < tile_size; ++t_off) {
        const float x2jc = static_cast<float>(
            x2[x2_off + static_cast<ulong>(t_off) * static_cast<ulong>(D)]);
        const float dij = x1ic - x2jc;
        // dij == 0 contributes 0 (sign(0) = 0); also dodges pow(0, neg) when
        // p<1.
        if (dij == 0.0f) {
          continue;
        }
        const float sij = (dij > 0.0f) ? 1.0f : -1.0f;
        const float r = s_reducer[t_off];
        if IF_CONSTEXPR (P_KIND == 0) {
          acc += r * sij;
        } else if IF_CONSTEXPR (P_KIND == 1) {
          if (::metal::precise::abs(dij) == s_cdist[t_off]) {
            acc += r * sij;
          }
        } else {
          acc +=
              r * sij * ::metal::precise::pow(::metal::precise::abs(dij), pm1);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (active) {
    out[x1_off] = static_cast<T>(acc);
  }
}

#define REGISTER_CDIST_BACKWARD(T, P_KIND, TG_C)                        \
  template [[host_name("cdist_backward_" #T "_p" #P_KIND "_tg" #TG_C)]] \
  kernel void cdist_backward<T, P_KIND, TG_C>(                          \
      device const T* x1 [[buffer(0)]],                                 \
      device const T* x2 [[buffer(1)]],                                 \
      device const T* grad [[buffer(2)]],                               \
      device const float* cdist [[buffer(3)]],                          \
      device T* out [[buffer(4)]],                                      \
      constant CdistBwdParams& params [[buffer(5)]],                    \
      uint3 tid [[thread_position_in_grid]],                            \
      uint3 ltid3 [[thread_position_in_threadgroup]]);

#define REGISTER_CDIST_BACKWARD_FOR_TYPE(T) \
  REGISTER_CDIST_BACKWARD(T, 0, 32)         \
  REGISTER_CDIST_BACKWARD(T, 0, 128)        \
  REGISTER_CDIST_BACKWARD(T, 1, 32)         \
  REGISTER_CDIST_BACKWARD(T, 1, 128)        \
  REGISTER_CDIST_BACKWARD(T, 2, 32)         \
  REGISTER_CDIST_BACKWARD(T, 2, 128)

REGISTER_CDIST_BACKWARD_FOR_TYPE(float)
REGISTER_CDIST_BACKWARD_FOR_TYPE(half)
REGISTER_CDIST_BACKWARD_FOR_TYPE(bfloat)
