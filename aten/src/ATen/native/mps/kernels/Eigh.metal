#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <ATen/native/mps/kernels/SVD.h>
#include <c10/metal/reduction_utils.h>
#include <metal_stdlib>

using namespace metal;

// Picks the threadgroup (staged) or device memory version of each workspace,
// and the barrier that orders accesses to it.
template <bool kStage>
struct EighWorkspace;

template <>
struct EighWorkspace<true> {
  template <typename U>
  static threadgroup U* select(threadgroup U* tg, device U*) {
    return tg;
  }
  static void barrier() {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

template <>
struct EighWorkspace<false> {
  template <typename U>
  static device U* select(threadgroup U*, device U* dev) {
    return dev;
  }
  static void barrier() {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
};

// Slot that pair k occupies in the given round of the round-robin schedule
// over ne slots. k - 1 + round < 2 (ne - 1), so a subtraction replaces %.
inline uint32_t round_robin_slot(uint32_t k, uint32_t round, uint32_t ne) {
  if (k == 0) {
    return 0;
  }
  const uint32_t i = k - 1 + round;
  return (i >= ne - 1 ? i - (ne - 1) : i) + 1;
}

// If kStage, all workspaces but Q are in threadgroup memory. Otherwise they are
// in device memory: A_work and Q_work are n x n per matrix, S_work holds sbuf,
// F_work holds cbuf then wv, and U_work holds pbuf, qbuf, then ord. Q is in
// threadgroup memory if kStageQ, which requires kStage.
template <typename T, bool kStage, bool kStageQ>
kernel void eigh_jacobi(
    device T* A [[buffer(0)]],
    device svd_real_t<T>* W [[buffer(1)]],
    device T* Q [[buffer(2)]],
    device int* info [[buffer(3)]],
    device T* A_work [[buffer(4)]],
    device T* Q_work [[buffer(5)]],
    device T* S_work [[buffer(6)]],
    device float* F_work [[buffer(7)]],
    device uint32_t* U_work [[buffer(8)]],
    constant EighParams& params [[buffer(9)]],
    threadgroup T* Atg [[threadgroup(0)]],
    threadgroup T* Qtg [[threadgroup(1)]],
    uint3 thread_pos [[thread_position_in_threadgroup]],
    uint3 tpg [[threads_per_threadgroup]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  using WS = EighWorkspace<kStage>;
  // Orders accesses to Q as well as to the other workspaces
  using WSQ = EighWorkspace<kStage && kStageQ>;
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
  auto Aw = WS::select(Atg, A_work + mat);
  auto Qw = EighWorkspace<kStageQ>::select(Qtg, Q_work + mat);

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

  threadgroup float cbuf_tg[kEighMaxStagedN / 2];
  threadgroup T sbuf_tg[kEighMaxStagedN / 2];
  threadgroup uint32_t pbuf_tg[kEighMaxStagedN / 2],
      qbuf_tg[kEighMaxStagedN / 2];
  device float* F_b = F_work + static_cast<ulong>(batch_idx) * (n_pairs + n);
  device uint32_t* U_b =
      U_work + static_cast<ulong>(batch_idx) * (2 * n_pairs + n);
  auto cbuf = WS::select(cbuf_tg, F_b);
  auto sbuf =
      WS::select(sbuf_tg, S_work + static_cast<ulong>(batch_idx) * n_pairs);
  auto pbuf = WS::select(pbuf_tg, U_b);
  auto qbuf = WS::select(qbuf_tg, U_b + n_pairs);
  // Concurrent SIMD-groups flag "I rotated"; a plain flag races, so use an
  // atomic.
  threadgroup atomic_uint any_rotation;

  constexpr uint32_t kMaxSimdGroups =
      kStage ? kEighMaxSimdGroupsStaged : kEighMaxSimdGroupsDevice;
  threadgroup float red_diag[kMaxSimdGroups];
  threadgroup float red_off[kMaxSimdGroups];

  uint32_t sweep = 0;
  for (; sweep < params.max_sweeps; ++sweep) {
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
        float app = svd_real_part(Aw[p * n + p]);
        float aqq = svd_real_part(Aw[q * n + q]);
        T apq = Aw[q * n + p];
        float apq_abs = precise::sqrt(svd_abs2(apq));
        float off = precise::sqrt(::metal::fabs(app * aqq));
        float c = 1.0f;
        T s = T(0);
        float thresh = max(params.tol * off, params.tol * gscale);
        bool rotate = apq_abs > thresh + 1e-30f;
        if (rotate) {
          if (simd_lane == 0) {
            atomic_store_explicit(&any_rotation, 1u, memory_order_relaxed);
          }
          T phi = apq * (1.0f / apq_abs);
          float tau = (aqq - app) / (2.0f * apq_abs);
          float t = (tau >= 0 ? 1.0f : -1.0f) /
              (fabs(tau) + precise::sqrt(1.0f + tau * tau));
          c = 1.0f / precise::sqrt(1.0f + t * t);
          float sreal = c * t;
          s = svd_mul(phi, svd_from_real(T(0), sreal));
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
      WSQ::barrier();

      if IF_CONSTEXPR (kStage) {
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
      } else {
        // Column j of J^H A depends only on column j of A, so a SIMD-group
        // per column keeps device memory accesses within one column.
        for (uint32_t j = simd_group; j < n; j += num_sg) {
          auto col = Aw + j * n;
          for (uint32_t k = simd_lane; k < n_pairs; k += kSimd) {
            uint32_t p = pbuf[k], q = qbuf[k];
            if (p >= n) {
              continue;
            }
            float c = cbuf[k];
            T s = sbuf[k];
            T ap = col[p], aq = col[q];
            col[p] = c * ap - svd_mul(s, aq);
            col[q] = svd_mul(svd_conj(s), ap) + c * aq;
          }
        }
      }
      WSQ::barrier();
    }
    if (atomic_load_explicit(&any_rotation, memory_order_relaxed) == 0u) {
      break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float wv_tg[kEighMaxStagedN];
  threadgroup uint32_t ord_tg[kEighMaxStagedN];
  auto wv = WS::select(wv_tg, F_b + n_pairs);
  auto ord = WS::select(ord_tg, U_b + 2 * n_pairs);
  for (uint32_t j = simd_group; j < n; j += num_sg) {
    if (simd_lane == 0) {
      wv[j] = svd_real_part(Aw[j * n + j]);
      ord[j] = j;
    }
  }
  WS::barrier();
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
  WS::barrier();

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
    // NaN/Inf never triggers a rotation, so flag info to raise like the CPU
    // path.
    bool nonfinite = false;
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

#define REGISTER_EIGH_JACOBI(T, MODE, STAGE, STAGE_Q)      \
  template [[host_name("eigh_jacobi_" #MODE "_" #T)]]      \
  kernel void eigh_jacobi<T, STAGE, STAGE_Q>(              \
      device T * A [[buffer(0)]],                          \
      device svd_real_t<T> * W [[buffer(1)]],              \
      device T * Q [[buffer(2)]],                          \
      device int* info [[buffer(3)]],                      \
      device T* A_work [[buffer(4)]],                      \
      device T* Q_work [[buffer(5)]],                      \
      device T* S_work [[buffer(6)]],                      \
      device float* F_work [[buffer(7)]],                  \
      device uint32_t* U_work [[buffer(8)]],               \
      constant EighParams& params [[buffer(9)]],           \
      threadgroup T* Atg [[threadgroup(0)]],               \
      threadgroup T* Qtg [[threadgroup(1)]],               \
      uint3 thread_pos [[thread_position_in_threadgroup]], \
      uint3 tpg [[threads_per_threadgroup]],               \
      uint3 tg_pos [[threadgroup_position_in_grid]],       \
      uint simd_lane [[thread_index_in_simdgroup]],        \
      uint simd_group [[simdgroup_index_in_threadgroup]]);

REGISTER_EIGH_JACOBI(float, staged, true, true);
REGISTER_EIGH_JACOBI(float, hybrid, true, false);
REGISTER_EIGH_JACOBI(float, device, false, false);
REGISTER_EIGH_JACOBI(float2, staged, true, true);
REGISTER_EIGH_JACOBI(float2, hybrid, true, false);
REGISTER_EIGH_JACOBI(float2, device, false, false);
