// Rank-1 GEMV kernels (M==1 xor N==1) and few-row GEMV kernels:
// gemv_t (output along matrix columns, simdgroups split K), gemv_t2d (2D lane
// layout with 16-byte loads, 1/2/4 rows), gemv_nt (one simdgroup per output
// row, 1/4/8 rows), and gemv_rows (simdgroups split K over kGemvRowsCols rows
// of A for 2/4 rows of x).
#pragma once

template <typename DT, int VEC, bool XC, typename IDX>
inline ::c10::metal::aligned_vector<DT, VEC> load_x(device const DT* x, IDX k, IDX xs) {
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  if IF_CONSTEXPR (XC) {
    return *((const device Vec*)(&x[k]));
  } else {
    Vec r;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      r.v[i] = x[(k + i) * xs];
    }
    return r;
  }
}

template <typename DT, int VEC, bool STRIDED, typename IDX>
inline ::c10::metal::aligned_vector<DT, VEC> load_matrix(device const DT* matrix, IDX offset, IDX stride) {
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  if IF_CONSTEXPR (!STRIDED) {
    return *((const device Vec*)(&matrix[offset]));
  } else {
    Vec result;
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      result.v[i] = matrix[(offset + i) * stride];
    }
    return result;
  }
}

template <typename DT, bool STRIDED, typename IDX>
inline DT load_matrix_element(device const DT* matrix, IDX offset, IDX stride) {
  if IF_CONSTEXPR (STRIDED) {
    return matrix[offset * stride];
  } else {
    return matrix[offset];
  }
}

// Row t of the RN rows of x (gP.rows of them, xr apart): rows past gP.rows
// read the last row and are not stored.
template <typename DT, int RN, typename IDX>
inline device const DT* gemv_x_row(device const DT* x, int t, int64_t rows, IDX xr) {
  return x + IDX(RN == 1 ? 0 : min(t, int(rows) - 1)) * xr;
}

// Epilogue applied to one output element, cast to OUT_T. beta==0 must not read
// bias (may be uninitialized/NaN; matches addmm semantics).
template <GemmEpilogue EPI, typename OUT_T, typename ACC_T, typename IDX>
inline OUT_T apply_epilogue(ACC_T acc,
                            IDX r,
                            IDX c,
                            device const OUT_T* bias,
                            IDX bias_r,
                            IDX bias_c,
                            float alpha,
                            float beta) {
  using op_t = ::c10::metal::opmath_t<OUT_T>;
  op_t v = static_cast<op_t>(acc);
  if IF_CONSTEXPR (EPI == GemmEpilogue::Bias) {
    v = alpha * v;
    if (beta != op_t(0)) {
      v += beta * static_cast<op_t>(bias[r * bias_r + c * bias_c]);
    }
  }
  return static_cast<OUT_T>(v);
}

// y = x @ B, B is (K, N) row-major. Lanes own VEC columns (a coalesced line);
// NSIMD simdgroups split K and reduce in threadgroup memory.
template <typename DT, int NSIMD, int VEC, GemmEpilogue EPI, bool STRIDED = false, typename IDX = int>
kernel void gemv_t(device const DT* B [[buffer(0)]],
                   device const DT* x [[buffer(1)]],
                   device DT* y [[buffer(2)]],
                   constant GemvDims& gP [[buffer(3)]],
                   device const DT* bias [[buffer(4)]],
                   constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                   uint3 tgid [[threadgroup_position_in_grid]],
                   uint sgid [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  using ACC_T = ::c10::metal::opmath_t<DT>;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  constexpr int BLOCK_N = 32 * VEC;
  const IDX gN = IDX(gP.n), gK = IDX(gP.K), gLdb = IDX(gP.ld);
  const IDX gMs = IDX(gP.ms), gXs = IDX(gP.xs);
  // +1 pad: the reduce reads partials[lane][cc] down a column; an odd row
  // stride keeps those 32 accesses on distinct banks.
  threadgroup ACC_T partials[NSIMD][BLOCK_N + 1];

  const IDX col0 = IDX(tgid.x) * BLOCK_N;
  const IDX n0 = col0 + IDX(lane) * VEC;

  const IDX k_per_simd = (gK + NSIMD - 1) / NSIMD;
  const IDX k_start = IDX(sgid) * k_per_simd;
  const IDX k_end = min(gK, k_start + k_per_simd);

  ACC_T acc0[VEC];
  ACC_T acc1[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc0[i] = (ACC_T)0;
    acc1[i] = (ACC_T)0;
  }

  const bool full = (n0 + VEC) <= gN;
  if (full) {
    IDX k = k_start;
    for (; k + 4 <= k_end; k += 4) {
      Vec b0 = load_matrix<DT, VEC, STRIDED>(&B[(k + 0) * gLdb], n0, gMs);
      Vec b1 = load_matrix<DT, VEC, STRIDED>(&B[(k + 1) * gLdb], n0, gMs);
      Vec b2 = load_matrix<DT, VEC, STRIDED>(&B[(k + 2) * gLdb], n0, gMs);
      Vec b3 = load_matrix<DT, VEC, STRIDED>(&B[(k + 3) * gLdb], n0, gMs);
      ACC_T x0 = (ACC_T)x[(k + 0) * gXs], x1 = (ACC_T)x[(k + 1) * gXs];
      ACC_T x2 = (ACC_T)x[(k + 2) * gXs], x3 = (ACC_T)x[(k + 3) * gXs];
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc0[i] = fma((ACC_T)b0.v[i], x0, acc0[i]);
        acc1[i] = fma((ACC_T)b1.v[i], x1, acc1[i]);
        acc0[i] = fma((ACC_T)b2.v[i], x2, acc0[i]);
        acc1[i] = fma((ACC_T)b3.v[i], x3, acc1[i]);
      }
    }
    for (; k < k_end; ++k) {
      Vec bv = load_matrix<DT, VEC, STRIDED>(&B[k * gLdb], n0, gMs);
      ACC_T xk = (ACC_T)x[k * gXs];
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc0[i] = fma((ACC_T)bv.v[i], xk, acc0[i]);
      }
    }
  } else {
    for (IDX k = k_start; k < k_end; ++k) {
      ACC_T xk = (ACC_T)x[k * gXs];
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        IDX n = n0 + i;
        if (n < gN) {
          acc0[i] = fma((ACC_T)load_matrix_element<DT, STRIDED>(&B[k * gLdb], n, gMs), xk, acc0[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    partials[sgid][int(lane) * VEC + i] = acc0[i] + acc1[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Cross-simdgroup reduce: every simdgroup owns BLOCK_N/NSIMD columns and
  // simd_sums the NSIMD partials of each (lanes >= NSIMD contribute zero).
  const ACC_T alpha = alpha_beta[0];
  const ACC_T beta = alpha_beta[1];
  for (int cc = int(sgid); cc < BLOCK_N; cc += NSIMD) {
    ACC_T v = int(lane) < NSIMD ? partials[lane][cc] : (ACC_T)0;
    v = simd_sum(v);
    const IDX n = col0 + cc;
    if (lane == 0 && n < gN) {
      y[n] = apply_epilogue<EPI, DT, ACC_T>(v, IDX(0), n, bias, IDX(gP.bias_r), IDX(gP.bias_c), alpha, beta);
    }
  }
}

// gemv_t with a 2D lane layout (KQ k-sublanes x C=32/KQ column groups), each
// lane loading a full 16-byte vector. Requires ld and offset VEC-aligned.
// RN > 1: up to RN rows of x (gP.rows, gP.xr apart), a row of y each (gP.yr
// apart); every load of B feeds all of them.
template <typename DT, int NSIMD, int KQ, GemmEpilogue EPI, typename IDX = int, int RN = 1>
kernel void gemv_t2d(device const DT* B [[buffer(0)]],
                     device const DT* x [[buffer(1)]],
                     device DT* y [[buffer(2)]],
                     constant GemvDims& gP [[buffer(3)]],
                     device const DT* bias [[buffer(4)]],
                     constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                     uint3 tgid [[threadgroup_position_in_grid]],
                     uint sgid [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  using ACC_T = ::c10::metal::opmath_t<DT>;
  constexpr int VEC = 16 / sizeof(DT);
  constexpr int C = 32 / KQ;
  constexpr int BLOCK_N = C * VEC;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  threadgroup ACC_T partials[NSIMD][BLOCK_N + 1];
  const IDX gN = IDX(gP.n), gK = IDX(gP.K), gLdb = IDX(gP.ld), gXs = IDX(gP.xs);
  const IDX col0 = IDX(tgid.x) * BLOCK_N;
  const int kq = int(lane) / C;
  const int cl = int(lane) % C;
  const IDX n0 = col0 + cl * VEC;
  const IDX kps = (gK + NSIMD - 1) / NSIMD;
  const IDX k_start = IDX(sgid) * kps;
  const IDX k_end = min(gK, k_start + kps);
  const IDX gXr = IDX(gP.xr);
  ACC_T acc[RN][VEC];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc[t][i] = (ACC_T)0;
    }
  }
  if ((n0 + VEC) <= gN) {
    IDX k = k_start + kq;
    for (; k + 3 * KQ < k_end; k += 4 * KQ) {
      Vec b0 = *((const device Vec*)(&B[(k + 0 * KQ) * gLdb + n0]));
      Vec b1 = *((const device Vec*)(&B[(k + 1 * KQ) * gLdb + n0]));
      Vec b2 = *((const device Vec*)(&B[(k + 2 * KQ) * gLdb + n0]));
      Vec b3 = *((const device Vec*)(&B[(k + 3 * KQ) * gLdb + n0]));
#pragma unroll
      for (int t = 0; t < RN; ++t) {
        const device DT* xt = gemv_x_row<DT, RN>(x, t, gP.rows, gXr);
        ACC_T x0 = (ACC_T)xt[(k + 0 * KQ) * gXs];
        ACC_T x1 = (ACC_T)xt[(k + 1 * KQ) * gXs];
        ACC_T x2 = (ACC_T)xt[(k + 2 * KQ) * gXs];
        ACC_T x3 = (ACC_T)xt[(k + 3 * KQ) * gXs];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[t][i] = fma((ACC_T)b0.v[i], x0, acc[t][i]);
          acc[t][i] = fma((ACC_T)b1.v[i], x1, acc[t][i]);
          acc[t][i] = fma((ACC_T)b2.v[i], x2, acc[t][i]);
          acc[t][i] = fma((ACC_T)b3.v[i], x3, acc[t][i]);
        }
      }
    }
    for (; k < k_end; k += KQ) {
      Vec bv = *((const device Vec*)(&B[k * gLdb + n0]));
#pragma unroll
      for (int t = 0; t < RN; ++t) {
        ACC_T xk = (ACC_T)gemv_x_row<DT, RN>(x, t, gP.rows, gXr)[k * gXs];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[t][i] = fma((ACC_T)bv.v[i], xk, acc[t][i]);
        }
      }
    }
  } else {
    for (IDX k = k_start + kq; k < k_end; k += KQ) {
#pragma unroll
      for (int t = 0; t < RN; ++t) {
        ACC_T xk = (ACC_T)gemv_x_row<DT, RN>(x, t, gP.rows, gXr)[k * gXs];
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          IDX n = n0 + i;
          if (n < gN) {
            acc[t][i] = fma((ACC_T)B[k * gLdb + n], xk, acc[t][i]);
          }
        }
      }
    }
  }
  // Fold the KQ k-sublanes of each column group (lane stride C).
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      for (uint off = 16; off >= uint(C); off >>= 1) {
        acc[t][i] += simd_shuffle_down(acc[t][i], off);
      }
    }
  }
  const ACC_T alpha = alpha_beta[0];
  const ACC_T beta = alpha_beta[1];
  for (int t = 0; t < RN; ++t) {
    if (t > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (kq == 0) {
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        partials[sgid][cl * VEC + i] = acc[t][i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (RN > 1 && t >= int(gP.rows)) {
      continue;
    }
    for (int cc = int(sgid); cc < BLOCK_N; cc += NSIMD) {
      ACC_T v = int(lane) < NSIMD ? partials[lane][cc] : (ACC_T)0;
      v = simd_sum(v);
      const IDX n = col0 + cc;
      if (lane == 0 && n < gN) {
        y[IDX(t) * IDX(gP.yr) + n] =
            apply_epilogue<EPI, DT, ACC_T>(v, IDX(t), n, bias, IDX(gP.bias_t), IDX(gP.bias_c), alpha, beta);
      }
    }
  }
}

// y = A @ x, A is (M, K) row-major. Each simdgroup owns one row; lanes stride
// K and reduce with simd_sum. XC: x is unit-stride and VEC-aligned. RN > 1:
// up to RN rows of x (gP.rows, gP.xr apart), a row of y each (gP.yr apart).
template <typename DT,
          int NSIMD,
          int VEC,
          GemmEpilogue EPI,
          bool XC,
          bool STRIDED = false,
          typename IDX = int,
          int RN = 1>
kernel void gemv_nt(device const DT* A [[buffer(0)]],
                    device const DT* x [[buffer(1)]],
                    device DT* y [[buffer(2)]],
                    constant GemvDims& gP [[buffer(3)]],
                    device const DT* bias [[buffer(4)]],
                    constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                    uint3 tgid [[threadgroup_position_in_grid]],
                    uint sgid [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  using ACC_T = ::c10::metal::opmath_t<DT>;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  const IDX gM = IDX(gP.n), gK = IDX(gP.K), gLda = IDX(gP.ld);
  const IDX gMs = IDX(gP.ms), gXs = IDX(gP.xs);
  const int K_STRIDE = 32 * VEC;

  const IDX row = IDX(tgid.x) * NSIMD + IDX(sgid);
  if (row >= gM) {
    return;
  }
  const device DT* Arow = &A[row * gLda];
  const IDX gXr = IDX(gP.xr);
  ACC_T acc[RN];
  ACC_T acc1[RN];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
    acc[t] = (ACC_T)0;
    acc1[t] = (ACC_T)0;
  }
  IDX k = IDX(lane) * VEC;
  for (; k + 3 * K_STRIDE + VEC <= gK; k += 4 * K_STRIDE) {
    Vec a0 = load_matrix<DT, VEC, STRIDED>(Arow, k + 0 * K_STRIDE, gMs);
    Vec a1 = load_matrix<DT, VEC, STRIDED>(Arow, k + 1 * K_STRIDE, gMs);
    Vec a2 = load_matrix<DT, VEC, STRIDED>(Arow, k + 2 * K_STRIDE, gMs);
    Vec a3 = load_matrix<DT, VEC, STRIDED>(Arow, k + 3 * K_STRIDE, gMs);
#pragma unroll
    for (int t = 0; t < RN; ++t) {
      const device DT* xt = gemv_x_row<DT, RN>(x, t, gP.rows, gXr);
      Vec x0 = load_x<DT, VEC, XC>(xt, k + 0 * K_STRIDE, gXs);
      Vec x1 = load_x<DT, VEC, XC>(xt, k + 1 * K_STRIDE, gXs);
      Vec x2 = load_x<DT, VEC, XC>(xt, k + 2 * K_STRIDE, gXs);
      Vec x3 = load_x<DT, VEC, XC>(xt, k + 3 * K_STRIDE, gXs);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[t] = fma((ACC_T)a0.v[i], (ACC_T)x0.v[i], acc[t]);
        acc1[t] = fma((ACC_T)a1.v[i], (ACC_T)x1.v[i], acc1[t]);
        acc[t] = fma((ACC_T)a2.v[i], (ACC_T)x2.v[i], acc[t]);
        acc1[t] = fma((ACC_T)a3.v[i], (ACC_T)x3.v[i], acc1[t]);
      }
    }
  }
  for (; k + VEC <= gK; k += K_STRIDE) {
    Vec av = load_matrix<DT, VEC, STRIDED>(Arow, k, gMs);
#pragma unroll
    for (int t = 0; t < RN; ++t) {
      Vec xv = load_x<DT, VEC, XC>(gemv_x_row<DT, RN>(x, t, gP.rows, gXr), k, gXs);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[t] = fma((ACC_T)av.v[i], (ACC_T)xv.v[i], acc[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < RN; ++t) {
    ACC_T s = simd_sum(acc[t] + acc1[t]);
    if (lane == 0 && (RN == 1 || t < int(gP.rows))) {
      if IF_CONSTEXPR (VEC > 1) {
        if (gK & (VEC - 1)) {
          const device DT* xt = gemv_x_row<DT, RN>(x, t, gP.rows, gXr);
          for (IDX kk = gK & ~IDX(VEC - 1); kk < gK; ++kk) {
            s = fma((ACC_T)load_matrix_element<DT, STRIDED>(Arow, kk, gMs), (ACC_T)xt[kk * gXs], s);
          }
        }
      }
      y[IDX(t) * IDX(gP.yr) + row] = apply_epilogue<EPI, DT, ACC_T>(
          s, row, IDX(t), bias, IDX(gP.bias_r), IDX(gP.bias_t), alpha_beta[0], alpha_beta[1]);
    }
  }
}

// y = A @ x, A is (M, K) row-major, 16-byte aligned and unit-stride x.
// NSIMD simdgroups split K in interleaved fashion for one output row per
// threadgroup, issuing 16-byte loads upfront.
template <typename DT, int NSIMD, GemmEpilogue EPI>
kernel void gemv_nt_sk(device const DT* A [[buffer(0)]],
                       device const DT* x [[buffer(1)]],
                       device DT* y [[buffer(2)]],
                       constant GemvDims& gP [[buffer(3)]],
                       device const DT* bias [[buffer(4)]],
                       constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                       uint3 tgid [[threadgroup_position_in_grid]],
                       uint sgid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr int VEC = 16 / sizeof(DT);
  constexpr int K_STRIDE = NSIMD * 32 * VEC;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  const int gM = int(gP.n), gK = int(gP.K), gLda = int(gP.ld);
  const int row = int(tgid.x);
  if (row >= gM) {
    return;
  }
  device const DT* arow = A + long(row) * gLda;
  float acc0 = 0.0f, acc1 = 0.0f;
  int k = (int(sgid) * 32 + int(lane)) * VEC;
  for (; k + K_STRIDE + VEC <= gK; k += 2 * K_STRIDE) {
    const Vec a0 = *reinterpret_cast<device const Vec*>(arow + k);
    const Vec a1 = *reinterpret_cast<device const Vec*>(arow + k + K_STRIDE);
    const Vec x0 = *reinterpret_cast<device const Vec*>(x + k);
    const Vec x1 = *reinterpret_cast<device const Vec*>(x + k + K_STRIDE);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc0 = fma(float(a0.v[i]), float(x0.v[i]), acc0);
      acc1 = fma(float(a1.v[i]), float(x1.v[i]), acc1);
    }
  }
  for (; k + VEC <= gK; k += K_STRIDE) {
    const Vec av = *reinterpret_cast<device const Vec*>(arow + k);
    const Vec xv = *reinterpret_cast<device const Vec*>(x + k);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc0 = fma(float(av.v[i]), float(xv.v[i]), acc0);
    }
  }
  threadgroup float partials[NSIMD];
  const float s = simd_sum(acc0 + acc1);
  if (lane == 0) {
    partials[sgid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0) {
    float v = simd_sum(int(lane) < NSIMD ? partials[lane] : 0.0f);
    if (lane == 0) {
      if (gK & (VEC - 1)) {
        for (int kk = gK & ~(VEC - 1); kk < gK; ++kk) {
          v = fma(float(arow[kk]), float(x[kk]), v);
        }
      }
      y[row] = apply_epilogue<EPI, DT, float>(v, row, 0, bias, int(gP.bias_r), 0, alpha_beta[0], alpha_beta[1]);
    }
  }
}

// y = x @ A^T for a few rows of x: A is (N, K) row-major, x holds rows <= RN
// rows of K with contiguous, VEC-aligned rows. Each threadgroup owns
// kGemvRowsCols rows of A, split over K by NSIMD simdgroups.
template <typename DT, int NSIMD, int VEC, int RN, GemmEpilogue EPI>
kernel void gemv_rows(device const DT* A [[buffer(0)]],
                      device const DT* x [[buffer(1)]],
                      device DT* y [[buffer(2)]],
                      constant GemvDims& gP [[buffer(3)]],
                      device const DT* bias [[buffer(4)]],
                      constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                      uint3 tgid [[threadgroup_position_in_grid]],
                      uint sgid [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  using ACC_T = ::c10::metal::opmath_t<DT>;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  constexpr int NC = kGemvRowsCols;
  constexpr int K_STRIDE = 32 * VEC;
  const int N = int(gP.n), K = int(gP.K), lda = int(gP.ld), rows = int(gP.rows);
  const int n0 = int(tgid.x) * NC;
  const device DT* a[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    a[c] = A + min(n0 + c, N - 1) * lda;
  }
  const device DT* xrow[RN];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
    xrow[t] = x + min(t, rows - 1) * int(gP.xr);
  }
  ACC_T acc[RN][NC];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      acc[t][c] = (ACC_T)0;
    }
  }
  const int per_simd = ((K / VEC + NSIMD - 1) / NSIMD) * VEC;
  const int k_lo = int(sgid) * per_simd, k_hi = min(K, k_lo + per_simd);
  for (int k = k_lo + int(lane) * VEC; k + VEC <= k_hi; k += K_STRIDE) {
    Vec xv[RN];
#pragma unroll
    for (int t = 0; t < RN; ++t) {
      xv[t] = *reinterpret_cast<const device Vec*>(xrow[t] + k);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const Vec av = *reinterpret_cast<const device Vec*>(a[c] + k);
#pragma unroll
      for (int t = 0; t < RN; ++t) {
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
          acc[t][c] += (ACC_T)av.v[i] * (ACC_T)xv[t].v[i];
        }
      }
    }
  }
  if (sgid == NSIMD - 1 && lane == 0) {
    for (int kk = (K / VEC) * VEC; kk < K; ++kk) {
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const ACC_T av = (ACC_T)a[c][kk];
#pragma unroll
        for (int t = 0; t < RN; ++t) {
          acc[t][c] += av * (ACC_T)xrow[t][kk];
        }
      }
    }
  }
  threadgroup ACC_T partials[NSIMD][RN][NC];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      const ACC_T s = simd_sum(acc[t][c]);
      if (lane == 0) {
        partials[sgid][t][c] = s;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid != 0) {
    return;
  }
  for (int idx = int(lane); idx < RN * NC; idx += 32) {
    const int t = idx / NC, n = n0 + idx % NC;
    if (n >= N || t >= int(gP.rows)) {
      continue;
    }
    ACC_T s = (ACC_T)0;
#pragma unroll
    for (int g = 0; g < NSIMD; ++g) {
      s += partials[g][t][idx % NC];
    }
    y[t * int(gP.yr) + n] =
        apply_epilogue<EPI, DT, ACC_T>(s, n, t, bias, int(gP.bias_r), int(gP.bias_t), alpha_beta[0], alpha_beta[1]);
  }
}

// Explicit instantiations (host_name = dispatch key): exactly the configs the
// GemvPolicy can emit, closed under clamp_vec (vec halved when the matrix is
// not vec-aligned) and the T2D->Standard misalignment fallback.
#define MB_GEMV_T(DT, NSIMD, VEC, EN, EV, SN, SV)                                       \
  template[[host_name("gemv_t_" #DT "_" #NSIMD "_" #VEC "_" #EN SN)]] kernel void       \
  gemv_t<DT, NSIMD, VEC, GemmEpilogue::EV, SV>(device const DT*,                        \
                                               device const DT*,                        \
                                               device DT*,                              \
                                               constant GemvDims&,                      \
                                               device const DT*,                        \
                                               constant ::c10::metal::array<float, 2>&, \
                                               uint3,                                   \
                                               uint,                                    \
                                               uint);
#define MB_GEMV_T_E(DT, NSIMD, VEC)                       \
  MB_GEMV_T(DT, NSIMD, VEC, none, None, "", false)        \
  MB_GEMV_T(DT, NSIMD, VEC, ab, Bias, "", false)          \
  MB_GEMV_T(DT, NSIMD, VEC, none, None, "_strided", true) \
  MB_GEMV_T(DT, NSIMD, VEC, ab, Bias, "_strided", true)

#define MB_GEMV_T2D(DT, NSIMD, KQ, EN, EV)                                                       \
  template [[host_name("gemv_t2d_" #DT "_" #NSIMD "_" #KQ "_" #EN)]]                             \
  kernel void gemv_t2d<DT, NSIMD, KQ, GemmEpilogue::EV>(device const DT*,                        \
                                                        device const DT*,                        \
                                                        device DT*,                              \
                                                        constant GemvDims&,                      \
                                                        device const DT*,                        \
                                                        constant ::c10::metal::array<float, 2>&, \
                                                        uint3,                                   \
                                                        uint,                                    \
                                                        uint);
#define MB_GEMV_T2D_E(DT, NSIMD, KQ)     \
  MB_GEMV_T2D(DT, NSIMD, KQ, none, None) \
  MB_GEMV_T2D(DT, NSIMD, KQ, ab, Bias)

#define MB_GEMV_NT(DT, NSIMD, VEC, EN, EV, XN, XV, SN, SV)                                   \
  template[[host_name("gemv_nt_" #DT "_" #NSIMD "_" #VEC "_" #EN "_" #XN SN)]] kernel void   \
  gemv_nt<DT, NSIMD, VEC, GemmEpilogue::EV, XV, SV>(device const DT*,                        \
                                                    device const DT*,                        \
                                                    device DT*,                              \
                                                    constant GemvDims&,                      \
                                                    device const DT*,                        \
                                                    constant ::c10::metal::array<float, 2>&, \
                                                    uint3,                                   \
                                                    uint,                                    \
                                                    uint);
// VEC==1: a vector x load degenerates to a scalar one, strided-x only.
#define MB_GEMV_NT_E1(DT, NSIMD)                                    \
  MB_GEMV_NT(DT, NSIMD, 1, none, None, xs, false, "", false)        \
  MB_GEMV_NT(DT, NSIMD, 1, ab, Bias, xs, false, "", false)          \
  MB_GEMV_NT(DT, NSIMD, 1, none, None, xs, false, "_strided", true) \
  MB_GEMV_NT(DT, NSIMD, 1, ab, Bias, xs, false, "_strided", true)

#define MB_GEMV_NT_EV(DT, NSIMD, VEC)                                 \
  MB_GEMV_NT(DT, NSIMD, VEC, none, None, xs, false, "", false)        \
  MB_GEMV_NT(DT, NSIMD, VEC, ab, Bias, xs, false, "", false)          \
  MB_GEMV_NT(DT, NSIMD, VEC, none, None, xc, true, "", false)         \
  MB_GEMV_NT(DT, NSIMD, VEC, ab, Bias, xc, true, "", false)           \
  MB_GEMV_NT(DT, NSIMD, VEC, none, None, xs, false, "_strided", true) \
  MB_GEMV_NT(DT, NSIMD, VEC, ab, Bias, xs, false, "_strided", true)   \
  MB_GEMV_NT(DT, NSIMD, VEC, none, None, xc, true, "_strided", true)  \
  MB_GEMV_NT(DT, NSIMD, VEC, ab, Bias, xc, true, "_strided", true)

#define MB_GEMV_NT_XC(DT, NSIMD, VEC)                         \
  MB_GEMV_NT(DT, NSIMD, VEC, none, None, xc, true, "", false) \
  MB_GEMV_NT(DT, NSIMD, VEC, ab, Bias, xc, true, "", false)

#define MB_GEMV_T_C(DT, NSIMD, VEC)                \
  MB_GEMV_T(DT, NSIMD, VEC, none, None, "", false) \
  MB_GEMV_T(DT, NSIMD, VEC, ab, Bias, "", false)

#define MB_GEMV_NT_SK(DT, NSIMD, EN, EV)                                                                            \
  template [[host_name("gemv_nt_sk_" #DT "_" #NSIMD "_" #EN)]] kernel void gemv_nt_sk<DT, NSIMD, GemmEpilogue::EV>( \
      device const DT*,                                                                                             \
      device const DT*,                                                                                             \
      device DT*,                                                                                                   \
      constant GemvDims&,                                                                                           \
      device const DT*,                                                                                             \
      constant ::c10::metal::array<float, 2>&,                                                                      \
      uint3,                                                                                                        \
      uint,                                                                                                         \
      uint);
#define MB_GEMV_NT_SK_E(DT, NSIMD)     \
  MB_GEMV_NT_SK(DT, NSIMD, none, None) \
  MB_GEMV_NT_SK(DT, NSIMD, ab, Bias)

// fp32 t: nsimd tiers {4, 8, 16, 32} at vec 2 (clamped to 1), scalar columns
// {32, 1}; nt: nsimd {1, 2, 4, 16} at vec 4 (clamped to 2/1), plus nt_sk;
// t2d at (16,4), (16,8).
#define MB_GEMV_FLOAT(DT)  \
  MB_GEMV_T_E(DT, 4, 1)    \
  MB_GEMV_T_E(DT, 8, 1)    \
  MB_GEMV_T_E(DT, 16, 1)   \
  MB_GEMV_T_E(DT, 32, 1)   \
  MB_GEMV_T_E(DT, 4, 2)    \
  MB_GEMV_T_E(DT, 8, 2)    \
  MB_GEMV_T_E(DT, 16, 2)   \
  MB_GEMV_T_E(DT, 32, 2)   \
  MB_GEMV_NT_E1(DT, 4)     \
  MB_GEMV_NT_E1(DT, 16)    \
  MB_GEMV_NT_EV(DT, 4, 2)  \
  MB_GEMV_NT_EV(DT, 16, 2) \
  MB_GEMV_NT_XC(DT, 1, 4)  \
  MB_GEMV_NT_XC(DT, 2, 4)  \
  MB_GEMV_NT_EV(DT, 4, 4)  \
  MB_GEMV_NT_EV(DT, 16, 4) \
  MB_GEMV_NT_SK_E(DT, 4)   \
  MB_GEMV_T2D_E(DT, 16, 4) \
  MB_GEMV_T2D_E(DT, 16, 8)

// half/bf16 t: nsimd {16, 32} at vec 2 (clamped to 1) plus 8-byte {16, 4};
// nt: nsimd {1, 2, 4, 8} at vec 8 (clamped to 4/2/1), plus nt_sk; t2d at (16,4), (16,8).
#define MB_GEMV_LP(DT)     \
  MB_GEMV_T_E(DT, 16, 1)   \
  MB_GEMV_T_E(DT, 32, 1)   \
  MB_GEMV_T_E(DT, 16, 2)   \
  MB_GEMV_T_E(DT, 32, 2)   \
  MB_GEMV_T_C(DT, 16, 4)   \
  MB_GEMV_NT_E1(DT, 4)     \
  MB_GEMV_NT_E1(DT, 8)     \
  MB_GEMV_NT_EV(DT, 4, 2)  \
  MB_GEMV_NT_EV(DT, 4, 4)  \
  MB_GEMV_NT_XC(DT, 1, 8)  \
  MB_GEMV_NT_XC(DT, 2, 8)  \
  MB_GEMV_NT_EV(DT, 4, 8)  \
  MB_GEMV_NT_EV(DT, 8, 2)  \
  MB_GEMV_NT_EV(DT, 8, 4)  \
  MB_GEMV_NT_EV(DT, 8, 8)  \
  MB_GEMV_NT_SK_E(DT, 4)   \
  MB_GEMV_T2D_E(DT, 16, 4) \
  MB_GEMV_T2D_E(DT, 16, 8)

// Apple7/Apple8 multi-row gemv_nt: {4, 4} up to 4 rows, {4, 2} up to 8 rows.
#define MB_GEMV_NT_RN(DT, NSIMD, VEC, EN, EV, XN, XV, RN)                                                \
  template [[host_name("gemv_nt_" #DT "_" #NSIMD "_" #VEC "_" #EN "_" #XN "_r" #RN)]] kernel void        \
  gemv_nt<DT, NSIMD, VEC, GemmEpilogue::EV, XV, false, int, RN>(device const DT*,                        \
                                                                device const DT*,                        \
                                                                device DT*,                              \
                                                                constant GemvDims&,                      \
                                                                device const DT*,                        \
                                                                constant ::c10::metal::array<float, 2>&, \
                                                                uint3,                                   \
                                                                uint,                                    \
                                                                uint);

MB_GEMV_FLOAT(float)
MB_GEMV_LP(half)
MB_GEMV_LP(bfloat)

#define MB_GEMV_NT_RN_E(DT, NSIMD, VEC, RN)                \
  MB_GEMV_NT_RN(DT, NSIMD, VEC, none, None, xs, false, RN) \
  MB_GEMV_NT_RN(DT, NSIMD, VEC, ab, Bias, xs, false, RN)   \
  MB_GEMV_NT_RN(DT, NSIMD, VEC, none, None, xc, true, RN)  \
  MB_GEMV_NT_RN(DT, NSIMD, VEC, ab, Bias, xc, true, RN)

MB_GEMV_NT_RN_E(bfloat, 4, 4, 4)
MB_GEMV_NT_RN_E(bfloat, 4, 2, 8)
MB_GEMV_NT_RN_E(half, 4, 4, 4)

#define MB_GEMV_ROWS(DT, NSIMD, VEC, RN, EN, EV)                                           \
  template [[host_name("gemv_rows_" #DT "_" #NSIMD "_" #RN "_" #EN)]] kernel void          \
  gemv_rows<DT, NSIMD, VEC, RN, GemmEpilogue::EV>(device const DT*,                        \
                                                  device const DT*,                        \
                                                  device DT*,                              \
                                                  constant GemvDims&,                      \
                                                  device const DT*,                        \
                                                  constant ::c10::metal::array<float, 2>&, \
                                                  uint3,                                   \
                                                  uint,                                    \
                                                  uint);

#define MB_GEMV_ROWS_E(DT, NSIMD, VEC, RN)     \
  MB_GEMV_ROWS(DT, NSIMD, VEC, RN, none, None) \
  MB_GEMV_ROWS(DT, NSIMD, VEC, RN, ab, Bias)

MB_GEMV_ROWS_E(bfloat, 4, 8, 2)
MB_GEMV_ROWS_E(bfloat, 4, 8, 4)
MB_GEMV_ROWS_E(half, 4, 8, 2)
MB_GEMV_ROWS_E(half, 4, 8, 4)
MB_GEMV_ROWS_E(float, 4, 4, 2)
MB_GEMV_ROWS_E(float, 4, 4, 4)

#define MB_GEMV_T2D_RN(DT, NSIMD, KQ, EN, EV, RN)                                                         \
  template [[host_name("gemv_t2d_" #DT "_" #NSIMD "_" #KQ "_" #EN "_r" #RN)]]                             \
  kernel void gemv_t2d<DT, NSIMD, KQ, GemmEpilogue::EV, int, RN>(device const DT*,                        \
                                                                 device const DT*,                        \
                                                                 device DT*,                              \
                                                                 constant GemvDims&,                      \
                                                                 device const DT*,                        \
                                                                 constant ::c10::metal::array<float, 2>&, \
                                                                 uint3,                                   \
                                                                 uint,                                    \
                                                                 uint);
#define MB_GEMV_T2D_RN_E(DT, NSIMD, KQ, RN)     \
  MB_GEMV_T2D_RN(DT, NSIMD, KQ, none, None, RN) \
  MB_GEMV_T2D_RN(DT, NSIMD, KQ, ab, Bias, RN)

MB_GEMV_T2D_RN_E(float, 16, 4, 2)
MB_GEMV_T2D_RN_E(float, 16, 4, 4)
MB_GEMV_T2D_RN_E(half, 16, 8, 2)
MB_GEMV_T2D_RN_E(half, 16, 8, 4)
MB_GEMV_T2D_RN_E(bfloat, 16, 8, 2)
MB_GEMV_T2D_RN_E(bfloat, 16, 8, 4)

// 64-bit-index variants for operands whose element offsets overflow int32.
#define MB_GEMV_T_I64(DT, NSIMD, VEC, EN, EV, SN, SV)                                         \
  template[[host_name("gemv_t_" #DT "_" #NSIMD "_" #VEC "_" #EN SN "_i64")]] kernel void      \
  gemv_t<DT, NSIMD, VEC, GemmEpilogue::EV, SV, long>(device const DT*,                        \
                                                     device const DT*,                        \
                                                     device DT*,                              \
                                                     constant GemvDims&,                      \
                                                     device const DT*,                        \
                                                     constant ::c10::metal::array<float, 2>&, \
                                                     uint3,                                   \
                                                     uint,                                    \
                                                     uint);
#define MB_GEMV_T_I64_E(DT, NSIMD, VEC)                       \
  MB_GEMV_T_I64(DT, NSIMD, VEC, none, None, "", false)        \
  MB_GEMV_T_I64(DT, NSIMD, VEC, ab, Bias, "", false)          \
  MB_GEMV_T_I64(DT, NSIMD, VEC, none, None, "_strided", true) \
  MB_GEMV_T_I64(DT, NSIMD, VEC, ab, Bias, "_strided", true)

#define MB_GEMV_NT_I64(DT, NSIMD, VEC, EN, EV, XN, XV, SN, SV)                                     \
  template[[host_name("gemv_nt_" #DT "_" #NSIMD "_" #VEC "_" #EN "_" #XN SN "_i64")]] kernel void  \
  gemv_nt<DT, NSIMD, VEC, GemmEpilogue::EV, XV, SV, long>(device const DT*,                        \
                                                          device const DT*,                        \
                                                          device DT*,                              \
                                                          constant GemvDims&,                      \
                                                          device const DT*,                        \
                                                          constant ::c10::metal::array<float, 2>&, \
                                                          uint3,                                   \
                                                          uint,                                    \
                                                          uint);
#define MB_GEMV_NT_I64_E1(DT, NSIMD)                                    \
  MB_GEMV_NT_I64(DT, NSIMD, 1, none, None, xs, false, "", false)        \
  MB_GEMV_NT_I64(DT, NSIMD, 1, ab, Bias, xs, false, "", false)          \
  MB_GEMV_NT_I64(DT, NSIMD, 1, none, None, xs, false, "_strided", true) \
  MB_GEMV_NT_I64(DT, NSIMD, 1, ab, Bias, xs, false, "_strided", true)
#define MB_GEMV_NT_I64_EV(DT, NSIMD, VEC)                                 \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, none, None, xs, false, "", false)        \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, ab, Bias, xs, false, "", false)          \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, none, None, xc, true, "", false)         \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, ab, Bias, xc, true, "", false)           \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, none, None, xs, false, "_strided", true) \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, ab, Bias, xs, false, "_strided", true)   \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, none, None, xc, true, "_strided", true)  \
  MB_GEMV_NT_I64(DT, NSIMD, VEC, ab, Bias, xc, true, "_strided", true)

#define MB_GEMV_I64_LP(DT)    \
  MB_GEMV_T_I64_E(DT, 16, 2)  \
  MB_GEMV_T_I64_E(DT, 16, 1)  \
  MB_GEMV_NT_I64_EV(DT, 8, 8) \
  MB_GEMV_NT_I64_EV(DT, 8, 4) \
  MB_GEMV_NT_I64_EV(DT, 8, 2) \
  MB_GEMV_NT_I64_E1(DT, 8)

MB_GEMV_I64_LP(half)
MB_GEMV_I64_LP(bfloat)
MB_GEMV_T_I64_E(float, 16, 2)
MB_GEMV_T_I64_E(float, 16, 1)
MB_GEMV_NT_I64_EV(float, 8, 4)
MB_GEMV_NT_I64_EV(float, 8, 2)
MB_GEMV_NT_I64_E1(float, 8)
