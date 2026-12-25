// GEMV kernels. Rank-1 (M==1 xor N==1): gemv_t (output along matrix columns,
// simdgroups split K), gemv_t2d (gemv_t with a 2D lane layout and 16-byte
// loads), gemv_nt (one simdgroup per output row) and gemv_nt_sk (one output
// row per threadgroup, simdgroups split K), each instantiated over the
// MB_GEMV_* config matrix for float/half/bfloat. gemv_rows runs 2 to
// kGemvRowsMax rows of x @ W.t(). gemv_t2d can share W across these rows for x @ W.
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

  ACC_T acc0[VEC], acc1[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc0[i] = acc1[i] = (ACC_T)0;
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
// lane loading a full 16-byte vector: up to 8x fewer/wider loads, which holds
// up under reduced GPU clocks. Requires ld and offset VEC-aligned (host
// checks).
template <typename DT, int NSIMD, int KQ, GemmEpilogue EPI, typename ACC_T, typename IDX = int>
kernel void gemv_t2d(device const DT* B [[buffer(0)]],
                     device const DT* x [[buffer(1)]],
                     device DT* y [[buffer(2)]],
                     constant GemvDims& gP [[buffer(3)]],
                     device const DT* bias [[buffer(4)]],
                     constant ::c10::metal::array<float, 2>& alpha_beta [[buffer(5)]],
                     uint3 tgid [[threadgroup_position_in_grid]],
                     uint sgid [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  // Accumulate one dot product per row from the same vector load of B.
  constexpr int rows = sizeof(ACC_T) / sizeof(float);
  // Three rows share the four-row kernel.
  const int count = rows == kGemvRowsMax ? int(gP.rows) : rows;
  const auto load = [&](IDX k) {
    ACC_T values;
    auto xk = reinterpret_cast<thread float*>(&values);
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      xk[r] = x[k * IDX(gP.xs) + min(r, count - 1) * IDX(gP.x_ld)];
    }
    return values;
  };
  constexpr int VEC = kGemvWideLoadBytes / sizeof(DT);
  constexpr int C = ::c10::metal::simdgroup_size / KQ;
  constexpr int BLOCK_N = C * VEC;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  threadgroup ACC_T partials[NSIMD][BLOCK_N + 1];
  const IDX gN = IDX(gP.n), gK = IDX(gP.K), gLdb = IDX(gP.ld);
  const IDX col0 = IDX(tgid.x) * BLOCK_N;
  const int kq = int(lane) / C;
  const int cl = int(lane) % C;
  const IDX n0 = col0 + cl * VEC;
  const IDX kps = (gK + NSIMD - 1) / NSIMD;
  const IDX k_start = IDX(sgid) * kps;
  const IDX k_end = min(gK, k_start + kps);
  ACC_T acc[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    acc[i] = (ACC_T)0;
  }
  if ((n0 + VEC) <= gN) {
#pragma unroll 4
    for (IDX k = k_start + kq; k < k_end; k += KQ) {
      Vec bv = *((const device Vec*)(&B[k * gLdb + n0]));
      ACC_T xk = load(k);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        acc[i] += (ACC_T)bv.v[i] * xk;
      }
    }
  } else {
    for (IDX k = k_start + kq; k < k_end; k += KQ) {
      ACC_T xk = load(k);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        IDX n = n0 + i;
        if (n < gN) {
          acc[i] += (ACC_T)B[k * gLdb + n] * xk;
        }
      }
    }
  }
  // Fold the KQ k-sublanes of each column group (lane stride C).
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    for (uint off = 16; off >= uint(C); off >>= 1) {
      acc[i] += simd_shuffle_down(acc[i], off);
    }
  }
  if (kq == 0) {
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      partials[sgid][cl * VEC + i] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float alpha = alpha_beta[0], beta = alpha_beta[1];
  for (int cc = int(sgid); cc < BLOCK_N; cc += NSIMD) {
    ACC_T v = int(lane) < NSIMD ? partials[lane][cc] : (ACC_T)0;
    v = simd_sum(v);
    const IDX n = col0 + cc;
    if (lane == 0 && n < gN) {
      const auto dots = reinterpret_cast<thread const float*>(&v);
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        if (r < count) {
          y[r * gP.y_ld + n] =
              apply_epilogue<EPI, DT>(dots[r], r, n, bias, IDX(gP.bias_r), IDX(gP.bias_c), alpha, beta);
        }
      }
    }
  }
}

// y = A @ x, A is (M, K) row-major. Each simdgroup owns one row; lanes stride
// K and reduce with simd_sum. XC: x is unit-stride and VEC-aligned.
template <typename DT, int NSIMD, int VEC, GemmEpilogue EPI, bool XC, bool STRIDED = false, typename IDX = int>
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
  ACC_T acc = (ACC_T)0, acc1 = (ACC_T)0;
  IDX k = IDX(lane) * VEC;
  for (; k + 3 * K_STRIDE + VEC <= gK; k += 4 * K_STRIDE) {
    Vec x0 = load_x<DT, VEC, XC>(x, k + 0 * K_STRIDE, gXs);
    Vec x1 = load_x<DT, VEC, XC>(x, k + 1 * K_STRIDE, gXs);
    Vec x2 = load_x<DT, VEC, XC>(x, k + 2 * K_STRIDE, gXs);
    Vec x3 = load_x<DT, VEC, XC>(x, k + 3 * K_STRIDE, gXs);
    Vec a0 = load_matrix<DT, VEC, STRIDED>(Arow, k + 0 * K_STRIDE, gMs);
    Vec a1 = load_matrix<DT, VEC, STRIDED>(Arow, k + 1 * K_STRIDE, gMs);
    Vec a2 = load_matrix<DT, VEC, STRIDED>(Arow, k + 2 * K_STRIDE, gMs);
    Vec a3 = load_matrix<DT, VEC, STRIDED>(Arow, k + 3 * K_STRIDE, gMs);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc = fma((ACC_T)a0.v[i], (ACC_T)x0.v[i], acc);
      acc1 = fma((ACC_T)a1.v[i], (ACC_T)x1.v[i], acc1);
      acc = fma((ACC_T)a2.v[i], (ACC_T)x2.v[i], acc);
      acc1 = fma((ACC_T)a3.v[i], (ACC_T)x3.v[i], acc1);
    }
  }
  for (; k + VEC <= gK; k += K_STRIDE) {
    Vec xv = load_x<DT, VEC, XC>(x, k, gXs);
    Vec av = load_matrix<DT, VEC, STRIDED>(Arow, k, gMs);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc = fma((ACC_T)av.v[i], (ACC_T)xv.v[i], acc);
    }
  }

  ACC_T s = simd_sum(acc + acc1);
  if (lane == 0) {
    for (IDX kk = (gK / VEC) * VEC; kk < gK; ++kk) {
      s = fma((ACC_T)load_matrix_element<DT, STRIDED>(Arow, kk, gMs), (ACC_T)x[kk * gXs], s);
    }
    y[row] = apply_epilogue<EPI, DT, ACC_T>(
        s, row, IDX(0), bias, IDX(gP.bias_r), IDX(gP.bias_c), alpha_beta[0], alpha_beta[1]);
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
  using ACC_T = ::c10::metal::opmath_t<DT>;
  constexpr int VEC = kGemvWideLoadBytes / sizeof(DT);
  constexpr int K_STRIDE = NSIMD * int(::c10::metal::simdgroup_size) * VEC;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  const int gK = int(gP.K), gLda = int(gP.ld);
  const int row = int(tgid.x);
  device const DT* arow = &A[row * gLda];
  ACC_T acc0 = (ACC_T)0, acc1 = (ACC_T)0;
  int k = (int(sgid) * int(::c10::metal::simdgroup_size) + int(lane)) * VEC;
  for (; k + K_STRIDE + VEC <= gK; k += 2 * K_STRIDE) {
    const Vec a0 = load_matrix<DT, VEC, false>(arow, k, 1);
    const Vec a1 = load_matrix<DT, VEC, false>(arow, k + K_STRIDE, 1);
    const Vec x0 = load_x<DT, VEC, true>(x, k, 1);
    const Vec x1 = load_x<DT, VEC, true>(x, k + K_STRIDE, 1);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc0 = fma(ACC_T(a0.v[i]), ACC_T(x0.v[i]), acc0);
      acc1 = fma(ACC_T(a1.v[i]), ACC_T(x1.v[i]), acc1);
    }
  }
  for (; k + VEC <= gK; k += K_STRIDE) {
    const Vec av = load_matrix<DT, VEC, false>(arow, k, 1);
    const Vec xv = load_x<DT, VEC, true>(x, k, 1);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      acc0 = fma(ACC_T(av.v[i]), ACC_T(xv.v[i]), acc0);
    }
  }
  threadgroup ACC_T partials[NSIMD];
  const ACC_T s = simd_sum(acc0 + acc1);
  if (lane == 0) {
    partials[sgid] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgid == 0) {
    ACC_T v = simd_sum(int(lane) < NSIMD ? partials[lane] : (ACC_T)0);
    if (lane == 0) {
      for (int kk = (gK / VEC) * VEC; kk < gK; ++kk) {
        v = fma(ACC_T(arow[kk]), ACC_T(x[kk]), v);
      }
      y[row] = apply_epilogue<EPI, DT, ACC_T>(v, row, 0, bias, int(gP.bias_r), 0, alpha_beta[0], alpha_beta[1]);
    }
  }
}

// y[t] = A @ x[t] for up to RN rows x[t]: A is (N, K) row-major, rows of A
// and of x 16-byte aligned. Each threadgroup owns kGemvRowsCols rows of A,
// split over K by NSIMD simdgroups.
template <typename DT, int NSIMD, int RN, GemmEpilogue EPI>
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
  constexpr int VEC = kGemvWideLoadBytes / sizeof(DT);
  constexpr int cols = kGemvRowsCols;
  constexpr int k_stride = int(::c10::metal::simdgroup_size) * VEC;
  using Vec = ::c10::metal::aligned_vector<DT, VEC>;
  const int gN = int(gP.n), gK = int(gP.K), gLda = int(gP.ld), gRows = int(gP.rows);
  const int n0 = int(tgid.x) * cols;
  const device DT* arow[cols];
#pragma unroll
  for (int c = 0; c < cols; ++c) {
    arow[c] = A + min(n0 + c, gN - 1) * gLda;
  }
  const device DT* xrow[RN];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
    xrow[t] = x + min(t, gRows - 1) * int(gP.x_ld);
  }
  ACC_T acc[RN][cols];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int c = 0; c < cols; ++c) {
      acc[t][c] = (ACC_T)0;
    }
  }
  const bool split = gK <= kGemvRowsSplitBytes / int(sizeof(DT));
  const int k_per_simd = split ? ::c10::metal::ceil_div(gK / VEC, NSIMD) * VEC : k_stride;
  const int k_lo = int(sgid) * k_per_simd, k_hi = split ? min(gK, k_lo + k_per_simd) : gK;
  for (int k = k_lo + int(lane) * VEC; k + VEC <= k_hi; k += split ? k_stride : NSIMD * k_stride) {
    Vec xv[RN];
#pragma unroll
    for (int t = 0; t < RN; ++t) {
      xv[t] = load_x<DT, VEC, true>(xrow[t], k, 1);
    }
#pragma unroll
    for (int c = 0; c < cols; ++c) {
      const Vec av = load_matrix<DT, VEC, false>(arow[c], k, 1);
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
    for (int k = (gK / VEC) * VEC; k < gK; ++k) {
#pragma unroll
      for (int c = 0; c < cols; ++c) {
        const ACC_T av = (ACC_T)arow[c][k];
#pragma unroll
        for (int t = 0; t < RN; ++t) {
          acc[t][c] += av * (ACC_T)xrow[t][k];
        }
      }
    }
  }
  threadgroup ACC_T partials[NSIMD][RN][cols];
#pragma unroll
  for (int t = 0; t < RN; ++t) {
#pragma unroll
    for (int c = 0; c < cols; ++c) {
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
  for (int idx = int(lane); idx < RN * cols; idx += int(::c10::metal::simdgroup_size)) {
    const int t = idx / cols, c = idx % cols, n = n0 + c;
    if (n >= gN || t >= gRows) {
      continue;
    }
    ACC_T s = (ACC_T)0;
#pragma unroll
    for (int g = 0; g < NSIMD; ++g) {
      s += partials[g][t][c];
    }
    y[t * int(gP.y_ld) + n] =
        apply_epilogue<EPI, DT, ACC_T>(s, t, n, bias, int(gP.bias_r), int(gP.bias_c), alpha_beta[0], alpha_beta[1]);
  }
}

// Explicit instantiations (host_name = dispatch key): exactly the configs the
// GemvPolicy can emit, closed under clamp_vec (vec halved when the matrix is
// not vec-aligned) and the T2D/NtSk->Standard misalignment fallbacks.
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

#define MB_GEMV_T2D(DT, NSIMD, KQ, ACC, EN, EV, SUFFIX)                    \
  template[[host_name("gemv_t2d_" #DT "_" #NSIMD "_" #KQ "_" #EN SUFFIX)]] \
      [[kernel]] decltype(gemv_t2d<DT, NSIMD, KQ, GemmEpilogue::EV, ACC>)  \
          gemv_t2d<DT, NSIMD, KQ, GemmEpilogue::EV, ACC>;
#define MB_GEMV_T2D_ACC(DT, NSIMD, KQ, ACC, SUFFIX)   \
  MB_GEMV_T2D(DT, NSIMD, KQ, ACC, none, None, SUFFIX) \
  MB_GEMV_T2D(DT, NSIMD, KQ, ACC, ab, Bias, SUFFIX)
#define MB_GEMV_T2D_E(DT, NSIMD, KQ) MB_GEMV_T2D_ACC(DT, NSIMD, KQ, float, "")
#define MB_GEMV_T2D_ROWS(DT, I, NSIMD, KQ)                                                                        \
  static_assert(kGemvT2dTiles[I].nsimd == NSIMD &&                                                                \
                    kGemvT2dTiles[I].cols * KQ * sizeof(DT) == ::c10::metal::simdgroup_size * kGemvWideLoadBytes, \
                "update the multi-row gemv_t2d instantiations");                                                  \
  MB_GEMV_T2D_ACC(DT, NSIMD, KQ, float2, "_r2")                                                                   \
  MB_GEMV_T2D_ACC(DT, NSIMD, KQ, float4, "_r4")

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
// {32, 1}; nt: nsimd 4 at vec 4 (clamped to 2/1), plus nt_sk; t2d at (16,8).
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
  MB_GEMV_NT_EV(DT, 4, 2)  \
  MB_GEMV_NT_EV(DT, 4, 4)  \
  MB_GEMV_T2D_E(DT, 16, 8) \
  MB_GEMV_NT_SK_E(DT, 4)

// half/bf16 t: nsimd {16, 32} at vec 2 (clamped to 1); nt: nsimd {4, 8} at
// vec 8 (clamped to 4/2/1), plus nt_sk; t2d at (16,4), (16,8).
#define MB_GEMV_LP(DT)     \
  MB_GEMV_T_E(DT, 16, 1)   \
  MB_GEMV_T_E(DT, 32, 1)   \
  MB_GEMV_T_E(DT, 16, 2)   \
  MB_GEMV_T_E(DT, 32, 2)   \
  MB_GEMV_NT_E1(DT, 4)     \
  MB_GEMV_NT_E1(DT, 8)     \
  MB_GEMV_NT_EV(DT, 4, 2)  \
  MB_GEMV_NT_EV(DT, 4, 4)  \
  MB_GEMV_NT_EV(DT, 4, 8)  \
  MB_GEMV_NT_EV(DT, 8, 2)  \
  MB_GEMV_NT_EV(DT, 8, 4)  \
  MB_GEMV_NT_EV(DT, 8, 8)  \
  MB_GEMV_NT_SK_E(DT, 4)   \
  MB_GEMV_T2D_E(DT, 16, 4) \
  MB_GEMV_T2D_E(DT, 16, 8)

MB_GEMV_FLOAT(float)
MB_GEMV_LP(half)
MB_GEMV_LP(bfloat)

static_assert(sizeof(kGemvT2dTiles) / sizeof(kGemvT2dTiles[0]) == 3, "update the multi-row gemv_t2d tiles");
#define MB_GEMV_T2D_ROWS_DT(DT, KQ0, KQ1, KQ2) \
  MB_GEMV_T2D_ROWS(DT, 0, 16, KQ0)             \
  MB_GEMV_T2D_ROWS(DT, 1, 16, KQ1)             \
  MB_GEMV_T2D_ROWS(DT, 2, 8, KQ2)

MB_GEMV_T2D_ROWS_DT(float, 4, 2, 1)
MB_GEMV_T2D_ROWS_DT(half, 8, 4, 2)
MB_GEMV_T2D_ROWS_DT(bfloat, 8, 4, 2)

#define MB_GEMV_ROWS(DT, NSIMD, RN, EN, EV)                                           \
  template [[host_name("gemv_rows_" #DT "_" #NSIMD "_" #RN "_" #EN)]] kernel void     \
  gemv_rows<DT, NSIMD, RN, GemmEpilogue::EV>(device const DT*,                        \
                                             device const DT*,                        \
                                             device DT*,                              \
                                             constant GemvDims&,                      \
                                             device const DT*,                        \
                                             constant ::c10::metal::array<float, 2>&, \
                                             uint3,                                   \
                                             uint,                                    \
                                             uint);

#define MB_GEMV_ROWS_E(DT, NSIMD, RN)     \
  MB_GEMV_ROWS(DT, NSIMD, RN, none, None) \
  MB_GEMV_ROWS(DT, NSIMD, RN, ab, Bias)
// Row counts round up to a power of two, K whole or split across
// kGemvRowsSimdgroups.
#define MB_GEMV_ROWS_DT(DT) \
  MB_GEMV_ROWS_E(DT, 1, 2)  \
  MB_GEMV_ROWS_E(DT, 1, 4)  \
  MB_GEMV_ROWS_E(DT, 4, 2)  \
  MB_GEMV_ROWS_E(DT, 4, 4)
static_assert(kGemvRowsMax == 4 && kGemvRowsSimdgroups == 4, "update the gemv_rows instantiations");

MB_GEMV_ROWS_DT(float)
MB_GEMV_ROWS_DT(half)
MB_GEMV_ROWS_DT(bfloat)

// 64-bit-index variants for operands whose element offsets overflow int32
// (matrix numel > 2^31, or huge view strides). Such matrices are DRAM-bound,
// so the host skips the policy and uses one fixed config per side, closed
// under the alignment clamps: gemv_t {16, 2}, gemv_nt {8, 8} (fp32 {8, 4});
// no t2d or nt_sk.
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
