// Fused SDPA backward: recomputes P = exp(S - lse) block by block.
// delta = rowsum(P * dP) comes from sdpa_backward_dq in fp32, since
// rowsum(dO * O) with a rounded O loses precision in fp16 and bf16.
#pragma once
#include <ATen/native/mps/kernels/PrefillAttention.h>

template <
    bool TRANSPOSED,
    bool HAS_MASK,
    bool DO_CAUSAL,
    typename MaskType,
    typename Tile>
METAL_FUNC void backward_mask_scores(
    thread Tile& S,
    const int row0,
    const int col0,
    const int qL,
    const int kL,
    const device MaskType* mask,
    const int64_t mask_q_stride) {
  PREFILL_PRAGMA_UNROLL
  for (short j = 0; j < Tile::kTileCols; j++) {
    PREFILL_PRAGMA_UNROLL
    for (short jj = 0; jj < Tile::MMAFrag_t::kElemCols; jj++) {
      const int r = row0;
      const int c = col0 + j * Tile::kFragCols + jj;
      const int q = TRANSPOSED ? c : r;
      const int k = TRANSPOSED ? r : c;
      auto s = S.frag_at(0, j)[jj];
      if (q >= qL || k >= kL || (DO_CAUSAL && k > q)) {
        s = -INFINITY;
      } else if IF_CONSTEXPR (HAS_MASK) {
        s += mask_log2e(float(mask[q * mask_q_stride + k]));
      }
      S.frag_at(0, j)[jj] = s;
    }
  }
}

template <typename T, int BD, bool HAS_MASK, bool DO_CAUSAL, typename MaskType>
[[kernel,
  max_total_threads_per_threadgroup(
      kBackwardSimdgroups* c10::metal::simdgroup_size)]] void
sdpa_backward_dq(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* lse [[buffer(4)]],
    device float* delta [[buffer(5)]],
    device T* dQ [[buffer(6)]],
    const constant AttnBackwardParams* params [[buffer(7)]],
    const constant PrefillAttnMaskParams* mask_params [[buffer(8)]],
    const device MaskType* mask [[buffer(9)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using AccumType = c10::metal::accum_t<T>;
  using Frag = BaseMMAFrag<AccumType, 8, 8>;
  constexpr int kThreads = kBackwardSimdgroups * c10::metal::simdgroup_size;
  constexpr int BQ = kBackwardBlock;
  constexpr int BK = backward_staged_rows(BD, sizeof(T));
  constexpr int TD = BD / 8;
  constexpr int TK = BK / 8;
  constexpr short LD = BD + 16 / sizeof(T);

  const int qL = params->qL, kL = params->kL;
  const int b = tid.z, h = tid.y, q0 = tid.x * BQ;
  if (q0 >= qL) {
    return;
  }
  const int hk = h / params->gqa_factor;
  const int q_rows = min(BQ, qL - q0);
  Q += b * params->Q_strides[0] + h * params->Q_strides[1] +
      q0 * params->Q_strides[2];
  dO += b * params->dO_strides[0] + h * params->dO_strides[1] +
      q0 * params->dO_strides[2];
  K += b * params->K_strides[0] + hk * params->K_strides[1];
  V += b * params->V_strides[0] + hk * params->V_strides[1];
  const ulong row_base = (ulong(b) * params->H + h) * qL;
  dQ += (row_base + q0) * BD;
  if IF_CONSTEXPR (HAS_MASK) {
    mask += b * mask_params->M_strides[0] + h * mask_params->M_strides[1];
  }

  threadgroup T smem[2 * BK * LD];
  threadgroup T* Ks = smem;
  threadgroup T* Vs = smem + BK * LD;

  const short2 coord = Frag::get_coord(simd_lane_id);
  const short sm = coord.y, sn = coord.x;
  const short tm = 8 * simd_group_id;

  MMATile<AccumType, 1, TD, Frag> Qt, dOt, dQt, PKt;
  {
    BlockLoaderT<T, BQ, BD, LD, 1, kThreads> loader(
        int(params->Q_strides[2]), smem, simd_group_id, simd_lane_id);
    loader.seek(Q);
    loader.load(short2(BD, q_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Qt.template load<T, 1, 1, LD, 1>(&smem[(tm + sm) * LD + sn]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BlockLoaderT<T, BQ, BD, LD, 1, kThreads> loader_do(
        int(params->dO_strides[2]), smem, simd_group_id, simd_lane_id);
    loader_do.seek(dO);
    loader_do.load(short2(BD, q_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dOt.template load<T, 1, 1, LD, 1>(&smem[(tm + sm) * LD + sn]);
  }
  dQt.clear();
  PKt.clear();

  // An infinite lse zeroes the weights of padding rows. The lse of a row masked
  // with finfo.min saturates like the mask does, or P would be infinite.
  const int row = q0 + tm + sm;
  const float lse2 = row < qL ? mask_log2e(lse[row_base + row]) : INFINITY;
  float row_delta = 0.0f;
  const AccumType scale2 = params->scale * M_LOG2E_F;

  using KVLoader = BlockLoaderT<T, BK, BD, LD, 1, kThreads>;
  KVLoader loader_k(int(params->K_strides[2]), Ks, simd_group_id, simd_lane_id);
  KVLoader loader_v(int(params->V_strides[2]), Vs, simd_group_id, simd_lane_id);

  int kb_end = c10::metal::ceil_div(kL, BK);
  if IF_CONSTEXPR (DO_CAUSAL) {
    kb_end = min(kb_end, c10::metal::ceil_div(q0 + q_rows, BK));
  }
  MMATile<AccumType, 1, TK, Frag> St, dPt, Bt;
  MMATile<AccumType, 1, TD, Frag> Kr;
  for (int kb = 0; kb < kb_end; kb++) {
    const int k0 = kb * BK;
    const int k_rows = min(BK, kL - k0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_k.seek(K + k0 * params->K_strides[2]);
    loader_k.load(short2(BD, k_rows));
    loader_v.seek(V + k0 * params->V_strides[2]);
    loader_v.load(short2(BD, k_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    St.clear();
    dPt.clear();
    PREFILL_PRAGMA_UNROLL
    for (short dd = 0; dd < TD; dd++) {
      Bt.template load<T, 1, 1, 1, LD>(&Ks[sn * LD + sm + dd * 8]);
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TK; j++) {
        Frag::mma(
            St.frag_at(0, j),
            Qt.frag_at(0, dd),
            Bt.frag_at(0, j),
            St.frag_at(0, j));
      }
      Bt.template load<T, 1, 1, 1, LD>(&Vs[sn * LD + sm + dd * 8]);
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TK; j++) {
        Frag::mma(
            dPt.frag_at(0, j),
            dOt.frag_at(0, dd),
            Bt.frag_at(0, j),
            dPt.frag_at(0, j));
      }
    }
    PREFILL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(St)::kElemsPerTile; i++) {
      St.val_frags[i / 2][i % 2] *= scale2;
    }
    backward_mask_scores<false, HAS_MASK, DO_CAUSAL>(
        St,
        row,
        k0 + sn,
        qL,
        kL,
        mask,
        HAS_MASK ? mask_params->M_strides[2] : 0);

    // dQ = (P * dP) K - delta * (P K), so delta is only needed at the end.
    PREFILL_PRAGMA_UNROLL
    for (short j = 0; j < TK; j++) {
      PREFILL_PRAGMA_UNROLL
      for (short jj = 0; jj < 2; jj++) {
        const AccumType p = fast::exp2(St.frag_at(0, j)[jj] - lse2);
        const AccumType pdp = p * dPt.frag_at(0, j)[jj];
        row_delta += pdp;
        St.frag_at(0, j)[jj] = p;
        dPt.frag_at(0, j)[jj] = pdp;
      }
    }
    PREFILL_PRAGMA_UNROLL
    for (short j = 0; j < TK; j++) {
      Kr.template load<T, 1, 1, LD, 1>(&Ks[(j * 8 + sm) * LD + sn]);
      PREFILL_PRAGMA_UNROLL
      for (short dd = 0; dd < TD; dd++) {
        Frag::mma(
            dQt.frag_at(0, dd),
            dPt.frag_at(0, j),
            Kr.frag_at(0, dd),
            dQt.frag_at(0, dd));
        Frag::mma(
            PKt.frag_at(0, dd),
            St.frag_at(0, j),
            Kr.frag_at(0, dd),
            PKt.frag_at(0, dd));
      }
    }
  }

  // Lanes differing in bits 0 and 3 hold the same row.
  row_delta += simd_shuffle_xor(row_delta, ushort(1));
  row_delta += simd_shuffle_xor(row_delta, ushort(8));
  if (sn == 0 && row < qL) {
    delta[row_base + row] = row_delta;
  }
  PREFILL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(dQt)::kElemsPerTile; i++) {
    dQt.val_frags[i / 2][i % 2] = params->scale *
        (dQt.val_frags[i / 2][i % 2] - row_delta * PKt.val_frags[i / 2][i % 2]);
  }
  device T* dst = dQ + (tm + sm) * BD + sn;
  if (q_rows < BQ) {
    if (tm + sm < q_rows) {
      dQt.template store_safe<T, 1, 1>(
          dst, BD, short2(BD - sn, q_rows - (tm + sm)));
    }
  } else {
    dQt.template store<T, 1, 1>(dst, BD);
  }
}

template <typename T, int BD, bool HAS_MASK, bool DO_CAUSAL, typename MaskType>
[[kernel,
  max_total_threads_per_threadgroup(
      kBackwardSimdgroups* c10::metal::simdgroup_size)]] void
sdpa_backward_dkdv(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* lse [[buffer(4)]],
    const device float* delta [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device T* dV [[buffer(7)]],
    const constant AttnBackwardParams* params [[buffer(8)]],
    const constant PrefillAttnMaskParams* mask_params [[buffer(9)]],
    const device MaskType* mask [[buffer(10)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using AccumType = c10::metal::accum_t<T>;
  using Frag = BaseMMAFrag<AccumType, 8, 8>;
  constexpr int kThreads = kBackwardSimdgroups * c10::metal::simdgroup_size;
  constexpr int BK = kBackwardBlock;
  constexpr int BQ = backward_staged_rows(BD, sizeof(T));
  constexpr int TD = BD / 8;
  constexpr int TQ = BQ / 8;
  constexpr short LD = BD + 16 / sizeof(T);

  const int qL = params->qL, kL = params->kL, G = params->gqa_factor;
  const int b = tid.z, hk = tid.y, k0 = tid.x * BK;
  if (k0 >= kL) {
    return;
  }
  const int k_rows = min(BK, kL - k0);
  K += b * params->K_strides[0] + hk * params->K_strides[1] +
      k0 * params->K_strides[2];
  V += b * params->V_strides[0] + hk * params->V_strides[1] +
      k0 * params->V_strides[2];
  const ulong kv_base = (ulong(b) * (params->H / G) + hk) * kL + k0;
  dK += kv_base * BD;
  dV += kv_base * BD;

  threadgroup T smem[2 * BQ * LD];
  threadgroup T* Qs = smem;
  threadgroup T* dOs = smem + BQ * LD;
  threadgroup float lse2s[BQ];
  threadgroup float deltas[BQ];

  const short2 coord = Frag::get_coord(simd_lane_id);
  const short sm = coord.y, sn = coord.x;
  const short tm = 8 * simd_group_id;
  const short thread_idx =
      simd_group_id * c10::metal::simdgroup_size + simd_lane_id;

  MMATile<AccumType, 1, TD, Frag> Kt, Vt, dKt, dVt;
  {
    BlockLoaderT<T, BK, BD, LD, 1, kThreads> loader_k(
        int(params->K_strides[2]), smem, simd_group_id, simd_lane_id);
    loader_k.seek(K);
    loader_k.load(short2(BD, k_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Kt.template load<T, 1, 1, LD, 1>(&smem[(tm + sm) * LD + sn]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BlockLoaderT<T, BK, BD, LD, 1, kThreads> loader_v(
        int(params->V_strides[2]), smem, simd_group_id, simd_lane_id);
    loader_v.seek(V);
    loader_v.load(short2(BD, k_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Vt.template load<T, 1, 1, LD, 1>(&smem[(tm + sm) * LD + sn]);
  }
  dKt.clear();
  dVt.clear();

  const int key = k0 + tm + sm;
  const AccumType scale2 = params->scale * M_LOG2E_F;
  const int qb_begin = DO_CAUSAL ? k0 / BQ : 0;
  const int qb_end = c10::metal::ceil_div(qL, BQ);

  using QLoader = BlockLoaderT<T, BQ, BD, LD, 1, kThreads>;
  MMATile<AccumType, 1, TQ, Frag> St, dPt, Bt;
  MMATile<AccumType, 1, TD, Frag> Ar;
  for (int g = 0; g < G; g++) {
    const int h = hk * G + g;
    const device T* Qh =
        Q + b * params->Q_strides[0] + h * params->Q_strides[1];
    const device T* dOh =
        dO + b * params->dO_strides[0] + h * params->dO_strides[1];
    const ulong row_base = (ulong(b) * params->H + h) * qL;
    const device MaskType* mask_h = mask;
    if IF_CONSTEXPR (HAS_MASK) {
      mask_h += b * mask_params->M_strides[0] + h * mask_params->M_strides[1];
    }
    QLoader loader_q(
        int(params->Q_strides[2]), Qs, simd_group_id, simd_lane_id);
    QLoader loader_do(
        int(params->dO_strides[2]), dOs, simd_group_id, simd_lane_id);

    for (int qb = qb_begin; qb < qb_end; qb++) {
      const int q0 = qb * BQ;
      const int q_rows = min(BQ, qL - q0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_q.seek(Qh + q0 * params->Q_strides[2]);
      loader_q.load(short2(BD, q_rows));
      loader_do.seek(dOh + q0 * params->dO_strides[2]);
      loader_do.load(short2(BD, q_rows));
      if (thread_idx < BQ) {
        const int r = q0 + thread_idx;
        lse2s[thread_idx] = r < qL ? mask_log2e(lse[row_base + r]) : INFINITY;
        deltas[thread_idx] = r < qL ? delta[row_base + r] : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      St.clear();
      dPt.clear();
      PREFILL_PRAGMA_UNROLL
      for (short dd = 0; dd < TD; dd++) {
        Bt.template load<T, 1, 1, 1, LD>(&Qs[sn * LD + sm + dd * 8]);
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < TQ; j++) {
          Frag::mma(
              St.frag_at(0, j),
              Kt.frag_at(0, dd),
              Bt.frag_at(0, j),
              St.frag_at(0, j));
        }
        Bt.template load<T, 1, 1, 1, LD>(&dOs[sn * LD + sm + dd * 8]);
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < TQ; j++) {
          Frag::mma(
              dPt.frag_at(0, j),
              Vt.frag_at(0, dd),
              Bt.frag_at(0, j),
              dPt.frag_at(0, j));
        }
      }
      PREFILL_PRAGMA_UNROLL
      for (short i = 0; i < decltype(St)::kElemsPerTile; i++) {
        St.val_frags[i / 2][i % 2] *= scale2;
      }
      backward_mask_scores<true, HAS_MASK, DO_CAUSAL>(
          St,
          key,
          q0 + sn,
          qL,
          kL,
          mask_h,
          HAS_MASK ? mask_params->M_strides[2] : 0);

      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TQ; j++) {
        PREFILL_PRAGMA_UNROLL
        for (short jj = 0; jj < 2; jj++) {
          St.frag_at(0, j)[jj] =
              fast::exp2(St.frag_at(0, j)[jj] - lse2s[j * 8 + sn + jj]);
        }
      }
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TQ; j++) {
        Ar.template load<T, 1, 1, LD, 1>(&dOs[(j * 8 + sm) * LD + sn]);
        PREFILL_PRAGMA_UNROLL
        for (short dd = 0; dd < TD; dd++) {
          Frag::mma(
              dVt.frag_at(0, dd),
              St.frag_at(0, j),
              Ar.frag_at(0, dd),
              dVt.frag_at(0, dd));
        }
      }
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TQ; j++) {
        PREFILL_PRAGMA_UNROLL
        for (short jj = 0; jj < 2; jj++) {
          St.frag_at(0, j)[jj] *=
              dPt.frag_at(0, j)[jj] - deltas[j * 8 + sn + jj];
        }
      }
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < TQ; j++) {
        Ar.template load<T, 1, 1, LD, 1>(&Qs[(j * 8 + sm) * LD + sn]);
        PREFILL_PRAGMA_UNROLL
        for (short dd = 0; dd < TD; dd++) {
          Frag::mma(
              dKt.frag_at(0, dd),
              St.frag_at(0, j),
              Ar.frag_at(0, dd),
              dKt.frag_at(0, dd));
        }
      }
    }
  }

  PREFILL_PRAGMA_UNROLL
  for (short i = 0; i < decltype(dKt)::kElemsPerTile; i++) {
    dKt.val_frags[i / 2][i % 2] *= params->scale;
  }
  device T* dk_dst = dK + (tm + sm) * BD + sn;
  device T* dv_dst = dV + (tm + sm) * BD + sn;
  if (k_rows < BK) {
    if (tm + sm < k_rows) {
      dKt.template store_safe<T, 1, 1>(
          dk_dst, BD, short2(BD - sn, k_rows - (tm + sm)));
      dVt.template store_safe<T, 1, 1>(
          dv_dst, BD, short2(BD - sn, k_rows - (tm + sm)));
    }
  } else {
    dKt.template store<T, 1, 1>(dk_dst, BD);
    dVt.template store<T, 1, 1>(dv_dst, BD);
  }
}

#define instantiate_attn_backward(dtype, bd, hm, dc, mtype)                    \
  instantiate_kernel(                                                          \
      "sdpa_backward_dq_" #dtype "_bd" #bd "_hm" #hm "_dc" #dc "_mask" #mtype, \
      sdpa_backward_dq,                                                        \
      dtype,                                                                   \
      bd,                                                                      \
      hm,                                                                      \
      dc,                                                                      \
      mtype);                                                                  \
  instantiate_kernel(                                                          \
      "sdpa_backward_dkdv_" #dtype "_bd" #bd "_hm" #hm "_dc" #dc               \
      "_mask" #mtype,                                                          \
      sdpa_backward_dkdv,                                                      \
      dtype,                                                                   \
      bd,                                                                      \
      hm,                                                                      \
      dc,                                                                      \
      mtype)

// Keep the tiles in sync with kBackwardTiles in Attention.h and with the head
// dims use_fused_backward in Attention.mm accepts.
#define instantiate_attn_backward_tiles(dtype, hm, dc, mtype) \
  instantiate_attn_backward(dtype, 32, hm, dc, mtype);        \
  instantiate_attn_backward(dtype, 64, hm, dc, mtype);        \
  instantiate_attn_backward(dtype, 72, hm, dc, mtype);        \
  instantiate_attn_backward(dtype, 80, hm, dc, mtype)

#define instantiate_attn_backward_causal(dtype)        \
  instantiate_attn_backward_tiles(dtype, 0, 1, dtype); \
  instantiate_attn_backward(dtype, 96, 0, 1, dtype);   \
  instantiate_attn_backward(dtype, 128, 0, 1, dtype)

#define instantiate_attn_backward_half(dtype)          \
  instantiate_attn_backward_tiles(dtype, 0, 0, dtype); \
  instantiate_attn_backward_tiles(dtype, 1, 0, dtype); \
  instantiate_attn_backward_tiles(dtype, 1, 0, float); \
  instantiate_attn_backward(dtype, 96, 0, 0, dtype);   \
  instantiate_attn_backward(dtype, 96, 1, 0, dtype);   \
  instantiate_attn_backward(dtype, 96, 1, 0, float)

instantiate_attn_backward_causal(half);
instantiate_attn_backward_causal(bfloat);
instantiate_attn_backward_causal(float);
instantiate_attn_backward_half(half);
instantiate_attn_backward_half(bfloat);
instantiate_attn_backward_tiles(float, 0, 0, float);
instantiate_attn_backward_tiles(float, 1, 0, float);
