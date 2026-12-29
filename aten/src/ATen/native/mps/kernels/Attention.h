// Parameters and constants shared by Attention.mm and the attention kernels.
#pragma once
#include <c10/metal/common.h>

// Decode takes up to 8 (kDecodeMaxQueries) query rows. Each row runs on one
// threadgroup of 1024 threads (kDecodeSimdgroups). From 1024 (kTwoPassMinKeys)
// keys and upwards, pass 1 instead runs each row on 32 (kDecodeBlocks)
// threadgroups of 256 threads (kDecode2PassSimdgroups), however many keys there
// are, to fill the GPU at small batch. Pass 2 merges the 32 partial results on
// one threadgroup of 1024 threads.
// DecodeAttention.h instantiates the kernels for each of 32, 64, 96, 128, 256
// and 512 (kDecodeTiles).
// sdpa_vector_wide takes up to 16 (kWideDecodeMaxKeys) keys: each key gets one
// lane of a simdgroup for the softmax and kDecodeSimdgroups / keys simdgroups
// for its QK dot product, two at 16 keys.
C10_METAL_CONSTEXPR int kDecodeMaxQueries = 8;
C10_METAL_CONSTEXPR int kWideDecodeMaxKeys = 16;
C10_METAL_CONSTEXPR int kTwoPassMinKeys = 1024;
C10_METAL_CONSTEXPR int kDecodeSimdgroups = 32;
C10_METAL_CONSTEXPR int kDecodeBlocks = 32;
C10_METAL_CONSTEXPR int kDecode2PassSimdgroups = 8;
C10_METAL_CONSTEXPR ::c10::metal::array<int, 6> kDecodeTiles =
    {32, 64, 96, 128, 256, 512};
static_assert(
    kDecodeSimdgroups * ::c10::metal::simdgroup_size <=
            ::c10::metal::max_threadgroup_size &&
        kDecodeBlocks * ::c10::metal::simdgroup_size <=
            ::c10::metal::max_threadgroup_size,
    "exceeds the Metal threadgroup size limit");
static_assert(
    kWideDecodeMaxKeys <= kDecodeSimdgroups &&
        kWideDecodeMaxKeys <= static_cast<int>(::c10::metal::simdgroup_size),
    "sdpa_vector_wide needs a simdgroup and a simdgroup lane per key");

// Prefill tiles (padded head dims); PrefillAttention.h and MppAttention.h
// instantiate the kernels for each. Head dims above the widest tile run on
// 128 (kChunkTile): the QK dim in 128-wide chunks, V/O in 128-wide column
// slabs. The 256 MPP tile (kMppWideTile) is register-bound on Apple10, where
// the chunked 128 tile runs faster, so it only serves an exact 256 head dim
// on earlier GPUs.
C10_METAL_CONSTEXPR ::c10::metal::array<int, 9> kPrefillTiles =
    {32, 64, 72, 80, 96, 128, 160, 192, 256};
C10_METAL_CONSTEXPR ::c10::metal::array<int, 3> kMppTiles = {64, 96, 128};
C10_METAL_CONSTEXPR int kMppWideTile = 256;
C10_METAL_CONSTEXPR int kChunkTile = 128;

// A prefill threadgroup takes a block of query rows and loops over the keys in
// blocks. It runs 4 (kPrefillSimdgroups) simdgroups, each owning 8 query rows
// on the simdgroup-matrix path or 16 on the MPP path.
// MPP path: 64-row Q blocks (kMppBQ), 32 keys at a time (kMppBK).
C10_METAL_CONSTEXPR int kPrefillSimdgroups = 4;
C10_METAL_CONSTEXPR int kMppBQ = kPrefillSimdgroups * 16;
C10_METAL_CONSTEXPR int kMppBK = 32;
// Simdgroup-matrix path: 32-row Q blocks (prefill_bq), 32 keys at a time
// (prefill_bk). Wide tiles take less so fp32 fits the 32 KB threadgroup memory:
// 16 keys on the 128 tile, 8 keys from 160 up, and 16 rows (2 simdgroups) on
// the 256 tile.
constexpr int prefill_bk(int bd) {
  return bd < 128 ? 32 : bd == 128 ? 16 : 8;
}
constexpr int prefill_simdgroups(int bd) {
  return bd == 256 ? 2 : kPrefillSimdgroups;
}
constexpr int prefill_bq(int bd) {
  return prefill_simdgroups(bd) * 8;
}

struct PrefillAttnParams {
  int B; // batch size
  int H; // number of query heads
  int D; // QK head dim; may exceed the tile width and is then chunked
  int qL; // query sequence length
  int kL; // key sequence length
  int gqa_factor; // num_q_heads / num_kv_heads
  float scale;
  int Dv; // V/O columns assigned to this threadgroup
  // Strides (B, H, L) - element stride in last dim is assumed to be 1.
  // 64-bit: a batch/head stride is a product of the other dimensions and
  // overflows 32 bits on large inputs, and the mask qL stride is multiplied
  // by an absolute query position, reaching qL * kL.
  ::c10::metal::array<int64_t, 3> Q_strides;
  ::c10::metal::array<int64_t, 3> K_strides;
  ::c10::metal::array<int64_t, 3> V_strides;
  ::c10::metal::array<int64_t, 3> O_strides;
};

struct PrefillAttnMaskParams {
  ::c10::metal::array<int64_t, 4> M_strides; // (B, H, qL, kL)
};

C10_METAL_CONSTEXPR ::c10::metal::array<int, 6> kBackwardTiles =
    {32, 64, 72, 80, 96, 128};
C10_METAL_CONSTEXPR int kBackwardSimdgroups = 4;
C10_METAL_CONSTEXPR int kBackwardBlock = kBackwardSimdgroups * 8;
// Two staged blocks must fit in 32 KB of threadgroup memory.
constexpr int backward_staged_rows(int bd, int elem_size) {
  return elem_size == 4 && bd >= 128 ? 16 : 32;
}
struct AttnBackwardParams {
  int B;
  int H;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  ::c10::metal::array<int64_t, 3> Q_strides;
  ::c10::metal::array<int64_t, 3> K_strides;
  ::c10::metal::array<int64_t, 3> V_strides;
  ::c10::metal::array<int64_t, 3> dO_strides;
};
#ifdef __METAL__
// An additive mask enters the exp2 softmax as mask * log2(e). The product
// overflows finite sentinels such as finfo(float32).min to -inf, which would
// zero a fully masked row where the CPU math path (fp32) averages it:
// saturate instead, keeping a true -inf and NaN as they are.
METAL_FUNC float mask_log2e(float m) {
  const float m2 = m * M_LOG2E_F;
  return m2 == -INFINITY && m != -INFINITY ? -FLT_MAX : m2;
}
// Softmax logsumexp of a row from its exp2-domain running max and sum. A fully
// masked row gets +inf, so exp(score - lse) is 0 for it in the backward.
METAL_FUNC float prefill_lse(float max_score2, float sum_score) {
  return max_score2 == -INFINITY
      ? INFINITY
      : (max_score2 + metal::log2(sum_score)) * M_LN2_F;
}
#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>
#endif
