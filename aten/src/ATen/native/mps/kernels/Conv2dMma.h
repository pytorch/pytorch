#pragma once

#include <c10/metal/common.h>

C10_METAL_CONSTEXPR int32_t kConv2dMmaFragment = 8; // pixels and channels of a simdgroup matrix

struct Conv2dMmaParams {
  int32_t C;
  int32_t H;
  int32_t W;
  int32_t O;
  int32_t outH;
  int32_t outW;
  int32_t stride;
  int32_t pad;
  int32_t ksize; // kH == kW
  int32_t taps;
  int32_t blocks; // C / 8 per tap, or ceil(reduction / 8) when folded
  int32_t reduction; // C * taps
  int32_t fragments; // ceil(O / 8), padded to a multiple of TN
  int32_t pixels;
  bool has_bias;
  bool weight_ohwi; // weights are [O][kh][kw][C], not [O][C][kh][kw]
  bool channels_last;
  bool pixel_first; // the grid's x walks the pixel tiles
};

#if defined(__METAL__)
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;
using c10::metal::simdgroup_size;

// A lane of a simdgroup's 8x8 matrix holds elements (ROW, COLUMN) and (ROW, COLUMN + 1).
#define CONV2D_MMA_ROW(lane) (int((lane) >> 1 & 3) + 4 * int((lane) >> 4))
#define CONV2D_MMA_COLUMN(lane) (2 * int((lane) & 1) + 4 * int((lane) >> 3 & 1))

// packed[tap][block][fragment][lane][2]: a lane's pair of B[k][n] = W[8 * fragment + n][8 * block + k][tap].
template <typename T>
kernel void conv2d_mma_pack_weights(device const T* weight [[buffer(0)]],
                                    device T* packed [[buffer(1)]],
                                    constant Conv2dMmaParams& p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
  const int lane = int(gid % simdgroup_size);
  int r = int(gid / simdgroup_size);
  const int n_fragment = r % p.fragments;
  r /= p.fragments;
  const int block = r % p.blocks, tap = r / p.blocks, c = 8 * block + CONV2D_MMA_ROW(lane);
  for (int e = 0; e < 2; ++e) {
    const int o = 8 * n_fragment + CONV2D_MMA_COLUMN(lane) + e;
    T value = T(0);
    if (o < p.O) {
      value = weight[p.weight_ohwi ? (int64_t(o) * p.taps + tap) * p.C + c : (int64_t(o) * p.C + c) * p.taps + tap];
    }
    packed[int64_t(gid) * 2 + e] = value;
  }
}

// A lane's two elements of an A fragment: channels c and c + 1 of pixel i, zero outside the image. Channels-last
// takes them as one 32-bit load; UNGUARDED loads outside the image too and selects after.
#define CONV2D_MMA_LOAD_A(i, frag, blk)                                                                          \
  {                                                                                                              \
    const uint raw = NHWC && UNGUARDED ? *reinterpret_cast<device const uint*>(a_ptr[i] + (blk) * a_block) : 0u; \
    const uint pair = !NHWC ? 0u                                                                                 \
        : UNGUARDED         ? select(0u, raw, inside[i])                                                         \
        : inside[i]         ? *reinterpret_cast<device const uint*>(a_ptr[i] + (blk) * a_block)                  \
                            : 0u;                                                                                        \
    const float raw_lo = !NHWC && UNGUARDED ? float(a_ptr[i][(blk) * a_block]) : 0.0f;                           \
    const float raw_hi = !NHWC && UNGUARDED ? float(a_ptr[i][(blk) * a_block + a_next]) : 0.0f;                  \
    const float lo = NHWC ? as_type<float>(pair << 16)                                                           \
        : UNGUARDED       ? select(0.0f, raw_lo, inside[i])                                                      \
        : inside[i]       ? float(a_ptr[i][(blk) * a_block])                                                     \
                          : 0.0f;                                                                                      \
    const float hi = NHWC ? as_type<float>(pair & 0xFFFF0000u)                                                   \
        : UNGUARDED       ? select(0.0f, raw_hi, inside[i])                                                      \
        : inside[i]       ? float(a_ptr[i][(blk) * a_block + a_next])                                            \
                          : 0.0f;                                                                                      \
    frag.thread_elements()[0] = lo;                                                                              \
    frag.thread_elements()[1] = hi;                                                                              \
  }
#define CONV2D_MMA_LOAD_A_PAIR(i, A0, A1, blk) CONV2D_MMA_LOAD_A(i, A0, blk) CONV2D_MMA_LOAD_A((i) + 1, A1, blk)
#define CONV2D_MMA_LOAD_B(j, frag, bp)                                                        \
  {                                                                                           \
    const uint pair = *reinterpret_cast<device const uint*>((bp) + (j) * 2 * simdgroup_size); \
    frag.thread_elements()[0] = as_type<float>(pair << 16);                                   \
    frag.thread_elements()[1] = as_type<float>(pair & 0xFFFF0000u);                           \
  }
#define CONV2D_MMA_LOAD_B_PAIR(j, B0, B1, bp) CONV2D_MMA_LOAD_B(j, B0, bp) CONV2D_MMA_LOAD_B((j) + 1, B1, bp)
// The A fragments of channel block `blk` and the B fragments at `bp` of a TM x TN tile.
#define CONV2D_MMA_LOAD_FRAGMENTS(A0, A1, A2, A3, B0, B1, B2, B3, blk, bp) \
  CONV2D_MMA_LOAD_A_PAIR(0, A0, A1, blk)                                   \
  if IF_CONSTEXPR (TM > 2) {                                               \
    CONV2D_MMA_LOAD_A_PAIR(2, A2, A3, blk)                                 \
  }                                                                        \
  CONV2D_MMA_LOAD_B_PAIR(0, B0, B1, bp)                                    \
  if IF_CONSTEXPR (TN > 2) {                                               \
    CONV2D_MMA_LOAD_B_PAIR(2, B2, B3, bp)                                  \
  }
#define CONV2D_MMA_QUAD(A0, A1, B0, B1, c00, c01, c10, c11) \
  simdgroup_multiply_accumulate(c00, A0, B0, c00);          \
  simdgroup_multiply_accumulate(c01, A0, B1, c01);          \
  simdgroup_multiply_accumulate(c10, A1, B0, c10);          \
  simdgroup_multiply_accumulate(c11, A1, B1, c11);
#define CONV2D_MMA_PRODUCTS(A0, A1, A2, A3, B0, B1, B2, B3)     \
  CONV2D_MMA_QUAD(A0, A1, B0, B1, acc00, acc01, acc10, acc11)   \
  if IF_CONSTEXPR (TN > 2) {                                    \
    CONV2D_MMA_QUAD(A0, A1, B2, B3, acc02, acc03, acc12, acc13) \
  }                                                             \
  if IF_CONSTEXPR (TM > 2) {                                    \
    CONV2D_MMA_QUAD(A2, A3, B0, B1, acc20, acc21, acc30, acc31) \
  }                                                             \
  if IF_CONSTEXPR (TM > 2 && TN > 2) {                          \
    CONV2D_MMA_QUAD(A2, A3, B2, B3, acc22, acc23, acc32, acc33) \
  }
// Outputs o and o + 1 (when `pair`) of a pixel: [pixel][channel] channels-last, [channel][pixel] otherwise.
#define CONV2D_MMA_STORE(i, j, frag)                                                                                 \
  {                                                                                                                  \
    const int pixel = (tile_m + (i)) * 8 + row, o = (tile_n + (j)) * 8 + column;                                     \
    if (pixel < p.pixels && o < p.O) {                                                                               \
      const auto e = frag.thread_elements();                                                                         \
      const float bias0 = p.has_bias ? float(bias[o]) : 0.0f;                                                        \
      const bool pair = o + 1 < p.O;                                                                                 \
      const float bias1 = p.has_bias && pair ? float(bias[o + 1]) : 0.0f;                                            \
      device bfloat* dst = NHWC ? output + int64_t(pixel) * p.O + o : output;                                        \
      if (NHWC && pair && (p.O & 1) == 0) {                                                                          \
        *reinterpret_cast<device vec<bfloat, 2>*>(dst) = vec<bfloat, 2>(bfloat(e[0] + bias0), bfloat(e[1] + bias1)); \
      } else {                                                                                                       \
        (NHWC ? dst : output + (int64_t(o) * out_plane + pixel))[0] = bfloat(e[0] + bias0);                          \
        if (pair) {                                                                                                  \
          (NHWC ? dst + 1 : output + (int64_t(o + 1) * out_plane + pixel))[0] = bfloat(e[1] + bias1);                \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
  }
#define CONV2D_MMA_STORE_QUAD(i, j, f00, f01, f10, f11) \
  CONV2D_MMA_STORE(i, j, f00)                           \
  CONV2D_MMA_STORE(i, (j) + 1, f01)                     \
  CONV2D_MMA_STORE((i) + 1, j, f10)                     \
  CONV2D_MMA_STORE((i) + 1, (j) + 1, f11)

template <int TM, int TN, bool NHWC, bool UNGUARDED, int KSTEP>
kernel void conv2d_mma(device const bfloat* input [[buffer(0)]],
                       device const bfloat* weight [[buffer(1)]],
                       device const bfloat* bias [[buffer(2)]],
                       device bfloat* output [[buffer(3)]],
                       constant Conv2dMmaParams& p [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  static_assert((TM == 2 || TM == 4) && (TN == 2 || TN == 4) && (KSTEP == 1 || KSTEP == 2), "fragment tile");
  const int row = CONV2D_MMA_ROW(lane), column = CONV2D_MMA_COLUMN(lane);
  const int tile_m = int(p.pixel_first ? tg.x : tg.y) * TM, tile_n = int(p.pixel_first ? tg.y : tg.x) * TN;
  const int plane = p.H * p.W;

  int h0[TM], w0[TM];
  bool valid[TM];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int pixel = (tile_m + i) * 8 + row;
    valid[i] = pixel < p.pixels;
    const int oh = (valid[i] ? pixel : 0) / p.outW;
    h0[i] = oh * p.stride - p.pad;
    w0[i] = ((valid[i] ? pixel : 0) - oh * p.outW) * p.stride - p.pad;
  }

  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
  simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);
  simdgroup_float8x8 acc20(0.0f), acc21(0.0f), acc22(0.0f), acc23(0.0f);
  simdgroup_float8x8 acc30(0.0f), acc31(0.0f), acc32(0.0f), acc33(0.0f);
  const int a_block = NHWC ? 8 : 8 * plane, a_next = NHWC ? 1 : plane;

  const int ksize = p.ksize;
  for (int tap = 0; tap < ksize * ksize; ++tap) {
    const int kh = tap / ksize, kw = tap - kh * ksize;
    device const bfloat* a_ptr[TM];
    bool inside[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int h = h0[i] + kh, w = w0[i] + kw;
      inside[i] = valid[i] && h >= 0 && h < p.H && w >= 0 && w < p.W;
      a_ptr[i] = input +
          (inside[i] ? (NHWC ? (int64_t(h) * p.W + w) * p.C + column : int64_t(column) * plane + int64_t(h) * p.W + w)
                     : 0);
    }
    device const bfloat* b_ptr =
        weight + ((int64_t(tap) * p.blocks * p.fragments + tile_n) * simdgroup_size + int64_t(lane)) * 2;
    for (int block = 0; block < p.blocks;
         block += KSTEP, b_ptr += int64_t(p.fragments) * (2 * simdgroup_size * KSTEP)) {
      const bool second = KSTEP == 2 && block + 1 < p.blocks;
      device const bfloat* b_next = b_ptr + (second ? int64_t(p.fragments) * (2 * simdgroup_size) : 0);
      const int next = second ? block + 1 : block;
      simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
      CONV2D_MMA_LOAD_FRAGMENTS(a0, a1, a2, a3, b0, b1, b2, b3, block, b_ptr)
      if IF_CONSTEXPR (KSTEP == 2) {
        CONV2D_MMA_LOAD_FRAGMENTS(c0, c1, c2, c3, d0, d1, d2, d3, next, b_next)
      }
      CONV2D_MMA_PRODUCTS(a0, a1, a2, a3, b0, b1, b2, b3)
      if (second) {
        CONV2D_MMA_PRODUCTS(c0, c1, c2, c3, d0, d1, d2, d3)
      }
    }
  }

  const int64_t out_plane = int64_t(p.outH) * p.outW;
  CONV2D_MMA_STORE_QUAD(0, 0, acc00, acc01, acc10, acc11)
  if IF_CONSTEXPR (TN > 2) {
    CONV2D_MMA_STORE_QUAD(0, 2, acc02, acc03, acc12, acc13)
  }
  if IF_CONSTEXPR (TM > 2) {
    CONV2D_MMA_STORE_QUAD(2, 0, acc20, acc21, acc30, acc31)
  }
  if IF_CONSTEXPR (TM > 2 && TN > 2) {
    CONV2D_MMA_STORE_QUAD(2, 2, acc22, acc23, acc32, acc33)
  }
}

constant constexpr uint kConv2dMmaNoTap = 0xFFFFFFFFu; // a (kh, kw) that fails every range check
constant constexpr int kConv2dMmaNoRow = -(1 << 20); // an input row that fails them for every tap

// packed[block][fragment][lane][2] over k = 8 * block + row; table[k] = {input offset in the window, kh << 16 | kw}.
template <typename T>
kernel void conv2d_mma_folded_pack(device const T* weight [[buffer(0)]],
                                   device T* packed [[buffer(1)]],
                                   device uint* table [[buffer(2)]],
                                   constant Conv2dMmaParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  const int lane = int(gid % simdgroup_size), r = int(gid / simdgroup_size), n_fragment = r % p.fragments;
  const int k = 8 * (r / p.fragments) + CONV2D_MMA_ROW(lane), ksize = p.ksize;
  const bool inside_k = k < p.reduction;
  int c = 0, kh = 0, kw = 0;
  if (inside_k) {
    int tap;
    if (p.channels_last) {
      tap = k / p.C;
      c = k - tap * p.C;
    } else {
      c = k / p.taps;
      tap = k - c * p.taps;
    }
    kh = tap / ksize;
    kw = tap - kh * ksize;
  }
  if (n_fragment == 0 && CONV2D_MMA_COLUMN(lane) == 0) {
    table[2 * k] = uint(p.channels_last ? (kh * p.W + kw) * p.C + c : c * (p.H * p.W) + kh * p.W + kw);
    table[2 * k + 1] = inside_k ? (uint(kh) << 16) | uint(kw) : kConv2dMmaNoTap;
  }
  for (int e = 0; e < 2; ++e) {
    const int o = 8 * n_fragment + CONV2D_MMA_COLUMN(lane) + e;
    T value = T(0);
    if (o < p.O && inside_k) {
      value = weight[p.weight_ohwi ? (int64_t(o) * p.taps + kh * ksize + kw) * p.C + c
                                   : (int64_t(o) * p.C + c) * p.taps + kh * ksize + kw];
    }
    packed[int64_t(gid) * 2 + e] = value;
  }
}

// 16 channel rows of 16 pixels, padded to 24: rows stay 16-byte aligned and a fragment's lanes store to distinct banks.
constant constexpr int kConv2dMmaTileRows = 16;
constant constexpr int kConv2dMmaTileStride = 24;

inline float2 conv2d_mma_bias(device const bfloat* bias, constant Conv2dMmaParams& p, int o) {
  return p.has_bias ? float2(o < p.O ? float(bias[o]) : 0.0f, o + 1 < p.O ? float(bias[o + 1]) : 0.0f) : float2(0.0f);
}

template <int TN>
inline void conv2d_mma_stage(threadgroup bfloat* tile,
                             simdgroup_float8x8 f,
                             int row,
                             int col,
                             int i,
                             int j,
                             float2 b,
                             bool_constant<true>) {
  const auto e = f.thread_elements();
  *reinterpret_cast<threadgroup vec<bfloat, 2>*>(tile + (i * 8 + row) * (8 * TN + 8) + j * 8 + col) =
      vec<bfloat, 2>(bfloat(e[0] + b.x), bfloat(e[1] + b.y));
}

template <int TN>
inline void conv2d_mma_stage(threadgroup bfloat* tile,
                             simdgroup_float8x8 f,
                             int row,
                             int col,
                             int i,
                             int j,
                             float2 b,
                             bool_constant<false>) {
  const auto e = f.thread_elements();
  tile[(j * 8 + col) * kConv2dMmaTileStride + i * 8 + row] = bfloat(e[0] + b.x);
  tile[(j * 8 + col + 1) * kConv2dMmaTileStride + i * 8 + row] = bfloat(e[1] + b.y);
}

// A staged tile into the channels-last output ([pixel][channel]), once all its passes are staged.
template <int TN>
inline void conv2d_mma_flush(threadgroup bfloat* tile,
                             device bfloat* output,
                             int o_fragment,
                             int pixel_fragment,
                             uint lane,
                             constant Conv2dMmaParams& p,
                             bool_constant<true>) {
  constexpr int stride = 8 * TN + 8;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int o_base = o_fragment * 8, pixel_base = pixel_fragment * 8;
  if ((p.O & 7) == 0) {
    for (int idx = int(lane); idx < 16 * TN; idx += int(simdgroup_size)) {
      const int fr = idx / TN, fc = idx - fr * TN;
      const int pixel = pixel_base + fr, o = o_base + 8 * fc;
      if (pixel < p.pixels && o < p.O) {
        *reinterpret_cast<device uint4*>(output + int64_t(pixel) * p.O + o) =
            *reinterpret_cast<threadgroup const uint4*>(tile + fr * stride + 8 * fc);
      }
    }
  } else {
    for (int idx = int(lane); idx < 16 * 8 * TN; idx += int(simdgroup_size)) {
      const int fr = idx / (8 * TN), col = idx - fr * (8 * TN);
      const int pixel = pixel_base + fr, o = o_base + col;
      if (pixel < p.pixels && o < p.O) {
        output[int64_t(pixel) * p.O + o] = tile[fr * stride + col];
      }
    }
  }
}

// Into the NCHW output ([channel][pixel]), between two passes that reuse the staging tile.
template <int TN>
inline void conv2d_mma_flush(threadgroup bfloat* tile,
                             device bfloat* output,
                             int o_fragment,
                             int pixel_fragment,
                             uint lane,
                             constant Conv2dMmaParams& p,
                             bool_constant<false>) {
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int o_base = o_fragment * 8, pixel_base = pixel_fragment * 8;
  const int64_t plane = p.pixels;
  if ((p.pixels & 7) == 0) {
    const int fr = int(lane) >> 1, px = pixel_base + 8 * int(lane & 1);
    if (o_base + fr < p.O && px < p.pixels) {
      *reinterpret_cast<device uint4*>(output + (o_base + fr) * plane + px) =
          *reinterpret_cast<threadgroup const uint4*>(tile + fr * kConv2dMmaTileStride + 8 * int(lane & 1));
    }
  } else {
    for (int idx = int(lane); idx < kConv2dMmaTileRows * 16; idx += int(simdgroup_size)) {
      const int fr = idx >> 4, col = idx & 15;
      if (o_base + fr < p.O && pixel_base + col < p.pixels) {
        output[(o_base + fr) * plane + pixel_base + col] = tile[fr * kConv2dMmaTileStride + col];
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

#define CONV2D_MMA_GATHER_A(i, frag)                                             \
  {                                                                              \
    const int h_lo = h0[i] + int(e.y >> 16), w_lo = w0[i] + int(e.y & 0xFFFFu);  \
    const int h_hi = h0[i] + int(e.w >> 16), w_hi = w0[i] + int(e.w & 0xFFFFu);  \
    const bool in_lo = uint(h_lo) < uint(p.H) && uint(w_lo) < uint(p.W);         \
    const bool in_hi = uint(h_hi) < uint(p.H) && uint(w_hi) < uint(p.W);         \
    frag.thread_elements()[0] = in_lo ? float(input[base[i] + int(e.x)]) : 0.0f; \
    frag.thread_elements()[1] = in_hi ? float(input[base[i] + int(e.z)]) : 0.0f; \
  }
#define CONV2D_MMA_PASS(j, f00, f10, f01, f11)                                                          \
  {                                                                                                     \
    const float2 bias_j = conv2d_mma_bias(bias, p, (tile_n + (j)) * 8 + column);                        \
    const float2 bias_k = conv2d_mma_bias(bias, p, (tile_n + (j) + 1) * 8 + column);                    \
    conv2d_mma_stage<TN>(tile, f00, row, column, 0, NHWC ? (j) : 0, bias_j, bool_constant<NHWC>{});     \
    conv2d_mma_stage<TN>(tile, f10, row, column, 1, NHWC ? (j) : 0, bias_j, bool_constant<NHWC>{});     \
    conv2d_mma_stage<TN>(tile, f01, row, column, 0, NHWC ? (j) + 1 : 1, bias_k, bool_constant<NHWC>{}); \
    conv2d_mma_stage<TN>(tile, f11, row, column, 1, NHWC ? (j) + 1 : 1, bias_k, bool_constant<NHWC>{}); \
    if IF_CONSTEXPR (!NHWC) {                                                                           \
      conv2d_mma_flush<TN>(tile, output, tile_n + (j), tile_m, lane, p, bool_constant<NHWC>{});         \
    }                                                                                                   \
  }

template <int TN, bool NHWC>
kernel void conv2d_mma_folded(device const bfloat* input [[buffer(0)]],
                              device const bfloat* weight [[buffer(1)]],
                              device const bfloat* bias [[buffer(2)]],
                              device bfloat* output [[buffer(3)]],
                              constant Conv2dMmaParams& p [[buffer(4)]],
                              device const uint* table [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  static_assert(TN == 2 || TN == 4, "fragment tile");
  threadgroup uint4 tile_storage[(NHWC ? 16 * (8 * TN + 8) : kConv2dMmaTileRows * kConv2dMmaTileStride) / 8];
  threadgroup bfloat* tile = reinterpret_cast<threadgroup bfloat*>(tile_storage);
  const int row = CONV2D_MMA_ROW(lane), column = CONV2D_MMA_COLUMN(lane);
  const int tile_m = int(NHWC ? tg.y : tg.x) * 2, tile_n = int(NHWC ? tg.x : tg.y) * TN;

  int h0[2], w0[2], base[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int pixel = (tile_m + i) * 8 + row;
    const bool valid = pixel < p.pixels;
    const int oh = (valid ? pixel : 0) / p.outW;
    h0[i] = valid ? oh * p.stride - p.pad : kConv2dMmaNoRow;
    w0[i] = ((valid ? pixel : 0) - oh * p.outW) * p.stride - p.pad;
    base[i] = !valid ? 0 : NHWC ? (h0[i] * p.W + w0[i]) * p.C : h0[i] * p.W + w0[i];
  }

  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
  simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

  device const bfloat* b_ptr = weight + (int64_t(tile_n) * simdgroup_size + int64_t(lane)) * 2;
  device const uint4* t_ptr = reinterpret_cast<device const uint4*>(table) + (column >> 1);
  for (int block = 0; block < p.blocks; ++block, b_ptr += int64_t(p.fragments) * (2 * simdgroup_size), t_ptr += 4) {
    const uint4 e = *t_ptr; // table[k] and table[k + 1] of k = 8 * block + column
    simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
    CONV2D_MMA_GATHER_A(0, a0)
    CONV2D_MMA_GATHER_A(1, a1)
    CONV2D_MMA_LOAD_B_PAIR(0, b0, b1, b_ptr)
    if IF_CONSTEXPR (TN > 2) {
      CONV2D_MMA_LOAD_B_PAIR(2, b2, b3, b_ptr)
    }
    CONV2D_MMA_QUAD(a0, a1, b0, b1, acc00, acc01, acc10, acc11)
    if IF_CONSTEXPR (TN > 2) {
      CONV2D_MMA_QUAD(a0, a1, b2, b3, acc02, acc03, acc12, acc13)
    }
  }

  CONV2D_MMA_PASS(0, acc00, acc10, acc01, acc11)
  if IF_CONSTEXPR (TN > 2) {
    CONV2D_MMA_PASS(2, acc02, acc12, acc03, acc13)
  }
  if IF_CONSTEXPR (NHWC) {
    conv2d_mma_flush<TN>(tile, output, tile_n, tile_m, lane, p, bool_constant<NHWC>{});
  }
}

#define CONV2D_MMA_ARGS \
  device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant Conv2dMmaParams&

#define INSTANTIATE_CONV2D_MMA(TM, TN, NHWC, UNGUARDED, KSTEP, SUFFIX)                       \
  template[[host_name("conv2d_mma_m" #TM "_n" #TN "_h" #NHWC SUFFIX "_bfloat")]] kernel void \
      conv2d_mma<TM, TN, NHWC, UNGUARDED, KSTEP>(CONV2D_MMA_ARGS, uint2, uint);

#define INSTANTIATE_CONV2D_MMA_FOLDED(TN, NHWC)                                                                   \
  template [[host_name("conv2d_mma_folded_n" #TN "_h" #NHWC "_bfloat")]] kernel void conv2d_mma_folded<TN, NHWC>( \
      CONV2D_MMA_ARGS, device const uint*, uint2, uint);

#define INSTANTIATE_CONV2D_MMA_PACK(DT)                                                           \
  template [[host_name("conv2d_mma_pack_weights_" #DT)]] kernel void conv2d_mma_pack_weights<DT>( \
      device const DT*, device DT*, constant Conv2dMmaParams&, uint);                             \
  template [[host_name("conv2d_mma_folded_pack_" #DT)]] kernel void conv2d_mma_folded_pack<DT>(   \
      device const DT*, device DT*, device uint*, constant Conv2dMmaParams&, uint);

#endif // __METAL__
