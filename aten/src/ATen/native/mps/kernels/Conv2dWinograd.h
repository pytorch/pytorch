#pragma once

#include <c10/metal/common.h>

// Each simdgroup owns two of the 16 F(2x2, 3x3) coefficients.
C10_METAL_CONSTEXPR int32_t kConv2dWinogradSimdgroups = 8;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradMinRows = 16;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradWideColumns = 32;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradPretransformedRows = 32;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradIk32SharedBytes = 32768;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradInTile = 4,
                            kConv2dWinogradOutTile = 2; // F(2x2, 3x3): 4x4 patch, 2x2 outputs
C10_METAL_CONSTEXPR int32_t kConv2dWinogradCoefficients = kConv2dWinogradInTile * kConv2dWinogradInTile;
C10_METAL_CONSTEXPR int32_t kConv2dWinogradIkChunk = 8; // input channels per chunk of conv2d_winograd_ik
C10_METAL_CONSTEXPR int32_t kConv2dWinogradIkFewRows = 8; // its tile for up to 8 output channels
C10_METAL_CONSTEXPR int32_t kConv2dWinogradPadColumns = 4; // columns per thread of conv2d_winograd_pad

inline constexpr bool conv2d_winograd_pretransformed(int32_t rows, int32_t columns) {
  return rows == kConv2dWinogradPretransformedRows ||
      (rows == kConv2dWinogradMinRows && columns == kConv2dWinogradWideColumns);
}

// Threads of a conv2d_winograd_ik threadgroup: half the simdgroups for tiles of at most 16 x 16.
inline constexpr int32_t conv2d_winograd_ik_threads(int32_t rows, int32_t columns) {
  const bool small = columns == kConv2dWinogradMinRows && rows <= kConv2dWinogradMinRows;
  return (small ? kConv2dWinogradSimdgroups / 2 : kConv2dWinogradSimdgroups) * c10::metal::simdgroup_size;
}

struct Conv2dWinogradParams {
  int32_t C_in, C_out, H, W, outH, outW, pad;
  int32_t tiles_w, tiles, c_blocks;
  bool has_bias, weight_channels_last;
  float tiles_w_rcp;
  // Border-first tile order: top rows, bottom rows, side tiles of the rows between, interior (row-major).
  int32_t border_tiles, top_tiles, bottom_tiles, side_tiles;
  int32_t interior_row, interior_col, interior_w, bottom_row, right_col;
  float interior_w_rcp;
};

struct Conv2dWinogradPadParams {
  int32_t H, W, Hp, Wp, top, left;
  int32_t row_vectors; // ceil(Wp / 4)
  int32_t count; // planes * Hp * row_vectors
};

struct Conv2dWinogradRepairParams {
  int32_t channels, height, width, pad_height, pad_width;
  bool channels_last, weight_channels_last;
};

#if defined(__METAL__)
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

inline int64_t conv2d_winograd_tap_index(bool ohwi, int channels, int o, int c, int k) {
  return ohwi ? (int64_t(o) * 9 + k) * channels + c : (int64_t(o) * channels + c) * 9 + k;
}

template <typename T>
float conv2d_winograd_repair(float value,
                             float bias,
                             device const T* input,
                             device const T* weight,
                             thread const Conv2dWinogradRepairParams& p,
                             int o,
                             int h,
                             int w) {
  if (isfinite(float(T(value)))) {
    return value;
  }
  float sum = 0.0f;
  for (int c = 0; c < p.channels; ++c) {
    for (int kh = 0; kh < 3; ++kh) {
      const int ih = h + kh - p.pad_height;
      for (int kw = 0; kw < 3; ++kw) {
        const int iw = w + kw - p.pad_width;
        const T x = ih >= 0 && ih < p.height && iw >= 0 && iw < p.width
            ? input[p.channels_last ? (int64_t(ih) * p.width + iw) * p.channels + c
                                    : (int64_t(c) * p.height + ih) * p.width + iw]
            : T(0);
        const T tap = weight[conv2d_winograd_tap_index(p.weight_channels_last, p.channels, o, c, kh * 3 + kw)];
        sum = fma(float(x), float(tap), sum);
      }
    }
  }
  return sum + bias;
}

template <typename T>
void conv2d_winograd_repair_at(device T* dst,
                               device const T* bias,
                               device const T* input,
                               device const T* weight,
                               thread const Conv2dWinogradRepairParams& p,
                               int o,
                               int h,
                               int w) {
  if (!isfinite(float(*dst))) {
    *dst = T(conv2d_winograd_repair(float(*dst), bias ? float(bias[o]) : 0.0f, input, weight, p, o, h, w));
  }
}

constant constexpr int kConv2dWinogradTaps = 9; // 3x3
constant constexpr int kConv2dWinogradFragment = 8; // rows and columns of a simdgroup matrix
constant constexpr int kConv2dWinogradMaxSharedFloats = 32 * 1024 / sizeof(float); // 32 KB of threadgroup memory
constant constexpr int kConv2dWinogradBanks = 32; // 4-byte threadgroup memory banks

inline float4 conv2d_winograd_filter_column(float g0, float g1, float g2) {
  return float4(g0, 0.5f * (g0 + g1 + g2), 0.5f * (g0 - g1 + g2), g2);
}

template <typename T>
inline __attribute__((always_inline)) void conv2d_winograd_load_filter(device const T* weight,
                                                                       constant Conv2dWinogradParams& p,
                                                                       int o,
                                                                       int c,
                                                                       thread float (&g)[kConv2dWinogradTaps]) {
  const bool valid = o < p.C_out && c < p.C_in;
  const int oc = min(o, p.C_out - 1), cc = min(c, p.C_in - 1);
#pragma unroll
  for (int k = 0; k < kConv2dWinogradTaps; ++k) {
    const float v = float(weight[conv2d_winograd_tap_index(p.weight_channels_last, p.C_in, oc, cc, k)]);
    g[k] = valid ? v : 0.0f;
  }
}

template <typename Dst>
inline __attribute__((always_inline)) void conv2d_winograd_transform_filter(
    thread const float (&g)[kConv2dWinogradTaps],
    Dst dst,
    int stride) {
  float4 r[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    r[j] = conv2d_winograd_filter_column(g[j], g[3 + j], g[6 + j]);
  }
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
    const float4 u = conv2d_winograd_filter_column(r[0][i], r[1][i], r[2][i]);
#pragma unroll
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      dst[(i * kConv2dWinogradInTile + j) * stride] = u[j];
    }
  }
}

// transformed: [ceil(C_out / rows)][c_blocks][16][rows][KC], zero padded.
template <typename T, int KC>
kernel void conv2d_winograd_weights(device const T* weight [[buffer(0)]],
                                    device float* transformed [[buffer(1)]],
                                    constant Conv2dWinogradParams& p [[buffer(2)]],
                                    uint2 pos [[thread_position_in_grid]]) {
  constexpr int rows = kConv2dWinogradPretransformedRows, stride = rows * KC;
  const int c = int(pos.x), o = int(pos.y);
  float g[kConv2dWinogradTaps];
  conv2d_winograd_load_filter(weight, p, o, c, g);
  const int64_t block = (int64_t(o / rows) * p.c_blocks + c / KC) * kConv2dWinogradCoefficients;
  conv2d_winograd_transform_filter(g, transformed + block * stride + o % rows * KC + c % KC, stride);
}

struct Conv2dWinogradPatch {
  int row[kConv2dWinogradInTile], col[kConv2dWinogradInTile];
  bool row_ok[kConv2dWinogradInTile], col_ok[kConv2dWinogradInTile], interior;
};

inline Conv2dWinogradPatch conv2d_winograd_patch(constant Conv2dWinogradParams& p, int t) {
  Conv2dWinogradPatch out;
  const bool valid = t < p.tiles;
  const int h0 = kConv2dWinogradOutTile * (t / p.tiles_w) - p.pad;
  const int w0 = kConv2dWinogradOutTile * (t % p.tiles_w) - p.pad;
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
    out.row_ok[i] = valid && h0 + i >= 0 && h0 + i < p.H;
    out.col_ok[i] = w0 + i >= 0 && w0 + i < p.W;
    out.row[i] = clamp(h0 + i, 0, p.H - 1) * p.W;
    out.col[i] = clamp(w0 + i, 0, p.W - 1);
  }
  out.interior = valid && h0 >= 0 && h0 + kConv2dWinogradInTile <= p.H && w0 >= 0 && w0 + kConv2dWinogradInTile <= p.W;
  return out;
}

template <typename T>
inline __attribute__((always_inline)) void conv2d_winograd_load_interior(device const T* x,
                                                                         thread const Conv2dWinogradPatch& patch,
                                                                         int,
                                                                         thread float4 (&d)[kConv2dWinogradInTile],
                                                                         false_type) {
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
    const auto row = *reinterpret_cast<device const packed_vec<T, 4>*>(x + patch.row[i] + patch.col[0]);
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      d[i][j] = float(row[j]);
    }
  }
}

template <typename T>
inline __attribute__((always_inline)) void conv2d_winograd_load_interior(device const T* x,
                                                                         thread const Conv2dWinogradPatch& patch,
                                                                         int pixel_stride,
                                                                         thread float4 (&d)[kConv2dWinogradInTile],
                                                                         true_type) {
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma unroll
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      d[i][j] = float(x[(patch.row[i] + patch.col[j]) * pixel_stride]);
    }
  }
}

template <typename T, bool IN_NHWC>
inline __attribute__((always_inline)) void conv2d_winograd_load_patch(device const T* x,
                                                                      thread const Conv2dWinogradPatch& patch,
                                                                      bool channel_ok,
                                                                      int pixel_stride,
                                                                      thread float4 (&d)[kConv2dWinogradInTile]) {
  if (channel_ok && patch.interior) {
    return conv2d_winograd_load_interior(x, patch, pixel_stride, d, bool_constant<IN_NHWC>{});
  }
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma unroll
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      const float v = float(x[(patch.row[i] + patch.col[j]) * (IN_NHWC ? pixel_stride : 1)]);
      d[i][j] = channel_ok && patch.row_ok[i] && patch.col_ok[j] ? v : 0.0f;
    }
  }
}

inline __attribute__((always_inline)) void conv2d_winograd_store_patch(thread const float4 (&d)[kConv2dWinogradInTile],
                                                                       threadgroup float* dst,
                                                                       int stride) {
  const float4 r[kConv2dWinogradInTile] = {d[0] - d[2], d[1] + d[2], d[2] - d[1], d[1] - d[3]};
#pragma unroll
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
    const float4 v(r[i].x - r[i].z, r[i].y + r[i].z, r[i].z - r[i].y, r[i].y - r[i].w);
#pragma unroll
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      dst[(i * kConv2dWinogradInTile + j) * stride] = v[j];
    }
  }
}

inline __attribute__((always_inline)) void conv2d_winograd_multiply_accumulate(
    thread float2& acc,
    thread const simdgroup_matrix<float, 8, 8>& a,
    thread const simdgroup_matrix<float, 8, 8>& b) {
  simdgroup_matrix<float, 8, 8> c;
  c.thread_elements()[0] = acc.x;
  c.thread_elements()[1] = acc.y;
  simdgroup_multiply_accumulate(c, a, b, c);
  acc = float2(c.thread_elements()[0], c.thread_elements()[1]);
}

template <typename T, int BM, int BN, bool IN_NHWC, bool OUT_NHWC>
struct Conv2dWinogradPipeline {
  using Fragment = simdgroup_matrix<float, kConv2dWinogradFragment, kConv2dWinogradFragment>;
  static constant constexpr bool pretransformed = conv2d_winograd_pretransformed(BM, BN);
  static constant constexpr int threads = kConv2dWinogradSimdgroups * c10::metal::simdgroup_size;
  static constant constexpr int coefficients = kConv2dWinogradCoefficients / kConv2dWinogradSimdgroups;
  static constant constexpr int KC = threads / BN, KS = KC / kConv2dWinogradFragment;
  static constant constexpr int TM = BM / kConv2dWinogradFragment, TN = BN / kConv2dWinogradFragment;
  static constant constexpr int patches = 1, filters = 1;
  static constant constexpr bool prefetch = pretransformed && KS == 1;
  static constant constexpr int stage_elements = kConv2dWinogradCoefficients * threads;
  static constant constexpr int u_rows = pretransformed ? kConv2dWinogradPretransformedRows : BM;
  static constant constexpr int filter_elements = kConv2dWinogradCoefficients * u_rows * KC;
  static constant constexpr int lane_channels = c10::metal::simdgroup_size / kConv2dWinogradFragment;
  static constant constexpr int fit = kConv2dWinogradMaxSharedFloats / (kConv2dWinogradCoefficients * BN);
  static constant constexpr int pass_rows = fit < BM ? fit : BM;
  static constant constexpr int bank_rows = BN < kConv2dWinogradBanks ? kConv2dWinogradBanks / BN : 1;
  static_assert(coefficients * kConv2dWinogradSimdgroups == kConv2dWinogradCoefficients, "Coefficients per simdgroup");
  static_assert(KC * BN == threads && (pretransformed || BM * KC == threads), "One patch and filter per thread");
  static_assert(2 * stage_elements <= kConv2dWinogradMaxSharedFloats, "Threadgroup memory");
  static_assert(BM % pass_rows == 0 && pass_rows % kConv2dWinogradFragment == 0, "Output passes of whole fragments");

  static int nhwc_swizzle(int t) {
    return t % kConv2dWinogradFragment / 2 % (pass_rows / kConv2dWinogradFragment) * kConv2dWinogradFragment;
  }
  static inline __attribute__((always_inline)) int slot_channel(int e) {
    const int lane = e % c10::metal::simdgroup_size, group = e / c10::metal::simdgroup_size;
    return IN_NHWC ? e % KC : group / TN * lane_channels + lane / kConv2dWinogradFragment;
  }
  static inline __attribute__((always_inline)) int slot_tile(int e) {
    const int lane = e % c10::metal::simdgroup_size, group = e / c10::metal::simdgroup_size;
    return IN_NHWC ? e / KC : group % TN * kConv2dWinogradFragment + lane % kConv2dWinogradFragment;
  }

  static inline __attribute__((always_inline)) void load(thread float4 (&d)[patches][kConv2dWinogradInTile],
                                                         thread float (&g)[filters][kConv2dWinogradTaps],
                                                         thread const Conv2dWinogradPatch (&slots)[patches],
                                                         device const T* input,
                                                         device const T* weight,
                                                         constant Conv2dWinogradParams& p,
                                                         int o0,
                                                         int c0,
                                                         uint tid) {
#pragma unroll
    for (int i = 0; i < patches; ++i) {
      const int e = int(tid) + i * threads;
      const int c = c0 + slot_channel(e);
      device const T* x = input + min(c, p.C_in - 1) * (IN_NHWC ? 1 : p.H * p.W);
      conv2d_winograd_load_patch<T, IN_NHWC>(x, slots[i], c < p.C_in, p.C_in, d[i]);
    }
    if IF_CONSTEXPR (pretransformed) {
      return;
    }
#pragma unroll
    for (int i = 0; i < filters; ++i) {
      const int e = int(tid) + i * threads;
      conv2d_winograd_load_filter(weight, p, o0 + e / KC, c0 + e % KC, g[i]);
    }
  }

  // stage: 16 x ([BN][KC] patches of NHWC input or [BN / 8][KC][8] of NCHW input), then 16 x [BM][KC] filters.
  static inline __attribute__((always_inline)) void stage_chunk(
      thread const float4 (&d)[patches][kConv2dWinogradInTile],
      thread const float (&g)[filters][kConv2dWinogradTaps],
      threadgroup float* stage,
      uint tid) {
#pragma unroll
    for (int i = 0; i < patches; ++i) {
      const int e = int(tid) + i * threads;
      const int c = slot_channel(e), t = slot_tile(e), row = t / kConv2dWinogradFragment * KC + c;
      const int slot = IN_NHWC ? t * KC + c : row * kConv2dWinogradFragment + t % kConv2dWinogradFragment;
      conv2d_winograd_store_patch(d[i], stage + slot, threads);
    }
    if IF_CONSTEXPR (pretransformed) {
      return;
    }
#pragma unroll
    for (int i = 0; i < filters; ++i) {
      const int e = int(tid) + i * threads;
      conv2d_winograd_transform_filter(g[i], stage + stage_elements + e, threads);
    }
  }

  template <typename FilterPtr>
  static inline __attribute__((always_inline)) void load_filters(thread Fragment (&a)[coefficients][KS][TM],
                                                                 FilterPtr u,
                                                                 uint sg) {
#pragma unroll
    for (int v = 0; v < coefficients; ++v) {
      const int q = int(sg) * coefficients + v;
#pragma unroll
      for (int s = 0; s < KS; ++s) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          simdgroup_load(
              a[v][s][m], u + (q * u_rows + m * kConv2dWinogradFragment) * KC + s * kConv2dWinogradFragment, KC);
        }
      }
    }
  }

  static inline __attribute__((always_inline)) void multiply(thread float2 (&acc)[coefficients][TM][TN],
                                                             thread const Fragment (&fa)[coefficients][KS][TM],
                                                             threadgroup const float* stage,
                                                             uint sg) {
#pragma unroll
    for (int v = 0; v < coefficients; ++v) {
      const int q = int(sg) * coefficients + v;
#pragma unroll
      for (int k = 0; k < KC; k += kConv2dWinogradFragment) {
        multiply_step(acc[v], fa[v][k / kConv2dWinogradFragment], stage, q, k);
      }
    }
  }

  template <typename FilterPtr>
  static inline __attribute__((always_inline)) void multiply(thread float2 (&acc)[coefficients][TM][TN],
                                                             FilterPtr u,
                                                             threadgroup const float* stage,
                                                             uint sg) {
#pragma unroll
    for (int v = 0; v < coefficients; ++v) {
      const int q = int(sg) * coefficients + v;
#pragma unroll
      for (int k = 0; k < KC; k += kConv2dWinogradFragment) {
        Fragment a[TM];
#pragma unroll
        for (int m = 0; m < TM; ++m) {
          simdgroup_load(a[m], u + (q * u_rows + m * kConv2dWinogradFragment) * KC + k, KC);
        }
        multiply_step(acc[v], a, stage, q, k);
      }
    }
  }

  static inline __attribute__((always_inline)) void multiply_step(thread float2 (&acc)[TM][TN],
                                                                  thread const Fragment (&a)[TM],
                                                                  threadgroup const float* stage,
                                                                  int q,
                                                                  int k) {
#pragma unroll
    for (int n = 0; n < TN; ++n) {
      Fragment b;
      if IF_CONSTEXPR (IN_NHWC) {
        simdgroup_load(b, stage + q * threads + n * kConv2dWinogradFragment * KC + k, KC, 0, true);
      } else {
        simdgroup_load(b, stage + q * threads + (n * KC + k) * kConv2dWinogradFragment, kConv2dWinogradFragment);
      }
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        conv2d_winograd_multiply_accumulate(acc[m][n], a[m], b);
      }
    }
  }

  static inline __attribute__((always_inline)) void accumulate(thread float2 (&acc)[coefficients][TM][TN],
                                                               thread const Conv2dWinogradPatch (&slots)[patches],
                                                               device const T* input,
                                                               device const T* weight,
                                                               device const float*,
                                                               constant Conv2dWinogradParams& p,
                                                               threadgroup float* stage,
                                                               int o0,
                                                               uint tid,
                                                               uint sg,
                                                               false_type) {
    float4 d[patches][kConv2dWinogradInTile];
    float g[filters][kConv2dWinogradTaps];
    const int chunks = (p.C_in + KC - 1) / KC;
    load(d, g, slots, input, weight, p, o0, 0, tid);
    for (int chunk = 0; chunk < chunks; ++chunk) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage_chunk(d, g, stage, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (chunk + 1 < chunks) {
        load(d, g, slots, input, weight, p, o0, (chunk + 1) * KC, tid);
      }
      multiply(acc, stage + stage_elements, stage, sg);
    }
  }

  static inline __attribute__((always_inline)) void accumulate(thread float2 (&acc)[coefficients][TM][TN],
                                                               thread const Conv2dWinogradPatch (&slots)[patches],
                                                               device const T* input,
                                                               device const T* weight,
                                                               device const float* u,
                                                               constant Conv2dWinogradParams& p,
                                                               threadgroup float* stage,
                                                               int o0,
                                                               uint tid,
                                                               uint sg,
                                                               true_type) {
    float4 d[patches][kConv2dWinogradInTile];
    float g[filters][kConv2dWinogradTaps];
    Fragment fa[coefficients][KS][TM];
    const int chunks = (p.C_in + KC - 1) / KC;
    load(d, g, slots, input, weight, p, o0, 0, tid);
    stage_chunk(d, g, stage, tid);
    if IF_CONSTEXPR (prefetch) {
      load_filters(fa, u, sg);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool more = chunk + 1 < chunks;
      if (more) {
        load(d, g, slots, input, weight, p, o0, (chunk + 1) * KC, tid);
      }
      threadgroup const float* current = stage + chunk % 2 * stage_elements;
      if IF_CONSTEXPR (prefetch) {
        multiply(acc, fa, current, sg);
      } else {
        multiply(acc, u + chunk * filter_elements, current, sg);
      }
      if (more) {
        if IF_CONSTEXPR (prefetch) {
          load_filters(fa, u + (chunk + 1) * filter_elements, sg);
        }
        stage_chunk(d, g, stage + (chunk + 1) % 2 * stage_elements, tid);
      }
    }
  }

  static inline __attribute__((always_inline)) void stage_product(threadgroup float* shared,
                                                                  thread const float2 (&a)[TM][TN],
                                                                  int m,
                                                                  int n,
                                                                  int q,
                                                                  int o,
                                                                  int t,
                                                                  false_type) {
    const int swizzle = o / bank_rows % TN * kConv2dWinogradFragment;
    *reinterpret_cast<threadgroup float2*>(shared + (q * pass_rows + o) * BN + (t ^ swizzle)) = a[m][n];
  }

  static inline __attribute__((always_inline)) void stage_product(threadgroup float* shared,
                                                                  thread const float2 (&a)[TM][TN],
                                                                  int m,
                                                                  int n,
                                                                  int q,
                                                                  int o,
                                                                  int t,
                                                                  true_type) {
    const int channel = o ^ nhwc_swizzle(t);
    shared[(q * BN + t) * pass_rows + channel] = a[m][n].x;
    shared[(q * BN + t + 1) * pass_rows + channel] = a[m][n].y;
  }

  static inline __attribute__((always_inline)) void store(thread const float2 (&acc)[coefficients][TM][TN],
                                                          threadgroup float* shared,
                                                          device const T* input,
                                                          device const T* weight,
                                                          device const T* bias,
                                                          device T* output,
                                                          constant Conv2dWinogradParams& p,
                                                          int o0,
                                                          int t0,
                                                          uint tid,
                                                          uint sg) {
    // thread_elements() of a lane: (fragment_row, fragment_col) and (fragment_row, fragment_col + 1) of the 8x8 matrix.
    const int lane = int(tid) % c10::metal::simdgroup_size, quad = lane / 4;
    const int fragment_row = (quad & 4) + (lane / 2) % 4, fragment_col = (quad & 2) * 2 + (lane % 2) * 2;
    constexpr int stride = pass_rows * BN;
    bool nonfinite = false;
#pragma unroll
    for (int pass = 0; pass < BM / pass_rows; ++pass) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        if (m * kConv2dWinogradFragment / pass_rows != pass) {
          continue;
        }
#pragma unroll
        for (int n = 0; n < TN; ++n) {
          const int o = m * kConv2dWinogradFragment % pass_rows + fragment_row;
          const int t = n * kConv2dWinogradFragment + fragment_col;
#pragma unroll
          for (int v = 0; v < coefficients; ++v) {
            const int q = int(sg) * coefficients + v;
            stage_product(shared, acc[v], m, n, q, o, t, bool_constant<OUT_NHWC>{});
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int e = int(tid); e < pass_rows * BN; e += threads) {
        const int o = o0 + pass * pass_rows + (OUT_NHWC ? e % pass_rows : e / BN);
        const int t = t0 + (OUT_NHWC ? e / pass_rows : e % BN);
        if (o >= p.C_out || t >= p.tiles) {
          continue;
        }
        const int slot =
            OUT_NHWC ? e ^ nhwc_swizzle(e / pass_rows) : e ^ (e / BN / bank_rows % TN * kConv2dWinogradFragment);
        threadgroup const float* m = shared + slot;
        float4 r[kConv2dWinogradOutTile];
#pragma unroll
        for (int j = 0; j < kConv2dWinogradInTile; ++j) {
          const float m0 = m[(0 * kConv2dWinogradInTile + j) * stride];
          const float m1 = m[(1 * kConv2dWinogradInTile + j) * stride];
          const float m2 = m[(2 * kConv2dWinogradInTile + j) * stride];
          const float m3 = m[(3 * kConv2dWinogradInTile + j) * stride];
          r[0][j] = m0 + m1 + m2;
          r[1][j] = m1 - m2 - m3;
        }
        const float b = p.has_bias ? float(bias[o]) : 0.0f;
        const int oh = kConv2dWinogradOutTile * (t / p.tiles_w), ow = kConv2dWinogradOutTile * (t % p.tiles_w);
#pragma unroll
        for (int i = 0; i < kConv2dWinogradOutTile; ++i) {
          if (oh + i < p.outH) {
            const float2 y = float2(r[i].x + r[i].y + r[i].z, r[i].y - r[i].z - r[i].w) + b;
            device T* dst =
                output + (OUT_NHWC ? ((oh + i) * p.outW + ow) * p.C_out + o : (o * p.outH + oh + i) * p.outW + ow);
            const T first = T(y.x), second = T(y.y);
            nonfinite |= !isfinite(float(first)) || !isfinite(float(second));
            if (!OUT_NHWC && ow + 1 < p.outW) {
              *reinterpret_cast<device packed_vec<T, 2>*>(dst) = packed_vec<T, 2>(first, second);
            } else {
              dst[0] = first;
              if (ow + 1 < p.outW) {
                dst[OUT_NHWC ? p.C_out : 1] = second;
              }
            }
          }
        }
      }
    }
    if (!nonfinite) {
      return;
    }
    const Conv2dWinogradRepairParams repair{p.C_in, p.H, p.W, p.pad, p.pad, IN_NHWC, p.weight_channels_last};
    device const T* repair_bias = p.has_bias ? bias : nullptr;
    for (int pass = 0; pass < BM / pass_rows; ++pass) {
      for (int e = int(tid); e < pass_rows * BN; e += threads) {
        const int o = o0 + pass * pass_rows + (OUT_NHWC ? e % pass_rows : e / BN);
        const int t = t0 + (OUT_NHWC ? e / pass_rows : e % BN);
        if (o < p.C_out && t < p.tiles) {
          const int oh = kConv2dWinogradOutTile * (t / p.tiles_w), ow = kConv2dWinogradOutTile * (t % p.tiles_w);
          for (int i = 0; i < kConv2dWinogradOutTile && oh + i < p.outH; ++i) {
            for (int j = 0; j < kConv2dWinogradOutTile && ow + j < p.outW; ++j) {
              device T* dst = output +
                  (OUT_NHWC ? ((oh + i) * p.outW + ow + j) * p.C_out + o : (o * p.outH + oh + i) * p.outW + ow + j);
              conv2d_winograd_repair_at(dst, repair_bias, input, weight, repair, o, oh + i, ow + j);
            }
          }
        }
      }
    }
  }
};

template <typename T, int BM, int BN, bool IN_NHWC, bool OUT_NHWC>
[[max_total_threads_per_threadgroup(kConv2dWinogradSimdgroups * c10::metal::simdgroup_size)]] kernel void
conv2d_winograd(device const T* input [[buffer(0)]],
                device const T* weight [[buffer(1)]],
                device const float* transformed [[buffer(2)]],
                device const T* bias [[buffer(3)]],
                device T* output [[buffer(4)]],
                constant Conv2dWinogradParams& p [[buffer(5)]],
                uint3 gid [[threadgroup_position_in_grid]],
                uint tid [[thread_index_in_threadgroup]],
                uint sg [[simdgroup_index_in_threadgroup]]) {
  using P = Conv2dWinogradPipeline<T, BM, BN, IN_NHWC, OUT_NHWC>;
  constexpr int rows = kConv2dWinogradPretransformedRows;
  threadgroup float shared[kConv2dWinogradMaxSharedFloats];
  const int o0 = int(gid.x) * BM, t0 = int(gid.y) * BN;
  input += int64_t(gid.z) * p.C_in * p.H * p.W;
  output += int64_t(gid.z) * p.C_out * p.outH * p.outW;
  device const float* u = transformed + int64_t(o0 / rows) * p.c_blocks * P::filter_elements + o0 % rows * P::KC;
  Conv2dWinogradPatch slots[P::patches];
#pragma unroll
  for (int i = 0; i < P::patches; ++i) {
    const int e = int(tid) + i * P::threads;
    slots[i] = conv2d_winograd_patch(p, t0 + P::slot_tile(e));
  }
  float2 acc[P::coefficients][P::TM][P::TN];
#pragma unroll
  for (int v = 0; v < P::coefficients; ++v) {
#pragma unroll
    for (int m = 0; m < P::TM; ++m) {
#pragma unroll
      for (int n = 0; n < P::TN; ++n) {
        acc[v][m][n] = 0.0f;
      }
    }
  }
  P::accumulate(acc, slots, input, weight, u, p, shared, o0, tid, sg, bool_constant<P::pretransformed>{});
  P::store(acc, shared, input, weight, bias, output, p, o0, t0, tid, sg);
}

// Staged 8x8 blocks: patches as [tile group][16][tile][channel], filters as [output group][16][channel][output].
constant constexpr int kConv2dWinogradIkBlock = 64;
constant constexpr int kConv2dWinogradIkGroup = kConv2dWinogradCoefficients * kConv2dWinogradIkBlock;

inline int conv2d_winograd_ik_divide(int i, int d, float d_rcp) {
  const int q = int(float(i) * d_rcp), r = i - q * d;
  return q + (r >= d ? 1 : 0) - (r < 0 ? 1 : 0);
}

template <int BM, int BN>
struct Conv2dWinogradIkTile {
  static constant constexpr int groups = BM / 8, tile_groups = BN / 8, split = groups == 1 ? 2 : 1;
  static constant constexpr int threads = conv2d_winograd_ik_threads(BM, BN);
  static constant constexpr int coefficients = kConv2dWinogradCoefficients / split;
  static constant constexpr int fragments = groups * tile_groups * split / (threads / c10::metal::simdgroup_size);
  static int channel(int j, int group) {
    return groups == 1 ? j : (j & 1) | ((group & 1) << 1) | ((j & 6) << 1) | ((group >> 1) << 4);
  }
  static constant constexpr int shared_floats = (groups + tile_groups) * kConv2dWinogradIkGroup;
  static constant constexpr bool all_filters = groups * kConv2dWinogradIkBlock >= threads;
  static constant constexpr bool all_patches = tile_groups * kConv2dWinogradIkBlock >= threads;
};

// Unaligned vec<bfloat, 4> loads are exact only on Apple9 and newer; other types and PACKED (Apple7) take packed_vec.
template <typename T, bool PACKED>
using Conv2dWinogradIkVec = conditional_t<PACKED || !is_same_v<T, bfloat>, packed_vec<T, 4>, vec<T, 4>>;

template <typename T, bool PACKED>
inline __attribute__((always_inline)) void conv2d_winograd_ik_load_filter(device const T* weight,
                                                                          int offset,
                                                                          thread float (&g)[kConv2dWinogradTaps]) {
  using Vec = Conv2dWinogradIkVec<T, PACKED>;
  const Vec a = *reinterpret_cast<device const Vec*>(weight + offset);
  const Vec b = *reinterpret_cast<device const Vec*>(weight + offset + 4);
  g[0] = float(a[0]);
  g[1] = float(a[1]);
  g[2] = float(a[2]);
  g[3] = float(a[3]);
  g[4] = float(b[0]);
  g[5] = float(b[1]);
  g[6] = float(b[2]);
  g[7] = float(b[3]);
  g[8] = float(weight[offset + 8]);
}

template <typename T, bool NHWC, bool PACKED>
struct Conv2dWinogradIkLoader {
  using Vec = Conv2dWinogradIkVec<T, PACKED>;
  static constant constexpr int step = kConv2dWinogradIkChunk;
  device const T* weight;
  device const T* input;
  device const T* weight_ptr;
  device const T* input_ptr;
  int output_channel, filter_channel, patch_channel, channels, width, height, plane, row0, col0;
  bool weight_ohwi;
  int row_offset[kConv2dWinogradInTile];
  bool row_ok[kConv2dWinogradInTile];
  int shift;
  uint pixel_ok; // bit 4 * i + j: pixel (i, j) of the patch is inside the image
  bool border;

  inline void init_border(bool_constant<false>) {
    const int start = clamp(col0, 0, max(width - kConv2dWinogradInTile, 0));
    shift = col0 - start;
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
      const int r = row0 + i;
      row_ok[i] = r >= 0 && r < height;
      row_offset[i] = clamp(r, 0, height - 1) * width;
    }
    border = simd_any(shift != 0 || !(row_ok[0] && row_ok[1] && row_ok[2] && row_ok[3]));
    input_ptr = input + int64_t(patch_channel) * plane + start;
  }

  inline void init_border(bool_constant<true>) {
    pixel_ok = 0;
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
      for (int j = 0; j < kConv2dWinogradInTile; ++j) {
        const bool ok = row0 + i >= 0 && row0 + i < height && col0 + j >= 0 && col0 + j < width;
        pixel_ok |= ok ? (1u << (4 * i + j)) : 0u;
      }
    }
    input_ptr = input + (int64_t(row0) * width + col0) * channels + patch_channel;
  }

  template <bool MASKED>
  inline void init(int patch_row0, int patch_col0) {
    row0 = patch_row0;
    col0 = patch_col0;
    weight_ptr = weight + conv2d_winograd_tap_index(NHWC && weight_ohwi, channels, output_channel, filter_channel, 0);
    if IF_CONSTEXPR (!MASKED) {
      init_border(bool_constant<NHWC>{});
    }
  }

  inline void load_patch(thread float4 (&d)[kConv2dWinogradInTile], bool_constant<false>) {
    if (!border) {
#pragma clang loop unroll(full)
      for (int i = 0; i < kConv2dWinogradInTile; ++i) {
        const Vec v = *reinterpret_cast<device const Vec*>(input_ptr + row_offset[i]);
        d[i] = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
      }
    } else {
#pragma clang loop unroll(full)
      for (int i = 0; i < kConv2dWinogradInTile; ++i) {
        const Vec v = *reinterpret_cast<device const Vec*>(input_ptr + row_offset[i]);
        const float4 row = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3])) * (row_ok[i] ? 1.0f : 0.0f);
        d[i] = shift == 0 ? row
            : shift < 0   ? float4(0.0f, row.x, row.y, row.z)
            : shift == 1  ? float4(row.y, row.z, row.w, 0.0f)
                          : float4(row.z, row.w, 0.0f, 0.0f);
      }
    }
  }

  inline void load_patch(thread float4 (&d)[kConv2dWinogradInTile], bool_constant<true>) {
    T raw[kConv2dWinogradInTile][kConv2dWinogradInTile];
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
      for (int j = 0; j < kConv2dWinogradInTile; ++j) {
        const bool ok = pixel_ok & (1u << (4 * i + j));
        const T v = *(ok ? input_ptr + (i * width + j) * channels : input);
        raw[i][j] = ok ? v : T(0);
      }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
      d[i] = float4(float(raw[i][0]), float(raw[i][1]), float(raw[i][2]), float(raw[i][3]));
    }
  }

  inline __attribute__((always_inline)) void load_cl_interior(thread float (&g)[kConv2dWinogradTaps],
                                                              thread float4 (&d)[kConv2dWinogradInTile]) {
    conv2d_winograd_ik_load_filter<T, PACKED>(weight_ptr, 0, g);
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
      for (int j = 0; j < kConv2dWinogradInTile; ++j) {
        d[i][j] = float(input_ptr[(i * width + j) * channels]);
      }
    }
    weight_ptr += step * kConv2dWinogradTaps;
    input_ptr += step;
  }

  inline __attribute__((always_inline)) void load(thread float (&g)[kConv2dWinogradTaps],
                                                  thread float4 (&d)[kConv2dWinogradInTile],
                                                  int,
                                                  bool filter,
                                                  bool patch,
                                                  bool_constant<false>) {
    if (filter) {
      if (NHWC && weight_ohwi) {
#pragma clang loop unroll(full)
        for (int k = 0; k < kConv2dWinogradTaps; ++k) {
          g[k] = float(weight_ptr[k * channels]);
        }
      } else {
        conv2d_winograd_ik_load_filter<T, PACKED>(weight_ptr, 0, g);
      }
    }
    if (patch) {
      load_patch(d, bool_constant<NHWC>{});
    }
    weight_ptr += NHWC && weight_ohwi ? step : step * kConv2dWinogradTaps;
    input_ptr += NHWC ? step : int64_t(step) * plane;
  }

  inline __attribute__((always_inline)) void load(thread float (&g)[kConv2dWinogradTaps],
                                                  thread float4 (&d)[kConv2dWinogradInTile],
                                                  int chunk,
                                                  bool filter,
                                                  bool patch,
                                                  bool_constant<true>) {
    if (filter) {
      const bool ok = chunk * step + filter_channel < channels;
      const int c = min(chunk * step + filter_channel, channels - 1);
      device const T* w = weight +
          (NHWC && weight_ohwi ? int64_t(output_channel) * kConv2dWinogradTaps * channels + c
                               : (int64_t(output_channel) * channels + c) * kConv2dWinogradTaps);
#pragma clang loop unroll(full)
      for (int k = 0; k < kConv2dWinogradTaps; ++k) {
        g[k] = ok ? float(w[NHWC && weight_ohwi ? k * channels : k]) : 0.0f;
      }
    }
    if (patch) {
      const bool ok = chunk * step + patch_channel < channels;
      const int c = min(chunk * step + patch_channel, channels - 1);
      device const T* x = input + (NHWC ? c : int64_t(c) * plane);
#pragma clang loop unroll(full)
      for (int i = 0; i < kConv2dWinogradInTile; ++i) {
        const int r = row0 + i;
        const bool row_valid = ok && r >= 0 && r < height;
        const int row = clamp(r, 0, height - 1) * width;
#pragma clang loop unroll(full)
        for (int j = 0; j < kConv2dWinogradInTile; ++j) {
          const int q = col0 + j, pixel = row + clamp(q, 0, width - 1);
          const float v = float(x[NHWC ? pixel * channels : pixel]);
          d[i][j] = row_valid && q >= 0 && q < width ? v : 0.0f;
        }
      }
    }
    weight_ptr += NHWC && weight_ohwi ? step : step * kConv2dWinogradTaps;
    input_ptr += NHWC ? step : int64_t(step) * plane;
  }
};

template <typename T, bool NHWC, int BM, int BN, bool PACKED>
struct Conv2dWinogradIkState {
  using Tile = Conv2dWinogradIkTile<BM, BN>;
  using Loader = Conv2dWinogradIkLoader<T, NHWC, PACKED>;
  using Fragment = simdgroup_matrix<float, 8, 8>;
  static constant constexpr int fragments = Tile::fragments, slots = 2 * fragments;

  threadgroup float* filter_stage;
  threadgroup float* patch_stage;
  threadgroup const float* v_frag;
  threadgroup const float* u_frag;
  int filter_store, patch_store;
  bool filter_active, patch_active;
  float2 acc[kConv2dWinogradCoefficients][fragments];

  inline __attribute__((always_inline)) void multiply() {
    constexpr int batch = 8, block = kConv2dWinogradIkBlock, group = kConv2dWinogradIkGroup;
#pragma clang loop unroll(full)
    for (int q0 = 0; q0 < Tile::coefficients; q0 += batch) {
      float2 a[batch], b[batch][fragments];
#pragma clang loop unroll(full)
      for (int k = 0; k < batch; ++k) {
        a[k] = *reinterpret_cast<threadgroup const float2*>(v_frag + (q0 + k) * block);
#pragma clang loop unroll(full)
        for (int f = 0; f < fragments; ++f) {
          b[k][f] = *reinterpret_cast<threadgroup const float2*>(u_frag + f * group + (q0 + k) * block);
        }
      }
#pragma clang loop unroll(full)
      for (int k = 0; k < batch; ++k) {
        Fragment fa;
        fa.thread_elements()[0] = a[k].x;
        fa.thread_elements()[1] = a[k].y;
#pragma clang loop unroll(full)
        for (int f = 0; f < fragments; ++f) {
          Fragment fb, c;
          fb.thread_elements()[0] = b[k][f].x;
          fb.thread_elements()[1] = b[k][f].y;
          c.thread_elements()[0] = acc[q0 + k][f].x;
          c.thread_elements()[1] = acc[q0 + k][f].y;
          simdgroup_multiply_accumulate(c, fa, fb, c);
          acc[q0 + k][f] = float2(c.thread_elements()[0], c.thread_elements()[1]);
        }
      }
    }
  }

  inline __attribute__((always_inline)) void stage(thread float (&g)[kConv2dWinogradTaps],
                                                   thread float4 (&d)[kConv2dWinogradInTile]) {
    if (filter_active) {
      conv2d_winograd_transform_filter(g, filter_stage + filter_store, kConv2dWinogradIkBlock);
    }
    if (patch_active) {
      conv2d_winograd_store_patch(d, patch_stage + patch_store, kConv2dWinogradIkBlock);
    }
  }

  template <bool MASKED, bool INTERIOR = false>
  inline __attribute__((always_inline)) void run(thread Loader& loader, int row0, int col0, int chunks) {
    if IF_CONSTEXPR (INTERIOR) {
      loader.weight_ptr =
          loader.weight + (loader.output_channel * loader.channels + loader.filter_channel) * kConv2dWinogradTaps;
      loader.input_ptr = loader.input + (int64_t(row0) * loader.width + col0) * loader.channels + loader.patch_channel;
    } else {
      loader.template init<MASKED>(row0, col0);
    }
    float g[kConv2dWinogradTaps];
    float4 d[kConv2dWinogradInTile];
    if IF_CONSTEXPR (!NHWC) {
      loader.load(g, d, 0, filter_active, patch_active, bool_constant<MASKED>{});
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
      if IF_CONSTEXPR (INTERIOR) {
        loader.load_cl_interior(g, d);
      } else if IF_CONSTEXPR (NHWC) {
        loader.load(g, d, chunk, filter_active, patch_active, bool_constant<MASKED>{});
      }
      stage(g, d);
      if (!NHWC && chunk + 1 < chunks) {
        loader.load(g, d, chunk + 1, filter_active, patch_active, bool_constant<MASKED>{});
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      multiply();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Split tiles: the simdgroups with the later coefficients pass them to the first one and are done (false).
  inline __attribute__((always_inline)) bool join(threadgroup float* shared, int slot, int sg_coefficients, true_type) {
    threadgroup float2* swap = reinterpret_cast<threadgroup float2*>(shared);
    if (sg_coefficients != 0) {
#pragma clang loop unroll(full)
      for (int q = 0; q < Tile::coefficients; ++q) {
#pragma clang loop unroll(full)
        for (int f = 0; f < fragments; ++f) {
          swap[slot + q * fragments + f] = acc[q][f];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_coefficients != 0) {
      return false;
    }
#pragma clang loop unroll(full)
    for (int q = 0; q < Tile::coefficients; ++q) {
#pragma clang loop unroll(full)
      for (int f = 0; f < fragments; ++f) {
        acc[Tile::coefficients + q][f] = swap[slot + q * fragments + f];
      }
    }
    return true;
  }
  inline __attribute__((always_inline)) bool join(threadgroup float*, int, int, false_type) {
    return true;
  }

  inline void transform(constant Conv2dWinogradParams& p,
                        device const T* bias,
                        int o0,
                        int sg_out,
                        int frag_col,
                        thread float2 (&y)[kConv2dWinogradOutTile][slots]) {
#pragma clang loop unroll(full)
    for (int f = 0; f < fragments; ++f) {
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int o = o0 + Tile::channel(frag_col + e, sg_out * fragments + f);
        float m[kConv2dWinogradCoefficients];
#pragma clang loop unroll(full)
        for (int q = 0; q < kConv2dWinogradCoefficients; ++q) {
          m[q] = acc[q][f][e];
        }
        float4 r0, r1;
#pragma clang loop unroll(full)
        for (int j = 0; j < kConv2dWinogradInTile; ++j) {
          r0[j] = m[j] + m[4 + j] + m[8 + j];
          r1[j] = m[4 + j] - m[8 + j] - m[12 + j];
        }
        const float bs = (p.has_bias && o < p.C_out) ? float(bias[o]) : 0.0f;
        y[0][2 * f + e] = float2(r0.x + r0.y + r0.z, r0.y - r0.z - r0.w) + bs;
        y[1][2 * f + e] = float2(r1.x + r1.y + r1.z, r1.y - r1.z - r1.w) + bs;
      }
    }
  }

  inline bool store(constant Conv2dWinogradParams& p,
                    device T* output,
                    thread const float2 (&y)[kConv2dWinogradOutTile][slots],
                    int o0,
                    int sg_out,
                    int frag_col,
                    int oh,
                    int ow,
                    bool tile_ok,
                    bool_constant<false>) {
    float pixels = (y[0][0].x + y[0][0].y) + (y[1][0].x + y[1][0].y);
    float channels = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 1; k < slots; ++k) {
      channels += y[0][k].x;
    }
    const bool nonfinite = !isfinite(pixels + channels);
#pragma clang loop unroll(full)
    for (int f = 0; f < fragments; ++f) {
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int o = o0 + Tile::channel(frag_col + e, sg_out * fragments + f);
        if (tile_ok && o < p.C_out) {
#pragma clang loop unroll(full)
          for (int i = 0; i < kConv2dWinogradOutTile; ++i) {
            if (oh + i < p.outH) {
              const T first = T(y[i][2 * f + e].x), second = T(y[i][2 * f + e].y);
              device T* dst = output + (o * p.outH + oh + i) * p.outW + ow;
              if (p.outW % 2 == 0) {
                *reinterpret_cast<device vec<T, 2>*>(dst) = vec<T, 2>(first, second);
              } else {
                dst[0] = first;
                if (ow + 1 < p.outW) {
                  dst[1] = second;
                }
              }
            }
          }
        }
      }
    }
    return nonfinite;
  }

  inline bool store(constant Conv2dWinogradParams& p,
                    device T* output,
                    thread const float2 (&y)[kConv2dWinogradOutTile][slots],
                    int o0,
                    int sg_out,
                    int frag_col,
                    int oh,
                    int ow,
                    bool tile_ok,
                    bool_constant<true>) {
    bool bad[kConv2dWinogradOutTile * kConv2dWinogradOutTile] = {};
    const int first = o0 + Tile::channel(frag_col, sg_out * fragments);
    if (p.C_out % slots == 0) {
      if (tile_ok && first < p.C_out) {
#pragma clang loop unroll(full)
        for (int i = 0; i < kConv2dWinogradOutTile; ++i) {
#pragma clang loop unroll(full)
          for (int j = 0; j < kConv2dWinogradOutTile; ++j) {
            if (oh + i < p.outH && ow + j < p.outW) {
              vec<T, slots> v;
#pragma clang loop unroll(full)
              for (int k = 0; k < slots; ++k) {
                v[k] = T(j == 0 ? y[i][k].x : y[i][k].y);
                bad[2 * i + j] |= !isfinite(float(v[k]));
              }
              *reinterpret_cast<device vec<T, slots>*>(output + ((oh + i) * p.outW + ow + j) * p.C_out + first) = v;
            }
          }
        }
      }
      return (bad[0] | bad[1]) | (bad[2] | bad[3]);
    }
#pragma clang loop unroll(full)
    for (int f = 0; f < fragments; ++f) {
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int o = o0 + Tile::channel(frag_col + e, sg_out * fragments + f);
        if (tile_ok && o < p.C_out) {
#pragma clang loop unroll(full)
          for (int i = 0; i < kConv2dWinogradOutTile; ++i) {
            if (oh + i < p.outH) {
              const T a = T(y[i][2 * f + e].x), b = T(y[i][2 * f + e].y);
              bad[2 * i + e] |= !isfinite(float(a)) || !isfinite(float(b));
              device T* dst = output + ((oh + i) * p.outW + ow) * p.C_out + o;
              dst[0] = a;
              if (ow + 1 < p.outW) {
                dst[p.C_out] = b;
              }
            }
          }
        }
      }
    }
    return (bad[0] | bad[1]) | (bad[2] | bad[3]);
  }
};

inline void conv2d_winograd_ik32_tile(constant Conv2dWinogradParams& p, int index, thread int& row, thread int& col);

template <typename T, bool NHWC, int BM, int BN, bool PACKED = false, bool OIHW = false, bool TILE_FIRST = false>
[[max_total_threads_per_threadgroup(Conv2dWinogradIkTile<BM, BN>::threads)]] kernel void conv2d_winograd_ik(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Conv2dWinogradParams& p [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using Tile = Conv2dWinogradIkTile<BM, BN>;
  using State = Conv2dWinogradIkState<T, NHWC, BM, BN, PACKED>;
  static_assert(!OIHW ||
                (NHWC && BM == kConv2dWinogradPretransformedRows && BN == kConv2dWinogradWideColumns && !PACKED));
  constexpr int block = kConv2dWinogradIkBlock, group = kConv2dWinogradIkGroup;
  threadgroup float shared[Tile::shared_floats];
  const int lane = int(tid) % c10::metal::simdgroup_size, simdgroup = int(tid) / c10::metal::simdgroup_size;
  const int sg_tile = simdgroup % Tile::tile_groups, sg_part = simdgroup / Tile::tile_groups;
  const int sg_out = sg_part / Tile::split, sg_coefficients = sg_part % Tile::split;
  const int o0 = int(TILE_FIRST ? gid.y : gid.x) * BM, t0 = int(TILE_FIRST ? gid.x : gid.y) * BN;
  input += int64_t(gid.z) * p.C_in * p.H * p.W;
  output += int64_t(gid.z) * p.C_out * p.outH * p.outW;
  const int filter_group = int(tid) / block, patch_tile = int(tid) / 8;
  const int patch_index = min(t0 + patch_tile, p.tiles - 1);
  int patch_row, patch_col;
  if IF_CONSTEXPR (OIHW) {
    conv2d_winograd_ik32_tile(p, patch_index, patch_row, patch_col);
  } else {
    patch_row = conv2d_winograd_ik_divide(patch_index, p.tiles_w, p.tiles_w_rcp);
    patch_col = patch_index - patch_row * p.tiles_w;
  }
  State b;
  b.filter_stage = shared + Tile::tile_groups * group;
  b.patch_stage = shared;
  b.filter_active = Tile::all_filters || filter_group < Tile::groups;
  b.patch_active = Tile::all_patches || patch_tile < BN;
  b.filter_store = filter_group * (group - block) + int(tid);
  b.patch_store = (patch_tile / 8) * (group - block) + int(tid);
  const int frag_row = ((lane >> 2) & 4) | ((lane >> 1) & 3), frag_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
  const int q_base = sg_coefficients * Tile::coefficients * block;
  b.v_frag = shared + sg_tile * group + frag_row * 8 + frag_col + q_base;
  b.u_frag = b.filter_stage + sg_out * State::fragments * group + frag_row * 8 + frag_col + q_base;
#pragma clang loop unroll(full)
  for (int q = 0; q < kConv2dWinogradCoefficients; ++q) {
#pragma clang loop unroll(full)
    for (int f = 0; f < State::fragments; ++f) {
      b.acc[q][f] = 0.0f;
    }
  }
  Conv2dWinogradIkLoader<T, NHWC, PACKED> loader;
  loader.weight = weight;
  loader.input = input;
  loader.channels = p.C_in;
  loader.width = p.W;
  loader.height = p.H;
  loader.plane = p.H * p.W;
  loader.weight_ohwi = !OIHW && p.weight_channels_last;
  loader.filter_channel = (int(tid) / 8) % 8;
  loader.patch_channel = int(tid) % 8;
  loader.output_channel = min(o0 + Tile::channel(int(tid) % 8, filter_group), p.C_out - 1);
  const int row0 = kConv2dWinogradOutTile * patch_row - p.pad, col0 = kConv2dWinogradOutTile * patch_col - p.pad;
  const int chunks = (p.C_in + kConv2dWinogradIkChunk - 1) / kConv2dWinogradIkChunk;
  if IF_CONSTEXPR (OIHW) {
    // The M4 plan supplies full input chunks and orders interior tiles after all border tiles.
    if (t0 >= p.border_tiles) {
      b.template run<false, true>(loader, row0, col0, chunks);
    } else {
      b.template run<false>(loader, row0, col0, chunks);
    }
  } else if (p.C_in % kConv2dWinogradIkChunk == 0 && (NHWC || p.W >= kConv2dWinogradInTile)) {
    b.template run<false>(loader, row0, col0, chunks);
  } else {
    b.template run<true>(loader, row0, col0, chunks);
  }
  const int slot = (sg_tile * c10::metal::simdgroup_size + lane) * Tile::coefficients * State::fragments;
  if (!b.join(shared, slot, sg_coefficients, bool_constant<(Tile::split > 1)>{})) {
    return;
  }
  const int t = t0 + sg_tile * 8 + frag_row;
  const bool tile_ok = t < p.tiles;
  const int out_index = min(t, p.tiles - 1);
  int oh, ow;
  if IF_CONSTEXPR (OIHW) {
    int out_row, out_col;
    conv2d_winograd_ik32_tile(p, out_index, out_row, out_col);
    oh = kConv2dWinogradOutTile * out_row;
    ow = kConv2dWinogradOutTile * out_col;
  } else {
    const int out_row = conv2d_winograd_ik_divide(out_index, p.tiles_w, p.tiles_w_rcp);
    oh = kConv2dWinogradOutTile * out_row;
    ow = kConv2dWinogradOutTile * (out_index - out_row * p.tiles_w);
  }
  float2 y[kConv2dWinogradOutTile][State::slots];
  b.transform(p, bias, o0, sg_out, frag_col, y);
  if (!b.store(p, output, y, o0, sg_out, frag_col, oh, ow, tile_ok, bool_constant<NHWC>{})) {
    return;
  }
  const Conv2dWinogradRepairParams repair{p.C_in, p.H, p.W, p.pad, p.pad, NHWC, NHWC && p.weight_channels_last};
  device const T* repair_bias = p.has_bias ? bias : nullptr;
  for (int f = 0; f < State::fragments; ++f) {
    const int og = sg_out * State::fragments + f;
    for (int e = 0; e < 2; ++e) {
      const int o = o0 + Tile::channel(frag_col + e, og);
      if (tile_ok && o < p.C_out) {
        for (int i = 0; i < kConv2dWinogradOutTile && oh + i < p.outH; ++i) {
          for (int j = 0; j < kConv2dWinogradOutTile && ow + j < p.outW; ++j) {
            device T* dst = output +
                (NHWC ? int64_t((oh + i) * p.outW + ow + j) * p.C_out + o
                      : (int64_t(o) * p.outH + oh + i) * p.outW + ow + j);
            conv2d_winograd_repair_at(dst, repair_bias, input, weight, repair, o, oh + i, ow + j);
          }
        }
      }
    }
  }
}

inline void conv2d_winograd_ik32_tile(constant Conv2dWinogradParams& p, int index, thread int& row, thread int& col) {
  if (index >= p.border_tiles) {
    const int i = index - p.border_tiles;
    row = conv2d_winograd_ik_divide(i, p.interior_w, p.interior_w_rcp);
    col = p.interior_col + i - row * p.interior_w;
    row += p.interior_row;
  } else if (index < p.top_tiles) {
    row = index / p.tiles_w;
    col = index - row * p.tiles_w;
  } else if (index < p.top_tiles + p.bottom_tiles) {
    const int i = index - p.top_tiles;
    row = i / p.tiles_w;
    col = i - row * p.tiles_w;
    row += p.bottom_row;
  } else {
    const int i = index - p.top_tiles - p.bottom_tiles;
    row = i / p.side_tiles;
    col = i - row * p.side_tiles;
    col = col < p.interior_col ? col : col - p.interior_col + p.right_col;
    row += p.interior_row;
  }
}

// A lane's 3x3 filter of the chunk at `offset`, which it advances: OIHW taps are adjacent, OHWI (true_type) taps are
// `channels` apart.
template <typename T, bool PACKED>
inline __attribute__((always_inline)) void conv2d_winograd_ik32_filter(device const T* weight,
                                                                       thread int& offset,
                                                                       int,
                                                                       thread float (&g)[kConv2dWinogradTaps],
                                                                       false_type) {
  conv2d_winograd_ik_load_filter<T, PACKED>(weight, offset, g);
  offset += kConv2dWinogradIkChunk * kConv2dWinogradTaps;
}
template <typename T, bool PACKED>
inline __attribute__((always_inline)) void conv2d_winograd_ik32_filter(device const T* weight,
                                                                       thread int& offset,
                                                                       int channels,
                                                                       thread float (&g)[kConv2dWinogradTaps],
                                                                       true_type) {
#pragma clang loop unroll(full)
  for (int k = 0; k < kConv2dWinogradTaps; ++k) {
    g[k] = float(weight[offset + k * channels]);
  }
  offset += kConv2dWinogradIkChunk;
}

// A lean-kernel lane's 4x4 patches. A border tile's patch leaves the image: `pixel_ok` masks its pixels
// channels-last; otherwise it starts at `row` and its columns sit `shift` from the 4 loaded at `start`.
// load() tags: channels-last, border tile.
template <typename T, bool PACKED>
struct Conv2dWinogradIk32Patch {
  using Vec = Conv2dWinogradIkVec<T, PACKED>;
  device const T* input;
  constant Conv2dWinogradParams& p;
  uint pixel_ok;
  int start, shift;

  inline void load(thread float4 (&d)[kConv2dWinogradInTile], int offset, int, true_type, true_type) const {
    T raw[kConv2dWinogradInTile][kConv2dWinogradInTile];
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
      for (int j = 0; j < kConv2dWinogradInTile; ++j) {
        const bool ok = pixel_ok & (1u << (4 * i + j));
        const T v = input[ok ? offset + (i * p.W + j) * p.C_in : 0];
        raw[i][j] = ok ? v : T(0);
      }
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
      d[i] = float4(float(raw[i][0]), float(raw[i][1]), float(raw[i][2]), float(raw[i][3]));
    }
  }
  inline void load(thread float4 (&d)[kConv2dWinogradInTile], int offset, int, true_type, false_type) const {
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
      for (int j = 0; j < kConv2dWinogradInTile; ++j) {
        d[i][j] = float(input[offset + (i * p.W + j) * p.C_in]);
      }
    }
  }
  inline void load(thread float4 (&d)[kConv2dWinogradInTile], int offset, int row, false_type, true_type) const {
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
      const Vec v = *reinterpret_cast<device const Vec*>(input + offset + clamp(row + i, 0, p.H - 1) * p.W + start);
      const float4 r =
          float4(float(v[0]), float(v[1]), float(v[2]), float(v[3])) * (uint(row + i) < uint(p.H) ? 1.0f : 0.0f);
      d[i] = shift == 0 ? r
          : shift < 0   ? float4(0.0f, r.x, r.y, r.z)
          : shift == 1  ? float4(r.y, r.z, r.w, 0.0f)
                        : float4(r.z, r.w, 0.0f, 0.0f);
    }
  }
  inline void load(thread float4 (&d)[kConv2dWinogradInTile], int offset, int, false_type, false_type) const {
#pragma clang loop unroll(full)
    for (int i = 0; i < kConv2dWinogradInTile; ++i) {
      const Vec v = *reinterpret_cast<device const Vec*>(input + offset + i * p.W);
      d[i] = float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    }
  }
};

template <typename T, bool NHWC, bool BORDER, bool OHWI, bool PACKED>
inline __attribute__((always_inline)) void conv2d_winograd_ik32_loop(
    thread float2 (&acc)[kConv2dWinogradCoefficients][2],
    device const T* weight,
    device const T* input,
    int weight_offset,
    int input_offset,
    int row0,
    int col0,
    uint pixel_ok,
    threadgroup float* shared,
    constant Conv2dWinogradParams& p,
    uint tid) {
  constexpr int block = kConv2dWinogradIkBlock, group = kConv2dWinogradIkGroup;
  const int chunks = p.C_in / kConv2dWinogradIkChunk, plane = p.H * p.W;
  const int lane = int(tid) % c10::metal::simdgroup_size, simdgroup = int(tid) / c10::metal::simdgroup_size;
  const int frag_row = ((lane >> 2) & 4) | ((lane >> 1) & 3), frag_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
  const int start = NHWC ? 0 : clamp(col0, 0, max(p.W - kConv2dWinogradInTile, 0)), shift = col0 - start;
  threadgroup const float* v_frag = shared + (simdgroup % 4) * group + frag_row * 8 + frag_col;
  threadgroup const float* u_frag = shared + 4 * group + (simdgroup / 4) * 2 * group + frag_row * 8 + frag_col;
  const Conv2dWinogradIk32Patch<T, PACKED> patch{input, p, pixel_ok, start, shift};
  for (int chunk = 0; chunk < chunks; ++chunk) {
    {
      float g[kConv2dWinogradTaps];
      conv2d_winograd_ik32_filter<T, PACKED>(weight, weight_offset, p.C_in, g, bool_constant<OHWI>{});
      conv2d_winograd_transform_filter(g, shared + 4 * group + (int(tid) / block) * (group - block) + int(tid), block);
    }
    // Fence: keeps the patch loads behind the filter transform (register pressure).
    if IF_CONSTEXPR (PACKED) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
      float4 d[kConv2dWinogradInTile];
      // chunk >> 30 is 0: it keeps the row addresses out of registers across chunks.
      const int row = row0 + (chunk >> 30);
      patch.load(d, input_offset, row, bool_constant<NHWC>{}, bool_constant<BORDER>{});
      conv2d_winograd_store_patch(d, shared + (int(tid) / block) * (group - block) + int(tid), block);
      input_offset += NHWC ? kConv2dWinogradIkChunk : plane * kConv2dWinogradIkChunk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if IF_CONSTEXPR (PACKED) {
#pragma clang loop unroll(full)
      for (int q = 0; q < kConv2dWinogradCoefficients; ++q) {
        const float2 a = *reinterpret_cast<threadgroup const float2*>(v_frag + q * block);
        const float2 b0 = *reinterpret_cast<threadgroup const float2*>(u_frag + q * block);
        const float2 b1 = *reinterpret_cast<threadgroup const float2*>(u_frag + group + q * block);
        simdgroup_matrix<float, 8, 8> fa, fb0, fb1;
        fa.thread_elements()[0] = a.x;
        fa.thread_elements()[1] = a.y;
        fb0.thread_elements()[0] = b0.x;
        fb0.thread_elements()[1] = b0.y;
        fb1.thread_elements()[0] = b1.x;
        fb1.thread_elements()[1] = b1.y;
        conv2d_winograd_multiply_accumulate(acc[q][0], fa, fb0);
        conv2d_winograd_multiply_accumulate(acc[q][1], fa, fb1);
      }
    } else {
      // Issue four coefficients' operand loads before their matrix products on M4.
      constexpr int batch = 4;
#pragma clang loop unroll(full)
      for (int q = 0; q < kConv2dWinogradCoefficients; q += batch) {
        float2 a[batch], b0[batch], b1[batch];
#pragma clang loop unroll(full)
        for (int k = 0; k < batch; ++k) {
          a[k] = *reinterpret_cast<threadgroup const float2*>(v_frag + (q + k) * block);
          b0[k] = *reinterpret_cast<threadgroup const float2*>(u_frag + (q + k) * block);
          b1[k] = *reinterpret_cast<threadgroup const float2*>(u_frag + group + (q + k) * block);
        }
#pragma clang loop unroll(full)
        for (int k = 0; k < batch; ++k) {
          simdgroup_matrix<float, 8, 8> fa, fb0, fb1;
          fa.thread_elements()[0] = a[k].x;
          fa.thread_elements()[1] = a[k].y;
          fb0.thread_elements()[0] = b0[k].x;
          fb0.thread_elements()[1] = b0[k].y;
          fb1.thread_elements()[0] = b1[k].x;
          fb1.thread_elements()[1] = b1[k].y;
          conv2d_winograd_multiply_accumulate(acc[q + k][0], fa, fb0);
          conv2d_winograd_multiply_accumulate(acc[q + k][1], fa, fb1);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename T, bool NHWC, bool OHWI, bool PACKED>
inline __attribute__((always_inline)) void conv2d_winograd_ik32_impl(device const T* input,
                                                                     device const T* weight,
                                                                     device const T* bias,
                                                                     device T* output,
                                                                     constant Conv2dWinogradParams& p,
                                                                     threadgroup float* shared,
                                                                     uint3 gid,
                                                                     uint tid) {
  constexpr int rows = kConv2dWinogradPretransformedRows, columns = kConv2dWinogradWideColumns;
  using Tile = Conv2dWinogradIkTile<rows, columns>;
  using State = Conv2dWinogradIkState<T, NHWC, rows, columns, true>;
  static_assert(Tile::shared_floats * sizeof(float) == kConv2dWinogradIk32SharedBytes, "threadgroup memory length");
  input += int64_t(gid.z) * p.C_in * p.H * p.W;
  output += int64_t(gid.z) * p.C_out * p.outH * p.outW;
  const int o0 = int(PACKED ? gid.x : gid.y) * rows, t0 = int(PACKED ? gid.y : gid.x) * columns;
  int patch_row, patch_col;
  conv2d_winograd_ik32_tile(p, min(t0 + int(tid) / 8, p.tiles - 1), patch_row, patch_col);
  const int row0 = kConv2dWinogradOutTile * patch_row - p.pad, col0 = kConv2dWinogradOutTile * patch_col - p.pad;
  bool inside = true;
  uint pixel_ok = 0;
#pragma clang loop unroll(full)
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
    inside = inside && uint(row0 + i) < uint(p.H);
    inside = inside && uint(col0 + i) < uint(p.W);
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < kConv2dWinogradInTile; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < kConv2dWinogradInTile; ++j) {
      pixel_ok |= uint(row0 + i) < uint(p.H) && uint(col0 + j) < uint(p.W) ? 1u << (4 * i + j) : 0u;
    }
  }
  const int weight_output = min(o0 + Tile::channel(int(tid) % 8, int(tid) / kConv2dWinogradIkBlock), p.C_out - 1);
  const int weight_channel = (int(tid) / 8) % 8;
  const int weight_offset = OHWI ? weight_output * kConv2dWinogradTaps * p.C_in + weight_channel
                                 : (weight_output * p.C_in + weight_channel) * kConv2dWinogradTaps;
  const int plane = NHWC ? int(tid) % 8 : (int(tid) % 8) * p.H * p.W;
  const int pixel = NHWC ? (row0 * p.W + col0) * p.C_in : row0 * p.W + col0;
  State b;
#pragma clang loop unroll(full)
  for (int q = 0; q < kConv2dWinogradCoefficients; ++q) {
#pragma clang loop unroll(full)
    for (int f = 0; f < State::fragments; ++f) {
      b.acc[q][f] = 0.0f;
    }
  }
  if (PACKED ? simd_all(inside) : t0 >= p.border_tiles) {
    conv2d_winograd_ik32_loop<T, NHWC, false, OHWI, PACKED>(
        b.acc, weight, input, weight_offset, plane + pixel, row0, col0, 0, shared, p, tid);
  } else {
    conv2d_winograd_ik32_loop<T, NHWC, true, OHWI, PACKED>(
        b.acc, weight, input, weight_offset, NHWC ? plane + pixel : plane, row0, col0, pixel_ok, shared, p, tid);
  }
  const int lane = int(tid) % c10::metal::simdgroup_size, simdgroup = int(tid) / c10::metal::simdgroup_size;
  const int sg_tile = simdgroup % Tile::tile_groups, sg_out = simdgroup / Tile::tile_groups;
  const int frag_row = ((lane >> 2) & 4) | ((lane >> 1) & 3), frag_col = (((lane >> 2) & 2) | (lane & 1)) * 2;
  const int t = t0 + sg_tile * 8 + frag_row;
  const bool tile_ok = t < p.tiles;
  int out_row, out_col;
  conv2d_winograd_ik32_tile(p, min(t, p.tiles - 1), out_row, out_col);
  const int oh = kConv2dWinogradOutTile * out_row, ow = kConv2dWinogradOutTile * out_col;
  float2 y[kConv2dWinogradOutTile][State::slots];
  b.transform(p, bias, o0, sg_out, frag_col, y);
  if (!NHWC && (t0 >= p.border_tiles || p.outH % 2 == 0) && t0 + columns <= p.tiles && p.outW % 2 == 0) {
    const bool all_channels = o0 + rows <= p.C_out;
    float pixels = (y[0][0].x + y[0][0].y) + (y[1][0].x + y[1][0].y);
    float channels = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 1; k < State::slots; ++k) {
      channels += y[0][k].x;
    }
#pragma clang loop unroll(full)
    for (int f = 0; f < State::fragments; ++f) {
#pragma clang loop unroll(full)
      for (int e = 0; e < 2; ++e) {
        const int o = o0 + Tile::channel(frag_col + e, sg_out * State::fragments + f);
        if (all_channels || o < p.C_out) {
#pragma clang loop unroll(full)
          for (int i = 0; i < kConv2dWinogradOutTile; ++i) {
            *reinterpret_cast<device vec<T, 2>*>(output + (o * p.outH + oh + i) * p.outW + ow) =
                vec<T, 2>(T(y[i][2 * f + e].x), T(y[i][2 * f + e].y));
          }
        }
      }
    }
    if (isfinite(pixels + channels)) {
      return;
    }
  } else if (!b.store(p, output, y, o0, sg_out, frag_col, oh, ow, tile_ok, bool_constant<NHWC>{})) {
    return;
  }
  const Conv2dWinogradRepairParams repair{p.C_in, p.H, p.W, p.pad, p.pad, NHWC, OHWI};
  device const T* repair_bias = p.has_bias ? bias : nullptr;
  for (int f = 0; f < State::fragments; ++f) {
    const int og = sg_out * State::fragments + f;
    for (int e = 0; e < 2; ++e) {
      const int o = o0 + Tile::channel(frag_col + e, og);
      if (tile_ok && o < p.C_out) {
        for (int i = 0; i < kConv2dWinogradOutTile && oh + i < p.outH; ++i) {
          for (int j = 0; j < kConv2dWinogradOutTile && ow + j < p.outW; ++j) {
            device T* dst = output +
                (NHWC ? int64_t((oh + i) * p.outW + ow + j) * p.C_out + o
                      : (int64_t(o) * p.outH + oh + i) * p.outW + ow + j);
            conv2d_winograd_repair_at(dst, repair_bias, input, weight, repair, o, oh + i, ow + j);
          }
        }
      }
    }
  }
}

// The packed variant runs 256 threads with a 512-thread limit, about 1.5x faster on M1 Pro and M2.
template <typename T, bool NHWC, bool OHWI>
[[max_total_threads_per_threadgroup(2 * kConv2dWinogradSimdgroups * c10::metal::simdgroup_size)]] kernel void
conv2d_winograd_ik32(device const T* input [[buffer(0)]],
                     device const T* weight [[buffer(1)]],
                     device const T* bias [[buffer(2)]],
                     device T* output [[buffer(3)]],
                     constant Conv2dWinogradParams& p [[buffer(4)]],
                     threadgroup float* shared [[threadgroup(0)]],
                     uint3 gid [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
  conv2d_winograd_ik32_impl<T, NHWC, OHWI, true>(input, weight, bias, output, p, shared, gid, tid);
}

template <typename T>
[[max_total_threads_per_threadgroup(kConv2dWinogradSimdgroups * c10::metal::simdgroup_size)]] kernel void
conv2d_winograd_ik32_nchw_vec(device const T* input [[buffer(0)]],
                              device const T* weight [[buffer(1)]],
                              device const T* bias [[buffer(2)]],
                              device T* output [[buffer(3)]],
                              constant Conv2dWinogradParams& p [[buffer(4)]],
                              uint3 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float shared[kConv2dWinogradIk32SharedBytes / sizeof(float)];
  conv2d_winograd_ik32_impl<T, false, false, false>(input, weight, bias, output, p, shared, gid, tid);
}

template <typename T>
kernel void conv2d_winograd_ik_weights(device const T* weight [[buffer(0)]],
                                       device T* output [[buffer(1)]],
                                       constant int& channels [[buffer(2)]],
                                       uint i [[thread_position_in_grid]]) {
  const int tap = int(i) % kConv2dWinogradTaps, pair = int(i) / kConv2dWinogradTaps;
  const int o = pair / channels, c = pair - o * channels;
  output[i] = weight[(int64_t(o) * kConv2dWinogradTaps + tap) * channels + c];
}

template <typename T>
kernel void conv2d_winograd_pad(device const T* input [[buffer(0)]],
                                device T* padded [[buffer(1)]],
                                constant Conv2dWinogradPadParams& p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  const int q = int(gid);
  if (q >= p.count) {
    return;
  }
  const int padded_row = q / p.row_vectors, x0 = (q - padded_row * p.row_vectors) * 4;
  const int plane = padded_row / p.Hp, sy = padded_row - plane * p.Hp - p.top;
  const bool row_ok = uint(sy) < uint(p.H);
  device const T* src = input + (int64_t(plane) * p.H + clamp(sy, 0, p.H - 1)) * p.W;
  device T* dst = padded + int64_t(padded_row) * p.Wp;
  for (int k = 0; k < 4 && x0 + k < p.Wp; ++k) {
    const int sx = x0 + k - p.left;
    dst[x0 + k] = row_ok && uint(sx) < uint(p.W) ? src[sx] : T(0);
  }
}

#define CONV2D_WINOGRAD_ARGS(DT) device const DT*, device DT*, constant Conv2dWinogradParams&

#define INSTANTIATE_CONV2D_WINOGRAD(DT, LAYOUT, NHWC, BM, BN)                            \
  template [[host_name("conv2d_winograd_" #LAYOUT "_" #BM "x" #BN "_" #DT)]] kernel void \
  conv2d_winograd<DT, BM, BN, NHWC, NHWC>(                                               \
      device const DT*, device const DT*, device const float*, CONV2D_WINOGRAD_ARGS(DT), uint3, uint, uint);

#define INSTANTIATE_CONV2D_WINOGRAD_TILES(DT, LAYOUT, NHWC) \
  INSTANTIATE_CONV2D_WINOGRAD(DT, LAYOUT, NHWC, 16, 16)     \
  INSTANTIATE_CONV2D_WINOGRAD(DT, LAYOUT, NHWC, 16, 32)     \
  INSTANTIATE_CONV2D_WINOGRAD(DT, LAYOUT, NHWC, 32, 16)     \
  INSTANTIATE_CONV2D_WINOGRAD(DT, LAYOUT, NHWC, 32, 32)

#define INSTANTIATE_CONV2D_WINOGRAD_WEIGHTS(DT, KC)                                                           \
  template [[host_name("conv2d_winograd_weights_" #KC "_" #DT)]] kernel void conv2d_winograd_weights<DT, KC>( \
      device const DT*, device float*, constant Conv2dWinogradParams&, uint2);

#define INSTANTIATE_CONV2D_WINOGRAD_ALL(DT)          \
  INSTANTIATE_CONV2D_WINOGRAD_WEIGHTS(DT, 8)         \
  INSTANTIATE_CONV2D_WINOGRAD_WEIGHTS(DT, 16)        \
  INSTANTIATE_CONV2D_WINOGRAD_TILES(DT, nchw, false) \
  INSTANTIATE_CONV2D_WINOGRAD_TILES(DT, nhwc, true)

#define INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, BM, BN, PACKED, SUFFIX)                  \
  template[[host_name("conv2d_winograd_ik_" #LAYOUT "_" #BM "x" #BN "_" #DT SUFFIX)]] kernel void \
  conv2d_winograd_ik<DT, NHWC, BM, BN, PACKED>(                                                   \
      device const DT*, device const DT*, CONV2D_WINOGRAD_ARGS(DT), uint3, uint);

// Keep the tiles in sync with plan_conv2d_winograd, the packed ones with plan_conv2d_winograd_m1pro.
#define INSTANTIATE_CONV2D_WINOGRAD_IK_TILES(DT, LAYOUT, NHWC)        \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 8, 16, false, "")  \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 32, 32, false, "") \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 16, 32, false, "") \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 16, 16, false, "")

#define INSTANTIATE_CONV2D_WINOGRAD_IK_ALL(DT)                                                          \
  INSTANTIATE_CONV2D_WINOGRAD_IK_TILES(DT, nchw, false)                                                 \
  INSTANTIATE_CONV2D_WINOGRAD_IK_TILES(DT, nhwc, true)                                                  \
  template [[host_name("conv2d_winograd_ik_weights_" #DT)]] kernel void conv2d_winograd_ik_weights<DT>( \
      device const DT*, device DT*, constant int&, uint);

#define INSTANTIATE_CONV2D_WINOGRAD_IK_OIHW(TILE_FIRST, SUFFIX)                          \
  template [[host_name("conv2d_winograd_ik_nhwc_32x32_bfloat_oihw" SUFFIX)]] kernel void \
  conv2d_winograd_ik<bfloat, true, 32, 32, false, true, TILE_FIRST>(                     \
      device const bfloat*, device const bfloat*, CONV2D_WINOGRAD_ARGS(bfloat), uint3, uint);

#define INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_TILES(DT, LAYOUT, NHWC)       \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 8, 16, true, "_packed")  \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 16, 16, true, "_packed") \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, LAYOUT, NHWC, 32, 16, true, "_packed")

#define INSTANTIATE_CONV2D_WINOGRAD_IK32(DT, LAYOUT, NHWC, OHWI)                                                    \
  template [[host_name("conv2d_winograd_ik32_" #LAYOUT "_" #DT)]] kernel void conv2d_winograd_ik32<DT, NHWC, OHWI>( \
      device const DT*, device const DT*, CONV2D_WINOGRAD_ARGS(DT), threadgroup float*, uint3, uint);

#define INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_ALL(DT)                                     \
  INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_TILES(DT, nchw, false)                            \
  INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_TILES(DT, nhwc, true)                             \
  INSTANTIATE_CONV2D_WINOGRAD_IK(DT, nchw, false, 16, 32, true, "_packed")                \
  INSTANTIATE_CONV2D_WINOGRAD_IK32(DT, nchw, false, false)                                \
  INSTANTIATE_CONV2D_WINOGRAD_IK32(DT, nhwc, true, false)                                 \
  INSTANTIATE_CONV2D_WINOGRAD_IK32(DT, nhwc_ohwi, true, true)                             \
  template [[host_name("conv2d_winograd_pad_" #DT)]] kernel void conv2d_winograd_pad<DT>( \
      device const DT*, device DT*, constant Conv2dWinogradPadParams&, uint);

#define INSTANTIATE_CONV2D_WINOGRAD_IK32_NCHW_VEC(DT)                                                         \
  template [[host_name("conv2d_winograd_ik32_nchw_vec_" #DT)]] kernel void conv2d_winograd_ik32_nchw_vec<DT>( \
      device const DT*, device const DT*, CONV2D_WINOGRAD_ARGS(DT), uint3, uint);

#endif // __METAL__
