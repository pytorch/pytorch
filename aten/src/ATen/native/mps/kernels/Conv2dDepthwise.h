#pragma once

#include <c10/metal/common.h>

C10_METAL_CONSTEXPR int32_t kConv2dDepthwiseVector = 4; // elements of an aligned NCHW row vector

#if defined(__METAL__)
#include <ATen/native/mps/kernels/Convolution.h>
#include <metal_stdlib>
using namespace metal;

template <typename T, int CV>
struct Conv2dDepthwiseLane;

template <typename T>
struct Conv2dDepthwiseLane<T, 1> {
  using V = float;
  static V load(device const T* q) {
    return float(*q);
  }
  static V gather(device const T* q, int) {
    return float(q[0]);
  }
  static void store(device T* q, V v) {
    *q = T(v);
  }
};

template <typename T>
struct Conv2dDepthwiseLane<T, 2> {
  using V = float2;
  static V load(device const T* q) {
    return float2(*reinterpret_cast<device const vec<T, 2>*>(q));
  }
  static V gather(device const T* q, int stride) {
    return float2(float(q[0]), float(q[stride]));
  }
  static void store(device T* q, V v) {
    *reinterpret_cast<device vec<T, 2>*>(q) = vec<T, 2>(v);
  }
};

template <typename T>
struct Conv2dDepthwiseLane<T, 4> {
  using V = float4;
  static V load(device const T* q) {
    return float4(*reinterpret_cast<device const vec<T, 4>*>(q));
  }
  static V gather(device const T* q, int stride) {
    return float4(float(q[0]), float(q[stride]), float(q[2 * stride]), float(q[3 * stride]));
  }
  static void store(device T* q, V v) {
    *reinterpret_cast<device vec<T, 4>*>(q) = vec<T, 4>(v);
  }
};

template <int K, int S, int OPT, typename V, typename Tap>
inline __attribute__((always_inline)) void conv2d_depthwise_row(thread const V (&win)[(OPT - 1) * S + K],
                                                                Tap tap,
                                                                thread V (&acc)[OPT]) {
#pragma unroll
  for (int kw = 0; kw < K; ++kw) {
    const V w = tap(kw);
#pragma unroll
    for (int j = 0; j < OPT; ++j) {
      acc[j] = fma(win[j * S + kw], w, acc[j]);
    }
  }
}

template <typename T, int OPT>
inline __attribute__((always_inline)) void conv2d_depthwise_store_nchw(device T* row,
                                                                       int ow0,
                                                                       int outW,
                                                                       thread const float (&acc)[OPT],
                                                                       bool vectors) {
  if (vectors) {
#pragma unroll
    for (int j = 0; j < OPT; j += kConv2dDepthwiseVector) {
      *reinterpret_cast<device vec<T, kConv2dDepthwiseVector>*>(row + j) =
          vec<T, kConv2dDepthwiseVector>(float4(acc[j], acc[j + 1], acc[j + 2], acc[j + 3]));
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < OPT; ++j) {
    if (ow0 + j < outW) {
      row[j] = T(acc[j]);
    }
  }
}

// Flat thread index of an NCHW grid: strips of a row fastest, then rows, channels and images.
struct Conv2dDepthwiseNchwThread {
  int ow0, oh, o, n;
};

template <int OPT>
inline Conv2dDepthwiseNchwThread conv2d_depthwise_nchw_thread(uint gid, constant Conv2DParams& p) {
  const int strips = (p.outW + OPT - 1) / OPT;
  int i = int(gid);
  Conv2dDepthwiseNchwThread t;
  t.ow0 = i % strips * OPT;
  i /= strips;
  t.oh = i % p.outH;
  i /= p.outH;
  t.o = i % p.C_out;
  t.n = i / p.C_out;
  return t;
}

// Element loads: any width, padding, vertical stride or dilation.
template <typename T, int K, int S, int OPT>
kernel void conv2d_depthwise_nchw(device const T* input [[buffer(0)]],
                                  device const T* weight [[buffer(1)]],
                                  device T* output [[buffer(2)]],
                                  constant Conv2DParams& p [[buffer(3)]],
                                  device const T* bias [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
  const auto t = conv2d_depthwise_nchw_thread<OPT>(gid, p);
  device const T* x = input + (int64_t(t.n) * p.C_in + t.o / (p.C_out / p.C_in)) * p.H * p.W;
  device const T* taps = weight + t.o * K * K;
  constexpr int WC = (OPT - 1) * S + K;
  const int iw0 = t.ow0 * S - p.padW;
  const float b = p.has_bias ? float(bias[t.o]) : 0.0f;
  float acc[OPT];
#pragma unroll
  for (int j = 0; j < OPT; ++j) {
    acc[j] = b;
  }
#pragma unroll
  for (int kh = 0; kh < K; ++kh) {
    const int ih = t.oh * p.sH - p.padH + kh * p.dH;
    if (ih < 0 || ih >= p.H) {
      continue;
    }
    device const T* row = x + int64_t(ih) * p.W;
    float win[WC];
#pragma unroll
    for (int l = 0; l < WC; ++l) {
      const int iw = iw0 + l;
      const float v = float(row[clamp(iw, 0, p.W - 1)]);
      win[l] = iw >= 0 && iw < p.W ? v : 0.0f;
    }
    conv2d_depthwise_row<K, S, OPT>(win, [&](int kw) { return float(taps[kh * K + kw]); }, acc);
  }
  device T* out = output + ((int64_t(t.n) * p.C_out + t.o) * p.outH + t.oh) * p.outW + t.ow0;
  conv2d_depthwise_store_nchw<T, OPT>(out, t.ow0, p.outW, acc, false);
}

// Aligned vector loads: rows of whole vectors, PAD columns of padding, strips that start on vectors.
template <typename T, int K, int S, int OPT, int PAD>
kernel void conv2d_depthwise_nchw_vec(device const T* input [[buffer(0)]],
                                      device const T* weight [[buffer(1)]],
                                      device T* output [[buffer(2)]],
                                      constant Conv2DParams& p [[buffer(3)]],
                                      device const T* bias [[buffer(4)]],
                                      uint gid [[thread_position_in_grid]]) {
  constexpr int V = kConv2dDepthwiseVector;
  static_assert(OPT * S % V == 0, "strips start on vectors");
  const auto t = conv2d_depthwise_nchw_thread<OPT>(gid, p);
  device const T* x = input + (int64_t(t.n) * p.C_in + t.o / (p.C_out / p.C_in)) * p.H * p.W;
  device const T* taps = weight + t.o * K * K;
  constexpr int WC = (OPT - 1) * S + K, SHIFT = (V - PAD % V) % V, NV = (SHIFT + WC + V - 1) / V;
  const int a0 = t.ow0 * S - PAD - SHIFT;
  const float b = p.has_bias ? float(bias[t.o]) : 0.0f;
  float acc[OPT];
#pragma unroll
  for (int j = 0; j < OPT; ++j) {
    acc[j] = b;
  }
#pragma unroll
  for (int kh = 0; kh < K; ++kh) {
    const int ih = t.oh * p.sH - p.padH + kh * p.dH;
    if (ih < 0 || ih >= p.H) {
      continue;
    }
    device const T* row = x + int64_t(ih) * p.W;
    float loaded[NV * V];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      const int col = a0 + v * V;
      const vec<T, V> q = *reinterpret_cast<device const vec<T, V>*>(row + clamp(col, 0, p.W - V));
      const bool inside = col >= 0 && col < p.W;
#pragma unroll
      for (int e = 0; e < V; ++e) {
        loaded[v * V + e] = inside ? float(q[e]) : 0.0f;
      }
    }
    float win[WC];
#pragma unroll
    for (int l = 0; l < WC; ++l) {
      win[l] = loaded[SHIFT + l];
    }
    conv2d_depthwise_row<K, S, OPT>(win, [&](int kw) { return float(taps[kh * K + kw]); }, acc);
  }
  device T* out = output + ((int64_t(t.n) * p.C_out + t.o) * p.outH + t.oh) * p.outW + t.ow0;
  conv2d_depthwise_store_nchw<T, OPT>(out, t.ow0, p.outW, acc, p.outW % V == 0 && t.ow0 + OPT <= p.outW);
}

template <typename T, int K, int S, int OPT, int ROWS>
kernel void conv2d_depthwise_nchw_rows(device const T* input [[buffer(0)]],
                                       device const T* weight [[buffer(1)]],
                                       device T* output [[buffer(2)]],
                                       constant Conv2DParams& p [[buffer(3)]],
                                       device const T* bias [[buffer(4)]],
                                       uint gid [[thread_position_in_grid]]) {
  constexpr int WC = (OPT - 1) * S + K, IR = (ROWS - 1) * S + K;
  const int strips = (p.outW + OPT - 1) / OPT, row_tiles = (p.outH + ROWS - 1) / ROWS;
  int i = int(gid);
  const int ow0 = i % strips * OPT;
  i /= strips;
  const int oh0 = i % row_tiles * ROWS;
  i /= row_tiles;
  const int o = i % p.C_out, n = i / p.C_out;
  device const T* x = input + (int64_t(n) * p.C_in + o / (p.C_out / p.C_in)) * p.H * p.W;
  device const T* taps = weight + o * K * K;
  const int iw0 = ow0 * S - p.padW;
  const float b = p.has_bias ? float(bias[o]) : 0.0f;
  float acc[ROWS][OPT];
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS; ++r) {
#pragma clang loop unroll(full)
    for (int j = 0; j < OPT; ++j) {
      acc[r][j] = b;
    }
  }
  float w[K * K];
#pragma clang loop unroll(full)
  for (int t = 0; t < K * K; ++t) {
    w[t] = float(taps[t]);
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < IR; ++r) {
    const int ih = oh0 * S - p.padH + r;
    if (ih < 0 || ih >= p.H) {
      continue;
    }
    device const T* row = x + int64_t(ih) * p.W;
    float win[WC];
#pragma clang loop unroll(full)
    for (int l = 0; l < WC; ++l) {
      const int iw = iw0 + l;
      // Padding is never multiplied by zero (Inf * 0 is NaN). Wide tiles branch around the load: a select costs them
      // 9-15% on Apple9. Narrow tiles select after it: the branch costs them 21-27% on the M1 Pro and M2.
      win[l] = OPT > 2 ? (uint(iw) < uint(p.W) ? float(row[iw]) : 0.0f)
                       : select(0.0f, float(row[clamp(iw, 0, p.W - 1)]), uint(iw) < uint(p.W));
    }
#pragma clang loop unroll(full)
    for (int orow = 0; orow < ROWS; ++orow) {
      const int kh = r - orow * S;
      if (kh >= 0 && kh < K) {
#pragma clang loop unroll(full)
        for (int kw = 0; kw < K; ++kw) {
#pragma clang loop unroll(full)
          for (int j = 0; j < OPT; ++j) {
            acc[orow][j] = fma(win[j * S + kw], w[kh * K + kw], acc[orow][j]);
          }
        }
      }
    }
  }
#pragma clang loop unroll(full)
  for (int orow = 0; orow < ROWS; ++orow) {
    if (oh0 + orow < p.outH) {
      device T* out = output + ((int64_t(n) * p.C_out + o) * p.outH + oh0 + orow) * p.outW + ow0;
      conv2d_depthwise_store_nchw<T, OPT>(out, ow0, p.outW, acc[orow], false);
    }
  }
}

template <typename T, int K, int S, int OPT, int CV>
kernel void conv2d_depthwise_nhwc(device const T* input [[buffer(0)]],
                                  device const T* weight [[buffer(1)]],
                                  device T* output [[buffer(2)]],
                                  constant Conv2DParams& p [[buffer(3)]],
                                  device const T* bias [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
  using L = Conv2dDepthwiseLane<T, CV>;
  using V = typename L::V;
  const int strips = (p.outW + OPT - 1) / OPT;
  int i = int(gid);
  const int o0 = i % (p.C_out / CV) * CV;
  i /= p.C_out / CV;
  const int ow0 = i % strips * OPT;
  i /= strips;
  const int oh = i % p.outH, n = i / p.outH, c0 = CV == 1 ? o0 / (p.C_out / p.C_in) : o0;
  device const T* x = input + int64_t(n) * p.H * p.W * p.C_in + c0;
  device const T* taps = weight + o0 * K * K;
  constexpr int WC = (OPT - 1) * S + K;
  const int iw0 = ow0 * S - p.padW;
  const V b = p.has_bias ? L::gather(bias + o0, 1) : V(0.0f);
  V acc[OPT];
#pragma unroll
  for (int j = 0; j < OPT; ++j) {
    acc[j] = b;
  }
#pragma unroll
  for (int kh = 0; kh < K; ++kh) {
    const int ih = oh * p.sH - p.padH + kh * p.dH;
    if (ih < 0 || ih >= p.H) {
      continue;
    }
    device const T* row = x + int64_t(ih) * p.W * p.C_in;
    V win[WC];
#pragma unroll
    for (int l = 0; l < WC; ++l) {
      const int iw = iw0 + l;
      const V v = L::load(row + clamp(iw, 0, p.W - 1) * p.C_in);
      win[l] = iw >= 0 && iw < p.W ? v : V(0.0f);
    }
    conv2d_depthwise_row<K, S, OPT>(win, [&](int kw) { return L::gather(taps + kh * K + kw, K * K); }, acc);
  }
  device T* out = output + ((int64_t(n) * p.outH + oh) * p.outW + ow0) * p.C_out + o0;
#pragma unroll
  for (int j = 0; j < OPT; ++j) {
    if (ow0 + j < p.outW) {
      L::store(out + j * p.C_out, acc[j]);
    }
  }
}

#define CONV2D_DEPTHWISE_ARGS(DT) \
  device const DT*, device const DT*, device DT*, constant Conv2DParams&, device const DT*, uint

#define INSTANTIATE_CONV2D_DEPTHWISE(KERNEL, DT, K, S, OPT, TAG, X)                                             \
  template[[host_name(#KERNEL "_" #DT "_k" #K "_s" #S "_c" #OPT TAG #X)]] kernel void KERNEL<DT, K, S, OPT, X>( \
      CONV2D_DEPTHWISE_ARGS(DT));

#define INSTANTIATE_CONV2D_DEPTHWISE_NCHW(DT, K, S, OPT)            \
  template [[host_name("conv2d_depthwise_nchw_" #DT "_k" #K "_s" #S \
                       "_c" #OPT)]] kernel void conv2d_depthwise_nchw<DT, K, S, OPT>(CONV2D_DEPTHWISE_ARGS(DT));

#define INSTANTIATE_CONV2D_DEPTHWISE_ROWS(DT, K, S, OPT, ROWS) \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nchw_rows, DT, K, S, OPT, "_r", ROWS)

// Vector strips at zero and "same" (PAD) padding.
#define INSTANTIATE_CONV2D_DEPTHWISE_VEC(DT, K, S, OPT, PAD)                      \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nchw_vec, DT, K, S, OPT, "_p", 0) \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nchw_vec, DT, K, S, OPT, "_p", PAD)

// Element strips of OPT columns, vector strips of VOPT columns, channels-last lanes of 1 and 2 channels over COLS
// columns.
#define INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, K, S, OPT, VOPT, PAD, COLS)    \
  INSTANTIATE_CONV2D_DEPTHWISE_NCHW(DT, K, S, OPT)                             \
  INSTANTIATE_CONV2D_DEPTHWISE_VEC(DT, K, S, VOPT, PAD)                        \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, K, S, COLS, "_l", 1) \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, K, S, COLS, "_l", 2)

// Exactly the kernels plan_conv2d_depthwise asks for (keep in sync): ragged stride-1 3x3 rows also take 4-column
// strips, and 7x7 lanes 4 channels.
#define INSTANTIATE_CONV2D_DEPTHWISE_ALL(DT)                                \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 3, 1, 8, 8, 1, 4)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 3, 2, 4, 8, 1, 4)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 5, 1, 8, 8, 2, 4)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 5, 2, 4, 8, 2, 4)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 7, 1, 4, 4, 3, 2)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_STRIDE(DT, 7, 2, 4, 4, 3, 2)                 \
  INSTANTIATE_CONV2D_DEPTHWISE_NCHW(DT, 3, 1, 4)                            \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, 7, 1, 2, "_l", 4) \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, 7, 2, 2, "_l", 4)

// 16-bit dtypes only: 3x3 row tiles (before Apple10) and 3x3 lanes of 4 channels.
#define INSTANTIATE_CONV2D_DEPTHWISE_16BIT(DT)                              \
  INSTANTIATE_CONV2D_DEPTHWISE_ROWS(DT, 3, 1, 4, 4)                         \
  INSTANTIATE_CONV2D_DEPTHWISE_ROWS(DT, 3, 2, 4, 2)                         \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, 3, 1, 4, "_l", 4) \
  INSTANTIATE_CONV2D_DEPTHWISE(conv2d_depthwise_nhwc, DT, 3, 2, 4, "_l", 4)

#endif // __METAL__
