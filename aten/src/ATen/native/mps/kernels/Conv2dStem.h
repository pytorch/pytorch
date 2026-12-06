#pragma once

#include <c10/metal/common.h>

// conv2d_stem: threads of a threadgroup, each keeping kConv2dStemPixels output
// pixels of a row and kConv2dStemOutputs output channels in registers.
C10_METAL_CONSTEXPR int32_t kConv2dStemLanes = 64;
C10_METAL_CONSTEXPR int32_t kConv2dStemOutputs = 8;
C10_METAL_CONSTEXPR int32_t kConv2dStemPixels = 2;

struct Conv2dStemParams {
  int32_t H;
  int32_t W;
  int32_t O;
  int32_t outH;
  int32_t outW;
  int32_t pairs; // ceil(outW / kConv2dStemPixels)
  bool has_bias;
};

// conv2d_stem_wide threadgroups (MPS's shapes): pixel lanes x groups of
// kConv2dStemOutputs outputs; a thread keeps `pixels` output pixels of a row.
constexpr int32_t conv2d_stem_wide_lanes(int32_t stride) {
  return stride == 1 ? 16 : 32;
}
constexpr int32_t conv2d_stem_wide_groups(int32_t stride) {
  return stride == 1 ? 4 : 2;
}
constexpr int32_t conv2d_stem_wide_pixels(int32_t stride) {
  return stride == 1 ? 4 : 3;
}

struct Conv2dStemWideParams {
  int32_t H;
  int32_t W;
  int32_t O;
  int32_t O8; // O rounded up to a multiple of kConv2dStemOutputs
  int32_t outH;
  int32_t outW;
  int32_t groups; // outH * ceil(outW / conv2d_stem_wide_pixels(stride))
  bool has_bias;
};

#if defined(__METAL__)
#include <metal_stdlib>
using namespace metal;

template <typename T, int PAD>
kernel void conv2d_stem(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Conv2dStemParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  constexpr int K = 3, S = 2, OB = kConv2dStemOutputs, OB4 = OB / 4;
  constexpr int span = S + K, head = PAD & 3, vectors = (span - head) / 4;
  threadgroup float4 staged[K * K * OB4];
  threadgroup float* floats = reinterpret_cast<threadgroup float*>(staged);
  const int idx = int(tg.x) * kConv2dStemLanes + int(lane);
  const int oh = idx / p.pairs, pair = idx - oh * p.pairs, o0 = int(tg.z) * OB;
  for (int i = int(lane); i < K * K * OB; i += kConv2dStemLanes) {
    const int tap = i / OB, o = o0 + i - tap * OB;
    floats[i] = o < p.O ? float(weight[o * K * K + tap]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (oh >= p.outH) {
    return;
  }
  const int ow = pair * kConv2dStemPixels;
  float4 a0[OB4], a1[OB4];
#pragma unroll
  for (int j = 0; j < OB4; ++j) {
    float4 initial = float4(0.0f);
    if (p.has_bias) {
      initial = float4(
          o0 + 4 * j + 0 < p.O ? float(bias[o0 + 4 * j + 0]) : 0.0f,
          o0 + 4 * j + 1 < p.O ? float(bias[o0 + 4 * j + 1]) : 0.0f,
          o0 + 4 * j + 2 < p.O ? float(bias[o0 + 4 * j + 2]) : 0.0f,
          o0 + 4 * j + 3 < p.O ? float(bias[o0 + 4 * j + 3]) : 0.0f);
    }
    a0[j] = initial;
    a1[j] = initial;
  }
  const int h0 = oh * S - PAD, w0 = ow * S - PAD;
#pragma unroll
  for (int kh = 0; kh < K; ++kh) {
    const int h = h0 + kh;
    const bool row_ok = h >= 0 && h < p.H;
    device const T* row = input + (row_ok ? int64_t(h) * p.W : 0);
    float v[span];
    const int w4 = w0 + head;
    if ((p.W & 3) == 0 && row_ok && w4 >= 0 && w4 + 4 * vectors <= p.W) {
#pragma unroll
      for (int i = 0; i < head; ++i) {
        v[i] = w0 + i >= 0 ? float(row[w0 + i]) : 0.0f;
      }
#pragma unroll
      for (int b = 0; b < vectors; ++b) {
        const packed_vec<T, 4> q =
            *reinterpret_cast<device const packed_vec<T, 4>*>(row + w4 + 4 * b);
        v[head + 4 * b + 0] = float(q[0]);
        v[head + 4 * b + 1] = float(q[1]);
        v[head + 4 * b + 2] = float(q[2]);
        v[head + 4 * b + 3] = float(q[3]);
      }
#pragma unroll
      for (int i = head + 4 * vectors; i < span; ++i) {
        v[i] = w0 + i < p.W ? float(row[w0 + i]) : 0.0f;
      }
    } else {
#pragma unroll
      for (int i = 0; i < span; ++i) {
        const int w = w0 + i;
        v[i] = row_ok && w >= 0 && w < p.W ? float(row[w]) : 0.0f;
      }
    }
#pragma unroll
    for (int kw = 0; kw < K; ++kw) {
      float4 w[OB4];
#pragma unroll
      for (int j = 0; j < OB4; ++j) {
        w[j] = staged[(kh * K + kw) * OB4 + j];
      }
#pragma unroll
      for (int j = 0; j < OB4; ++j) {
        a0[j] = fma(float4(v[kw]), w[j], a0[j]);
        a1[j] = fma(float4(v[S + kw]), w[j], a1[j]);
      }
    }
  }
  const int64_t plane = int64_t(p.outH) * p.outW;
  device T* dst = output + int64_t(o0) * plane + int64_t(oh) * p.outW + ow;
  if ((p.outW & 1) == 0) {
#pragma unroll
    for (int j = 0; j < OB; ++j) {
      if (o0 + j < p.O) {
        *reinterpret_cast<device vec<T, 2>*>(dst + int64_t(j) * plane) =
            vec<T, 2>(T(a0[j / 4][j % 4]), T(a1[j / 4][j % 4]));
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < OB; ++j) {
      if (o0 + j < p.O) {
        dst[int64_t(j) * plane] = T(a0[j / 4][j % 4]);
        if (ow + 1 < p.outW) {
          dst[int64_t(j) * plane + 1] = T(a1[j / 4][j % 4]);
        }
      }
    }
  }
}

template <typename T, int CIN, int K, int S, int PAD>
kernel void conv2d_stem_wide(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Conv2dStemWideParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
  constexpr int OB = kConv2dStemOutputs, PIX = conv2d_stem_wide_pixels(S);
  constexpr int span = (PIX - 1) * S + K;
  const int group = int(tg.y) * conv2d_stem_wide_lanes(S) + int(tid.x);
  const int o0 = (int(tg.z) * conv2d_stem_wide_groups(S) + int(tid.z)) * OB;
  if (group >= p.groups || o0 >= p.O) {
    return;
  }
  const int groups_w = (p.outW + PIX - 1) / PIX, oh = group / groups_w;
  const int ow = (group - oh * groups_w) * PIX;
  float4 acc[PIX][2];
  float4 b0 = float4(0.0f), b1 = float4(0.0f);
  if (p.has_bias) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      b0[j] = o0 + j < p.O ? float(bias[o0 + j]) : 0.0f;
      b1[j] = o0 + 4 + j < p.O ? float(bias[o0 + 4 + j]) : 0.0f;
    }
  }
#pragma clang loop unroll(full)
  for (int x = 0; x < PIX; ++x) {
    acc[x][0] = b0;
    acc[x][1] = b1;
  }
  const int h0 = oh * S - PAD, w0 = ow * S - PAD, plane = p.H * p.W;
#pragma clang loop unroll(disable)
  for (int step = 0; step < CIN * K; ++step) {
    const int c = step / K, kh = step - c * K, h = h0 + kh;
    float v[span];
    const bool row_ok = h >= 0 && h < p.H;
    device const T* row =
        input + c * plane + (PAD == 0 ? h : clamp(h, 0, p.H - 1)) * p.W;
#pragma clang loop unroll(full)
    for (int i = 0; i < span; ++i) {
      const int w = w0 + i;
      const uint mask = row_ok && uint(w) < uint(p.W) ? ~0u : 0u;
      v[i] = PAD == 0
          ? float(row[min(w, p.W - 1)])
          : as_type<float>(
                as_type<uint>(float(row[clamp(w, 0, p.W - 1)])) & mask);
    }
#pragma clang loop unroll(full)
    for (int kw = 0; kw < K; ++kw) {
      const uint4 q = *reinterpret_cast<device const uint4*>(
          weight + (step * K + kw) * p.O8 + o0);
      const float4 wa = as_type<float4>(
          uint4(q.x << 16, q.x & 0xFFFF0000u, q.y << 16, q.y & 0xFFFF0000u));
      const float4 wb = as_type<float4>(
          uint4(q.z << 16, q.z & 0xFFFF0000u, q.w << 16, q.w & 0xFFFF0000u));
#pragma clang loop unroll(full)
      for (int x = 0; x < PIX; ++x) {
        acc[x][0] = fma(float4(v[x * S + kw]), wa, acc[x][0]);
        acc[x][1] = fma(float4(v[x * S + kw]), wb, acc[x][1]);
      }
    }
  }
  const int out_plane = p.outH * p.outW;
  device T* dst = output + o0 * out_plane + oh * p.outW + ow;
  const bool whole = p.outW % PIX == 0;
#pragma clang loop unroll(full)
  for (int j = 0; j < OB; ++j) {
    if (o0 + j >= p.O) {
      continue;
    }
    device T* d = dst + j * out_plane;
    if (PIX == 4 && whole) {
      *reinterpret_cast<device vec<T, 4>*>(d) = vec<T, 4>(
          T(acc[0][j / 4][j % 4]),
          T(acc[1][j / 4][j % 4]),
          T(acc[2][j / 4][j % 4]),
          T(acc[3][j / 4][j % 4]));
      continue;
    }
#pragma clang loop unroll(full)
    for (int x = 0; x < PIX; ++x) {
      if (ow + x < p.outW) {
        d[x] = T(acc[x][j / 4][j % 4]);
      }
    }
  }
}

// weight [O][taps] -> transposed [taps][O8], the padding outputs zero.
template <typename T>
kernel void conv2d_stem_wide_weights(
    device const T* weight [[buffer(0)]],
    device T* transposed [[buffer(1)]],
    constant Conv2dStemWideParams& p [[buffer(2)]],
    constant int32_t& taps [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int tap = int(gid) / p.O8, o = int(gid) - tap * p.O8;
  if (tap < taps) {
    transposed[gid] = o < p.O ? weight[o * taps + tap] : T(0);
  }
}

#define CONV2D_STEM_ARGS(DT, PARAMS)                                \
  device const DT*, device const DT*, device const DT*, device DT*, \
      constant PARAMS&, uint3

#define INSTANTIATE_CONV2D_STEM(DT, PAD)                              \
  template [[host_name("conv2d_stem_k3_p" #PAD "_" #DT)]] kernel void \
      conv2d_stem<DT, PAD>(CONV2D_STEM_ARGS(DT, Conv2dStemParams), uint);

#define INSTANTIATE_CONV2D_STEM_WIDE(DT, CIN, K, S, PAD)                   \
  template [[host_name("conv2d_stem_wide_c" #CIN "_k" #K "_s" #S "_p" #PAD \
                       "_" #DT)]] kernel void                              \
      conv2d_stem_wide<DT, CIN, K, S, PAD>(                                \
          CONV2D_STEM_ARGS(DT, Conv2dStemWideParams), uint3);

#define INSTANTIATE_CONV2D_STEM_WIDE_WEIGHTS(DT)                      \
  template [[host_name("conv2d_stem_wide_weights_" #DT)]] kernel void \
  conv2d_stem_wide_weights<DT>(                                       \
      device const DT*,                                               \
      device DT*,                                                     \
      constant Conv2dStemWideParams&,                                 \
      constant int32_t&,                                              \
      uint);

#endif // __METAL__
