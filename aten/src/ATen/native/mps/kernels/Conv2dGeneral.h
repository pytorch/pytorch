#pragma once

#include <ATen/native/mps/kernels/Convolution.h>
#include <c10/metal/common.h>

// conv2d_simd: input channel taps a K step stages, simdgroups of a threadgroup
// along the positions and the channels. conv2d_direct: output columns of a
// thread when the grid stays full. Threads of a threadgroup of the flat grids.
C10_METAL_CONSTEXPR int32_t kConv2dSimdK = 16;
C10_METAL_CONSTEXPR int32_t kConv2dSimdgroupsM = 2;
C10_METAL_CONSTEXPR int32_t kConv2dSimdgroupsN = 2;
C10_METAL_CONSTEXPR int32_t kConv2dDirectColumns = 4;
C10_METAL_CONSTEXPR int32_t kConv2dFlatThreads = 256;

struct Conv2dGeneralParams {
  Conv2DParams conv;
  ::c10::metal::array<int64_t, 4> input_strides; // elements, per N, C, H, W
  ::c10::metal::array<int64_t, 4> weight_strides; // per O, I, kH, kW
  ::c10::metal::array<int64_t, 4> output_strides;
};

#if defined(__METAL__)
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

struct Conv2dPosition {
  int n, oh, ow;
};

template <typename IDX>
inline Conv2dPosition conv2d_position(IDX m, constant Conv2DParams& p) {
  const IDX positions = IDX(p.outH) * p.outW;
  Conv2dPosition q;
  q.n = int(m / positions);
  const int rem = int(m - IDX(q.n) * positions);
  q.oh = rem / p.outW;
  q.ow = rem - q.oh * p.outW;
  return q;
}

template <typename T, typename IDX, int BM, int BN>
kernel void conv2d_simd(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2dGeneralParams& gp [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constant Conv2DParams& p = gp.conv;
  constexpr int BK = kConv2dSimdK, F = 8;
  constexpr int WM = kConv2dSimdgroupsM, WN = kConv2dSimdgroupsN;
  constexpr int THREADS = WM * WN * c10::metal::simdgroup_size;
  constexpr int TM = BM / WM / F, TN = BN / WN / F;
  // Padded pitches keep the fragment loads off one threadgroup memory bank.
  constexpr int LDA = BK + F, LDB = BN + F;
  constexpr int AK = BM * BK / THREADS, BR = BK * BN / THREADS;
  static_assert(BM % (WM * F) == 0 && BN % (WN * F) == 0, "whole fragments");
  static_assert(
      AK % 4 == 0 && BK % AK == 0 && BR * (THREADS / BN) == BK && LDA % 4 == 0,
      "gather mappings");
  threadgroup float4 As4[BM * LDA / 4];
  threadgroup float Bs[BK * LDB];
  threadgroup float* As = reinterpret_cast<threadgroup float*>(As4);

  const int tid = int(sg) * c10::metal::simdgroup_size + int(lane);
  const int blocks = (p.C_out_per_group + BN - 1) / BN;
  const int g = int(tgid.x) / blocks, o0 = int(tgid.x) % blocks * BN;
  const IDX total = IDX(p.N) * p.outH * p.outW;
  const int fan_in = p.C_in_per_group * p.kH * p.kW;
  const IDX in_c = IDX(gp.input_strides[1]), in_h = IDX(gp.input_strides[2]),
            in_w = IDX(gp.input_strides[3]);

  const int am = tid % BM, ak0 = tid / BM * AK;
  const IDX m = IDX(tgid.y) * BM + am;
  const bool m_ok = m < total;
  const auto q = conv2d_position(min(m, total - 1), p);
  device const T* image =
      input + IDX(q.n) * gp.input_strides[0] + IDX(g) * p.C_in_per_group * in_c;
  const int ih0 = q.oh * p.sH - p.padH, iw0 = q.ow * p.sW - p.padW;
  const int bn = tid % BN, br0 = tid / BN, o = o0 + bn;
  const bool o_ok = o < p.C_out_per_group;
  device const T* column =
      weight + g * p.C_out_per_group + min(o, p.C_out_per_group - 1);

  simdgroup_matrix<float, F, F> acc[TM][TN];
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = simdgroup_matrix<float, F, F>(0.0f);
    }
  }
  const int wm = int(sg) / WN * (BM / WM), wn = int(sg) % WN * (BN / WN);

  for (int k0 = 0; k0 < fan_in; k0 += BK) {
    const int k = k0 + ak0; // over [kh][kw][c] like the packed weights
    int c = k % p.C_in_per_group;
    const int tap = k / p.C_in_per_group;
    int kw = tap % p.kW, kh = tap / p.kW;
    float a[AK];
    for (int j = 0; j < AK; ++j) {
      const int ih = ih0 + kh * p.dH, iw = iw0 + kw * p.dW;
      const bool ok =
          m_ok && k + j < fan_in && ih >= 0 && ih < p.H && iw >= 0 && iw < p.W;
      const T v = image
          [IDX(c) * in_c + IDX(clamp(ih, 0, p.H - 1)) * in_h +
           IDX(clamp(iw, 0, p.W - 1)) * in_w];
      a[j] = ok ? float(v) : 0.0f;
      if (++c == p.C_in_per_group) {
        c = 0;
        if (++kw == p.kW) {
          kw = 0;
          ++kh;
        }
      }
    }
    float b[BR];
    for (int i = 0; i < BR; ++i) {
      const int kk = k0 + br0 + i * (THREADS / BN);
      const T v = column[IDX(min(kk, fan_in - 1)) * p.C_out];
      b[i] = kk < fan_in && o_ok ? float(v) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < AK; j += 4) {
      *reinterpret_cast<threadgroup float4*>(As + am * LDA + ak0 + j) =
          float4(a[j], a[j + 1], a[j + 2], a[j + 3]);
    }
    for (int i = 0; i < BR; ++i) {
      Bs[(br0 + i * (THREADS / BN)) * LDB + bn] = b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < BK; kk += F) {
      simdgroup_matrix<float, F, F> fa[TM], fb[TN];
      for (int i = 0; i < TM; ++i) {
        simdgroup_load(fa[i], As + (wm + i * F) * LDA + kk, LDA);
      }
      for (int j = 0; j < TN; ++j) {
        simdgroup_load(fb[j], Bs + kk * LDB + wn + j * F, LDB);
      }
      for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
      }
    }
  }

  // A lane holds (row, column) and (row, column + 1) of every fragment.
  const int quad = int(lane) / 4, frow = (quad & 4) + int(lane) / 2 % 4;
  const int fcol = (quad & 2) * 2 + int(lane) % 2 * 2;
  for (int i = 0; i < TM; ++i) {
    const IDX row = IDX(tgid.y) * BM + wm + i * F + frow;
    if (row >= total) {
      continue;
    }
    const auto out = conv2d_position(row, p);
    device T* dst = output + IDX(out.n) * gp.output_strides[0] +
        IDX(out.oh) * gp.output_strides[2] + IDX(out.ow) * gp.output_strides[3];
    for (int j = 0; j < TN; ++j) {
      for (int e = 0; e < 2; ++e) {
        const int oc = o0 + wn + j * F + fcol + e;
        if (oc >= p.C_out_per_group) {
          continue;
        }
        const int og = g * p.C_out_per_group + oc;
        const float v = acc[i][j].thread_elements()[e] +
            (p.has_bias ? float(bias[og]) : 0.0f);
        dst[IDX(og) * gp.output_strides[1]] = T(v);
      }
    }
  }
}

template <typename T, typename IDX, int R>
kernel void conv2d_direct(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2dGeneralParams& gp [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  constant Conv2DParams& p = gp.conv;
  const uint strips = (uint(p.outW) + R - 1) / R;
  uint rem = tid;
  const int ow0 = int(rem % strips) * R;
  rem /= strips;
  const int oh = int(rem % uint(p.outH));
  rem /= uint(p.outH);
  const int co = int(rem % uint(p.C_out)), n = int(rem / uint(p.C_out));
  const int ci0 = co / p.C_out_per_group * p.C_in_per_group;
  const int ih0 = oh * p.sH - p.padH, iw0 = ow0 * p.sW - p.padW;
  const IDX in_c = IDX(gp.input_strides[1]), in_h = IDX(gp.input_strides[2]),
            in_w = IDX(gp.input_strides[3]);
  const IDX w_i = IDX(gp.weight_strides[1]), w_h = IDX(gp.weight_strides[2]),
            w_w = IDX(gp.weight_strides[3]);
  device const T* image = input + IDX(n) * gp.input_strides[0];
  device const T* filter = weight + IDX(co) * gp.weight_strides[0];

  float acc[R];
  const float b = p.has_bias ? float(bias[co]) : 0.0f;
  for (int r = 0; r < R; ++r) {
    acc[r] = b;
  }
  for (int ci = 0; ci < p.C_in_per_group; ++ci) {
    device const T* plane = image + IDX(ci0 + ci) * in_c;
    device const T* taps = filter + IDX(ci) * w_i;
    for (int kh = 0; kh < p.kH; ++kh) {
      const int ih = ih0 + kh * p.dH;
      if (ih < 0 || ih >= p.H) {
        continue;
      }
      device const T* row = plane + IDX(ih) * in_h;
      for (int kw = 0; kw < p.kW; ++kw) {
        const float wv = float(taps[IDX(kh) * w_h + IDX(kw) * w_w]);
        const int iw = iw0 + kw * p.dW;
        for (int r = 0; r < R; ++r) {
          const int iwr = iw + r * p.sW;
          if (iwr >= 0 && iwr < p.W) {
            acc[r] = fma(float(row[IDX(iwr) * in_w]), wv, acc[r]);
          }
        }
      }
    }
  }
  device T* out = output + IDX(n) * gp.output_strides[0] +
      IDX(co) * gp.output_strides[1] + IDX(oh) * gp.output_strides[2];
  for (int r = 0; r < R; ++r) {
    if (ow0 + r < p.outW) {
      out[IDX(ow0 + r) * gp.output_strides[3]] = T(acc[r]);
    }
  }
}

// columns[position][c][kh][kw], position = (n * outH + oh) * outW + ow.
template <typename T, typename IDX>
kernel void conv2d_im2col(
    device const T* input [[buffer(0)]],
    device T* columns [[buffer(1)]],
    constant Conv2dGeneralParams& gp [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]) {
  constant Conv2DParams& p = gp.conv;
  const IDX m = IDX(tid.x);
  const int c = int(tid.y);
  const IDX total = IDX(p.N) * p.outH * p.outW;
  if (m >= total || c >= p.C_in) {
    return;
  }
  const auto q = conv2d_position(m, p);
  device const T* plane = input + IDX(q.n) * gp.input_strides[0] +
      IDX(c) * IDX(gp.input_strides[1]);
  const int taps = p.kH * p.kW;
  device T* dst = columns + (m * p.C_in + c) * taps;
  for (int kh = 0; kh < p.kH; ++kh) {
    const int ih = q.oh * p.sH - p.padH + kh * p.dH;
    const bool row_ok = ih >= 0 && ih < p.H;
    device const T* row =
        plane + IDX(clamp(ih, 0, p.H - 1)) * IDX(gp.input_strides[2]);
    for (int kw = 0; kw < p.kW; ++kw) {
      const int iw = q.ow * p.sW - p.padW + kw * p.dW;
      const bool ok = row_ok && iw >= 0 && iw < p.W;
      const T v = row[IDX(clamp(iw, 0, p.W - 1)) * IDX(gp.input_strides[3])];
      dst[kh * p.kW + kw] = ok ? v : T(0);
    }
  }
}

#define CONV2D_GENERAL_ARGS(DT)                   \
  device const DT*, device const DT*, device DT*, \
      constant Conv2dGeneralParams&, device const DT*

#define INSTANTIATE_CONV2D_SIMD(DT, IDX, INAME, BM, BN)                       \
  template                                                                    \
      [[host_name("conv2d_simd_" #DT "_" INAME "_" #BM "x" #BN)]] kernel void \
          conv2d_simd<DT, IDX, BM, BN>(                                       \
              CONV2D_GENERAL_ARGS(DT), uint3, ushort, ushort);

#define INSTANTIATE_CONV2D_DIRECT(DT, IDX, INAME, R)                         \
  template [[host_name("conv2d_direct_" #DT "_" INAME "_c" #R)]] kernel void \
      conv2d_direct<DT, IDX, R>(CONV2D_GENERAL_ARGS(DT), uint);

static_assert(kConv2dDirectColumns == 4, "the instantiated strip width");

#define INSTANTIATE_CONV2D_GENERAL_INDEX(DT, IDX, INAME)                   \
  template [[host_name("conv2d_im2col_" #DT "_" INAME)]] kernel void       \
  conv2d_im2col<DT, IDX>(                                                  \
      device const DT*, device DT*, constant Conv2dGeneralParams&, uint2); \
  INSTANTIATE_CONV2D_SIMD(DT, IDX, INAME, 64, 64)                          \
  INSTANTIATE_CONV2D_SIMD(DT, IDX, INAME, 64, 32)                          \
  INSTANTIATE_CONV2D_SIMD(DT, IDX, INAME, 32, 64)                          \
  INSTANTIATE_CONV2D_SIMD(DT, IDX, INAME, 32, 32)                          \
  INSTANTIATE_CONV2D_DIRECT(DT, IDX, INAME, 1)                             \
  INSTANTIATE_CONV2D_DIRECT(DT, IDX, INAME, 4)

#define INSTANTIATE_CONV2D_GENERAL(DT)             \
  INSTANTIATE_CONV2D_GENERAL_INDEX(DT, int, "i32") \
  INSTANTIATE_CONV2D_GENERAL_INDEX(DT, long, "i64")

#endif // __METAL__
