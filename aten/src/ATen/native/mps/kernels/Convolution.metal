// Templated conv3d kernels. conv3d_mpp bakes popular geometries into bundled
// entry points; catalog misses use conv3d_simd.
#include <ATen/native/mps/kernels/Conv2dDepthwise.h>
#include <ATen/native/mps/kernels/Conv2dGemv.h>
#include <ATen/native/mps/kernels/Conv2dGeneral.h>
#include <ATen/native/mps/kernels/Conv2dMma.h>
#include <ATen/native/mps/kernels/Conv2dReduce.h>
#include <ATen/native/mps/kernels/Conv2dStem.h>
#include <ATen/native/mps/kernels/Conv2dWinograd.h>
#include <ATen/native/mps/kernels/Convolution.h>
#include <c10/metal/utils.h>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

// Tiled NCDHW -> NDHWC transpose; PyTorch's generic strided copy runs well
// below memory bandwidth for this permutation.
template <typename T, int TC, int TX, int NTH, bool VECR, bool VECW>
kernel void nchw_to_nhwc(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant int2& dims [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup T tile[TC][TX + 1];
  const int C = dims.x, X = dims.y;
  const int c0 = int(tgid.y) * TC;
  const int x0 = int(tgid.x) * TX;
  device const T* s = src + (int64_t)tgid.z * C * X;
  device T* d = dst + (int64_t)tgid.z * C * X;

  if IF_CONSTEXPR (VECR) {
    for (int i = tid; i < TC * (TX / 2); i += NTH) {
      const int x = (i % (TX / 2)) * 2, c = i / (TX / 2);
      const int gc = c0 + c, gx = x0 + x;
      if (gc >= C || gx >= X) {
        continue;
      }
      const int64_t off = (int64_t)gc * X + gx;
      if (gx + 1 < X) {
        vec<T, 2> v = *(device const vec<T, 2>*)(s + off);
        tile[c][x] = v.x;
        tile[c][x + 1] = v.y;
      } else {
        tile[c][x] = s[off];
      }
    }
  } else {
    for (int i = tid; i < TC * TX; i += NTH) {
      const int x = i % TX, c = i / TX;
      const int gc = c0 + c, gx = x0 + x;
      if (gc < C && gx < X) {
        tile[c][x] = s[(int64_t)gc * X + gx];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if IF_CONSTEXPR (VECW) {
    for (int i = tid; i < (TC / 2) * TX; i += NTH) {
      const int c = (i % (TC / 2)) * 2, x = i / (TC / 2);
      const int gc = c0 + c, gx = x0 + x;
      if (gx >= X || gc >= C) {
        continue;
      }
      const int64_t off = (int64_t)gx * C + gc;
      if (gc + 1 < C) {
        *(device vec<T, 2>*)(d + off) = vec<T, 2>(tile[c][x], tile[c + 1][x]);
      } else {
        d[off] = tile[c][x];
      }
    }
  } else {
    for (int i = tid; i < TC * TX; i += NTH) {
      const int c = i % TC, x = i / TC;
      const int gc = c0 + c, gx = x0 + x;
      if (gc < C && gx < X) {
        d[(int64_t)gx * C + gc] = tile[c][x];
      }
    }
  }
}

// Implicit-GEMM conv3d on simdgroup_matrix per (batch, out-depth) plane; k
// walks DHWIO order, geometry is runtime state, fp32 accumulation. IDX = long
// widens the flat spatial index when a plane exceeds int32.
template <typename T, typename IDX, int BM, int BN, int BK, int WM, int WN>
kernel void conv3d_simd(
    device T* act [[buffer(0)]],
    device T* wts [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant Conv3DParams& gP [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constant Conv2DParams& p = gP.conv2d;
  constexpr int TGP = WM * WN * 32;
  constexpr int WT_M = BM / WM, WT_N = BN / WN;
  constexpr int TM = WT_M / 8, TN = WT_N / 8;
  constexpr int LDA = BK + 8, LDB = BN + 8;
  static_assert(BM % (8 * WM) == 0 && BN % (8 * WN) == 0 && BK % 8 == 0, "");
  static_assert(TGP % BK == 0 && TGP % BN == 0, "cooperative load mappings");

  threadgroup T As[BM * LDA];
  threadgroup T Bs[BK * LDB];

  const int tid = int(sgid) * 32 + int(lane);
  const int n_tiles = p.C_out_per_group / BN + (p.C_out_per_group % BN != 0);
  const int g = int(tgid.x) / n_tiles;
  const int n_block = (int(tgid.x) % n_tiles) * BN;
  const IDX m_block = IDX(tgid.y) * BM;
  const int dd = int(tgid.z) % gP.outD;
  const int nb = int(tgid.z) / gP.outD;
  const int c0 = g * p.C_in_per_group;
  const int o0 = g * p.C_out_per_group;

  const IDX M = IDX(p.outH) * p.outW;
  const int K = gP.kD * p.kH * p.kW * p.C_in_per_group;
  const int64_t act_nb = (int64_t)nb * gP.D * p.H * p.W * p.C_in;

  simdgroup_matrix<float, 8, 8> Cfrag[TM][TN];
  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      Cfrag[i][j] = simdgroup_matrix<float, 8, 8>(0);
    }
  }
  const int warp_m = (int(sgid) / WN) * WT_M;
  const int warp_n = (int(sgid) % WN) * WT_N;

  // fixed k-column / n-column per thread so the k -> (c, kw, kh, kd)
  // decomposition happens once per K-tile, not once per element
  const int a_k = tid % BK;
  const int a_r0 = tid / BK;
  const int b_n = tid % BN;
  const int b_r0 = tid / BN;

  for (int k0 = 0; k0 < K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int k = k0 + a_k;
    int di = 0, dh = 0, dw = 0, cc = 0;
    bool k_ok = k < K;
    if (k_ok) {
      cc = k % p.C_in_per_group;
      int r = k / p.C_in_per_group;
      const int kw = r % p.kW;
      r /= p.kW;
      const int kh = r % p.kH;
      const int kd = r / p.kH;
      di = dd * gP.sD - gP.padD + kd * gP.dD;
      dh = kh * p.dH - p.padH;
      dw = kw * p.dW - p.padW;
      k_ok = di >= 0 && di < gP.D;
    }
    for (int rl = a_r0; rl < BM; rl += TGP / BK) {
      const IDX m = m_block + rl;
      T v = T(0);
      if (k_ok && m < M) {
        const int hi = int(m / p.outW) * p.sH + dh;
        const int wi = int(m % p.outW) * p.sW + dw;
        if (hi >= 0 && hi < p.H && wi >= 0 && wi < p.W) {
          v =
              act[act_nb + (((int64_t)di * p.H + hi) * p.W + wi) * p.C_in + c0 +
                  cc];
        }
      }
      As[rl * LDA + a_k] = v;
    }
    for (int rl = b_r0; rl < BK; rl += TGP / BN) {
      const int kb = k0 + rl;
      const int n = n_block + b_n;
      Bs[rl * LDB + b_n] = (kb < K && n < p.C_out_per_group)
          ? wts[(int64_t)kb * p.C_out + o0 + n]
          : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_matrix<T, 8, 8> Afrag[TM];
      simdgroup_matrix<T, 8, 8> Bfrag[TN];
      for (int i = 0; i < TM; ++i) {
        simdgroup_load(Afrag[i], &As[(warp_m + i * 8) * LDA + kk], LDA);
      }
      for (int j = 0; j < TN; ++j) {
        simdgroup_load(Bfrag[j], &Bs[kk * LDB + warp_n + j * 8], LDB);
      }
      for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
          simdgroup_multiply_accumulate(
              Cfrag[i][j], Afrag[i], Bfrag[j], Cfrag[i][j]);
        }
      }
    }
  }

  // per-lane (row, col) ownership within an 8x8 fragment; thread_elements()
  // holds (row, col) and (row, col + 1)
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;

  for (int i = 0; i < TM; ++i) {
    for (int j = 0; j < TN; ++j) {
      const IDX m = m_block + warp_m + i * 8 + fm;
      if (m >= M) {
        continue;
      }
      const int ho = int(m / p.outW), wo = int(m % p.outW);
      for (int e = 0; e < 2; ++e) {
        const int n = n_block + warp_n + j * 8 + fn + e;
        if (n >= p.C_out_per_group) {
          continue;
        }
        float v = Cfrag[i][j].thread_elements()[e];
        const int o = o0 + n;
        if (p.has_bias) {
          v += (float)bias[o];
        }
        int64_t idx;
        if (gP.out_ncdhw) {
          idx = ((((int64_t)nb * p.C_out + o) * gP.outD + dd) * p.outH + ho) *
                  p.outW +
              wo;
        } else {
          idx = ((((int64_t)nb * gP.outD + dd) * p.outH + ho) * p.outW + wo) *
                  p.C_out +
              o;
        }
        dst[idx] = (T)v;
      }
    }
  }
}

#define INSTANTIATE_CONV3D_SIMD(PFX, DT, IDX, BM, BN, BK, WM, WN)            \
  template                                                                   \
      [[host_name(PFX "_" #DT "_" #BM "_" #BN "_" #WM "_" #WN)]] kernel void \
      conv3d_simd<DT, IDX, BM, BN, BK, WM, WN>(                              \
          device DT*,                                                        \
          device DT*,                                                        \
          device DT*,                                                        \
          constant Conv3DParams&,                                            \
          device const DT*,                                                  \
          uint3,                                                             \
          uint,                                                              \
          uint);

// int covers planes within int32; one long variant handles the rest
#define INSTANTIATE_CONV3D_SIMD_ALL(DT)                             \
  INSTANTIATE_CONV3D_SIMD("conv3d_simd", DT, int, 64, 64, 16, 2, 2) \
  INSTANTIATE_CONV3D_SIMD("conv3d_simd", DT, int, 32, 64, 16, 1, 2) \
  INSTANTIATE_CONV3D_SIMD("conv3d_simd_long", DT, long, 64, 64, 16, 2, 2)

INSTANTIATE_CONV3D_SIMD_ALL(float)
INSTANTIATE_CONV3D_SIMD_ALL(half)
INSTANTIATE_CONV3D_SIMD_ALL(bfloat)

#define INSTANTIATE_NCHW_TO_NHWC(DT, TC, TX, VECR, VECW)             \
  template [[host_name("nchw_to_nhwc_" #DT "_" #TC "_" #TX "_" #VECR \
                       "_" #VECW)]] kernel void                      \
  nchw_to_nhwc<DT, TC, TX, 256, VECR, VECW>(                         \
      device const DT*, device DT*, constant int2&, uint3, uint);

#define INSTANTIATE_NCHW_TO_NHWC_ALL(DT)             \
  INSTANTIATE_NCHW_TO_NHWC(DT, 16, 64, false, false) \
  INSTANTIATE_NCHW_TO_NHWC(DT, 16, 64, false, true)  \
  INSTANTIATE_NCHW_TO_NHWC(DT, 16, 64, true, false)  \
  INSTANTIATE_NCHW_TO_NHWC(DT, 16, 64, true, true)   \
  INSTANTIATE_NCHW_TO_NHWC(DT, 32, 32, false, false) \
  INSTANTIATE_NCHW_TO_NHWC(DT, 32, 32, false, true)  \
  INSTANTIATE_NCHW_TO_NHWC(DT, 32, 32, true, false)  \
  INSTANTIATE_NCHW_TO_NHWC(DT, 32, 32, true, true)

INSTANTIATE_NCHW_TO_NHWC_ALL(float)
INSTANTIATE_NCHW_TO_NHWC_ALL(half)
INSTANTIATE_NCHW_TO_NHWC_ALL(bfloat)

// DHWIO copy of an OIDHW weight view; ATen's generic permute copy runs well
// below memory bandwidth for this permutation. Each thread streams one kW row.
template <typename T>
kernel void conv_weight_to_dhwio(
    device const T* source [[buffer(0)]],
    device T* destination [[buffer(1)]],
    constant ConvWeightPermuteParams& params [[buffer(2)]],
    uint3 position [[thread_position_in_grid]]) {
  const int output_channel = position.x;
  const int input_channel = position.y;
  const int kernel_plane_index = position.z;
  const int kernel_height_index = kernel_plane_index % params.kernel_height;
  const int kernel_depth_index = kernel_plane_index / params.kernel_height;
  device const T* source_row = source +
      output_channel * params.output_channel_stride +
      input_channel * params.input_channel_stride +
      kernel_depth_index * params.depth_stride +
      kernel_height_index * params.height_stride;
  device T* destination_row = destination +
      (kernel_plane_index * params.kernel_width *
           params.input_channels_per_group +
       input_channel) *
          params.output_channels +
      output_channel;
  for (uint kernel_width_index = 0; kernel_width_index < params.kernel_width;
       ++kernel_width_index) {
    destination_row
        [kernel_width_index * params.input_channels_per_group *
         params.output_channels] =
            source_row[kernel_width_index * params.width_stride];
  }
}

#define INSTANTIATE_CONV_WEIGHT_TO_DHWIO(DT)                      \
  template [[host_name("conv_weight_to_dhwio_" #DT)]] kernel void \
  conv_weight_to_dhwio<DT>(                                       \
      device const DT*, device DT*, constant ConvWeightPermuteParams&, uint3);

INSTANTIATE_CONV_WEIGHT_TO_DHWIO(float)
INSTANTIATE_CONV_WEIGHT_TO_DHWIO(half)
INSTANTIATE_CONV_WEIGHT_TO_DHWIO(bfloat)

template <typename T, bool OUT_NLC>
kernel void conv1d_depthwise(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2DParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 pos [[thread_position_in_grid]]) {
  const int x = int(pos.x) * kConv1dDepthwiseOutputsPerThread, o = int(pos.y);
  device const T* row =
      input + (int64_t(pos.z) * p.C_in + o / p.C_out_per_group) * p.W;
  float acc[kConv1dDepthwiseOutputsPerThread];
  for (int j = 0; j < kConv1dDepthwiseOutputsPerThread; ++j) {
    acc[j] = p.has_bias ? float(bias[o]) : 0.0f;
  }
  for (int tap = 0; tap < p.kW; ++tap) {
    const float w = float(weight[o * p.kW + tap]);
    for (int j = 0; j < kConv1dDepthwiseOutputsPerThread; ++j) {
      const int i = (x + j) * p.sW + tap * p.dW - p.padW;
      if (i >= 0 && i < p.W) {
        acc[j] += float(row[i]) * w;
      }
    }
  }
  for (int j = 0; j < kConv1dDepthwiseOutputsPerThread && x + j < p.outW; ++j) {
    output
        [OUT_NLC ? (int64_t(pos.z) * p.outW + x + j) * p.C_out + o
                 : (int64_t(pos.z) * p.C_out + o) * p.outW + x + j] = T(acc[j]);
  }
}

#define INSTANTIATE_CONV1D_DEPTHWISE(DT, OUT, OUT_NLC)                 \
  template [[host_name("conv1d_depthwise_" #OUT "_" #DT)]] kernel void \
  conv1d_depthwise<DT, OUT_NLC>(                                       \
      device const DT*,                                                \
      device const DT*,                                                \
      device DT*,                                                      \
      constant Conv2DParams&,                                          \
      device const DT*,                                                \
      uint3);

INSTANTIATE_CONV1D_DEPTHWISE(float, ncl, false)
INSTANTIATE_CONV1D_DEPTHWISE(half, ncl, false)
INSTANTIATE_CONV1D_DEPTHWISE(bfloat, ncl, false)
INSTANTIATE_CONV1D_DEPTHWISE(float, nlc, true)
INSTANTIATE_CONV1D_DEPTHWISE(half, nlc, true)
INSTANTIATE_CONV1D_DEPTHWISE(bfloat, nlc, true)

INSTANTIATE_CONV2D_WINOGRAD_ALL(float)
INSTANTIATE_CONV2D_WINOGRAD_ALL(half)
INSTANTIATE_CONV2D_WINOGRAD_ALL(bfloat)
INSTANTIATE_CONV2D_WINOGRAD_IK_ALL(half)
INSTANTIATE_CONV2D_WINOGRAD_IK_ALL(bfloat)
INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_ALL(bfloat)
INSTANTIATE_CONV2D_WINOGRAD_IK_OIHW(false, "")
INSTANTIATE_CONV2D_WINOGRAD_IK_OIHW(true, "_tile_first")

// Pixel by channel fragments, layout, unguarded loads, channel blocks per
// step: keep in sync with plan_conv2d_mma.
INSTANTIATE_CONV2D_MMA(2, 2, 0, false, 1, "")
INSTANTIATE_CONV2D_MMA(2, 2, 0, true, 1, "_u")
INSTANTIATE_CONV2D_MMA(2, 2, 0, true, 2, "_u2")
INSTANTIATE_CONV2D_MMA(2, 2, 1, false, 1, "")
INSTANTIATE_CONV2D_MMA(2, 2, 1, true, 1, "_u")
INSTANTIATE_CONV2D_MMA(2, 4, 0, false, 1, "")
INSTANTIATE_CONV2D_MMA(2, 4, 0, true, 1, "_u")
INSTANTIATE_CONV2D_MMA(2, 4, 1, false, 1, "")
INSTANTIATE_CONV2D_MMA(2, 4, 1, true, 1, "_u")
INSTANTIATE_CONV2D_MMA(4, 4, 0, false, 1, "")
INSTANTIATE_CONV2D_MMA(4, 4, 0, true, 1, "_u")
INSTANTIATE_CONV2D_MMA(4, 4, 0, true, 2, "_u2")
INSTANTIATE_CONV2D_MMA(4, 4, 1, false, 1, "")
INSTANTIATE_CONV2D_MMA(4, 4, 1, true, 1, "_u")
INSTANTIATE_CONV2D_MMA_FOLDED(2, 0)
INSTANTIATE_CONV2D_MMA_FOLDED(2, 1)
INSTANTIATE_CONV2D_MMA_FOLDED(4, 0)
INSTANTIATE_CONV2D_MMA_FOLDED(4, 1)
INSTANTIATE_CONV2D_MMA_PACK(bfloat)
INSTANTIATE_CONV2D_POINTWISE_REDUCE(bfloat)

INSTANTIATE_CONV2D_STEM(bfloat, 0)
INSTANTIATE_CONV2D_STEM(bfloat, 1)
INSTANTIATE_CONV2D_STEM_WIDE(bfloat, 3, 3, 1, 1)
INSTANTIATE_CONV2D_STEM_WIDE(bfloat, 3, 3, 2, 0)
INSTANTIATE_CONV2D_STEM_WIDE_WEIGHTS(bfloat)

INSTANTIATE_CONV2D_GEMV_LANES(bfloat, 1)
INSTANTIATE_CONV2D_GEMV_LANES(bfloat, 4)

INSTANTIATE_CONV2D_DEPTHWISE_ALL(float)
INSTANTIATE_CONV2D_DEPTHWISE_ALL(half)
INSTANTIATE_CONV2D_DEPTHWISE_ALL(bfloat)
INSTANTIATE_CONV2D_DEPTHWISE_16BIT(half)
INSTANTIATE_CONV2D_DEPTHWISE_16BIT(bfloat)
// M1 Pro and M2: 2-column tiles, and the M2's 4-column vector strips on 3x3
// stride 2.
INSTANTIATE_CONV2D_DEPTHWISE_ROWS(bfloat, 3, 2, 2, 1)
INSTANTIATE_CONV2D_DEPTHWISE_ROWS(bfloat, 3, 2, 2, 2)
INSTANTIATE_CONV2D_DEPTHWISE_ROWS(bfloat, 5, 1, 2, 2)
INSTANTIATE_CONV2D_DEPTHWISE_ROWS(bfloat, 5, 2, 2, 1)
INSTANTIATE_CONV2D_DEPTHWISE_VEC(bfloat, 3, 2, 4, 1)

#if C10_METAL_HAS_MPP
#include <ATen/native/mps/kernels/Conv2dGemm.h>
#include <metal_cooperative_tensor>
#include <metal_simdgroup>

using namespace mpp::tensor_ops;

template <int X, int Y, int Z>
struct StaticInt3 {
  static constexpr constant int x = X;
  static constexpr constant int y = Y;
  static constexpr constant int z = Z;
};

// One 2D convolution per (batch, output-depth) slice; the KD loop accumulates
// kernel-depth taps into one cooperative tensor, skipping depth padding.
template <
    typename T,
    typename Block,
    int NSG,
    typename Kernel,
    typename Stride,
    typename Dilation,
    typename Source,
    bool RELAXED,
    bool HAS_BIAS,
    bool OUT_NCDHW,
    bool GROUPED>
kernel void conv3d_mpp(
    device T* act [[buffer(0)]],
    device T* wts [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant Conv3DParams& gP [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constant Conv2DParams& p = gP.conv2d;
  constexpr int BO = Block::x, BW = Block::y, BH = Block::z;
  constexpr int KW = Kernel::x, KH = Kernel::y, KD = Kernel::z;
  constexpr int SX = Stride::x, SY = Stride::y, SZ = Stride::z;
  constexpr int DX = Dilation::x, DY = Dilation::y, DZ = Dilation::z;
  constexpr int SRCC = Source::x, SRCW = Source::y, SRCH = Source::z;
  const int h_tiles = p.outH / BH + (p.outH % BH != 0);
  int o_off, o_end, c0;
  if constexpr (GROUPED) {
    const int o_tiles = p.C_out_per_group / BO + (p.C_out_per_group % BO != 0);
    const int g = int(tgid.x) / o_tiles;
    o_off = (int(tgid.x) % o_tiles) * BO + g * p.C_out_per_group;
    o_end = g * p.C_out_per_group + p.C_out_per_group;
    c0 = g * p.C_in_per_group;
  } else {
    o_off = int(tgid.x) * BO;
    o_end = p.C_out;
    c0 = 0;
  }
  const int wo_off = int(tgid.y) * BW;
  int zi = int(tgid.z);
  const int ho_off = (zi % h_tiles) * BH;
  zi /= h_tiles;
  const int dd = zi % gP.outD;
  const int nb = zi / gP.outD;

  // DHWIO weights viewed innermost-first; kernel-depth slice kd starts at
  // row kd * KH of the flattened (KH * KD) height axis.
  tensor<device T, dextents<int32_t, 4>, tensor_inline> tWt(
      wts, dextents<int32_t, 4>(p.C_out, p.C_in_per_group, KW, KH * KD));

  constexpr auto desc = convolution2d_descriptor(
      int4(BO, BW, BH, 1),
      int4(SRCC, SRCW, SRCH, 1),
      int2(KW, KH),
      convolution2d_activation_layout::nhwc,
      convolution2d_weights_layout::hwio,
      int2(SX, SY),
      int2(DX, DY),
      1,
      RELAXED,
      convolution2d_descriptor::mode::multiply_accumulate);
  convolution2d<desc, execution_simdgroups<NSG>> op;
  // MPP anchors the window at ceil((K - 1) * dilation / 2) (measured; for
  // even kernels with dilation > 1 this is NOT (K / 2) * dilation).
  op.set_offsets(int2(
      wo_off * SX - p.padW + ((KW - 1) * DX + 1) / 2,
      ho_off * SY - p.padH + ((KH - 1) * DY + 1) / 2));

  const int64_t plane = (int64_t)p.H * p.W * p.C_in;
  device T* actn = act + (int64_t)nb * gP.D * plane;
  auto act_view = [&](device T* ptr) {
    if constexpr (GROUPED) {
      return tensor<device T, dextents<int32_t, 4>, tensor_inline>(
          ptr,
          dextents<int32_t, 4>(c0 + p.C_in_per_group, p.W, p.H, 1),
          array<int32_t, 4>{1, p.C_in, p.C_in * p.W, p.C_in * p.W * p.H});
    } else {
      return tensor<device T, dextents<int32_t, 4>, tensor_inline>(
          ptr, dextents<int32_t, 4>(p.C_in, p.W, p.H, 1));
    }
  };
  auto tA0 = act_view(actn);
  auto mA0 = tA0.slice(c0, 0, 0, 0);
  auto mW0 = tWt.slice(o_off, 0, 0, 0);

  auto cT = op.template get_destination_cooperative_tensor<
      decltype(mA0),
      decltype(mW0),
      float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
    cT[i] = 0.0f;
  }

  for (int kd = 0; kd < KD; ++kd) {
    const int di = dd * SZ - gP.padD + kd * DZ;
    if (di < 0 || di >= gP.D) {
      continue;
    }
    auto tA = act_view(actn + di * plane);
    auto mA = tA.slice(c0, 0, 0, 0);
    auto mW = tWt.slice(o_off, 0, 0, kd * KH);
    op.run(mA, mW, cT);
  }

  if constexpr (GROUPED || OUT_NCDHW) {
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      auto idx = cT.get_multidimensional_index(i);
      const int o = o_off + (int)idx[0];
      const int x = wo_off + (int)idx[1];
      const int y = ho_off + (int)idx[2];
      if (o >= o_end || x >= p.outW || y >= p.outH) {
        continue;
      }
      float v = cT[i];
      if constexpr (HAS_BIAS) {
        v += (float)bias[o];
      }
      int64_t di;
      if constexpr (OUT_NCDHW) {
        di = ((((int64_t)nb * p.C_out + o) * gP.outD + dd) * p.outH + y) *
                p.outW +
            x;
      } else {
        di = ((((int64_t)nb * gP.outD + dd) * p.outH + y) * p.outW + x) *
                p.C_out +
            o;
      }
      dst[di] = (T)v;
    }
  } else {
    device T* dstn =
        dst + ((int64_t)nb * gP.outD + dd) * p.outH * p.outW * p.C_out;
    tensor<device T, dextents<int32_t, 4>, tensor_inline> tD(
        dstn, dextents<int32_t, 4>(p.C_out, p.outW, p.outH, 1));
    auto mD = tD.slice(o_off, wo_off, ho_off, 0);
    auto cO = op.template get_destination_cooperative_tensor<
        decltype(mA0),
        decltype(mW0),
        T>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
      float v = cT[i];
      if constexpr (HAS_BIAS) {
        // clamp: lanes past O are masked by the bounds-aware store below
        const int o = o_off + (int)cT.get_multidimensional_index(i)[0];
        v += (float)bias[min(o, p.C_out - 1)];
      }
      cO[i] = (T)v;
    }
    cO.store(mD);
  }
}

#define INSTANTIATE_CONV3D_MPP(                                             \
    DT,                                                                     \
    DNAME,                                                                  \
    RELAXED,                                                                \
    BO,                                                                     \
    BW,                                                                     \
    BH,                                                                     \
    NSG,                                                                    \
    KD,                                                                     \
    KH,                                                                     \
    KW,                                                                     \
    SZ,                                                                     \
    SY,                                                                     \
    SX,                                                                     \
    DZ,                                                                     \
    DY,                                                                     \
    DX,                                                                     \
    CNAME,                                                                  \
    SRCC,                                                                   \
    BNAME,                                                                  \
    HAS_BIAS,                                                               \
    LNAME,                                                                  \
    OUT_NCDHW,                                                              \
    GNAME,                                                                  \
    GROUPED)                                                                \
  template                                                                  \
      [[host_name("conv3d_mpp_" #DNAME "_b" #BO "_w" #BW "_h" #BH "_s" #NSG \
                  "_k" #KD #KH #KW "_s" #SZ #SY #SX "_d" #DZ #DY #DX        \
                  "_c" #CNAME "_" #BNAME "_" #LNAME "_" #GNAME)]]           \
      kernel void conv3d_mpp<                                               \
          DT,                                                               \
          StaticInt3<BO, BW, BH>,                                           \
          NSG,                                                              \
          StaticInt3<KW, KH, KD>,                                           \
          StaticInt3<SX, SY, SZ>,                                           \
          StaticInt3<DX, DY, DZ>,                                           \
          StaticInt3<SRCC, 16384, 16384>,                                   \
          RELAXED,                                                          \
          HAS_BIAS,                                                         \
          OUT_NCDHW,                                                        \
          GROUPED>(                                                         \
          device DT*,                                                       \
          device DT*,                                                       \
          device DT*,                                                       \
          constant Conv3DParams&,                                           \
          device const DT*,                                                 \
          uint3);

#define INSTANTIATE_CONV3D_MPP_DTYPES( \
    BO,                                \
    BW,                                \
    BH,                                \
    NSG,                               \
    KD,                                \
    KH,                                \
    KW,                                \
    SZ,                                \
    SY,                                \
    SX,                                \
    DZ,                                \
    DY,                                \
    DX,                                \
    CNAME,                             \
    SRCC,                              \
    BNAME,                             \
    HAS_BIAS,                          \
    LNAME,                             \
    OUT_NCDHW,                         \
    GNAME,                             \
    GROUPED)                           \
  INSTANTIATE_CONV3D_MPP(              \
      float,                           \
      float,                           \
      false,                           \
      BO,                              \
      BW,                              \
      BH,                              \
      NSG,                             \
      KD,                              \
      KH,                              \
      KW,                              \
      SZ,                              \
      SY,                              \
      SX,                              \
      DZ,                              \
      DY,                              \
      DX,                              \
      CNAME,                           \
      SRCC,                            \
      BNAME,                           \
      HAS_BIAS,                        \
      LNAME,                           \
      OUT_NCDHW,                       \
      GNAME,                           \
      GROUPED)                         \
  INSTANTIATE_CONV3D_MPP(              \
      half,                            \
      half,                            \
      true,                            \
      BO,                              \
      BW,                              \
      BH,                              \
      NSG,                             \
      KD,                              \
      KH,                              \
      KW,                              \
      SZ,                              \
      SY,                              \
      SX,                              \
      DZ,                              \
      DY,                              \
      DX,                              \
      CNAME,                           \
      SRCC,                            \
      BNAME,                           \
      HAS_BIAS,                        \
      LNAME,                           \
      OUT_NCDHW,                       \
      GNAME,                           \
      GROUPED)                         \
  INSTANTIATE_CONV3D_MPP(              \
      bfloat,                          \
      bfloat,                          \
      true,                            \
      BO,                              \
      BW,                              \
      BH,                              \
      NSG,                             \
      KD,                              \
      KH,                              \
      KW,                              \
      SZ,                              \
      SY,                              \
      SX,                              \
      DZ,                              \
      DY,                              \
      DX,                              \
      CNAME,                           \
      SRCC,                            \
      BNAME,                           \
      HAS_BIAS,                        \
      LNAME,                           \
      OUT_NCDHW,                       \
      GNAME,                           \
      GROUPED)

#define INSTANTIATE_CONV3D_MPP_TILES( \
    KD,                               \
    KH,                               \
    KW,                               \
    SZ,                               \
    SY,                               \
    SX,                               \
    DZ,                               \
    DY,                               \
    DX,                               \
    CNAME,                            \
    SRCC,                             \
    BNAME,                            \
    HAS_BIAS,                         \
    LNAME,                            \
    OUT_NCDHW,                        \
    GNAME,                            \
    GROUPED)                          \
  INSTANTIATE_CONV3D_MPP_DTYPES(      \
      32,                             \
      8,                              \
      8,                              \
      2,                              \
      KD,                             \
      KH,                             \
      KW,                             \
      SZ,                             \
      SY,                             \
      SX,                             \
      DZ,                             \
      DY,                             \
      DX,                             \
      CNAME,                          \
      SRCC,                           \
      BNAME,                          \
      HAS_BIAS,                       \
      LNAME,                          \
      OUT_NCDHW,                      \
      GNAME,                          \
      GROUPED)                        \
  INSTANTIATE_CONV3D_MPP_DTYPES(      \
      32,                             \
      16,                             \
      8,                              \
      4,                              \
      KD,                             \
      KH,                             \
      KW,                             \
      SZ,                             \
      SY,                             \
      SX,                             \
      DZ,                             \
      DY,                             \
      DX,                             \
      CNAME,                          \
      SRCC,                           \
      BNAME,                          \
      HAS_BIAS,                       \
      LNAME,                          \
      OUT_NCDHW,                      \
      GNAME,                          \
      GROUPED)                        \
  INSTANTIATE_CONV3D_MPP_DTYPES(      \
      64,                             \
      8,                              \
      8,                              \
      2,                              \
      KD,                             \
      KH,                             \
      KW,                             \
      SZ,                             \
      SY,                             \
      SX,                             \
      DZ,                             \
      DY,                             \
      DX,                             \
      CNAME,                          \
      SRCC,                           \
      BNAME,                          \
      HAS_BIAS,                       \
      LNAME,                          \
      OUT_NCDHW,                      \
      GNAME,                          \
      GROUPED)                        \
  INSTANTIATE_CONV3D_MPP_DTYPES(      \
      64,                             \
      16,                             \
      8,                              \
      4,                              \
      KD,                             \
      KH,                             \
      KW,                             \
      SZ,                             \
      SY,                             \
      SX,                             \
      DZ,                             \
      DY,                             \
      DX,                             \
      CNAME,                          \
      SRCC,                           \
      BNAME,                          \
      HAS_BIAS,                       \
      LNAME,                          \
      OUT_NCDHW,                      \
      GNAME,                          \
      GROUPED)                        \
  INSTANTIATE_CONV3D_MPP_DTYPES(      \
      128,                            \
      8,                              \
      8,                              \
      4,                              \
      KD,                             \
      KH,                             \
      KW,                             \
      SZ,                             \
      SY,                             \
      SX,                             \
      DZ,                             \
      DY,                             \
      DX,                             \
      CNAME,                          \
      SRCC,                           \
      BNAME,                          \
      HAS_BIAS,                       \
      LNAME,                          \
      OUT_NCDHW,                      \
      GNAME,                          \
      GROUPED)

#define INSTANTIATE_CONV3D_MPP_STANDARD_VARIANT(          \
    KD, KH, KW, SZ, SY, SX, CNAME, SRCC, BNAME, HAS_BIAS) \
  INSTANTIATE_CONV3D_MPP_TILES(                           \
      KD,                                                 \
      KH,                                                 \
      KW,                                                 \
      SZ,                                                 \
      SY,                                                 \
      SX,                                                 \
      1,                                                  \
      1,                                                  \
      1,                                                  \
      CNAME,                                              \
      SRCC,                                               \
      BNAME,                                              \
      HAS_BIAS,                                           \
      ncdhw,                                              \
      true,                                               \
      ungrouped,                                          \
      false)

#define INSTANTIATE_CONV3D_MPP_STANDARD(KD, KH, KW, SZ, SY, SX, CNAME, SRCC) \
  INSTANTIATE_CONV3D_MPP_STANDARD_VARIANT(                                   \
      KD, KH, KW, SZ, SY, SX, CNAME, SRCC, bias, true)                       \
  INSTANTIATE_CONV3D_MPP_STANDARD_VARIANT(                                   \
      KD, KH, KW, SZ, SY, SX, CNAME, SRCC, nobias, false)

#define INSTANTIATE_CONV3D_MPP_GROUPED(KD, KH, KW, SZ, SY, SX) \
  INSTANTIATE_CONV3D_MPP_TILES(                                \
      KD,                                                      \
      KH,                                                      \
      KW,                                                      \
      SZ,                                                      \
      SY,                                                      \
      SX,                                                      \
      1,                                                       \
      1,                                                       \
      1,                                                       \
      1,                                                       \
      1,                                                       \
      nobias,                                                  \
      false,                                                   \
      ncdhw,                                                   \
      true,                                                    \
      grouped,                                                 \
      true)

// Deduplicated direct Conv3d specs from the surveyed model shapes.
INSTANTIATE_CONV3D_MPP_GROUPED(1, 1, 2, 1, 1, 2)
INSTANTIATE_CONV3D_MPP_GROUPED(1, 2, 1, 1, 2, 1)
INSTANTIATE_CONV3D_MPP_GROUPED(2, 1, 1, 2, 1, 1)
INSTANTIATE_CONV3D_MPP_STANDARD(1, 2, 2, 1, 2, 2, 16, 16)
INSTANTIATE_CONV3D_MPP_STANDARD(1, 2, 2, 1, 2, 2, 36, 36)
INSTANTIATE_CONV3D_MPP_STANDARD(1, 3, 3, 1, 1, 1, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(1, 3, 3, 1, 1, 1, 16, 16)
INSTANTIATE_CONV3D_MPP_STANDARD(1, 3, 3, 1, 2, 2, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 1, 1, 1, 1, 1, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 1, 1, 1, 1, 1, 3, 3)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 1, 1, 1, 1, 1, 16, 16)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 1, 1, 2, 1, 1, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 1, 1, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 1, 1, 3, 3)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 1, 1, 16, 16)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 1, 1, 48, 48)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 1, 1, 64, 64)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 1, 2, 2, dyn, -1)
INSTANTIATE_CONV3D_MPP_STANDARD(3, 3, 3, 2, 2, 2, dyn, -1)

template <typename T, bool NLC, bool OUT_NLC, int BO, int NSG>
kernel void conv1d_mpp(
    device T* input [[buffer(0)]],
    device T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2DParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    device T* head [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  using extents = dextents<int32_t, 2>;
  using strides = array<int32_t, 2>;
  using tensor2d = tensor<device T, extents, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      OUT_NLC ? 64 : BO,
      OUT_NLC ? BO : 64,
      static_cast<int>(dynamic_extent),
      OUT_NLC && !NLC,
      OUT_NLC || NLC,
      !is_same_v<T, float>,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<
      tensor2d,
      tensor2d,
      float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const int cg = p.C_in_per_group, og = p.C_out_per_group;
  const int group = int(tgid.x) / ((og + BO - 1) / BO);
  const int o_off = int(tgid.x) % ((og + BO - 1) / BO) * BO;
  const int x_off = int(tgid.y) * 64;
  const bool merged = NLC && p.dW == 1 && p.C_in == cg;
  const int K = merged ? p.kW * cg : cg;
  // Tiles are 64 output positions wide (the matmul2d N extent). `head` holds
  // the positions read by the tiles that start inside the left padding: up to
  // ceil(padW / 64) * 64 of them plus the taps reaching past the last one.
  const bool from_head = !NLC && x_off < p.padW;
  const int length = from_head
      ? min(p.W + p.padW, (p.padW + 63) / 64 * 64 + (p.kW - 1) * p.dW)
      : p.W;
  device T* in = (from_head ? head : input) +
      int64_t(tgid.z) * length * p.C_in + group * cg * (NLC ? 1 : length);
  for (int tap = 0; tap < (merged ? 1 : p.kW); ++tap) {
    const int start =
        NLC ? tap * p.dW : x_off + tap * p.dW - (from_head ? 0 : p.padW);
    if (!NLC && start >= length) {
      continue;
    }
    tensor2d wt(
        weight + (merged ? 0 : (int64_t(tap) * p.C_out + group * og) * cg),
        extents(K, og),
        strides{1, merged ? p.kW * cg : cg});
    tensor2d xt(
        in + start * (NLC ? p.C_in : 1),
        NLC ? extents(K, p.outW) : extents(length - start, cg),
        strides{1, NLC ? p.sW * p.C_in : length});
    auto w_tile = wt.slice(0, o_off);
    auto x_tile = xt.slice(0, NLC ? x_off : 0);
    if constexpr (OUT_NLC) {
      op.run(x_tile, w_tile, acc);
    } else {
      op.run(w_tile, x_tile, acc);
    }
  }
  auto out =
      op.template get_destination_cooperative_tensor<tensor2d, tensor2d, T>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    const int o = group * og +
        min(o_off + int(acc.get_multidimensional_index(i)[OUT_NLC ? 0 : 1]),
            og - 1);
    out[i] =
        T(acc[i] +
          (p.has_bias && acc.is_valid_element(i) ? float(bias[o]) : 0.0f));
  }
  tensor2d dst(
      output + int64_t(tgid.z) * p.C_out * p.outW +
          group * og * (OUT_NLC ? 1 : p.outW),
      OUT_NLC ? extents(og, p.outW) : extents(p.outW, og),
      strides{1, OUT_NLC ? p.C_out : p.outW});
  auto dst_tile = OUT_NLC ? dst.slice(o_off, x_off) : dst.slice(x_off, o_off);
  out.store(dst_tile);
}

#define INSTANTIATE_CONV1D_MPP(DT, IN, NLC, OUT, OUT_NLC, BO, NSG)   \
  template [[host_name("conv1d_mpp_" #IN "_" #OUT "_b" #BO "_s" #NSG \
                       "_" #DT)]] kernel void                        \
  conv1d_mpp<DT, NLC, OUT_NLC, BO, NSG>(                             \
      device DT*,                                                    \
      device DT*,                                                    \
      device DT*,                                                    \
      constant Conv2DParams&,                                        \
      device const DT*,                                              \
      device DT*,                                                    \
      uint3);

#define INSTANTIATE_CONV1D_MPP_NCL(DT, BO, NSG)               \
  INSTANTIATE_CONV1D_MPP(DT, ncl, false, ncl, false, BO, NSG) \
  INSTANTIATE_CONV1D_MPP(DT, ncl, false, nlc, true, BO, NSG)

#define INSTANTIATE_CONV1D_MPP_LAYOUTS(DT, NSG)              \
  INSTANTIATE_CONV1D_MPP_NCL(DT, 64, NSG)                    \
  INSTANTIATE_CONV1D_MPP(DT, nlc, true, ncl, false, 64, NSG) \
  INSTANTIATE_CONV1D_MPP(DT, nlc, true, nlc, true, 64, NSG)

#define INSTANTIATE_CONV1D_MPP_ALL(DT)  \
  INSTANTIATE_CONV1D_MPP_LAYOUTS(DT, 2) \
  INSTANTIATE_CONV1D_MPP_LAYOUTS(DT, 4) \
  INSTANTIATE_CONV1D_MPP_NCL(DT, 16, 2) \
  INSTANTIATE_CONV1D_MPP_NCL(DT, 32, 2)

INSTANTIATE_CONV1D_MPP_ALL(float)
INSTANTIATE_CONV1D_MPP_ALL(half)
INSTANTIATE_CONV1D_MPP_ALL(bfloat)

// 16x16 fragments for 16-bit operands on Apple10, 8x8 fragments elsewhere.
INSTANTIATE_CONV2D_GEMM_LAYOUT(half, Fragment16Layout, 16x16)
INSTANTIATE_CONV2D_GEMM_LAYOUT(bfloat, Fragment16Layout, 16x16)
INSTANTIATE_CONV2D_GEMM_LAYOUT(half, Fragment8Layout, 8x8)
INSTANTIATE_CONV2D_GEMM_LAYOUT(bfloat, Fragment8Layout, 8x8)
INSTANTIATE_CONV2D_GEMM_LAYOUT(float, Fragment8Layout, 8x8)
INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT(half, Fragment16Layout, 16x16)
INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT(bfloat, Fragment16Layout, 16x16)
INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT(half, Fragment8Layout, 8x8)
INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT(bfloat, Fragment8Layout, 8x8)
INSTANTIATE_CONV2D_GEMM_FOLDED(half, Fragment8Layout, 8x8, true, "_direct")
INSTANTIATE_CONV2D_GEMM_FOLDED(bfloat, Fragment8Layout, 8x8, true, "_direct")
INSTANTIATE_CONV2D_GEMM_NARROW(half)
INSTANTIATE_CONV2D_GEMM_NARROW(bfloat)
INSTANTIATE_CONV2D_GEMM_NARROW8(half)
INSTANTIATE_CONV2D_GEMM_NARROW8(bfloat)
INSTANTIATE_CONV2D_GEMM_POINTWISE(half)
INSTANTIATE_CONV2D_GEMM_POINTWISE(bfloat)

#endif // C10_METAL_HAS_MPP

INSTANTIATE_CONV2D_GENERAL(float)
INSTANTIATE_CONV2D_GENERAL(half)
INSTANTIATE_CONV2D_GENERAL(bfloat)
INSTANTIATE_CONV2D_WINOGRAD_IK32_NCHW_VEC(bfloat)
