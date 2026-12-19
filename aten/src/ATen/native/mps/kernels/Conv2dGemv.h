#pragma once

#include <c10/metal/common.h>

C10_METAL_CONSTEXPR int32_t kConv2dGemvThreads = 128; // per threadgroup
C10_METAL_CONSTEXPR int32_t kConv2dGemvVector = 4; // channels per aligned load

struct Conv2dGemvParams {
  int32_t C;
  int32_t O;
  bool has_bias;
};

#if defined(__METAL__)
#include <metal_stdlib>
using namespace metal;

template <typename T, int V>
inline float conv2d_gemv_dot(device const T* x, device const T* w) {
  static_assert(V == 1 || V == 4, "channels per load");
  return V == 1 ? float(*x) * float(*w)
                : dot(float4(*reinterpret_cast<device const vec<T, 4>*>(x)),
                      float4(*reinterpret_cast<device const vec<T, 4>*>(w)));
}

// The sum over L neighbouring lanes of a simdgroup.
template <int L>
inline float conv2d_gemv_shuffle_sum(float acc) {
#pragma unroll
  for (int offset = L / 2; offset > 0; offset /= 2) {
    acc += simd_shuffle_xor(acc, ushort(offset));
  }
  return acc;
}

// An output over several simdgroups adds their sums through threadgroup memory.
template <int L>
inline float conv2d_gemv_join(
    float acc,
    threadgroup float* partial,
    uint tid,
    uint lane,
    uint simdgroup) {
  constexpr int simd = c10::metal::simdgroup_size;
  if (lane == 0) {
    partial[simdgroup] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  acc = 0.0f;
#pragma unroll
  for (int s = 0; s < L / simd; ++s) {
    acc += partial[(int(tid) / L) * (L / simd) + s];
  }
  return acc;
}

template <typename T, int L, int V>
kernel void conv2d_gemv(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* y [[buffer(3)]],
    constant Conv2dGemvParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr int simd = c10::metal::simdgroup_size;
  threadgroup float partial[kConv2dGemvThreads / simd];
  const int channels = p.C, outputs = p.O;
  const int o = int(tg.x) * (kConv2dGemvThreads / L) + int(tid) / L;
  const int k0 = int(tid) % L;
  device const T* xr = x + int64_t(tg.z) * channels;
  device const T* wr = w + int64_t(min(o, outputs - 1)) * channels;
  float acc = 0.0f;
  for (int k = k0 * V; k < channels; k += L * V) {
    acc += conv2d_gemv_dot<T, V>(xr + k, wr + k);
  }
  acc = L >= simd ? simd_sum(acc) : conv2d_gemv_shuffle_sum<L>(acc);
  if IF_CONSTEXPR (L > simd) {
    acc = conv2d_gemv_join<L>(acc, partial, tid, lane, simdgroup);
  }
  if (k0 == 0 && o < outputs) {
    y[int64_t(tg.z) * outputs + o] =
        T(acc + (p.has_bias ? float(bias[o]) : 0.0f));
  }
}

#define INSTANTIATE_CONV2D_GEMV(DT, L, V)                                \
  template [[host_name("conv2d_gemv_l" #L "_v" #V "_" #DT)]] kernel void \
  conv2d_gemv<DT, L, V>(                                                 \
      device const DT*,                                                  \
      device const DT*,                                                  \
      device const DT*,                                                  \
      device DT*,                                                        \
      constant Conv2dGemvParams&,                                        \
      uint3,                                                             \
      uint,                                                              \
      uint,                                                              \
      uint);

#define INSTANTIATE_CONV2D_GEMV_LANES(DT, V) \
  INSTANTIATE_CONV2D_GEMV(DT, 4, V)          \
  INSTANTIATE_CONV2D_GEMV(DT, 8, V)          \
  INSTANTIATE_CONV2D_GEMV(DT, 16, V)         \
  INSTANTIATE_CONV2D_GEMV(DT, 32, V)         \
  INSTANTIATE_CONV2D_GEMV(DT, 64, V)         \
  INSTANTIATE_CONV2D_GEMV(DT, 128, V)

#endif
