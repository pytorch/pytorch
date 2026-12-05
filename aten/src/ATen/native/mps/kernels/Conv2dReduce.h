#pragma once

#include <c10/metal/common.h>

// NCHW: threads of a threadgroup, the most input channels (their weights are
// staged in threadgroup memory), output positions of a thread. Channels-last:
// channels of a lane, loads a lane keeps in flight, simdgroups of a
// threadgroup.
C10_METAL_CONSTEXPR int32_t kConv2dReduceLanes = 64;
C10_METAL_CONSTEXPR int32_t kConv2dReduceMaxChannels = 128;
C10_METAL_CONSTEXPR int32_t kConv2dReducePositions = 4;
C10_METAL_CONSTEXPR int32_t kConv2dReduceVector = 8;
C10_METAL_CONSTEXPR int32_t kConv2dReduceLoads = 4;
C10_METAL_CONSTEXPR int32_t kConv2dReduceSimdgroups = 4;

struct Conv2dReduceParams {
  int32_t C;
  int32_t H;
  int32_t W;
  bool has_bias;
};

#if defined(__METAL__)
#include <metal_stdlib>
using namespace metal;

template <typename T>
kernel void conv2d_pointwise_reduce_nchw(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Conv2dReduceParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  // kChannels: the channel loads a thread issues before it multiplies them.
  constexpr int kPositions = kConv2dReducePositions, kChannels = 4;
  threadgroup float staged[kConv2dReduceMaxChannels];
  for (int i = int(lane); i < p.C; i += kConv2dReduceLanes) {
    staged[i] = float(weight[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int64_t positions = int64_t(p.H) * p.W;
  const int64_t first = int64_t(gid) * kPositions;
  if (first >= positions) {
    return;
  }
  const float initial = p.has_bias ? float(bias[0]) : 0.0f;
  float acc[kPositions] = {initial, initial, initial, initial};
  device const T* x = input + first;
  int c = 0;
  if (first + kPositions <= positions) {
    for (; c + kChannels <= p.C; c += kChannels) {
      packed_vec<T, kPositions> v[kChannels];
#pragma unroll
      for (int u = 0; u < kChannels; ++u) {
        v[u] = *reinterpret_cast<device const packed_vec<T, kPositions>*>(
            x + int64_t(c + u) * positions);
      }
#pragma unroll
      for (int u = 0; u < kChannels; ++u) {
        const float value = staged[c + u];
#pragma unroll
        for (int q = 0; q < kPositions; ++q) {
          acc[q] = fma(float(v[u][q]), value, acc[q]);
        }
      }
    }
  }
  for (; c < p.C; ++c) {
    const float value = staged[c];
    device const T* channel = x + int64_t(c) * positions;
    for (int q = 0; q < kPositions && first + q < positions; ++q) {
      acc[q] = fma(float(channel[q]), value, acc[q]);
    }
  }
  for (int q = 0; q < kPositions && first + q < positions; ++q) {
    output[first + q] = T(acc[q]);
  }
}

template <typename T>
kernel void conv2d_pointwise_reduce_nhwc(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device const T* bias [[buffer(2)]],
    device T* output [[buffer(3)]],
    constant Conv2dReduceParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int kLoads = kConv2dReduceLoads, kVector = kConv2dReduceVector;
  const int lanes = p.C / kVector, part = int(lane) % lanes,
            per_load = int(c10::metal::simdgroup_size) / lanes;
  float value[kVector];
#pragma unroll
  for (int k = 0; k < kVector; ++k) {
    value[k] = float(weight[part * kVector + k]);
  }
  const float initial = p.has_bias ? float(bias[0]) : 0.0f;
  const int64_t positions = int64_t(p.H) * p.W;
  const int64_t first =
      (int64_t(tgid) * kConv2dReduceSimdgroups + sg) * (per_load * kLoads);
  packed_vec<T, kVector> v[kLoads];
#pragma unroll
  for (int u = 0; u < kLoads; ++u) {
    const int64_t position = first + u * per_load + int(lane) / lanes;
    v[u] = position < positions
        ? *reinterpret_cast<device const packed_vec<T, kVector>*>(
              input + position * p.C + part * kVector)
        : packed_vec<T, kVector>(T(0));
  }
#pragma unroll
  for (int u = 0; u < kLoads; ++u) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kVector; ++k) {
      sum = fma(float(v[u][k]), value[k], sum);
    }
    for (int d = 1; d < lanes; d <<= 1) {
      sum += simd_shuffle_xor(sum, ushort(d));
    }
    const int64_t position = first + u * per_load + int(lane) / lanes;
    if (part == 0 && position < positions) {
      output[position] = T(sum + initial);
    }
  }
}

#define CONV2D_REDUCE_ARGS(DT)                                      \
  device const DT*, device const DT*, device const DT*, device DT*, \
      constant Conv2dReduceParams&, uint, uint

#define INSTANTIATE_CONV2D_POINTWISE_REDUCE(DT)                           \
  template [[host_name("conv2d_pointwise_reduce_nchw_" #DT)]] kernel void \
      conv2d_pointwise_reduce_nchw<DT>(CONV2D_REDUCE_ARGS(DT));           \
  template [[host_name("conv2d_pointwise_reduce_nhwc_" #DT)]] kernel void \
      conv2d_pointwise_reduce_nhwc<DT>(CONV2D_REDUCE_ARGS(DT), uint);

#endif // __METAL__
