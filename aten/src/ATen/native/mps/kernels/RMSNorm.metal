// Adapted from
// https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/rms_norm.metal
// Copyright © 2024 Apple Inc.

#include <c10/metal/common.h>
#include <c10/metal/reduction_utils.h>
#include <c10/metal/utils.h>
#include <metal_common>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using c10::metal::opmath_t;
using c10::metal::simdgroup_size;

template <typename T>
inline T rms_norm_apply(T x, opmath_t<T> inv, T w) {
  using op_T = opmath_t<T>;
  return static_cast<T>((static_cast<op_T>(x) * inv) * static_cast<op_T>(w));
}

template <typename T>
inline T rms_norm_apply(T x, opmath_t<T> inv) {
  using op_T = opmath_t<T>;
  return static_cast<T>(static_cast<op_T>(x) * inv);
}

template <typename T>
[[kernel]] void rms_single_row(
    device const T* x,
    device const T* w,
    device T* out,
    device float* rstd,
    constant float& eps,
    constant uint& axis_size,
    constant uint& w_stride,
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr int N_READS = 4;

  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const bool has_w = w != nullptr;
  float acc = 0;
  x += gid * size_t(axis_size) + lid * N_READS;
  if (has_w) {
    w += w_stride * lid * N_READS;
  }
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) {
      float xi = x[i];
      acc += xi * xi;
    }
  } else {
    for (int i = 0; i < N_READS; i++) {
      if ((lid * N_READS + i) < axis_size) {
        float xi = x[i];
        acc += xi * xi;
      }
    }
  }
  acc = simd_sum(acc);
  //  Initialize shared memory
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write simd accumulations into shared memory
  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Accumulate over simd groups
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      float inv = metal::precise::rsqrt(acc / axis_size + eps);
      local_inv_mean[0] = inv;
      rstd[gid] = inv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write the outputs
  out += gid * size_t(axis_size) + lid * N_READS;
  if (lid * N_READS + N_READS <= axis_size) {
    for (int i = 0; i < N_READS; i++) {
      out[i] = has_w ? rms_norm_apply(x[i], local_inv_mean[0], w[w_stride * i])
                     : rms_norm_apply(x[i], local_inv_mean[0]);
    }
  } else {
    for (int i = 0; i < N_READS; i++) {
      if ((lid * N_READS + i) < axis_size) {
        out[i] = has_w
            ? rms_norm_apply(x[i], local_inv_mean[0], w[w_stride * i])
            : rms_norm_apply(x[i], local_inv_mean[0]);
      }
    }
  }
}

template <typename T>
[[kernel]] void rms_looped(
    device const T* x,
    device const T* w,
    device T* out,
    device float* rstd,
    constant float& eps,
    constant uint& axis_size,
    constant uint& w_stride,
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr int N_READS = 4;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const bool has_w = w != nullptr;
  float acc = 0;
  const size_t axis_sz = size_t(axis_size);
  const size_t lid_offset = size_t(lid) * N_READS;
  const size_t stride = size_t(lsize) * N_READS;
  x += gid * axis_sz + lid_offset;
  if (has_w) {
    w += size_t(w_stride) * lid_offset;
  }
  for (size_t r = 0; r < axis_sz; r += stride) {
    if (r + lid_offset + N_READS <= axis_sz) {
      for (int i = 0; i < N_READS; i++) {
        float xi = x[r + i];
        acc += xi * xi;
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        if ((r + lid_offset + i) < axis_sz) {
          float xi = x[r + i];
          acc += xi * xi;
        }
      }
    }
  }
  acc = simd_sum(acc);
  //  Initialize shared memory
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write simd accumulations into shared memory
  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Accumulate over simd groups
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      float inv = metal::precise::rsqrt(acc / axis_size + eps);
      local_inv_mean[0] = inv;
      rstd[gid] = inv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write the outputs
  out += gid * axis_sz + lid_offset;
  for (size_t r = 0; r < axis_sz; r += stride) {
    if (r + lid_offset + N_READS <= axis_sz) {
      for (int i = 0; i < N_READS; i++) {
        out[r + i] = has_w ? rms_norm_apply(
                                 x[r + i],
                                 local_inv_mean[0],
                                 w[size_t(w_stride) * (size_t(i) + r)])
                           : rms_norm_apply(x[r + i], local_inv_mean[0]);
      }
    } else {
      for (int i = 0; i < N_READS; i++) {
        if ((r + lid_offset + i) < axis_sz) {
          out[r + i] = has_w ? rms_norm_apply(
                                   x[r + i],
                                   local_inv_mean[0],
                                   w[size_t(w_stride) * (size_t(i) + r)])
                             : rms_norm_apply(x[r + i], local_inv_mean[0]);
        }
      }
    }
  }
}

// clang-format off
#define instantiate_rms_single_row(itype)                     \
  template [[host_name("rms_norm_" #itype)]] [[kernel]] void  \
  rms_single_row<itype>(                                      \
      device const itype* x,                                  \
      device const itype* w,                                  \
      device itype* out,                                      \
      device float* rstd,                                     \
      constant float& eps,                                    \
      constant uint& axis_size,                               \
      constant uint& w_stride,                                \
      uint gid [[threadgroup_position_in_grid]],              \
      uint lid [[thread_position_in_threadgroup]],            \
      uint simd_lane_id [[thread_index_in_simdgroup]],        \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);

#define instantiate_rms_looped(itype)                               \
  template [[host_name("rms_norm_looped_" #itype)]] [[kernel]] void \
  rms_looped<itype>(                                                \
      device const itype* x,                                        \
      device const itype* w,                                        \
      device itype* out,                                            \
      device float* rstd,                                           \
      constant float& eps,                                          \
      constant uint& axis_size,                                     \
      constant uint& w_stride,                                      \
      uint gid [[threadgroup_position_in_grid]],                    \
      uint lid [[thread_position_in_threadgroup]],                  \
      uint lsize [[threads_per_threadgroup]],                       \
      uint simd_lane_id [[thread_index_in_simdgroup]],              \
      uint simd_group_id [[simdgroup_index_in_threadgroup]])

#define instantiate_rms(itype)      \
  instantiate_rms_single_row(itype) \
  instantiate_rms_looped(itype)

instantiate_rms(float);
instantiate_rms(half);
instantiate_rms(bfloat);
// clang-format on

using namespace c10::metal;

#include <ATen/native/mps/kernels/NormBackward.h>

template <typename T>
struct RMSNormOp {
  using opmath = opmath_t<T>;
  using extra_t = const T;
  using acc_t = float;
  opmath unused_stat, rstd;
  device const T* gamma;
  opmath grad(opmath dy, uint j) const {
    return dy * (gamma != nullptr ? opmath(gamma[j]) : 1);
  }
  opmath dir(opmath x) const {
    return x * rstd;
  }
  NormBackwardCoeffs<T> finish(opmath, opmath sum_prod, uint size, uint, bool)
      const {
    return {rstd, 0, sum_prod / size};
  }
  static float column_term(
      opmath dy,
      opmath x,
      device const float*,
      device const float* rstds,
      uint row) {
    return dy * x * rstds[row];
  }
};

template <typename T>
kernel void rms_norm_backward_weight_combine(
    device const float* part [[buffer(0)]],
    device T* dgamma [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint col [[thread_position_in_grid]]) {
  float acc = 0;
  for (uint p = 0; p < dims.x; ++p) {
    acc += part[ulong(p) * dims.y + col];
  }
  dgamma[col] = static_cast<T>(acc);
}

#define REGISTER_RMS_NORM_WEIGHT_TILED(T, A)                                 \
  template [[host_name("rms_norm_backward_weight_tiled_" #T "_" #A)]]        \
  [[kernel]] decltype(norm_backward_column_tiled<T, RMSNormOp<T>, A, float>) \
      norm_backward_column_tiled<T, RMSNormOp<T>, A, float>

REGISTER_RMS_NORM_WEIGHT_TILED(float, float);
REGISTER_RMS_NORM_WEIGHT_TILED(half, half);
REGISTER_RMS_NORM_WEIGHT_TILED(half, float);
REGISTER_RMS_NORM_WEIGHT_TILED(bfloat, bfloat);
REGISTER_RMS_NORM_WEIGHT_TILED(bfloat, float);

#define REGISTER_RMS_NORM_BACKWARD(T)                                         \
  REGISTER_NORM_BACKWARD_ROWS_STAT("rms_norm_backward", T, RMSNormOp, float); \
  template [[host_name("rms_norm_backward_weight_combine_" #T)]] [[kernel]]   \
  decltype(rms_norm_backward_weight_combine<T>)                               \
      rms_norm_backward_weight_combine<T>

REGISTER_RMS_NORM_BACKWARD(float);
REGISTER_RMS_NORM_BACKWARD(half);
REGISTER_RMS_NORM_BACKWARD(bfloat);
