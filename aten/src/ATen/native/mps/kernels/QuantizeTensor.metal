#include <ATen/native/mps/kernels/QuantizeTensor.h>
#include <c10/metal/float8.h>
#include <metal_stdlib>

using namespace metal;

namespace {

template <typename T>
inline void load_block_f32_bits(
    device const T* input,
    uint64_t block_idx,
    thread uint4& v0,
    thread uint4& v1,
    thread uint4& v2,
    thread uint4& v3);

template <>
inline void load_block_f32_bits<float>(
    device const float* input,
    uint64_t block_idx,
    thread uint4& v0,
    thread uint4& v1,
    thread uint4& v2,
    thread uint4& v3) {
  device const packed_uint4* in4 =
      reinterpret_cast<device const packed_uint4*>(input) + block_idx * 4;
  v0 = uint4(in4[0]);
  v1 = uint4(in4[1]);
  v2 = uint4(in4[2]);
  v3 = uint4(in4[3]);
}

template <>
inline void load_block_f32_bits<bfloat>(
    device const bfloat* input,
    uint64_t block_idx,
    thread uint4& v0,
    thread uint4& v1,
    thread uint4& v2,
    thread uint4& v3) {
  device const packed_ushort4* in4 =
      reinterpret_cast<device const packed_ushort4*>(input) + block_idx * 4;
  v0 = uint4(ushort4(in4[0])) << 16;
  v1 = uint4(ushort4(in4[1])) << 16;
  v2 = uint4(ushort4(in4[2])) << 16;
  v3 = uint4(ushort4(in4[3])) << 16;
}

template <>
inline void load_block_f32_bits<half>(
    device const half* input,
    uint64_t block_idx,
    thread uint4& v0,
    thread uint4& v1,
    thread uint4& v2,
    thread uint4& v3) {
  device const packed_half4* in4 =
      reinterpret_cast<device const packed_half4*>(input) + block_idx * 4;
  v0 = as_type<uint4>(float4(half4(in4[0])));
  v1 = as_type<uint4>(float4(half4(in4[1])));
  v2 = as_type<uint4>(float4(half4(in4[2])));
  v3 = as_type<uint4>(float4(half4(in4[3])));
}

inline uchar quantize_f32_bits_to_fp4_e2m1(
    uint bits,
    float rcp,
    bool huge_rcp) {
  const uint sign_nibble = (bits >> 28) & 8u;
  const uint abs_bits = bits & 0x7fffffffu;
  float scaled;
  if (huge_rcp && abs_bits > 0u && abs_bits < 0x00800000u) {
    // Keep subnormal FP32 inputs exact even if GPU ALU flushes subnormals.
    scaled = (float(abs_bits) * 0x1.0p-125f) * (rcp * 0x1.0p-24f);
  } else {
    scaled = as_type<float>(abs_bits) * rcp;
  }
  if (isnan(scaled)) {
    // FP4 E2M1 has no NaN encoding; map NaN to positive maximum finite (+6).
    return 7u;
  }
  uchar mag;
  if (scaled >= 6.0f) {
    mag = 7u;
  } else if (scaled < 1.0f) {
    // Adding 2^22 aligns ULP to 0.5 with exact IEEE-754 RNE guard/sticky bits.
    constexpr uint denorm_mask = 149u << 23;
    uint u = as_type<uint>(scaled + as_type<float>(denorm_mask));
    mag = static_cast<uchar>(u - denorm_mask);
  } else {
    // Normal E2M1 range [1, 6): exp bias 1, 1 mantissa bit, RNE tie-to-even.
    uint u = as_type<uint>(scaled);
    mag = static_cast<uchar>((u - 0x3EE00001u + ((u >> 22) & 1u)) >> 22);
  }
  return static_cast<uchar>(sign_nibble | mag);
}

inline uint pack_8_fp4(uint4 a, uint4 b, float rcp, bool huge_rcp) {
  const uint b0 = uint(quantize_f32_bits_to_fp4_e2m1(a.x, rcp, huge_rcp)) |
      (uint(quantize_f32_bits_to_fp4_e2m1(a.y, rcp, huge_rcp)) << 4);
  const uint b1 = uint(quantize_f32_bits_to_fp4_e2m1(a.z, rcp, huge_rcp)) |
      (uint(quantize_f32_bits_to_fp4_e2m1(a.w, rcp, huge_rcp)) << 4);
  const uint b2 = uint(quantize_f32_bits_to_fp4_e2m1(b.x, rcp, huge_rcp)) |
      (uint(quantize_f32_bits_to_fp4_e2m1(b.y, rcp, huge_rcp)) << 4);
  const uint b3 = uint(quantize_f32_bits_to_fp4_e2m1(b.z, rcp, huge_rcp)) |
      (uint(quantize_f32_bits_to_fp4_e2m1(b.w, rcp, huge_rcp)) << 4);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

} // namespace

template <typename T>
kernel void quantize_nvfp4(
    device const T* input [[buffer(0)]],
    device uchar* qdata [[buffer(1)]],
    device uchar* scales [[buffer(2)]],
    device const float* outer_scale [[buffer(3)]],
    constant QuantizeNVFP4Params& params [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const uint64_t block_idx = uint64_t(tid);
  uint4 v0, v1, v2, v3;
  load_block_f32_bits<T>(input, block_idx, v0, v1, v2, v3);

  // Integer max on unsigned FP32 magnitude bits preserves subnormals and
  // propagates Inf (0x7f800000) and NaN (> 0x7f800000).
  const uint4 m =
      max(max(v0 & 0x7fffffffu, v1 & 0x7fffffffu),
          max(v2 & 0x7fffffffu, v3 & 0x7fffffffu));
  const uint max_abs_bits = max(max(m.x, m.y), max(m.z, m.w));

  const float outer = params.broadcast_outer_scale
      ? outer_scale[0]
      : outer_scale[tid / params.blocks_per_plane];
  const uint outer_abs_bits = as_type<uint>(outer) & 0x7fffffffu;
  constexpr float f32_max = FLT_MAX;
  float rcp_outer;
  if (outer_abs_bits > 0x7f800000u) {
    rcp_outer = NAN;
  } else if (outer_abs_bits == 0x7f800000u) {
    rcp_outer = 0.0f;
  } else if (outer_abs_bits == 0u) {
    rcp_outer = f32_max;
  } else if (outer_abs_bits < 0x00800000u) {
    const float r = (0x1.0p125f / float(outer_abs_bits)) * 0x1.0p24f;
    rcp_outer = (r > f32_max) ? f32_max : r;
  } else {
    const float r = 1.0f / as_type<float>(outer_abs_bits);
    rcp_outer = (r > f32_max) ? f32_max : r;
  }

  uchar scale_u8;
  if (max_abs_bits >= 0x7f800000u || isnan(rcp_outer)) {
    scale_u8 = 0x7Fu;
  } else {
    float block_scale;
    if (max_abs_bits == 0u) {
      block_scale = 0.0f;
    } else if (max_abs_bits < 0x00800000u) {
      if (rcp_outer > 0x1.0p100f) {
        const float amax_scaled = float(max_abs_bits) * 0x1.0p-125f;
        block_scale = (amax_scaled / 6.0f) * (rcp_outer * 0x1.0p-24f);
      } else {
        block_scale = 0.0f;
      }
    } else {
      block_scale = (as_type<float>(max_abs_bits) / 6.0f) * rcp_outer;
    }
    if (block_scale > 448.0f) {
      block_scale = 448.0f;
    }
    scale_u8 = c10::metal::detail::fp8e4m3fn_from_fp32(block_scale);
  }
  scales[block_idx] = scale_u8;

  const float scale_f32 = c10::metal::detail::fp8e4m3fn_to_fp32(scale_u8);
  float rcp = rcp_outer / scale_f32;
  if (rcp > f32_max) {
    rcp = f32_max;
  }
  const bool huge_rcp = rcp > 0x1.0p100f;

  // Each 16-element block packs into 8 contiguous bytes; qdata is allocated
  // freshly by ATen so base alignment is >= 8 bytes.
  reinterpret_cast<device uint2*>(qdata)[block_idx] = uint2(
      pack_8_fp4(v0, v1, rcp, huge_rcp), pack_8_fp4(v2, v3, rcp, huge_rcp));
}

#define REGISTER_QUANTIZE_NVFP4(T)                                            \
  template [[host_name("quantize_nvfp4_" #T)]] kernel void quantize_nvfp4<T>( \
      device const T*,                                                        \
      device uchar*,                                                          \
      device uchar*,                                                          \
      device const float*,                                                    \
      constant QuantizeNVFP4Params&,                                          \
      uint);

REGISTER_QUANTIZE_NVFP4(float);
REGISTER_QUANTIZE_NVFP4(half);
REGISTER_QUANTIZE_NVFP4(bfloat);
