#include <c10/metal/indexing.h>
#include <torch/headeronly/util/FloatRounding.h>

using torch::headeronly::FloatRoundingMode;
using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;
using namespace c10::metal;

inline float rounded_conversion_load(
    device const void* input,
    int offset,
    uint dtype) {
  switch (static_cast<ScalarType>(dtype)) {
    case ScalarType::Half:
      return cast_to<float>(val_at_offs<half>(input, offset));
    case ScalarType::BFloat16:
      return cast_to<float>(val_at_offs<bfloat>(input, offset));
    case ScalarType::Float8_e4m3fn:
      return detail::fp8e4m3fn_to_fp32(val_at_offs<uchar>(input, offset));
    case ScalarType::Float8_e8m0fnu:
      return detail::fp8e8m0fnu_to_fp32(val_at_offs<uchar>(input, offset));
    default:
      return metal::as_type<float>(val_at_offs<uint>(input, offset));
  }
}

inline void rounded_conversion_store(
    device void* output,
    int offset,
    uint size,
    uint bits) {
  if (size == 1) {
    ref_at_offs<uchar>(output, offset) = bits;
  } else if (size == 2) {
    ref_at_offs<ushort>(output, offset) = bits;
  } else {
    ref_at_offs<uint>(output, offset) = bits;
  }
}

kernel void rounded_conversion_dense(
    device void* output [[buffer(0)]],
    device const void* input [[buffer(1)]],
    constant FloatFormat& dst [[buffer(2)]],
    constant uint4& types [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
  const auto value = rounded_conversion_load(input, idx * types.z, types.x);
  const auto bits =
      convert_to_format(value, dst, static_cast<FloatRoundingMode>(types.w));
  rounded_conversion_store(output, idx * types.y, types.y, bits);
}

kernel void rounded_conversion_strided(
    device void* output [[buffer(0)]],
    device const void* input [[buffer(1)]],
    constant FloatFormat& dst [[buffer(2)]],
    constant uint4& types [[buffer(3)]],
    constant long* sizes [[buffer(4)]],
    constant long* output_strides [[buffer(5)]],
    constant long* input_strides [[buffer(6)]],
    constant uint& ndim [[buffer(7)]],
    uint idx [[thread_position_in_grid]]) {
  const auto offsets = offsets_from_thread_index(
      int(idx), sizes, ndim, output_strides, input_strides);
  const auto value = rounded_conversion_load(input, offsets[1], types.x);
  const auto bits =
      convert_to_format(value, dst, static_cast<FloatRoundingMode>(types.w));
  rounded_conversion_store(output, offsets[0], types.y, bits);
}
