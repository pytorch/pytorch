#include <c10/metal/indexing.h>
#include <torch/headeronly/util/FloatRounding.h>

using torch::headeronly::FloatRoundingMode;
using torch::headeronly::detail::convert_to_format;
using torch::headeronly::detail::FloatFormat;
using namespace c10::metal;

kernel void rounded_conversion_dense(
    device void* output [[buffer(0)]],
    device const void* input [[buffer(1)]],
    constant FloatFormat& dst [[buffer(2)]],
    constant uint3& types [[buffer(3)]],
    constant uint2& elem_sizes [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  const auto value = val_at_offs<float>(
      input, long(idx) * elem_sizes.y, static_cast<ScalarType>(types.x));
  const auto bits =
      convert_to_format(value, dst, static_cast<FloatRoundingMode>(types.z));
  store_at_offs<uint32_t>(
      output, long(idx) * elem_sizes.x, static_cast<ScalarType>(types.y), bits);
}

kernel void rounded_conversion_strided(
    device void* output [[buffer(0)]],
    device const void* input [[buffer(1)]],
    constant FloatFormat& dst [[buffer(2)]],
    constant uint3& types [[buffer(3)]],
    constant long* sizes [[buffer(4)]],
    constant long* output_strides [[buffer(5)]],
    constant long* input_strides [[buffer(6)]],
    constant uint& ndim [[buffer(7)]],
    uint2 thread_pos [[thread_position_in_grid]]) {
  const auto offsets = offsets_from_thread_index(
      thread_pos, sizes, ndim, output_strides, input_strides);
  const auto value =
      val_at_offs<float>(input, offsets[1], static_cast<ScalarType>(types.x));
  const auto bits =
      convert_to_format(value, dst, static_cast<FloatRoundingMode>(types.z));
  store_at_offs<uint32_t>(
      output, offsets[0], static_cast<ScalarType>(types.y), bits);
}
