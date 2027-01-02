#pragma once

#include <torch/headeronly/cpu/vec/vec512/vec512_bfloat16.h>
#include <torch/headeronly/cpu/vec/vec512/vec512_double.h>
#include <torch/headeronly/cpu/vec/vec512/vec512_float8.h>
#include <torch/headeronly/cpu/vec/vec512/vec512_int.h>
#include <torch/headeronly/cpu/vec/vec_convert.h>

HIDDEN_NAMESPACE_BEGIN(at, vec)
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_AVX512)

template <typename T>
__m512i pack_saturate_and_clamp(
    __m512i first,
    __m512i second,
    T min_val,
    T max_val);

template <>
inline __m512i pack_saturate_and_clamp<int8_t>(
    __m512i first,
    __m512i second,
    int8_t min_val,
    int8_t max_val) {
  __m512i packed_and_sat = _mm512_packs_epi16(first, second);
  return _mm512_max_epi8(
      _mm512_set1_epi8(min_val),
      _mm512_min_epi8(packed_and_sat, _mm512_set1_epi8(max_val)));
}

template <>
inline __m512i pack_saturate_and_clamp<uint8_t>(
    __m512i first,
    __m512i second,
    uint8_t min_val,
    uint8_t max_val) {
  __m512i packed_and_sat = _mm512_packus_epi16(first, second);
  return _mm512_max_epu8(
      _mm512_set1_epi8(min_val),
      _mm512_min_epu8(packed_and_sat, _mm512_set1_epi8(max_val)));
}

template <typename T>
typename std::enable_if_t<
    std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>,
    at::vec::Vectorized<
        float>> inline convert_int8_to_float(at::vec::Vectorized<T> src) {
  // Note: this function only convert inputs number of elements equal to
  // at::vec::Vectorized<float>.size() Only handle first 16*8 bits
  __m128i input_128 = _mm512_castsi512_si128(src);
  // Convert from 16*uint8/int8 to 16*int32
  __m512i input_512_extended;
  if constexpr (std::is_same_v<T, uint8_t>)
    input_512_extended = _mm512_cvtepu8_epi32(input_128);
  else
    input_512_extended = _mm512_cvtepi8_epi32(input_128);
  // Convert from 16*int32 to 16*float32
  return _mm512_cvtepi32_ps(input_512_extended);
}

template <typename T>
at::vec::Vectorized<T> inline convert_float_to_int8(
    at::vec::Vectorized<float> src);

template <>
at::vec::Vectorized<int8_t> inline convert_float_to_int8(
    at::vec::Vectorized<float> src) {
  // Convert from float32 to int32 with truncation
  __m512i x_values_int32 = _mm512_cvttps_epi32(src);

  // Convert from int32 to int16 using signed saturation
  __m512i xy_packed_v = _mm512_packs_epi32(x_values_int32, x_values_int32);

  constexpr auto min_val = std::numeric_limits<int8_t>::min();
  constexpr auto max_val = std::numeric_limits<int8_t>::max();

  // Convert from int16 to int8 using unsigned saturation
  __m512i xyzw_clamped_v = pack_saturate_and_clamp<int8_t>(
      xy_packed_v, xy_packed_v, min_val, max_val);
  __m512i permute_mask_v = _mm512_set_epi32(
      0x0f,
      0x0b,
      0x07,
      0x03,
      0x0e,
      0x0a,
      0x06,
      0x02,
      0x0d,
      0x09,
      0x05,
      0x01,
      0x0c,
      0x08,
      0x04,
      0x00);
  return _mm512_permutexvar_epi32(permute_mask_v, xyzw_clamped_v);
}

template <>
at::vec::Vectorized<uint8_t> inline convert_float_to_int8(
    at::vec::Vectorized<float> src) {
  // The type of *_val should be int32_t to ensure correct clamping behavior.
  constexpr auto min_val = std::numeric_limits<int32_t>::min();
  constexpr auto max_val = std::numeric_limits<int32_t>::max();
  __m512 float32_min_val = _mm512_set1_ps(float(min_val));
  __m512 float32_max_val = _mm512_set1_ps(float(max_val));
  __m512 float32_src = _mm512_max_ps(src, float32_min_val);
  float32_src = _mm512_min_ps(float32_src, float32_max_val);
  __m512i int32_src_clamped = _mm512_cvttps_epi32(float32_src);
  __m128i int8_src = _mm512_cvtepi32_epi8(int32_src_clamped);
  return _mm512_castsi128_si512(int8_src);
}

template <typename T>
at::vec::Vectorized<T> inline round_convert_float_to_int8(
    at::vec::Vectorized<float> src);

template <>
at::vec::Vectorized<int8_t> inline round_convert_float_to_int8(
    at::vec::Vectorized<float> src) {
  // Convert from float32 to int32 with round nearest
  __m512i int32_src_round = _mm512_cvt_roundps_epi32(
      src, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  // Convert from int32 to int8 with saturate
  __m128i int8_src = _mm512_cvtsepi32_epi8(int32_src_round);
  return _mm512_castsi128_si512(int8_src);
}

template <>
at::vec::Vectorized<uint8_t> inline round_convert_float_to_int8(
    at::vec::Vectorized<float> src) {
  // Clamp float32 to unsigned int range
  constexpr auto min_val = std::numeric_limits<uint8_t>::min();
  __m512 float32_min_val = _mm512_set1_ps(float(min_val));
  __m512 float32_src = _mm512_max_ps(src, float32_min_val);
  // Convert from float32 to int32 with round nearest
  __m512i int32_src_round = _mm512_cvt_roundps_epi32(
      float32_src, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  // Convert from int32 to int8 with saturate
  __m128i int8_src = _mm512_cvtusepi32_epi8(int32_src_round);
  return _mm512_castsi128_si512(int8_src);
}

#if !defined(_MSC_VER)

template <>
struct VecConvert<float, 1, torch::headeronly::BFloat16, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<torch::headeronly::BFloat16, 1>& src) {
    VectorizedN<float, 1> result;
    __m512 value;
    cvtbf16_fp32(_mm512_castsi512_si256(src[0]), value);
    result[0] = value;
    return result;
  }
};

template <>
struct VecConvert<float, 1, torch::headeronly::Half, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<torch::headeronly::Half, 1>& src) {
    VectorizedN<float, 1> result;
    __m512 value;
    cvtfp16_fp32(_mm512_castsi512_si256(src[0]), value);
    result[0] = value;
    return result;
  }
};

template <>
struct VecConvert<torch::headeronly::BFloat16, 1, float, 1> {
  static inline VectorizedN<torch::headeronly::BFloat16, 1> apply(
      const VectorizedN<float, 1>& src) {
    VectorizedN<torch::headeronly::BFloat16, 1> result;
    result[0] = _mm512_castsi256_si512(cvtfp32_bf16(src[0]));
    return result;
  }
};

template <>
struct VecConvert<torch::headeronly::BFloat16, 1, float, 2> {
  static inline VectorizedN<torch::headeronly::BFloat16, 1> apply(
      const VectorizedN<float, 2>& src) {
    VectorizedN<torch::headeronly::BFloat16, 1> result;
    result[0] = convert_float_bfloat16(src[0], src[1]);
    return result;
  }
};

template <>
struct VecConvert<float, 2, torch::headeronly::BFloat16, 1> {
  static inline VectorizedN<float, 2> apply(
      const VectorizedN<torch::headeronly::BFloat16, 1>& src) {
    VectorizedN<float, 2> result;
    std::tie(result[0], result[1]) = convert_bfloat16_float(src[0]);
    return result;
  }
};

template <>
struct VecConvert<torch::headeronly::Half, 1, float, 1> {
  static inline VectorizedN<torch::headeronly::Half, 1> apply(
      const VectorizedN<float, 1>& src) {
    VectorizedN<torch::headeronly::Half, 1> result;
    result[0] = _mm512_castsi256_si512(cvtfp32_fp16(src[0]));
    return result;
  }
};

template <>
struct VecConvert<torch::headeronly::Half, 1, float, 2> {
  static inline VectorizedN<torch::headeronly::Half, 1> apply(
      const VectorizedN<float, 2>& src) {
    VectorizedN<torch::headeronly::Half, 1> result;
    result[0] = convert_float_half(src[0], src[1]);
    return result;
  }
};

template <>
struct VecConvert<float, 2, torch::headeronly::Half, 1> {
  static inline VectorizedN<float, 2> apply(
      const VectorizedN<torch::headeronly::Half, 1>& src) {
    VectorizedN<float, 2> result;
    std::tie(result[0], result[1]) = convert_half_float(src[0]);
    return result;
  }
};

template <>
struct VecConvert<float, 1, int64_t, 2> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<int64_t, 2>& src) {
    auto low = _mm512_cvtepi64_ps(src[0]);
    auto high = _mm512_cvtepi64_ps(src[1]);
    return Vectorized<float>(
        _mm512_insertf32x8(_mm512_castps256_ps512(low), high, 1));
  }
};

template <>
struct VecConvert<int64_t, 2, float, 1> {
  static inline VectorizedN<int64_t, 2> apply(
      const VectorizedN<float, 1>& src) {
    at::vec::VectorizedN<int64_t, 2> result;
    result[0] = _mm512_cvt_roundps_epi64(
        _mm512_castps512_ps256(src[0]), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    result[1] = _mm512_cvt_roundps_epi64(
        _mm512_extractf32x8_ps(src[0], 1),
        _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    return result;
  }
};

template <>
struct VecConvert<int32_t, 1, int64_t, 2> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<int64_t, 2>& src) {
    auto low = _mm512_cvtepi64_epi32(src[0]);
    auto high = _mm512_cvtepi64_epi32(src[1]);
    return Vectorized<int32_t>(
        _mm512_inserti32x8(_mm512_castsi256_si512(low), high, 1));
  }
};

template <>
struct VecConvert<int64_t, 2, int32_t, 1> {
  static inline VectorizedN<int64_t, 2> apply(
      const VectorizedN<int32_t, 1>& src) {
    at::vec::VectorizedN<int64_t, 2> result;
    result[0] = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(src[0]));
    result[1] = _mm512_cvtepi32_epi64(_mm512_extracti32x8_epi32(src[0], 1));
    return result;
  }
};

template <>
struct VecConvert<int32_t, 1, int8_t, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<int8_t, 1>& src) {
    auto src128 = _mm512_castsi512_si128(src[0]);
    return Vectorized<int32_t>(_mm512_cvtepi8_epi32(src128));
  }
};

template <>
struct VecConvert<int32_t, 1, uint8_t, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<uint8_t, 1>& src) {
    auto src128 = _mm512_castsi512_si128(src[0]);
    return Vectorized<int32_t>(_mm512_cvtepu8_epi32(src128));
  }
};

template <>
struct VecConvert<int32_t, 1, float, 1> {
  static inline VectorizedN<int32_t, 1> apply(
      const VectorizedN<float, 1>& src) {
    return Vectorized<int32_t>(_mm512_cvttps_epi32(src[0]));
  }
};

template <>
struct VecConvert<float, 1, int32_t, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<int32_t, 1>& src) {
    return Vectorized<float>(_mm512_cvtepi32_ps(src[0]));
  }
};

template <>
struct VecConvert<int16_t, 1, uint8_t, 1> {
  static inline VectorizedN<int16_t, 1> apply(
      const VectorizedN<uint8_t, 1>& src) {
    auto src256 = _mm512_castsi512_si256(src[0]);
    return Vectorized<int16_t>(_mm512_cvtepu8_epi16(src256));
  }
};

template <>
struct VecConvert<int8_t, 1, int32_t, 1> {
  static inline VectorizedN<int8_t, 1> apply(
      const VectorizedN<int32_t, 1>& src) {
    auto src128 = _mm512_cvtepi32_epi8(src[0]);
    return Vectorized<int8_t>(_mm512_castsi128_si512(src128));
  }
};

template <>
struct VecConvert<int8_t, 1, int16_t, 1> {
  static inline VectorizedN<int8_t, 1> apply(
      const VectorizedN<int16_t, 1>& src) {
    auto src256 = _mm512_cvtepi16_epi8(src[0]);
    return Vectorized<int8_t>(_mm512_castsi256_si512(src256));
  }
};

template <typename dst_t, typename src_t>
struct VecConvert<
    dst_t,
    1,
    src_t,
    1,
    typename std::enable_if_t<
        (is_reduced_floating_point_v<dst_t> && is_8bit_integer_v<src_t>) ||
            (is_reduced_floating_point_v<src_t> && is_8bit_integer_v<dst_t>),
        void>> {
  static inline VectorizedN<dst_t, 1> apply(const VectorizedN<src_t, 1>& src) {
    VectorizedN<float, 2> tmp_fp32 = VecConvert<float, 2, src_t, 1>::apply(src);
    return VecConvert<dst_t, 1, float, 2>::apply(tmp_fp32);
  }
};

template <typename dst_t>
struct VecRoundConvert<
    dst_t,
    1,
    float,
    2,
    typename std::enable_if_t<is_8bit_integer_v<dst_t>, void>> {
  static inline VectorizedN<dst_t, 1> apply(const VectorizedN<float, 2>& src) {
    at::vec::Vectorized<dst_t> vec1 =
        round_convert_float_to_int8<dst_t>(src[0]);
    at::vec::Vectorized<dst_t> vec2 =
        round_convert_float_to_int8<dst_t>(src[1]);
    __m128i vec2_lo = _mm512_castsi512_si128(vec2);
    __m512i out = _mm512_inserti32x4(vec1, vec2_lo, 1);
    return VectorizedN<dst_t, 1>(at::vec::Vectorized<dst_t>(out));
  }
};

template <typename dst_t>
struct VecConvert<
    dst_t,
    1,
    float,
    2,
    typename std::enable_if_t<is_8bit_integer_v<dst_t>, void>> {
  static inline VectorizedN<dst_t, 1> apply(const VectorizedN<float, 2>& src) {
    at::vec::Vectorized<dst_t> vec1 = convert_float_to_int8<dst_t>(src[0]);
    at::vec::Vectorized<dst_t> vec2 = convert_float_to_int8<dst_t>(src[1]);
    __m128 lane2 = _mm512_castps512_ps128(_mm512_castsi512_ps(vec2));
    __m512 result = _mm512_insertf32x4(
        _mm512_castsi512_ps(vec1),
        lane2,
        1); // Insert lane2 into the second 128-bit lane
    return at::vec::Vectorized<dst_t>(_mm512_castps_si512(result));
  }
};

template <typename dst_t>
struct VecConvert<
    dst_t,
    1,
    float,
    1,
    typename std::enable_if_t<is_8bit_integer_v<dst_t>, void>> {
  static inline VectorizedN<dst_t, 1> apply(const VectorizedN<float, 1>& src) {
    return convert_float_to_int8<dst_t>(src[0]);
  }
};

template <typename dst_t>
struct VecRoundConvert<
    dst_t,
    1,
    float,
    1,
    typename std::enable_if_t<is_8bit_integer_v<dst_t>, void>> {
  static inline VectorizedN<dst_t, 1> apply(const VectorizedN<float, 1>& src) {
    return round_convert_float_to_int8<dst_t>(src[0]);
  }
};

template <typename src_t>
struct VecConvert<
    float,
    2,
    src_t,
    1,
    typename std::enable_if_t<is_8bit_integer_v<src_t>, void>> {
  static inline VectorizedN<float, 2> apply(const VectorizedN<src_t, 1>& src) {
    __m512i src2 =
        _mm512_castsi128_si512(_mm_castps_si128(_mm512_extractf32x4_ps(
            _mm512_castsi512_ps(src[0]), 1) // Extract the second 128-bit lane
                                                ));
    return VectorizedN<float, 2>(
        convert_int8_to_float<src_t>(src[0]),
        convert_int8_to_float<src_t>(src2));
  }
};

template <typename src_t>
struct VecConvert<
    float,
    1,
    src_t,
    1,
    typename std::enable_if_t<is_8bit_integer_v<src_t>, void>> {
  static inline VectorizedN<float, 1> apply(const VectorizedN<src_t, 1>& src) {
    return convert_int8_to_float<src_t>(src[0]);
  }
};

template <typename dst_t>
struct VecConvert<
    dst_t,
    1,
    int64_t,
    2,
    std::enable_if_t<
        std::is_same_v<dst_t, int8_t> || std::is_same_v<dst_t, uint8_t>>> {
  static inline VectorizedN<dst_t, 1> apply(
      const VectorizedN<int64_t, 2>& src) {
    return VecConvert<dst_t, 1, int32_t, 1>::apply(
        VecConvert<int32_t, 1, int64_t, 2>::apply(src));
  }
};

template <>
struct VecConvert<torch::headeronly::Float8_e4m3fn, 1, float, 1> {
  static inline VectorizedN<torch::headeronly::Float8_e4m3fn, 1> apply(
      const VectorizedN<float, 1>& src_n) {
    at::vec::Vectorized<float> src = src_n[0];
    __m128i res128 = cvtfp32_fp8e4m3(src);
    return at::vec::Vectorized<torch::headeronly::Float8_e4m3fn>(
        _mm512_castsi128_si512(res128));
  }
};

template <>
struct VecConvert<float, 1, torch::headeronly::Float8_e4m3fn, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<torch::headeronly::Float8_e4m3fn, 1>& src_n) {
    // cvt first 16x8 bits from torch::headeronly::Float8_e4m3fn to float
    at::vec::Vectorized<torch::headeronly::Float8_e4m3fn> src = src_n[0];
    __m512 result;
    cvtfp8e4m3_fp32(_mm512_castsi512_si128(src), result);
    return at::vec::Vectorized<float>(result);
  }
};

template <>
struct VecConvert<torch::headeronly::Float8_e5m2, 1, float, 1> {
  static inline VectorizedN<torch::headeronly::Float8_e5m2, 1> apply(
      const VectorizedN<float, 1>& src_n) {
    at::vec::Vectorized<float> src = src_n[0];
    __m128i res128 = cvtfp32_fp8e5m2(src);
    return at::vec::Vectorized<torch::headeronly::Float8_e5m2>(
        _mm512_castsi128_si512(res128));
  }
};

template <>
struct VecConvert<float, 1, torch::headeronly::Float8_e5m2, 1> {
  static inline VectorizedN<float, 1> apply(
      const VectorizedN<torch::headeronly::Float8_e5m2, 1>& src_n) {
    // cvt first 16x8 bits from torch::headeronly::Float8_e5m2 to float
    at::vec::Vectorized<torch::headeronly::Float8_e5m2> src = src_n[0];
    __m512 result;
    cvtfp8e5m2_fp32(_mm512_castsi512_si128(src), result);
    return at::vec::Vectorized<float>(result);
  }
};

template <>
struct VecConvert<float, 2, torch::headeronly::Float8_e4m3fn, 1> {
  static inline VectorizedN<float, 2> apply(
      const VectorizedN<torch::headeronly::Float8_e4m3fn, 1>& src_n) {
    at::vec::Vectorized<torch::headeronly::Float8_e4m3fn> src = src_n[0];
    __m512i values = src;
    __m512 result0, result1;
    cvtfp8e4m3_fp32(_mm512_castsi512_si128(values), result0);
    cvtfp8e4m3_fp32(_mm512_extracti32x4_epi32(values, 1), result1);
    return VectorizedN<float, 2>(
        at::vec::Vectorized<float>(result0),
        at::vec::Vectorized<float>(result1));
  }
};

template <>
struct VecConvert<torch::headeronly::Float8_e4m3fn, 1, float, 2> {
  static inline VectorizedN<torch::headeronly::Float8_e4m3fn, 1> apply(
      const VectorizedN<float, 2>& src_n) {
    at::vec::Vectorized<float> src0 = src_n[0];
    at::vec::Vectorized<float> src1 = src_n[1];
    __m128i lane0 = cvtfp32_fp8e4m3(src0);
    __m128i lane1 = cvtfp32_fp8e4m3(src1);
    __m512i result = _mm512_setzero_si512();
    result = _mm512_inserti32x4(result, lane0, 0);
    result = _mm512_inserti32x4(result, lane1, 1);
    return at::vec::Vectorized<torch::headeronly::Float8_e4m3fn>(result);
  }
};

#endif
#endif

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(at, vec)
