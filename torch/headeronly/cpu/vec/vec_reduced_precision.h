#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec256/vec256_types.h>
#endif
#include <torch/headeronly/cpu/vec/vec_convert.h>

HIDDEN_NAMESPACE_BEGIN(at, vec)

// Vector conversion between float and bfloat16/half
template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<
    torch::headeronly::BFloat16>(
    const Vectorized<torch::headeronly::BFloat16>& a) {
  return convert_bfloat16_float(a);
}

template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<
    torch::headeronly::Half>(const Vectorized<torch::headeronly::Half>& a) {
  return convert_half_float(a);
}

template <>
inline Vectorized<torch::headeronly::BFloat16> convert_from_float<
    torch::headeronly::BFloat16>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_bfloat16(a, b);
}

template <>
inline Vectorized<torch::headeronly::Half> convert_from_float<
    torch::headeronly::Half>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_half(a, b);
}

HIDDEN_NAMESPACE_END(at, vec)
