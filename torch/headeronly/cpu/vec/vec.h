#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec128/vec128.h>
#include <torch/headeronly/cpu/vec/vec256/vec256.h>
#endif

HIDDEN_NAMESPACE_BEGIN(at, vec)
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline Vectorized<bool> convert_to_bool(Vectorized<int8_t> x) {
  __at_align__ bool buffer[x.size()];
  x.ne(Vectorized<int8_t>(0)).store(buffer);

  Vectorized<bool> ret;
  static_assert(x.size() == ret.size());
  std::memcpy(ret, buffer, ret.size() * sizeof(bool));
  return ret;
}

template <>
inline Vectorized<bool> Vectorized<bool>::loadu(const void* ptr) {
  // See NOTE [Loading boolean values]
  return convert_to_bool(Vectorized<int8_t>::loadu(ptr));
}

template <>
inline Vectorized<bool> Vectorized<bool>::loadu(
    const void* ptr,
    int64_t count) {
  // See NOTE [Loading boolean values]
  return convert_to_bool(Vectorized<int8_t>::loadu(ptr, count));
}

template <typename VT>
struct VecHoldType {
  using hold_type = typename VT::value_type;
};

template <>
struct VecHoldType<Vectorized<torch::headeronly::BFloat16>> {
  using hold_type = torch::headeronly::BFloat16;
};

template <>
struct VecHoldType<Vectorized<torch::headeronly::Half>> {
  using hold_type = torch::headeronly::Half;
};

template <typename VT>
using vechold_type = typename VecHoldType<VT>::hold_type;

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(at, vec)

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {

// Import overloads after the selected backend has declared them.
using at::vec::cast;
using at::vec::clamp_min;
using at::vec::convert;
using at::vec::convert_to_int_of_same_size;
using at::vec::fmadd;
using at::vec::fmsub;
using at::vec::mask_gather;
using at::vec::maximum;
using at::vec::minimum;

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
