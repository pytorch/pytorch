#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec128/vec128.h>
#include <torch/headeronly/cpu/vec/vec256/vec256.h>
#endif

namespace at::vec {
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
} // namespace at::vec

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {

template <detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> maximum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::maximum(a, b);
}

template <detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> minimum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::minimum(a, b);
}

template <detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> clamp_min(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::clamp_min(a, b);
}

template <
    detail::HeaderOnlyVectorScalar To,
    detail::HeaderOnlyVectorScalar From>
inline void convert(const From* src, To* dst, int64_t count) {
  at::vec::convert(src, dst, count);
}

template <
    detail::HeaderOnlyVectorScalar To,
    detail::HeaderOnlyVectorScalar From>
inline Vectorized<To> cast(const Vectorized<From>& src) {
  return at::vec::cast<To>(src);
}

template <detail::HeaderOnlyVectorScalar T>
inline auto convert_to_int_of_same_size(const Vectorized<T>& src) {
  return at::vec::convert_to_int_of_same_size(src);
}

template <int64_t Scale = 1, detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> mask_gather(
    const Vectorized<T>& src,
    const T* base_addr,
    const Vectorized<int_same_size_t<T>>& index,
    const Vectorized<T>& mask) {
  return at::vec::mask_gather<Scale>(src, base_addr, index, mask);
}

template <detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> fmadd(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  return at::vec::fmadd(a, b, c);
}

template <detail::HeaderOnlyVectorScalar T, int N>
inline VectorizedN<T, N> fmadd(
    const VectorizedN<T, N>& a,
    const VectorizedN<T, N>& b,
    const VectorizedN<T, N>& c) {
  return at::vec::fmadd(a, b, c);
}

template <detail::HeaderOnlyVectorScalar T>
inline Vectorized<T> fmsub(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    const Vectorized<T>& c) {
  return at::vec::fmsub(a, b, c);
}

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
