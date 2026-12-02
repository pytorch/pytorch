#pragma once

#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/irange.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(_M_ARM64) && !defined(__clang__)
template <typename T, typename Op>
inline Vectorized<T> int_elementwise_binary_128(
    const Vectorized<T>& a,
    const Vectorized<T>& b,
    Op op) {
  __at_align__ T left[Vectorized<T>::size()];
  __at_align__ T right[Vectorized<T>::size()];
  a.store(left);
  b.store(right);
  for (const auto i : c10::irange(Vectorized<T>::size())) {
    left[i] = op(left[i], right[i]);
  }
  return Vectorized<T>::loadu(left);
}
#endif

} // namespace CPU_CAPABILITY
} // namespace at::vec
