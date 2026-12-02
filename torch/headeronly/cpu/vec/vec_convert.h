#pragma once

#include <torch/headeronly/cpu/vec/vec_base.h>
#include <torch/headeronly/cpu/vec/vec_n.h>
#include <torch/headeronly/util/irange.h>

namespace at::vec {
inline namespace CPU_CAPABILITY {

template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    typename Enabled = void>
struct VecConvert {
  C10_HIDDEN static inline VectorizedN<dst_t, dst_n> apply(
      const VectorizedN<src_t, src_n>& src) {
    constexpr int count = std::min(
        VectorizedN<src_t, src_n>::size(), VectorizedN<dst_t, dst_n>::size());
    __at_align__ src_t src_buf[VectorizedN<src_t, src_n>::size()];
    src.store(src_buf);
    __at_align__ dst_t dst_buf[VectorizedN<dst_t, dst_n>::size()];
    // Keep the `i < count` exit test. With an equality exit test, including
    // `for (const auto i : torch::headeronly::irange(count))`, clang 21 crashes
    // building for aarch64 ("Don't know how to widen the operands for
    // INSERT_SUBVECTOR"), first seen in the BFloat16/double instantiation of
    // cpu_flash_attention.
    for (int i = 0; i < count; i++) {
      dst_buf[i] = torch::headeronly::convert<dst_t>(src_buf[i]);
    }
    return VectorizedN<dst_t, dst_n>::loadu(dst_buf, count);
  }
};

// Specialized for float-to-int vector conversion.
// It ensures the result staying within the destination
// type's limits without any undefined behavior.
template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    typename =
        std::enable_if_t<is_integer_v<dst_t> && is_floating_point_v<src_t>>>
struct VecRoundConvert {
  C10_HIDDEN static inline VectorizedN<dst_t, dst_n> apply(
      const VectorizedN<src_t, src_n>& src) {
    constexpr int count = std::min(
        VectorizedN<src_t, src_n>::size(), VectorizedN<dst_t, dst_n>::size());
    __at_align__ src_t src_buf[VectorizedN<src_t, src_n>::size()];
    src.store(src_buf);
    __at_align__ dst_t dst_buf[VectorizedN<dst_t, dst_n>::size()];
    constexpr auto min_val =
        static_cast<src_t>(std::numeric_limits<dst_t>::min());
    constexpr auto max_val =
        static_cast<src_t>(std::numeric_limits<dst_t>::max());
    for (const auto i : torch::headeronly::irange(count)) {
      dst_buf[i] = static_cast<dst_t>(
          std::clamp(std::round(src_buf[i]), min_val, max_val));
    }
    return VectorizedN<dst_t, dst_n>::loadu(dst_buf, count);
  }
};

template <typename dst_t, int dst_n, typename src_t, int src_n>
struct VecConvert<
    dst_t,
    dst_n,
    src_t,
    src_n,
    std::enable_if_t<std::is_same_v<dst_t, src_t> && dst_n == src_n>> {
  C10_HIDDEN static inline VectorizedN<dst_t, dst_n> apply(
      const VectorizedN<src_t, src_n>& src) {
    return src;
  }
};

template <typename dst_t, typename src_t>
C10_HIDDEN inline std::
    enable_if_t<std::is_same_v<dst_t, src_t>, Vectorized<src_t>>
    convert(const Vectorized<src_t>& src) {
  return src;
}

template <typename dst_t, typename src_t>
C10_HIDDEN inline std::
    enable_if_t<std::is_same_v<dst_t, src_t>, Vectorized<src_t>>
    round_convert(const Vectorized<src_t>& src) {
  return src;
}

template <typename dst_t, typename src_t>
C10_HIDDEN inline std::
    enable_if_t<!std::is_same_v<dst_t, src_t>, Vectorized<dst_t>>
    convert(const Vectorized<src_t>& src) {
  return VecConvert<dst_t, 1, src_t, 1>::apply(src);
}

template <typename dst_t, typename src_t>
C10_HIDDEN inline std::
    enable_if_t<!std::is_same_v<dst_t, src_t>, Vectorized<dst_t>>
    round_convert(const Vectorized<src_t>& src) {
  return VecRoundConvert<dst_t, 1, src_t, 1>::apply(src);
}

template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    std::enable_if_t<dst_n != 1, int> = 0>
C10_HIDDEN inline VectorizedN<dst_t, dst_n> convert(
    const VectorizedN<src_t, src_n>& src) {
  return VecConvert<dst_t, dst_n, src_t, src_n>::apply(src);
}

template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    std::enable_if_t<dst_n != 1, int> = 0>
C10_HIDDEN inline VectorizedN<dst_t, dst_n> round_convert(
    const VectorizedN<src_t, src_n>& src) {
  return VecRoundConvert<dst_t, dst_n, src_t, src_n>::apply(src);
}

template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    bool keep = false,
    std::enable_if_t<dst_n == 1, int> = 0>
C10_HIDDEN inline std::
    conditional_t<keep, VectorizedN<dst_t, 1>, Vectorized<dst_t>>
    convert(const VectorizedN<src_t, src_n>& src) {
  return VecConvert<dst_t, dst_n, src_t, src_n>::apply(src);
}

template <
    typename dst_t,
    int dst_n,
    typename src_t,
    int src_n,
    bool keep = false,
    std::enable_if_t<dst_n == 1, int> = 0>
C10_HIDDEN inline std::
    conditional_t<keep, VectorizedN<dst_t, 1>, Vectorized<dst_t>>
    round_convert(const VectorizedN<src_t, src_n>& src) {
  return VecRoundConvert<dst_t, dst_n, src_t, src_n>::apply(src);
}

} // namespace CPU_CAPABILITY

} // namespace at::vec

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
using at::vec::convert;
using at::vec::round_convert;
using at::vec::VecConvert;
using at::vec::VecRoundConvert;
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
