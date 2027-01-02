#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/TensorOperators.h>

#include <type_traits>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#endif

namespace at::native {

template <
    typename index_t,
    void compute(const index_t*, const int64_t*, index_t*, int64_t, int64_t)>
static inline Tensor repeat_interleave_common(
    const Tensor& repeats,
    std::optional<int64_t> output_size) {
  TORCH_CHECK(
      repeats.dim() == 1, "repeat_interleave only accept 1D vector as repeat");
  TORCH_CHECK(
      repeats.scalar_type() == at::kLong ||
          repeats.scalar_type() == at::kInt ||
          repeats.scalar_type() == at::kShort ||
          repeats.scalar_type() == at::kChar ||
          repeats.scalar_type() == at::kByte,
      "repeats has to be Long, Int, Short, Char, or Byte tensor");
  if (repeats.size(0) == 0) {
    return at::empty_like(repeats, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
  }
  Tensor repeats_ = repeats.contiguous();
  Tensor cumsum = repeats.cumsum(0);
  const int64_t size = repeats.size(0);
  const index_t* repeat_ptr = repeats_.const_data_ptr<index_t>();
  const int64_t* cumsum_ptr = cumsum.const_data_ptr<int64_t>();
  int64_t total = 0;
  if (output_size.has_value()) {
    total = output_size.value();
  } else if (repeats.is_cpu()) {
    total = cumsum_ptr[size - 1];
    if constexpr (std::is_signed_v<index_t>) {
      for (int64_t i = 0; i < size; ++i) {
        TORCH_CHECK(repeat_ptr[i] >= 0, "repeats can not be negative");
      }
    }
  } else {
    total = cumsum[-1].item<int64_t>();
    TORCH_CHECK(
        repeats.min().item<int64_t>() >= 0, "repeats can not be negative");
  }

  Tensor result = at::empty({total}, repeats.options());
  index_t* result_ptr = result.data_ptr<index_t>();
  compute(repeat_ptr, cumsum_ptr, result_ptr, size, total);
  return result;
}

} // namespace at::native
