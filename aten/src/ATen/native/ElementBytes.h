#pragma once

#include <ATen/core/Tensor.h>

namespace at::native {

// Packed float shell dtypes (see c10::isPackedShellFloatType) lack typed kernels
// for most ops. Ops that only move or compare whole elements run on this uint8
// view, which appends a trailing dim of the element size and aliases t's
// storage.
inline Tensor as_element_bytes(const Tensor& t) {
  return t.unsqueeze(-1).view(kByte);
}

// Inverse of as_element_bytes. bytes must have a trailing dim of
// elementSize(dtype) bytes with stride 1.
inline Tensor from_element_bytes(const Tensor& bytes, ScalarType dtype) {
  return bytes.view(dtype).squeeze(-1);
}

} // namespace at::native
