#pragma once

#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/core/Tensor.h>
#include <cstdint>

// Shared constants for the stateless Philox RNG kernels. Keep these in one
// place so the CPU and CUDA kernels can't drift apart: both must agree for
// results to stay bitwise identical across devices.
namespace at::native {

// Elements produced per Philox 4x32 call: a call yields 128 bits, so 4 elements
// for 4-byte types (float/half/bfloat16/uint32) and 2 for 8-byte types
// (double/uint64). Note that we use a full float for each generated
// half/bfloat16 for better numerics.
template <typename scalar_t>
constexpr int elems_per_call = sizeof(scalar_t) == 8 ? 2 : 4;

// Largest randint range allowed for a 4-byte output. Bias from the modulo
// reduction scales as range / 2^32; this bounds it to ~6%.
constexpr uint64_t kMaxRange32 = uint64_t{1} << 28;

// Validates key and the output self it generates into.
inline void philox_check_gen_args(const char* op_name, const Tensor& self, const Tensor& key) {
  TORCH_CHECK(key.scalar_type() == kUInt64,
      op_name, ": key must have dtype uint64, got ",
      key.scalar_type());
  TORCH_CHECK(self.device() == key.device(),
      op_name, ": self and key must be on the same device, got ",
      self.device(), " and ", key.device());
  TORCH_CHECK(key.dim() >= 1 && key.size(-1) == 2,
      op_name, ": key must have shape (2,) or (*batch, 2), got shape ",
      key.sizes());
  if (key.dim() > 1) {
    TORCH_CHECK(key.dim() == self.dim() + 1,
        op_name, ": batched key must have ndim == output ndim + 1, "
        "got key shape ", key.sizes(), " with output shape ", self.sizes());
    auto key_batch = key.sizes().slice(0, self.dim());
    TORCH_CHECK(is_expandable_to(key_batch, self.sizes()),
        op_name, ": key batch shape ", key_batch,
        " is not broadcastable with output shape ", self.sizes());
  }
  at::assert_no_internal_overlap(self);
  at::assert_no_overlap(self, key);
}

// Validates a tensor bound and converts it to dtype. The kernels write self
// while the bound is still read, so a bound sharing self's storage is cloned:
// assert_no_overlap lets through aliases it can't analyze (e.g. a non-dense
// view of self).
inline Tensor philox_prepare_bound(
    const char* op_name, const char* name, const Tensor& bound, const Tensor& self, ScalarType dtype) {
  TORCH_CHECK(bound.is_floating_point(),
      op_name, ": ", name, " must be a floating point tensor, got ",
      bound.scalar_type());
  TORCH_CHECK(is_expandable_to(bound.sizes(), self.sizes()),
      op_name, ": ", name, " shape ", bound.sizes(),
      " is not broadcastable to the output shape ", self.sizes());
  at::assert_no_overlap(self, bound);
  auto converted = bound.to(dtype);
  return converted.is_alias_of(self) ? converted.clone() : converted;
}

} // namespace at::native
