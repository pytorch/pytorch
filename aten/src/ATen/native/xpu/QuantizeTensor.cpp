#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/Exception.h>

#include <vector>

namespace at::native {

std::vector<Tensor> _quantize_tensor_xpu(
    const Tensor& /*input*/,
    at::IntArrayRef /*dim*/,
    int64_t /*scaling_type*/,
    ScalarType /*qdata_dtype*/,
    int64_t /*scaling_algorithm*/,
    int64_t /*swizzle_type*/,
    bool /*scaling_type_use_square_block_size*/) {
  TORCH_CHECK(
      false,
      "torch._quantize_tensor on XPU requires the native Triton JIT and "
      "a compatible Triton installation with XPU support");
}

std::vector<Tensor> _quantize_tensor_dual_xpu(
    const Tensor& /*input*/,
    at::IntArrayRef /*dim*/,
    int64_t /*scaling_type*/,
    ScalarType /*qdata_dtype*/,
    int64_t /*scaling_algorithm*/,
    int64_t /*swizzle_type*/,
    bool /*scaling_type_use_square_block_size*/) {
  TORCH_CHECK(
      false,
      "torch._quantize_tensor_dual on XPU requires the native Triton JIT and "
      "a compatible Triton installation with XPU support");
}

}  // namespace at::native
