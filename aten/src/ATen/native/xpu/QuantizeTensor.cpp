#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/Exception.h>

#include <optional>
#include <vector>

namespace at::native {

std::vector<Tensor> _quantize_tensor_xpu(
    const Tensor& /*input*/,
    at::IntArrayRef /*dim*/,
    int64_t /*scaling_type*/,
    ScalarType /*qdata_dtype*/,
    int64_t /*scaling_algorithm*/,
    int64_t /*swizzle_type*/,
    bool /*scaling_type_use_square_block_size*/,
    std::optional<at::TensorList> /*precalculated_scale*/) {
  TORCH_CHECK(
      false,
      "torch._quantize_tensor on XPU requires an Intel GPU, Triton >= 3.9 "
      "with XPU support, and the native Triton JIT enabled");
}

std::vector<Tensor> _quantize_tensor_dual_xpu(
    const Tensor& /*input*/,
    at::IntArrayRef /*dim*/,
    int64_t /*scaling_type*/,
    ScalarType /*qdata_dtype*/,
    int64_t /*scaling_algorithm*/,
    int64_t /*swizzle_type*/,
    bool /*scaling_type_use_square_block_size*/,
    std::optional<at::TensorList> /*precalculated_scale*/,
    std::optional<at::TensorList> /*precalculated_scale_reverse*/) {
  TORCH_CHECK(
      false,
      "torch._quantize_tensor_dual on XPU requires an Intel GPU, Triton >= 3.9 "
      "with XPU support, and the native Triton JIT enabled");
}

}  // namespace at::native
