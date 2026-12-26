#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/Exception.h>

#include <optional>
#include <vector>

namespace at::native {

std::vector<Tensor> _quantize_tensor_cuda(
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
      "torch._quantize_tensor requires an NVIDIA GPU with CUDA compute "
      "capability 10.0 or higher and the optional nvidia-cutlass-dsl and "
      "apache-tvm-ffi packages. The CuTeDSL implementation registers only "
      "on a supported nvidia-cutlass-dsl version (see "
      "torch._native.cutedsl_utils._CUTEDSL_REQUIRED_VERSIONS); if the "
      "installed version is outside that set, setting "
      "TORCH_NATIVE_SKIP_VERSION_CHECK=1 before importing torch disables "
      "all native DSL version checks and registers it anyway.");
}

std::vector<Tensor> _quantize_tensor_dual_cuda(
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
      "torch._quantize_tensor_dual requires an NVIDIA GPU with CUDA compute "
      "capability 10.0 or higher and the optional nvidia-cutlass-dsl and "
      "apache-tvm-ffi packages. The CuTeDSL implementation registers only "
      "on a supported nvidia-cutlass-dsl version (see "
      "torch._native.cutedsl_utils._CUTEDSL_REQUIRED_VERSIONS); if the "
      "installed version is outside that set, setting "
      "TORCH_NATIVE_SKIP_VERSION_CHECK=1 before importing torch disables "
      "all native DSL version checks and registers it anyway.");
}

}  // namespace at::native
