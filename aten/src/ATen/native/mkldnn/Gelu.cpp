#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/Config.h>
#include <ATen/native/Activation.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/gelu_native.h>
#include <ATen/ops/gelu_backward_native.h>
#endif

#if !AT_MKLDNN_ENABLED()

namespace at::native {

Tensor mkldnn_gelu(const Tensor& input, std::string_view approximate) {
  TORCH_CHECK(false, "mkldnn_gelu: ATen not compiled with MKLDNN support");
}

Tensor mkldnn_gelu_backward(const Tensor& grad_output, const Tensor& input, std::string_view approximate) {
  TORCH_CHECK(false, "mkldnn_gelu_backward: ATen not compiled with MKLDNN support");
}

}

#else // AT_MKLDNN_ENABLED

#include <ATen/native/mkldnn/MKLDNNCommon.h>
#include <ATen/native/mkldnn/Utils.h>
#include <ATen/native/mkldnn/detail/Eltwise.h>

namespace at::native {

Tensor mkldnn_gelu(const Tensor& input, std::string_view approximate) {
  if (input.scalar_type() == ScalarType::BFloat16) {
    TORCH_CHECK(mkldnn_bf16_device_check(),
        "mkldnn_gelu: bf16 path needs the cpu support avx512bw, avx512vl and avx512dq");
  }
  TORCH_CHECK(get_gelutype_enum(approximate) == GeluType::None,
                  "mkldnn_gelu: fast, approximate gelu is not supported");
  const mkldnn::MkldnnMemory& x = memory_from_const_tensor(input);
  mkldnn::MkldnnMemory y;
  mkldnn::eltwise_forward(
      x, y, dnnl::algorithm::eltwise_gelu_erf, dnnl::prop_kind::forward_training, /*alpha*/ 0.0);
  return new_with_mkldnn_memory(std::move(y), optTypeMetaToScalarType(input.options().dtype_opt()),
                                 input.options().device_opt());
}

Tensor mkldnn_gelu_backward(const Tensor& grad_output, const Tensor& input, std::string_view approximate) {
  TORCH_CHECK(get_gelutype_enum(approximate) == GeluType::None,
                  "mkldnn_gelu_backward: fast, approximate gelu is not supported");
  const mkldnn::MkldnnMemory& x = memory_from_const_tensor(input);
  // A dense grad_output may have zero strides, which oneDNN rejects.
  const Tensor grad_output_ = grad_output.is_mkldnn() ? grad_output : grad_output.contiguous();
  mkldnn::MkldnnMemory grady = memory_from_const_tensor(grad_output_);
  mkldnn::MkldnnMemory gradx;
  mkldnn::eltwise_backward(x, grady, gradx,
      dnnl::algorithm::eltwise_gelu_erf, /*alpha*/ 0.0);
  return new_with_mkldnn_memory(std::move(gradx),
                                 optTypeMetaToScalarType(grad_output.options().dtype_opt()),
                                 grad_output.options().device_opt());
}

}

#endif // AT_MKLDNN_ENABLED
