#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/RoundedConversion.h>

#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/mps/OperationUtils.h>

namespace at::native {
namespace {

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = mps::MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/RoundedConversion_metallib.h>
#endif

bool is_supported_mps_dtype(ScalarType st) {
  return st == kFloat || st == kHalf || st == kBFloat16 || st == kFloat8_e4m3fn || st == kFloat8_e8m0fnu;
}

void to_dtype_rounded_kernel_mps(TensorIteratorBase& iter,
                                 torch::headeronly::detail::FloatFormat dst,
                                 ScalarType bits_dtype,
                                 c10::FloatRoundingMode mode) {
  TORCH_CHECK_NOT_IMPLEMENTED(
      is_supported_mps_dtype(iter.input_dtype()) && is_supported_mps_dtype(iter.dtype(0)),
      "_to_dtype_rounded on MPS only supports float32, float16, bfloat16, float8_e4m3fn and float8_e8m0fnu, "
      "but got ",
      iter.input_dtype(),
      " to ",
      iter.dtype(0));
  if (iter.numel() == 0) {
    return;
  }
  if (!iter.can_use_32bit_indexing()) {
    for (auto& sub_iter : iter.with_32bit_indexing()) {
      to_dtype_rounded_kernel_mps(sub_iter, dst, bits_dtype, mode);
    }
    return;
  }
  const bool dense = iter.is_contiguous();
  const std::string name = dense ? "rounded_conversion_dense" : "rounded_conversion_strided";
  const auto pipeline = lib.getPipelineStateForFunc(name);
  const c10::metal::vec3<uint32_t> types = {
      static_cast<uint32_t>(iter.input_dtype()),
      static_cast<uint32_t>(bits_dtype),
      static_cast<uint32_t>(mode),
  };
  auto* stream = at::mps::getCurrentMPSStream();
  at::mps::dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      at::mps::getMPSProfiler().beginProfileKernel(pipeline, name, false, stream);
      [encoder setComputePipelineState:pipeline];
      mps::bind_iter_tensors(encoder, iter);
      mps::mtl_setArgs<2>(encoder, dst, types);
      if (dense) {
        const std::array<uint32_t, 2> elem_sizes = {
            static_cast<uint32_t>(iter.element_size(0)),
            static_cast<uint32_t>(iter.element_size(1)),
        };
        mps::mtl_setArgs<4>(encoder, elem_sizes);
        mps::mtl_dispatch1DJob(encoder, pipeline, iter.numel());
      } else {
        mps::mtl_setArgs<4>(
            encoder, iter.shape(), iter.strides(0), iter.strides(1), static_cast<uint32_t>(iter.ndim()));
        const auto inner = static_cast<NSUInteger>(iter.shape()[0]);
        const auto outer = static_cast<NSUInteger>(iter.numel()) / inner;
        mps::mtl_dispatch2DJob(encoder, pipeline, inner, outer);
      }
      at::mps::getMPSProfiler().endProfileKernel(pipeline, stream);
    }
  });
}

} // namespace

REGISTER_MPS_DISPATCH(to_dtype_rounded_stub, &to_dtype_rounded_kernel_mps)

} // namespace at::native
