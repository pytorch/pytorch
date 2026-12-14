#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_fused_rms_norm_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#endif
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/layer_norm.h>
#include <ATen/native/mps/OperationUtils.h>
#include <fmt/format.h>
#include <limits>
#include <vector>

namespace at::native {
using namespace mps;

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/RMSNorm_metallib.h>
#endif

std::tuple<Tensor, Tensor> _fused_rms_norm_mps(const Tensor& input,
                                               IntArrayRef normalized_shape,
                                               const std::optional<Tensor>& weight_opt,
                                               const std::optional<double> eps) {
  c10::MaybeOwned<Tensor> weight_maybe_owned = at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  const auto M_N = _check_layer_norm_inputs(input, normalized_shape, weight, weight);
  const int64_t M = M_N.first;
  const int64_t N = M_N.second;

  const auto dtype = input.scalar_type();
  TORCH_CHECK_NOT_IMPLEMENTED(
      supportedFloatingType(dtype), "\"_fused_rms_norm_mps\" not implemented for '", dtype, "'");
  if (weight.defined()) {
    TORCH_CHECK_TYPE(
        weight.scalar_type() == dtype,
        "Expected weight to have same dtype as input (",
        dtype,
        "), but got ",
        weight.scalar_type());
    TORCH_CHECK(
        weight.device() == input.device(),
        "Expected weight to be on the same device as input (",
        input.device(),
        "), but got ",
        weight.device());
  }

  auto X = input.expect_contiguous();
  const std::optional<Tensor> gamma =
      weight.defined() ? std::make_optional(*weight.expect_contiguous()) : std::nullopt;
  const float eps_val = static_cast<float>(eps.value_or(std::numeric_limits<float>::epsilon()));

  auto output = at::empty_like(*X, MemoryFormat::Contiguous);
  auto rstd = at::empty({M}, X->options().dtype(kFloat));

  const auto input_shape = input.sizes();
  const auto input_ndim = input.dim();
  const int64_t axis = input_ndim - static_cast<int64_t>(normalized_shape.size());
  std::vector<int64_t> stat_shape;
  stat_shape.reserve(input_ndim);
  for (const auto idx : c10::irange(axis)) {
    stat_shape.push_back(input_shape[idx]);
  }
  for ([[maybe_unused]] const auto idx : c10::irange(axis, input_ndim)) {
    stat_shape.push_back(1);
  }

  if (M == 0) {
    return std::make_tuple(std::move(output), rstd.view(stat_shape));
  }
  if (N == 0) {
    rstd.fill_(std::numeric_limits<float>::quiet_NaN());
    return std::make_tuple(std::move(output), rstd.view(stat_shape));
  }

  TORCH_CHECK(N <= std::numeric_limits<uint32_t>::max(), "RMSNorm normalized size exceeds uint32_t max");

  static constexpr int SIMD_SIZE = 32;
  static constexpr int N_READS = 4;
  static constexpr int LOOPED_LIMIT = 4096;
  const std::string name = N > LOOPED_LIMIT ? "rms_norm_looped" : "rms_norm";
  const auto axis_size = static_cast<uint32_t>(N);
  const uint32_t w_stride = 1;

  MPSStream* mpsStream = getCurrentMPSStream();

  dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
      const std::string kernel = fmt::format("{}_{}", name, scalarToMetalTypeString(output));
      id<MTLComputePipelineState> rms_norm_pso = lib.getPipelineStateForFunc(kernel);
      const std::vector<Tensor> profiled_tensors =
          gamma.has_value() ? std::vector<Tensor>{*X, *gamma} : std::vector<Tensor>{*X};
      getMPSProfiler().beginProfileKernel(rms_norm_pso, kernel, profiled_tensors, mpsStream);

      [computeEncoder setComputePipelineState:rms_norm_pso];
      mtl_setArgs(computeEncoder, *X, gamma, output, rstd, eps_val, axis_size, w_stride);

      const auto maxThreadsPerGroup = static_cast<size_t>([rms_norm_pso maxTotalThreadsPerThreadgroup]);
      size_t threadgroup_size = (maxThreadsPerGroup / SIMD_SIZE) * SIMD_SIZE;
      if (N <= LOOPED_LIMIT) {
        size_t threadgroup_needed = (static_cast<size_t>(N) + N_READS - 1) / N_READS;
        size_t simds_needed = (threadgroup_needed + SIMD_SIZE - 1) / SIMD_SIZE;
        threadgroup_size = SIMD_SIZE * simds_needed;
        assert(threadgroup_size <= maxThreadsPerGroup);
      }

      [computeEncoder dispatchThreadgroups:MTLSizeMake(static_cast<size_t>(M), 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threadgroup_size, 1, 1)];

      getMPSProfiler().endProfileKernel(rms_norm_pso, mpsStream);
    }
  });

  return std::make_tuple(std::move(output), rstd.view(stat_shape));
}

} // namespace at::native
