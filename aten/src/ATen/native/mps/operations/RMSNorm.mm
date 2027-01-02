#define TORCH_ASSERT_ONLY_METHOD_OPERATORS

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_fused_rms_norm_backward_native.h>
#include <ATen/ops/_fused_rms_norm_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/zeros_like.h>
#endif
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/layer_norm.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/operations/NormBackwardHeuristics.h>
#include <c10/util/safe_conv.h>
#include <fmt/format.h>
#include <array>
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
    TORCH_CHECK_TYPE(weight.scalar_type() == dtype,
                     "Expected weight to have same dtype as input (",
                     dtype,
                     "), but got ",
                     weight.scalar_type());
    TORCH_CHECK(weight.device() == input.device(),
                "Expected weight to be on the same device as input (",
                input.device(),
                "), but got ",
                weight.device());
  }

  auto X = input.expect_contiguous();
  const std::optional<Tensor> gamma = weight.defined() ? std::make_optional(*weight.expect_contiguous()) : std::nullopt;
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

  const auto rows = c10::safe_conv<uint32_t>(M, "rms_norm rows");
  const auto axis_size = c10::safe_conv<uint32_t>(N, "rms_norm normalized size");

  static constexpr int SIMD_SIZE = 32;
  static constexpr int N_READS = 4;
  static constexpr int LOOPED_LIMIT = 4096;
  const std::string name = N > LOOPED_LIMIT ? "rms_norm_looped" : "rms_norm";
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
        TORCH_INTERNAL_ASSERT(threadgroup_size <= maxThreadsPerGroup);
      }

      [computeEncoder dispatchThreadgroups:MTLSizeMake(static_cast<size_t>(rows), 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(threadgroup_size, 1, 1)];

      getMPSProfiler().endProfileKernel(rms_norm_pso, mpsStream);
    }
  });

  return std::make_tuple(std::move(output), rstd.view(stat_shape));
}

std::tuple<Tensor, Tensor> _fused_rms_norm_backward_mps(const Tensor& grad_out,
                                                        const Tensor& input,
                                                        IntArrayRef normalized_shape,
                                                        const Tensor& rstd,
                                                        const std::optional<Tensor>& weight_opt,
                                                        std::array<bool, 2> grad_input_mask) {
  c10::MaybeOwned<Tensor> weight_maybe_owned = at::borrow_from_optional_tensor(weight_opt);
  const Tensor& weight = *weight_maybe_owned;
  const auto [M, N] = _check_layer_norm_inputs(input, normalized_shape, weight, weight);

  const auto dtype = input.scalar_type();
  TORCH_CHECK_NOT_IMPLEMENTED(
      supportedFloatingType(dtype), "\"_fused_rms_norm_backward_mps\" not implemented for '", dtype, "'");
  TORCH_CHECK_TYPE(grad_out.scalar_type() == dtype,
                   "_fused_rms_norm_backward: expected grad_out dtype ",
                   dtype,
                   " but got ",
                   grad_out.scalar_type());
  TORCH_CHECK(grad_out.device() == input.device(),
              "_fused_rms_norm_backward: expected grad_out to be on the same device as input (",
              input.device(),
              "), but got ",
              grad_out.device());
  TORCH_CHECK(rstd.device() == input.device(),
              "_fused_rms_norm_backward: expected rstd to be on the same device as input (",
              input.device(),
              "), but got ",
              rstd.device());
  if (weight.defined()) {
    TORCH_CHECK(weight.device() == input.device(),
                "_fused_rms_norm_backward: expected weight to be on the same device as input (",
                input.device(),
                "), but got ",
                weight.device());
    TORCH_CHECK_NOT_IMPLEMENTED(supportedFloatingType(weight.scalar_type()),
                                "\"_fused_rms_norm_backward_mps\" not implemented for weight dtype '",
                                weight.scalar_type(),
                                "'");
  }
  TORCH_CHECK_VALUE(grad_out.numel() == M * N && rstd.numel() == M,
                    "_fused_rms_norm_backward: grad_out and rstd must match the input");

  auto X = input.expect_contiguous();
  auto dOut = grad_out.expect_contiguous();

  Tensor grad_input, grad_weight;
  if (grad_input_mask[0]) {
    grad_input = at::empty_like(*X, MemoryFormat::Contiguous);
  }
  if (grad_input_mask[1] && weight.defined()) {
    grad_weight =
        M > 0 ? at::empty_like(weight, MemoryFormat::Contiguous) : at::zeros_like(weight, MemoryFormat::Contiguous);
  }
  if (M == 0 || N == 0 || (!grad_input.defined() && !grad_weight.defined())) {
    return std::make_tuple(std::move(grad_input), std::move(grad_weight));
  }

  const auto rstd_c = rstd.to(kFloat).contiguous();
  const auto gamma = weight.defined() ? std::make_optional(weight.to(dtype).contiguous()) : std::nullopt;
  const auto rows = c10::safe_conv<uint32_t>(M, "rms_norm rows");
  const auto row_size = c10::safe_conv<uint32_t>(N, "rms_norm normalized size");
  const auto dx_cfg = select_norm_row_config(M, N, occupancy_threadgroups());
  const auto dx_part = grad_input.defined() && dx_cfg.chunks > 1
      ? std::make_optional(at::empty({M, dx_cfg.chunks, 2}, X->options().dtype(kFloat)))
      : std::nullopt;
  const auto tiles = select_norm_column_config(M, N, occupancy_threadgroups());
  const auto splits = tiles.splits;
  const bool direct = splits == 1 && grad_weight.defined() &&
      (grad_weight.scalar_type() == dtype || grad_weight.scalar_type() == kFloat);
  const auto partials =
      grad_weight.defined() && !direct ? at::empty({splits, N}, X->options().dtype(kFloat)) : Tensor();
  const auto type_str = scalarToMetalTypeString(*X);
  auto stream = getCurrentMPSStream();

  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto enc = stream->commandEncoder();
      if (grad_input.defined()) {
        const std::array<uint32_t, 4> dims{dx_cfg.rows, dx_cfg.row_size, dx_cfg.lanes, dx_cfg.chunk_size};
        mtl_setArgs(enc, *dOut, *X, rstd_c, rstd_c, grad_input, dx_part, dims, gamma);
        const std::vector<Tensor> profiled_tensors =
            gamma.has_value() ? std::vector<Tensor>{*dOut, *X, rstd_c, *gamma} : std::vector<Tensor>{*dOut, *X, rstd_c};
        for (const auto pass : dx_cfg.passes()) {
          const std::string kernel = fmt::format("rms_norm_backward_{}_{}", pass, type_str);
          auto pso = lib.getPipelineStateForFunc(kernel);
          getMPSProfiler().beginProfileKernel(pso, kernel, profiled_tensors, stream);
          [enc setComputePipelineState:pso];
          [enc dispatchThreadgroups:MTLSizeMake(dx_cfg.chunks, dx_cfg.row_groups, 1)
              threadsPerThreadgroup:MTLSizeMake(dx_cfg.threads, 1, 1)];
          getMPSProfiler().endProfileKernel(pso, stream);
        }
      }
      if (grad_weight.defined()) {
        const std::string tiled_kernel = fmt::format(
            "rms_norm_backward_weight_tiled_{}_{}", type_str, direct ? scalarToMetalTypeString(grad_weight) : "float");
        auto pso = lib.getPipelineStateForFunc(tiled_kernel);
        getMPSProfiler().beginProfileKernel(pso, tiled_kernel, {*dOut, *X, rstd_c}, stream);
        [enc setComputePipelineState:pso];
        mtl_setArgs(enc,
                    *dOut,
                    *X,
                    rstd_c,
                    rstd_c,
                    direct ? std::nullopt : std::make_optional(partials),
                    direct ? std::make_optional(grad_weight) : std::nullopt,
                    std::optional<Tensor>{},
                    std::array<uint32_t, 2>{rows, row_size});
        [enc dispatchThreadgroups:MTLSizeMake(tiles.col_groups, splits, 1)
            threadsPerThreadgroup:MTLSizeMake(tiles.tx, tiles.ty, 1)];
        getMPSProfiler().endProfileKernel(pso, stream);
        if (!direct) {
          const std::string combine_kernel =
              fmt::format("rms_norm_backward_weight_combine_{}", scalarToMetalTypeString(grad_weight));
          pso = lib.getPipelineStateForFunc(combine_kernel);
          getMPSProfiler().beginProfileKernel(pso, combine_kernel, {partials}, stream);
          [enc setComputePipelineState:pso];
          mtl_setArgs(enc, partials, grad_weight, std::array<uint32_t, 2>{static_cast<uint32_t>(splits), row_size});
          mtl_dispatch1DJob(enc, pso, row_size);
          getMPSProfiler().endProfileKernel(pso, stream);
        }
      }
    }
  });

  return std::make_tuple(std::move(grad_input), std::move(grad_weight));
}

} // namespace at::native
