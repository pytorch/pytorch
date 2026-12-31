#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/Distance.h>
#include <ATen/native/mps/OperationUtils.h>
#include <c10/metal/common.h>
#include <utility>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/linalg_vector_norm.h>
#include <ATen/ops/where.h>
#endif

#include <ATen/native/mps/kernels/Distance.h>
#include <cmath>

namespace at::native {
using namespace mps;

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Distance_metallib.h>
#endif

static void cdist_kernel_mps(Tensor& result, const Tensor& x1, const Tensor& x2, const double p) {
  // Promote fp16/bf16 to fp32 internally so the max-norm argmax selection
  // matches what the CPU reference does (which falls back to fp32 for
  // these dtypes anyway).
  const auto out_dtype = result.scalar_type();
  const bool promote = at::isReducedFloatingType(out_dtype);
  const auto compute_dtype = promote ? at::kFloat : out_dtype;
  auto diff = x1.to(compute_dtype).unsqueeze(-2).sub(x2.to(compute_dtype).unsqueeze(-3));
  auto out = at::linalg_vector_norm(diff, p, makeArrayRef<int64_t>(-1), /*keepdim=*/false, /*dtype=*/std::nullopt);
  if (promote) {
    out = out.to(out_dtype);
  }
  result.copy_(out.reshape(result.sizes()));
}

static void cdist_backward_kernel_mps(Tensor& result,
                                      const Tensor& grad,
                                      const Tensor& x1,
                                      const Tensor& x2,
                                      const double p,
                                      const Tensor& cdist) {
  if (p == 0.0) {
    result.fill_(0);
    return;
  }

  const int64_t batch_product = result.size(0);
  const int64_t r1 = x1.size(-2);
  const int64_t r2 = x2.size(-2);
  const int64_t c = x1.size(-1);

  // p == 2: Euclidean identity, no kernel needed.
  if (p == 2.0) {
    Tensor coeff = at::where(cdist.eq(0), 0, grad.div(cdist));
    Tensor grad_x1 = x1.mul(coeff.sum(-1, /*keepdim=*/true)).sub(coeff.matmul(x2));
    result.copy_(grad_x1.reshape({batch_product, r1, c}));
    return;
  }

  // Kernel reads cdist as fp32. For p == inf with reduced precision the
  // fp16-rounded saved cdist would miss the argmax-c match, so recompute.
  const bool reduced = at::isReducedFloatingType(x1.scalar_type());
  const Tensor cdistc = (std::isinf(p) && reduced)
      ? at::linalg_vector_norm(x1.to(at::kFloat).unsqueeze(-2).sub(x2.to(at::kFloat).unsqueeze(-3)),
                               p,
                               makeArrayRef<int64_t>(-1),
                               /*keepdim=*/false,
                               /*dtype=*/std::nullopt)
            .contiguous()
      : cdist.to(at::kFloat).contiguous();

  const CdistBwdParams params{
      .B = batch_product,
      .P = r1,
      .R = r2,
      .D = c,
      .p_minus_1 = static_cast<float>(p - 1.0),
  };

  // Values must match `P_KIND` in kernels/Distance.metal.
  const int p_kind = std::isinf(p) ? 1 : (p == 1.0 ? 0 : 2);
  // TG_C choices must match REGISTER_CDIST_BACKWARD_FOR_TYPE in Distance.metal.
  constexpr uint32_t kSmallTG = c10::metal::simdgroup_size;
  constexpr uint32_t kLargeTG = 4 * c10::metal::simdgroup_size;
  const uint32_t tg_c = (c >= 2 * kSmallTG) ? kLargeTG : kSmallTG;
  TORCH_CHECK(std::in_range<int32_t>(c) && std::in_range<uint32_t>(r1) && std::in_range<uint32_t>(batch_product),
              "cdist_backward: MPS does not support x1 of size ",
              x1.sizes());
  const auto D_padded = c10::metal::ceil_div(static_cast<uint32_t>(c), tg_c) * tg_c;

  auto stream = getCurrentMPSStream();
  @autoreleasepool {
    auto pso = lib.getPipelineStateForFunc(
        fmt::format("cdist_backward_{}_p{}_tg{}", scalarToMetalTypeString(x1), p_kind, tg_c));
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        auto compute_encoder = stream->commandEncoder();
        [compute_encoder setComputePipelineState:pso];
        mtl_setArgs(compute_encoder, x1, x2, grad, cdistc, result, params);
        const MTLSize grid = MTLSizeMake(D_padded, static_cast<NSUInteger>(r1), static_cast<NSUInteger>(batch_product));
        const MTLSize tg = MTLSizeMake(tg_c, 1, 1);
        [compute_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
      }
    });
  }
}

static void pdist_forward_kernel_mps(Tensor& result, const Tensor& self, const double p) {
  const int64_t n = self.size(0);
  const int64_t m = self.size(1);
  const int64_t total = result.numel();
  if (total == 0 || m == 0) {
    return;
  }

  TORCH_CHECK(std::in_range<int32_t>(n) && std::in_range<int32_t>(m),
              "pdist_forward: MPS does not support input of size ",
              self.sizes());

  constexpr uint32_t kTile = 16u;
  const uint32_t num_tiles = c10::metal::ceil_div(static_cast<uint32_t>(n), kTile);
  const PdistFwdParams params{
      .N = static_cast<uint32_t>(n),
      .M = static_cast<uint32_t>(m),
      .num_tiles = num_tiles,
      .p = static_cast<float>(p),
  };

  // Values must match `P_KIND` in pdist_forward kernels in kernels/Distance.metal.
  const int p_kind = (p == 0.0) ? 0 : (p == 1.0 ? 1 : (p == 2.0 ? 2 : (std::isinf(p) ? 3 : 4)));
  const bool use_tg = (n <= static_cast<int64_t>(kTile)) && (m > 256);

  auto stream = getCurrentMPSStream();
  @autoreleasepool {
    auto pso = lib.getPipelineStateForFunc(fmt::format(
        "{}_{}_p{}", use_tg ? "pdist_forward_tg" : "pdist_forward_tiled", scalarToMetalTypeString(self), p_kind));
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        auto compute_encoder = stream->commandEncoder();
        [compute_encoder setComputePipelineState:pso];
        mtl_setArgs(compute_encoder, self, result, params);
        if (use_tg) {
          const uint32_t max_tg = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
          const uint32_t tg_size = std::min<uint32_t>(256u, max_tg);
          [compute_encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(total), 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        } else {
          const uint32_t t_odd = num_tiles | 1u;
          [compute_encoder dispatchThreadgroups:MTLSizeMake(t_odd, (t_odd + 1u) / 2u, 1)
                          threadsPerThreadgroup:MTLSizeMake(kTile, kTile, 1)];
        }
      }
    });
  }
}

static void pdist_backward_kernel_mps(Tensor& result,
                                      const Tensor& grad,
                                      const Tensor& self,
                                      const double p,
                                      const Tensor& pdist) {
  if (p == 0.0 || grad.numel() == 0 || self.numel() == 0) {
    result.fill_(0);
    return;
  }

  const int64_t n = self.size(0);
  const int64_t m = self.size(1);
  TORCH_CHECK(std::in_range<int32_t>(m) && std::in_range<uint32_t>(n),
              "pdist_backward: MPS does not support input of size ",
              self.sizes());

  // For p == inf with reduced precision, recompute pdist in fp32 so the
  // abs(dij) == dist argmax check matches the fp32 forward computation.
  Tensor dist_f32;
  if (std::isinf(p) && at::isReducedFloatingType(self.scalar_type())) {
    dist_f32 = at::empty({pdist.numel()}, self.options().dtype(at::kFloat));
    pdist_forward_kernel_mps(dist_f32, self.to(at::kFloat), p);
  } else {
    dist_f32 = pdist.to(at::kFloat).contiguous();
  }

  const PdistBwdParams params{
      .grad_stride = grad.stride(0),
      .N = static_cast<uint32_t>(n),
      .M = static_cast<uint32_t>(m),
      .p_minus_1 = static_cast<float>(p - 1.0),
  };

  // Values must match `P_KIND` in pdist_backward in kernels/Distance.metal.
  const int p_kind = std::isinf(p) ? 1 : (p == 1.0 ? 0 : (p == 2.0 ? 2 : 3));
  constexpr uint32_t kSmallTG = c10::metal::simdgroup_size;
  constexpr uint32_t kLargeTG = 4 * c10::metal::simdgroup_size;
  const uint32_t tg_c = (m >= 2 * kSmallTG) ? kLargeTG : kSmallTG;
  const auto D_padded = c10::metal::ceil_div(static_cast<uint32_t>(m), tg_c) * tg_c;

  auto stream = getCurrentMPSStream();
  @autoreleasepool {
    auto pso = lib.getPipelineStateForFunc(
        fmt::format("pdist_backward_{}_p{}_tg{}", scalarToMetalTypeString(self), p_kind, tg_c));
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        auto compute_encoder = stream->commandEncoder();
        [compute_encoder setComputePipelineState:pso];
        mtl_setArgs(compute_encoder, self, grad, dist_f32, result, params);
        const MTLSize grid = MTLSizeMake(D_padded, static_cast<NSUInteger>(n), 1);
        const MTLSize tg = MTLSizeMake(tg_c, 1, 1);
        [compute_encoder dispatchThreads:grid threadsPerThreadgroup:tg];
      }
    });
  }
}

REGISTER_DISPATCH(pdist_forward_stub, &pdist_forward_kernel_mps)
REGISTER_DISPATCH(pdist_backward_stub, &pdist_backward_kernel_mps)
REGISTER_DISPATCH(cdist_stub, &cdist_kernel_mps)
REGISTER_DISPATCH(cdist_backward_stub, &cdist_backward_kernel_mps)

} // namespace at::native
