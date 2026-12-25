#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/ceil_div.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/BatchLinearAlgebra.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <fmt/format.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/_linalg_eigh.h>
#endif

#include <algorithm>

namespace at::native {
namespace mps {
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Eigh_metallib.h>
#endif

static void eigh_kernel_mps(const Tensor& eigenvalues,
                            const Tensor& eigenvectors,
                            const Tensor& infos,
                            bool upper,
                            bool compute_eigenvectors) {
  using namespace mps;

  if (eigenvectors.numel() == 0) {
    return;
  }

  const auto dtype = eigenvectors.scalar_type();
  const int64_t n = eigenvectors.size(-1);
  const int64_t batch = c10::multiply_integers(eigenvectors.sizes().slice(0, eigenvectors.dim() - 2));
  const int64_t staging_bytes = ceil_div<int64_t>(n * n * eigenvectors.element_size(), 16) * 16;
  const int64_t tg_limit = static_cast<int64_t>([MPSDevice::getInstance()->device() maxThreadgroupMemoryLength]);
  TORCH_CHECK_NOT_IMPLEMENTED(
      dtype == kFloat || dtype == kComplexFloat, "linalg.eigh: MPS supports only float32 and complex64, got ", dtype);

  const auto options = eigenvectors.options();
  const auto type_str = scalarToMetalTypeString(eigenvectors);
  const int64_t q_tg_bytes = compute_eigenvectors ? staging_bytes : 16;
  // The workspaces go in threadgroup memory if they fit next to the kernel's
  // static threadgroup arrays. Otherwise Q goes in device memory, then A and
  // the remaining workspaces too
  auto staged_pso = lib.getPipelineStateForFunc(fmt::format("eigh_jacobi_staged_{}", type_str));
  const int64_t static_tg_bytes = static_cast<int64_t>(staged_pso.staticThreadgroupMemoryLength);
  const bool stage = n <= kEighMaxStagedN && staging_bytes + 16 + static_tg_bytes <= tg_limit;
  const bool stage_q = stage && staging_bytes + q_tg_bytes + static_tg_bytes <= tg_limit;

  // With A in device memory the kernel is bandwidth bound: each of the n - 1
  // rounds of a sweep streams A twice and Q once (24 n^2 bytes for float32
  // eigh), and it takes ~10 sweeps, so n = 1024 moves ~250 GB per matrix. One
  // threadgroup gets ~55 GB/s on M4 Pro (4.8 s vs 48 ms for LAPACK) and eight
  // saturate DRAM, so the kernel only wins with many small matrices
  if (!stage && (n > 128 || batch < 16)) {
    auto [L_cpu, V_cpu] = at::_linalg_eigh(eigenvectors.cpu(), upper ? "U" : "L", compute_eigenvectors);
    const_cast<Tensor&>(eigenvalues).copy_(L_cpu);
    if (compute_eigenvectors) {
      const_cast<Tensor&>(eigenvectors).copy_(V_cpu);
    }
    const_cast<Tensor&>(infos).zero_();
    return;
  }
  const char* mode = stage_q ? "staged" : (stage ? "hybrid" : "device");
  auto pso = stage_q ? staged_pso : lib.getPipelineStateForFunc(fmt::format("eigh_jacobi_{}_{}", mode, type_str));

  Tensor V = eigenvectors.reshape({batch, n, n});
  // Unused workspaces bind V rather than allocating a placeholder
  Tensor A_work = V, Q_work = V, S_work = V, F_work = V, U_work = V;
  if (!stage_q && compute_eigenvectors) {
    Q_work = at::empty({batch, n, n}, options);
  }
  if (!stage) {
    const int64_t n_pairs = (n + 1) / 2;
    A_work = at::empty({batch, n, n}, options);
    S_work = at::empty({batch, n_pairs}, options);
    F_work = at::empty({batch, n_pairs + n}, options.dtype(kFloat));
    U_work = at::empty({batch, 2 * n_pairs + n}, options.dtype(kInt));
  }

  const bool W_direct = eigenvalues.is_contiguous() && eigenvalues.scalar_type() == c10::toRealValueType(dtype);
  const bool info_direct = infos.is_contiguous() && infos.scalar_type() == kInt;
  Tensor W =
      W_direct ? eigenvalues.reshape({batch, n}) : at::empty({batch, n}, options.dtype(c10::toRealValueType(dtype)));
  Tensor info_b = info_direct ? infos.reshape({batch}) : at::empty({batch}, options.dtype(kInt));

  EighParams params{static_cast<uint32_t>(n),
                    /*max_sweeps=*/80u,
                    /*tol=*/1e-6f,
                    compute_eigenvectors,
                    upper};

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pso, "eigh_jacobi", {eigenvectors}, stream);
      [enc setComputePipelineState:pso];
      // V binds to both A (in) and Q (out): safe since all reads copy into the
      // workspace before any writeback.
      mtl_setArgs(enc, V, W, V, info_b, A_work, Q_work, S_work, F_work, U_work, params);
      [enc setThreadgroupMemoryLength:(stage ? staging_bytes : 16) atIndex:0];
      [enc setThreadgroupMemoryLength:(stage_q ? q_tg_bytes : 16) atIndex:1];
      const NSUInteger simd = 32;
      const NSUInteger kMaxSimdGroups = stage ? kEighMaxSimdGroupsStaged : kEighMaxSimdGroupsDevice;
      const NSUInteger maxThreads = pso.maxTotalThreadsPerThreadgroup;
      const NSUInteger nPairs = (n + 1) / 2;
      const NSUInteger wantSG = std::min<NSUInteger>(std::max<NSUInteger>(nPairs, 1), kMaxSimdGroups);
      NSUInteger tgs = std::min<NSUInteger>(maxThreads, wantSG * simd);
      [enc dispatchThreads:MTLSizeMake(tgs * batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
      getMPSProfiler().endProfileKernel(pso, stream);
    }
  });

  if (!W_direct) {
    const_cast<Tensor&>(eigenvalues).copy_(W.reshape(eigenvalues.sizes()));
  }
  if (!info_direct) {
    const_cast<Tensor&>(infos).copy_(info_b.reshape(infos.sizes()));
  }
}

} // namespace mps

REGISTER_DISPATCH(linalg_eigh_stub, mps::eigh_kernel_mps);

} // namespace at::native
