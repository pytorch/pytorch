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

// Blocked Jacobi, see eigh_block_* in Eigh.metal. V is both input and output
static void eigh_blocked_mps(const Tensor& V, const Tensor& W, const Tensor& info, bool upper, bool compute_v) {
  const int64_t batch = V.size(0), n = V.size(-1);
  constexpr int64_t m = 2 * kEighBlock;
  int64_t nb = ceil_div<int64_t>(n, kEighBlock);
  nb += nb & 1;
  const int64_t ld = nb * kEighBlock, n_pairs = nb / 2;
  const auto options = V.options();
  Tensor Aw = at::empty({batch, ld, ld}, options);
  Tensor Qw = compute_v ? at::empty({batch, ld, ld}, options) : Aw;
  Tensor Vb = at::empty({batch, n_pairs, m, m}, options);
  Tensor rot = at::empty({batch, n_pairs}, options.dtype(kInt));
  Tensor state = at::zeros({batch, 2}, options.dtype(kInt));
  Tensor rotated = state.select(1, 1);
  Tensor wv = at::empty({batch, n}, options.dtype(kFloat));
  Tensor ord = at::empty({batch, n}, options.dtype(kInt));
  EighBlockParams params{static_cast<uint32_t>(n),
                         static_cast<uint32_t>(ld),
                         static_cast<uint32_t>(nb),
                         0,
                         /*tol=*/1e-6f,
                         compute_v,
                         upper};
  const auto type_str = scalarToMetalTypeString(V);
  auto init_pso = lib.getPipelineStateForFunc("eigh_block_init_" + type_str);
  auto solve_pso = lib.getPipelineStateForFunc("eigh_block_solve_" + type_str);
  auto update_a_pso = lib.getPipelineStateForFunc("eigh_block_update_a_" + type_str);
  auto update_q_pso = lib.getPipelineStateForFunc("eigh_block_update_q_" + type_str);
  auto finalize_pso = lib.getPipelineStateForFunc("eigh_block_finalize_" + type_str);
  constexpr NSUInteger kSolveThreads = kEighBlock * 32;
  TORCH_INTERNAL_ASSERT(solve_pso.maxTotalThreadsPerThreadgroup >= kSolveThreads);

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:init_pso];
      mtl_setArgs(enc, V, Aw, Qw, state, params);
      [enc dispatchThreads:MTLSizeMake(ld * ld, batch, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  constexpr int kMaxSweeps = 40;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    if (sweep > 0) {
      rotated.zero_();
    }
    dispatch_sync_with_rethrow(stream->queue(), ^() {
      @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
        for (uint32_t round = 0; round < nb - 1; ++round) {
          EighBlockParams p = params;
          p.round = round;
          [enc setComputePipelineState:solve_pso];
          mtl_setArgs(enc, Aw, Vb, rot, state, p);
          [enc dispatchThreadgroups:MTLSizeMake(n_pairs, batch, 1)
              threadsPerThreadgroup:MTLSizeMake(kSolveThreads, 1, 1)];
          [enc setComputePipelineState:update_a_pso];
          mtl_setArgs(enc, Aw, Vb, rot, p);
          [enc dispatchThreadgroups:MTLSizeMake(n_pairs, n_pairs, batch) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (compute_v) {
            [enc setComputePipelineState:update_q_pso];
            mtl_setArgs(enc, Qw, Vb, rot, p);
            [enc dispatchThreadgroups:MTLSizeMake(ld / m, n_pairs, batch) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }
    });
    if (!rotated.any().item<bool>()) {
      break;
    }
  }
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:finalize_pso];
      mtl_setArgs(enc, V, W, info, Aw, Qw, wv, ord, state, params);
      const NSUInteger threads = std::min<NSUInteger>(1024, finalize_pso.maxTotalThreadsPerThreadgroup);
      [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
  });
}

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

  // With A in device memory eigh_jacobi is bandwidth bound: each of the n - 1
  // rounds of a sweep streams A twice and Q once (24 n^2 bytes for float32
  // eigh), and it takes ~10 sweeps, so n = 1024 moves ~250 GB per matrix on one
  // threadgroup (4.8 s vs 48 ms for LAPACK on M4 Pro). The blocked kernels need
  // ~n / 16 rounds per sweep and spread each over many threadgroups, but launch
  // 3 kernels per round. Measured on M4 Pro, eigh_jacobi wins for n <= 128 and
  // the blocked kernels for n <= 256, both only with enough matrices to fill
  // the GPU; LAPACK wins otherwise
  const bool use_device = !stage && n <= 128 && batch >= 16;
  const bool use_blocked = !stage && n > 128 && n <= 256 && batch >= 8;
  if (!stage && !use_device && !use_blocked) {
    auto [L_cpu, V_cpu] = at::_linalg_eigh(eigenvectors.cpu(), upper ? "U" : "L", compute_eigenvectors);
    const_cast<Tensor&>(eigenvalues).copy_(L_cpu);
    if (compute_eigenvectors) {
      const_cast<Tensor&>(eigenvectors).copy_(V_cpu);
    }
    const_cast<Tensor&>(infos).zero_();
    return;
  }
  const bool W_direct = eigenvalues.is_contiguous() && eigenvalues.scalar_type() == c10::toRealValueType(dtype);
  const bool info_direct = infos.is_contiguous() && infos.scalar_type() == kInt;
  Tensor W =
      W_direct ? eigenvalues.reshape({batch, n}) : at::empty({batch, n}, options.dtype(c10::toRealValueType(dtype)));
  Tensor info_b = info_direct ? infos.reshape({batch}) : at::empty({batch}, options.dtype(kInt));
  Tensor V = eigenvectors.reshape({batch, n, n});
  auto finish = [&]() {
    if (!W_direct) {
      const_cast<Tensor&>(eigenvalues).copy_(W.reshape(eigenvalues.sizes()));
    }
    if (!info_direct) {
      const_cast<Tensor&>(infos).copy_(info_b.reshape(infos.sizes()));
    }
  };
  if (use_blocked) {
    eigh_blocked_mps(V, W, info_b, upper, compute_eigenvectors);
    finish();
    return;
  }
  const char* mode = stage_q ? "staged" : (stage ? "hybrid" : "device");
  auto pso = stage_q ? staged_pso : lib.getPipelineStateForFunc(fmt::format("eigh_jacobi_{}_{}", mode, type_str));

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

  finish();
}

} // namespace mps

REGISTER_DISPATCH(linalg_eigh_stub, mps::eigh_kernel_mps);

} // namespace at::native
