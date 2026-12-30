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
#include <ATen/ops/empty.h>
#include <ATen/ops/gather.h>
#include <ATen/ops/real.h>
#include <ATen/ops/sort.h>
#include <ATen/ops/zeros.h>
#endif

#include <algorithm>
#include <limits>

namespace at::native {
namespace mps {
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Eigh_metallib.h>
#endif

// Blocked Jacobi, see eigh_block_* in Eigh.metal. V is both input and output.
// All sweeps are encoded up front, with indirect dispatches that become empty
// once the batch has converged, so the host never waits on the GPU
static void eigh_blocked_mps(const Tensor& V, const Tensor& W, const Tensor& info, bool upper, bool compute_v) {
  const int64_t batch = V.size(0), n = V.size(-1);
  constexpr int64_t m = 2 * kEighBlock;
  int64_t nb = ceil_div<int64_t>(n, kEighBlock);
  nb += nb & 1;
  const int64_t ld = nb * kEighBlock, n_pairs = nb / 2;
  // The kernels index a matrix with 32-bit integers
  TORCH_CHECK(
      ld * ld <= std::numeric_limits<uint32_t>::max(), "linalg.eigh: matrix of size ", n, " is too large for MPS");
  const auto options = V.options();
  Tensor Aw = at::empty({batch, ld, ld}, options);
  Tensor Qw = compute_v ? at::empty({batch, ld, ld}, options) : Aw;
  Tensor Vb = at::empty({batch, n_pairs, m, m}, options);
  Tensor rot = at::empty({batch, n_pairs}, options.dtype(kInt));
  Tensor state = at::zeros({batch, kEighBlockStateSize}, options.dtype(kInt));
  Tensor args = at::empty({6}, options.dtype(kInt));
  const uint32_t batch_u = static_cast<uint32_t>(batch);
  const EighBlockParams params{static_cast<uint32_t>(n),
                               static_cast<uint32_t>(ld),
                               static_cast<uint32_t>(nb),
                               0,
                               /*tol=*/1e-6f,
                               compute_v,
                               upper};
  const auto type_str = scalarToMetalTypeString(V);
  auto init_pso = lib.getPipelineStateForFunc("eigh_block_init_" + type_str);
  auto sweep_pso = lib.getPipelineStateForFunc("eigh_block_sweep");
  auto solve_pso = lib.getPipelineStateForFunc("eigh_block_solve_" + type_str);
  auto update_a_pso = lib.getPipelineStateForFunc("eigh_block_update_a_" + type_str);
  auto update_q_pso = lib.getPipelineStateForFunc("eigh_block_update_q_" + type_str);
  constexpr NSUInteger kSolveThreads = kEighBlock * c10::metal::simdgroup_size;
  TORCH_INTERNAL_ASSERT(solve_pso.maxTotalThreadsPerThreadgroup >= kSolveThreads);
  const MTLSize update_threads = MTLSizeMake(kEighUpdateThreads, 1, 1);
  const NSUInteger sweep_threads = std::min<NSUInteger>(1024, sweep_pso.maxTotalThreadsPerThreadgroup);
  id<MTLBuffer> args_buf = getMTLBufferStorage(args);
  const NSUInteger args_offset = args.storage_offset() * args.element_size();

  MPSStream* stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(solve_pso, "eigh_block", {V}, stream);
      [enc setComputePipelineState:init_pso];
      mtl_setArgs(enc, V, Aw, Qw, state, params);
      [enc dispatchThreads:MTLSizeMake(ld * ld, batch, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      for (uint32_t sweep = 0; sweep < kEighBlockMaxSweeps; ++sweep) {
        [enc setComputePipelineState:sweep_pso];
        mtl_setArgs(enc, state, args, params, batch_u);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sweep_threads, 1, 1)];
        for (uint32_t round = 0; round < nb - 1; ++round) {
          EighBlockParams p = params;
          p.round = round;
          [enc setComputePipelineState:solve_pso];
          mtl_setArgs(enc, Aw, Vb, rot, state, p);
          [enc dispatchThreadgroupsWithIndirectBuffer:args_buf
                                 indirectBufferOffset:args_offset
                                threadsPerThreadgroup:MTLSizeMake(kSolveThreads, 1, 1)];
          [enc setComputePipelineState:update_a_pso];
          mtl_setArgs(enc, Aw, Vb, rot, p);
          [enc dispatchThreadgroupsWithIndirectBuffer:args_buf
                                 indirectBufferOffset:args_offset + 3 * sizeof(uint32_t)
                                threadsPerThreadgroup:update_threads];
          if (compute_v) {
            [enc setComputePipelineState:update_q_pso];
            mtl_setArgs(enc, Qw, Vb, rot, p);
            [enc dispatchThreadgroupsWithIndirectBuffer:args_buf
                                   indirectBufferOffset:args_offset + 3 * sizeof(uint32_t)
                                  threadsPerThreadgroup:update_threads];
          }
        }
      }
      getMPSProfiler().endProfileKernel(solve_pso, stream);
    }
  });
  // Sort the eigenvalues; Qw[b, j, :n] is eigenvector j and V is column-major,
  // so V^T is contiguous
  Tensor diag = at::real(Aw.diagonal(0, -2, -1).narrow(-1, 0, n));
  Tensor idx = at::empty({batch, n}, options.dtype(kLong));
  Tensor W_out = W;
  at::sort_out(W_out, idx, diag, /*stable=*/std::optional<bool>(true), /*dim=*/-1);
  if (compute_v) {
    Tensor V_cols = V.mT();
    at::gather_out(V_cols, Qw.narrow(-1, 0, n), 1, idx.unsqueeze(-1).expand({batch, n, n}));
  }
  // Nothing rotates once an Inf makes max |a|^2 non-finite, so check it too
  const Tensor finite = diag.isfinite().all(-1).logical_and(state.select(1, 0).view(kFloat).isfinite());
  const Tensor converged = state.select(1, 2).ne(0).logical_or(state.select(1, 1).eq(0));
  info.copy_(converged.logical_and(finite).logical_not());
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
  TORCH_CHECK_NOT_IMPLEMENTED(
      dtype == kFloat || dtype == kComplexFloat, "linalg.eigh: MPS supports only float32 and complex64, got ", dtype);
  const int64_t n = eigenvectors.size(-1);
  const int64_t batch = c10::multiply_integers(eigenvectors.sizes().slice(0, eigenvectors.dim() - 2));
  const auto options = eigenvectors.options();
  const auto type_str = scalarToMetalTypeString(eigenvectors);

  const bool W_direct = eigenvalues.is_contiguous() && eigenvalues.scalar_type() == c10::toRealValueType(dtype);
  const bool info_direct = infos.is_contiguous() && infos.scalar_type() == kInt;
  Tensor W =
      W_direct ? eigenvalues.reshape({batch, n}) : at::empty({batch, n}, options.dtype(c10::toRealValueType(dtype)));
  Tensor info_b = info_direct ? infos.reshape({batch}) : at::empty({batch}, options.dtype(kInt));
  Tensor V = eigenvectors.reshape({batch, n, n});

  // eigh_jacobi keeps A and Q in threadgroup memory next to its static
  // threadgroup arrays. Larger matrices use the blocked kernels
  const int64_t staging_bytes = ceil_div<int64_t>(n * n * eigenvectors.element_size(), 16) * 16;
  const int64_t q_tg_bytes = compute_eigenvectors ? staging_bytes : 16;
  const int64_t tg_limit = static_cast<int64_t>([MPSDevice::getInstance()->device() maxThreadgroupMemoryLength]);
  auto pso = lib.getPipelineStateForFunc(fmt::format("eigh_jacobi_{}", type_str));
  const int64_t static_tg_bytes = static_cast<int64_t>(pso.staticThreadgroupMemoryLength);
  const bool stage = n <= kEighMaxStagedN && staging_bytes + q_tg_bytes + static_tg_bytes <= tg_limit;

  if (!stage) {
    eigh_blocked_mps(V, W, info_b, upper, compute_eigenvectors);
  } else {
    const EighParams params{static_cast<uint32_t>(n),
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
        mtl_setArgs(enc, V, W, V, info_b, params);
        [enc setThreadgroupMemoryLength:staging_bytes atIndex:0];
        [enc setThreadgroupMemoryLength:q_tg_bytes atIndex:1];
        const NSUInteger maxThreads = pso.maxTotalThreadsPerThreadgroup;
        const NSUInteger nPairs = ceil_div<int64_t>(n, 2);
        const NSUInteger wantSG = std::min<NSUInteger>(std::max<NSUInteger>(nPairs, 1), kEighMaxSimdGroups);
        NSUInteger tgs = std::min<NSUInteger>(maxThreads, wantSG * c10::metal::simdgroup_size);
        [enc dispatchThreads:MTLSizeMake(tgs * batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        getMPSProfiler().endProfileKernel(pso, stream);
      }
    });
  }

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
