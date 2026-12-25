#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <c10/cuda/CUDAMacros.h>
#include <c10/util/CallOnce.h>
#include <c10/util/env.h>
#include <c10/util/typeid.h>
#include <c10/util/Exception.h>
#include <c10/util/SmallVector.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/Dispatch.h>
#include <ATen/ExpandUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/TensorUtils.h>
#include <ATen/cuda/CUDABlas.h>
#include <ATen/cuda/detail/CUDAHooks.h>
#include <ATen/native/LinearAlgebraUtils.h>
#include <ATen/native/ScaledBlasUtils.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <ATen/cuda/tunable/TunableGemm.h>
#include <ATen/native/Resize.h>
#include <c10/util/MaybeOwned.h>
#include <ATen/native/GroupedMMUtils.h>
#include <ATen/native/cuda/cuBlasCommonArgs.h>
#include <ATen/native/cuda/Gfx942Tf32Rounding.h>

#ifdef USE_MSLK
#include <mslk/gemm/gemm_torch.h>
#endif

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_addmm_activation_native.h>
#include <ATen/ops/_efficientzerotensor.h>
#include <ATen/ops/_int_mm_native.h>
#include <ATen/ops/abs.h>
#include <ATen/ops/addmm_native.h>
#include <ATen/ops/addmv_native.h>
#include <ATen/ops/baddbmm_native.h>
#include <ATen/ops/bmm_native.h>
#include <ATen/ops/copy_native.h>
#include <ATen/ops/dot_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/gelu.h>
#include <ATen/ops/max.h>
#include <ATen/ops/mm_native.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/scalar_tensor_native.h>
#include <ATen/ops/vdot_native.h>
#endif

namespace at::native {

using at::blas::ScalingType;
using at::blas::SwizzleType;

c10::MaybeOwned<Tensor> prepare_batch_matrix_for_cublas(const Tensor& tensor, bool& transpose_tensor, int64_t& ld_tensor, bool transpose_result, int64_t m, int64_t n) {
  IntArrayRef tensor_strides = tensor.strides();
  c10::MaybeOwned<Tensor> tensor_;
  int fast_dim = transpose_result ? 2 : 1;
  int leading_dim = transpose_result ? 1 : 2;

  if (tensor_strides[fast_dim] == 1 &&
    (tensor_strides[leading_dim] >= std::max<int64_t>(1, m))) {
    transpose_tensor = false;
    tensor_ = resolve_conj_if_indicated(tensor, true);
    ld_tensor = tensor_->strides()[leading_dim];
  } else if ((tensor_strides[leading_dim] == 1) &&
    (tensor_strides[fast_dim] >= std::max<int64_t>(1, n))) {
    transpose_tensor = true;
    tensor_ = resolve_conj_if_indicated(tensor, false);
    ld_tensor = tensor_->strides()[fast_dim];
  } else {
    transpose_tensor = !transpose_result;
    // gemm call requires leading dimension and stride parameters to be non-zero
    bool is_stride_non_zero = tensor.strides()[1] != 0 && tensor.strides()[2] != 0;
    if (tensor.is_contiguous() && is_stride_non_zero) {
      tensor_ = resolve_conj_if_indicated(tensor, transpose_result);
    } else {
      tensor_ = c10::MaybeOwned<Tensor>::owned(tensor.clone(at::MemoryFormat::Contiguous));
    }
    ld_tensor = tensor_->strides()[1];
  }

  return tensor_;
}

namespace {

enum class Activation {
  None,
  RELU,
  GELU,
};

#ifdef USE_ROCM
bool is_gfx942_device(const DeviceIndex device_index) {
  TORCH_INTERNAL_ASSERT(
      device_index >= 0 && device_index < C10_COMPILE_TIME_MAX_GPUS);

  static std::array<c10::once_flag, C10_COMPILE_TIME_MAX_GPUS> once_flags;
  static std::array<bool, C10_COMPILE_TIME_MAX_GPUS> results{};
  c10::call_once(once_flags[device_index], [device_index] {
    static const std::vector<std::string> gfx942_archs{"gfx942"};
    results[device_index] =
        at::detail::getCUDAHooks().isGPUArch(gfx942_archs, device_index);
  });
  return results[device_index];
}

bool should_round_gfx942_tf32_inputs_to_nearest(
    const Tensor& input,
    const Scalar& alpha) {
  static const bool enable_gfx942_rn =
      c10::utils::check_env("TORCH_GFX942_ENABLE_RN") == true;
  // gfx942 XF32 MFMA truncates its inputs. Values rounded to the XF32 grid
  // beforehand survive that conversion unchanged.
  return enable_gfx942_rn && input.scalar_type() == ScalarType::Float &&
      alpha.toComplexDouble() != 0.0 &&
      at::globalContext().float32Precision(
          at::Float32Backend::CUDA, at::Float32Op::MATMUL) ==
          at::Float32Precision::TF32 &&
      is_gfx942_device(input.get_device());
}
#endif

std::pair<Tensor, Tensor> round_gfx942_tf32_operands_to_nearest_if_needed(
    const Tensor& first,
    const Tensor& second,
    const Scalar& alpha) {
#ifdef USE_ROCM
  if (first.numel() != 0 && second.numel() != 0 &&
      should_round_gfx942_tf32_inputs_to_nearest(first, alpha)) {
    return {
        round_gfx942_tf32_rne_cuda(first),
        round_gfx942_tf32_rne_cuda(second)};
  }
#else
  (void)alpha;
#endif
  return {first, second};
}

cuda::blas::GEMMAndBiasActivationEpilogue activation_to_gemm_and_blas_arg(Activation a) {
  switch (a) {
    case Activation::None:
      return cuda::blas::GEMMAndBiasActivationEpilogue::None;
    case Activation::RELU:
      return cuda::blas::GEMMAndBiasActivationEpilogue::RELU;
    case Activation::GELU:
      return cuda::blas::GEMMAndBiasActivationEpilogue::GELU;
    default:
      TORCH_CHECK(false, "Unknown activation epologue type");
  }
}

/*
 * Checks whether DISABLE_ADDMM_CUDA_LT is set.
 * Additionally, for ROCM we test whether the architecture supports the Lt.
 */
static bool isGloballyDisabledAddmmCudaLt(const at::Device& device) {
  /* On ROCM, we have the following order of precedence:
  - When hipBLASLt is NOT supported on the architecture, return true.
  - If and only if the environment is set, then return the value that it set to.
  - If the environment variable is NOT set, treturn a value based on the preferred BLAS backend.
  */
  static const auto is_addmm_cuda_lt_disabled = c10::utils::get_env("DISABLE_ADDMM_CUDA_LT");
  #ifdef USE_ROCM
  const auto& archs = at::detail::getCUDAHooks().getHipblasltSupportedArchs();
  const auto is_hipblas_lt_arch_supported = at::detail::getCUDAHooks().isGPUArch(archs, device.index());
  if (!is_hipblas_lt_arch_supported) {
    return true;
  }

  // If environment variable is explicitly set, respect it
  if (is_addmm_cuda_lt_disabled.has_value()) {
    return is_addmm_cuda_lt_disabled == "1";
  }

  // The available BLAS backends on ROCm are: rocBLAS, hipBLASLt, and CK.
  const auto preferred_backend = at::globalContext().blasPreferredBackend();
  if (preferred_backend == at::BlasBackend::Cublaslt) {
    return false;
  } else {
    return true;
  }

  #else
  if (is_addmm_cuda_lt_disabled == "1") {
    return true;
  }

  return false;
  #endif
}
/*
 * Check whether for the given input we want to enable the Lt interface
 */
static bool isInputCompliesAddmmCudaLt(
    Tensor& result,
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha,
    Activation activation
) {
  #ifdef USE_ROCM
  // Implies 2D bias which we currently not send through Lt.
  // TODO: this check is done pre col-major input preparation,
  // so, this condition can be ralexed in cases when a col-major
  // copy of result is needed.
  if (self.is_same(result) || self.dim() == 2) {
    return false;
  }
  #endif

  #if defined(USE_ROCM) && ROCM_VERSION == 60400
  // hipblaslt TT fp32 regression on ROCm 6.4, cannot use
  const auto args = cublasCommonArgs(mat1, mat2, result);
  if (args.transa == 't' && args.transb == 't') {
    return false;
  }
  #endif

  const auto mat1_sizes = mat1.sizes();
  const auto mat2_sizes = mat2.sizes();
  const auto scalar_type = mat1.scalar_type();
  return (beta.toComplexDouble() == 1.0
    // NOTE: row-major result is important when bias is 1D.
    // This is because Lt broadcasts 1D bias over the columns
    // while the aten::addmm API broadcasts it over the rows,
    // and this is in conjunction with the data preparation
    // procedure that does not transpose arguments with
    // col-major result. For col-major result we need
    // to explicitly transpose the problem so that bias is
    // correctly applied.
    // TODO: enable col-major result if needed.
    // TODO: no need to check result's layout when
    // !result.is_same(self) and self.dim() == 2, because
    // self needs to be copied into result and the bias ptr
    // will be ignored.
    && result.dim() == 2 && result.is_contiguous()
    && (
      ( // Conditions for bias to be fusable -- implies direct Lt path without copies.
        self.is_contiguous() &&
        // NOTE: fine to have 1-len dims to the left from the right-most one
        (self.dim() == 1 || self.squeeze().dim() == 1) &&
        self.sizes().back() == mat2_sizes[1]
      )
      || ( // 2D bias restrictions. self.is_contiguous() is implicit when result.is_same(self),
        // and we need to copy self into result otherwise, so the self's layout becomes irrelevant.
        // See also TODO from above.
        activation != Activation::None && // Lt is faster when activation is fused
        (self.dim() == 2 && at::is_expandable_to(self.sizes(), {mat1_sizes[0], mat2_sizes[1]}))
      )
    )
    && ( // some dtype restrictions
      #ifndef USE_ROCM
      scalar_type == at::ScalarType::Double ||
      #endif
      scalar_type == at::ScalarType::Float ||
      scalar_type == at::ScalarType::Half ||
      scalar_type == at::ScalarType::BFloat16
    )
    && ( // some shape/stride restrictions
      // Strangely, if mat2 has only 1 row or column, we get
      // CUBLAS_STATUS_INVALID_VALUE error from cublasLtMatmulAlgoGetHeuristic.
      mat2_sizes[0] > 1 && mat2_sizes[1] > 1
    )
  );
}

#ifndef USE_ROCM
// A 2D tensor can be handed to cuBLASLt as long as it is row-major, possibly
// with padding between rows, which the leading dimension expresses.
static bool isRowMajorWithValidLeadingDim(const Tensor& t) {
  return t.dim() == 2 && t.stride(1) == 1 && t.stride(0) >= t.sizes()[1];
}

// 3D counterpart of isRowMajorWithValidLeadingDim for batched cuBLASLt.
static bool isRowMajor3DWithValidLeadingDim(const Tensor& t) {
  return t.dim() == 3 && t.stride(2) == 1 && t.stride(1) >= t.sizes()[2];
}
#endif

static bool canUseBaddbmmCudaLtWithDistinctCAndD(
    const Tensor& result,
    const Tensor& self,
    const Tensor& batch1,
    const Tensor& batch2) {
#ifdef USE_ROCM
  // Mirrors canUseAddmmCudaLtWithDistinctCAndD: no ROCm coverage on this path.
  return false;
#else
  // Uses cuBLASLt directly (mirroring addmm's distinct-C/D path), even when
  // preferred_blas_library() is the default Cublas, because cuBLAS
  // cublasGemmStridedBatchedEx only supports in-place C == D. Set
  // DISABLE_ADDMM_CUDA_LT=1 to disable this path and force copy-then-bgemm.
  if (isGloballyDisabledAddmmCudaLt(self.device())) {
    return false;
  }
  if (at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()) {
    return false;
  }

  if (result.is_same(self) || self.dim() != 3 || result.dim() != 3) {
    return false;
  }
  if (self.sizes() != result.sizes()) {
    return false;
  }
  if (!isRowMajor3DWithValidLeadingDim(self) ||
      !isRowMajor3DWithValidLeadingDim(result)) {
    return false;
  }

  // Write target D must have batch-disjoint planes when batch_count > 1, and C
  // must not use undocumented batch stride 0 (e.g. from (1, M, N).expand(B, M, N)).
  if (result.sizes()[0] > 1 &&
      (result.stride(0) < result.sizes()[1] * result.stride(1) ||
       self.stride(0) == 0)) {
    return false;
  }
  if (self.is_conj() || result.is_conj() || self.is_neg() || result.is_neg()) {
    return false;
  }
  // Conservative: decline any shared storage between write target D and C/A/B.
  // Note self aliasing batch1 or batch2 is safe because A, B, and C are read-only.
  if (result.is_alias_of(self) || result.is_alias_of(batch1) ||
      result.is_alias_of(batch2)) {
    return false;
  }

  if (self.scalar_type() != batch1.scalar_type() ||
      batch2.scalar_type() != batch1.scalar_type() ||
      result.scalar_type() != batch1.scalar_type()) {
    return false;
  }
  const auto scalar_type = batch1.scalar_type();
  // Reduced precision only, matching addmm's distinct-C/D policy (see comment in
  // canUseAddmmCudaLtWithDistinctCAndD).
  if (scalar_type != at::ScalarType::Half &&
      scalar_type != at::ScalarType::BFloat16) {
    return false;
  }

  // Batch-invariant mode (allow_splitk=False) keeps C == D: there
  // bgemm_internal_cublaslt gives M == 1 the algorithm of M > 1
  // (lie_to_cublaslt), which distinct C/D skips.
  const auto reduction = scalar_type == at::ScalarType::Half
      ? at::globalContext().allowFP16ReductionCuBLAS()
      : at::globalContext().allowBF16ReductionCuBLAS();
  if (reduction ==
      at::CuBLASReductionOption::DisallowReducedPrecisionDisallowSplitK) {
    return false;
  }

  // Match addmm's m > 1, k > 1, n > 1 backstop (see
  // canUseAddmmCudaLtWithDistinctCAndD).
  return batch1.sizes()[1] > 1 && batch1.sizes()[2] > 1 &&
      batch2.sizes()[2] > 1;
#endif
}

static bool canUseAddmmCudaLtWithDistinctCAndD(
    Tensor& result,
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    bool disable_addmm_cuda_lt) {
#ifdef USE_ROCM
  // isInputCompliesAddmmCudaLt() deliberately keeps 2D `self` away from
  // hipBLASLt, and this path has no ROCm coverage, so stay off it entirely.
  return false;
#else
  if (disable_addmm_cuda_lt) {
    return false;
  }
  // Taking this path would silently skip TunableOp for a shape that is tuned
  // today through the non-Lt gemm.
  if (at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()) {
    return false;
  }
  if (result.is_same(self) || self.dim() != 2 || result.dim() != 2) {
    return false;
  }
  if (self.sizes()[0] != result.sizes()[0] || self.sizes()[1] != result.sizes()[1]) {
    return false;
  }
  if (!isRowMajorWithValidLeadingDim(self) ||
      !isRowMajorWithValidLeadingDim(result)) {
    return false;
  }
  if (self.is_conj() || result.is_conj() || self.is_neg() || result.is_neg()) {
    return false;
  }
  // Conservative: any shared storage between C and D falls back. Note that
  // at::get_overlap_status() cannot be used here, as it reports TooHard for the
  // padded (non-dense) layouts this path accepts.
  if (self.is_alias_of(result)) {
    return false;
  }
  if (self.scalar_type() != mat1.scalar_type() || result.scalar_type() != mat1.scalar_type()) {
    return false;
  }
  const auto scalar_type = mat1.scalar_type();
  // Reduced precision only. Handing cuBLASLt distinct C and D changes which
  // algorithm its heuristic returns, so results shift by an ulp or two relative
  // to copy-then-GEMM. That is still a legal GEMM result, and measured against an
  // fp64 reference this form is no less accurate, but it is enough to break tests
  // that require deterministic output. bf16 is the common case for this path and
  // is where the avoided copy is worth that drift; fp32/fp64 have little to gain
  // here, so they keep copy-then-GEMM.
  if (scalar_type != at::ScalarType::Half &&
      scalar_type != at::ScalarType::BFloat16) {
    return false;
  }
  // Match the existing cuBLASLt shape guard (k > 1, n > 1), and additionally
  // exclude m == 1: on a degenerate row cuBLASLt may pick a kernel that leaves
  // D unwritten, which is only correct while C has already been copied into D
  // and the two pointers alias.
  return mat1.sizes()[0] > 1 && mat2.sizes()[0] > 1 && mat2.sizes()[1] > 1;
#endif
}

// Direct call into at::cuda::blas::gemm_and_bias -- the same code path
// taken when TunableOp is disabled. Extracted into a free function so both
// the "TunableOp disabled" branch and the "TunableOp enabled but tunable
// lookup missed" branch in launchGemmAndBiasCublasLt can call it without
// having to flip the global TunableOp enable flag (which would be a data
// race in multithreaded benchmark configs).
template <typename scalar_t, typename res_scalar_t = scalar_t>
bool launchGemmAndBiasNonTunable(
    cublasCommonArgs& args,
    const scalar_t* self_ptr,
    const Scalar& alpha,
    Activation activation) {
  return at::cuda::blas::gemm_and_bias<scalar_t, res_scalar_t>(
    args.transa == 't',
    args.transb == 't',
    args.m,
    args.n,
    args.k,
    alpha.to<at::opmath_type<scalar_t>>(),
    args.mata->const_data_ptr<scalar_t>(),
    args.lda,
    args.matb->const_data_ptr<scalar_t>(),
    args.ldb,
    self_ptr,
    args.result->data_ptr<res_scalar_t>(),
    args.result_ld,
    activation_to_gemm_and_blas_arg(activation));
}

// Returns true iff the TunableOp dispatch succeeded. On a total miss
// operator() resolves to ResultEntry::Default(), which is the same
// at::cuda::blas::gemm_and_bias call launchGemmAndBiasNonTunable makes, so a
// miss costs nothing extra. False means the selected kernel reported a non-OK
// status and the caller must retry via launchGemmAndBiasNonTunable.
template <typename scalar_t>
bool launchTunableGemmAndBias(cublasCommonArgs &args, const Scalar& alpha, const scalar_t* bias, cuda::blas::GEMMAndBiasActivationEpilogue activation) {
  bool transa_ = ((args.transa != 'n') && (args.transa != 'N'));
  bool transb_ = ((args.transb != 'n') && (args.transb != 'N'));
  at::cuda::tunable::GemmAndBiasParams<scalar_t> params;
  // Stamp the per-call dynamic-dims mask onto the params, remapping to BLAS
  // frame when the dispatch swapped (M, N) -> (n, m). See
  // GetCurrentDynamicDimsMask() in ATen/cuda/tunable/Tunable.h for the frame
  // and remap rationale.
  {
    auto raw_mask = at::cuda::tunable::GetCurrentDynamicDimsMask();
    if (args.swapped_mn) {
      params.dynamic_dims_mask = at::cuda::tunable::DynamicDimsMask(
          /*M=*/raw_mask.n(),
          /*N=*/raw_mask.m(),
          /*K=*/raw_mask.k(),
          /*BATCH=*/raw_mask.batch());
    } else {
      params.dynamic_dims_mask = raw_mask;
    }
  }
  params.transa = args.transa;
  params.transb = args.transb;
  params.m = args.m;
  params.n = args.n;
  params.k = args.k;
  params.alpha = alpha.to<at::opmath_type<scalar_t>>();
  params.a = args.mata->const_data_ptr<scalar_t>();
  params.lda = args.lda;
  params.b = args.matb->const_data_ptr<scalar_t>();
  params.ldb = args.ldb;
  params.c = args.result->data_ptr<scalar_t>();
  params.ldc = args.result_ld;
  params.bias = bias;
  params.activation = activation;

  if (transa_ && transb_) {
    static at::cuda::tunable::GemmAndBiasTunableOp<scalar_t, at::cuda::tunable::BlasOp::T, at::cuda::tunable::BlasOp::T> gemm{};
    return gemm(&params) == at::cuda::tunable::OK;
  }
  else if (transa_ && !transb_) {
    static at::cuda::tunable::GemmAndBiasTunableOp<scalar_t, at::cuda::tunable::BlasOp::T, at::cuda::tunable::BlasOp::N> gemm{};
    return gemm(&params) == at::cuda::tunable::OK;
  }
  else if (!transa_ && transb_) {
    static at::cuda::tunable::GemmAndBiasTunableOp<scalar_t, at::cuda::tunable::BlasOp::N, at::cuda::tunable::BlasOp::T> gemm{};
    return gemm(&params) == at::cuda::tunable::OK;
  }
  else if (!transa_ && !transb_) {
    static at::cuda::tunable::GemmAndBiasTunableOp<scalar_t, at::cuda::tunable::BlasOp::N, at::cuda::tunable::BlasOp::N> gemm{};
    return gemm(&params) == at::cuda::tunable::OK;
  }
  else {
    TORCH_CHECK(false, "unreachable");
  }
}

template <typename scalar_t, typename res_scalar_t = scalar_t>
bool launchGemmAndBiasCublasLt(
    // args contains result which is modified
    cublasCommonArgs& args,
    const std::optional<Tensor>& self,
    const Scalar& alpha,
    Activation activation = Activation::None
) {
  // We apply bias in the epilogue only when it is 1D,
  // or when it can be squeezed to 1D.
  // self_ptr == nullptr implies ignore bias epilogue
  // and use standard gemm-like API.
  const auto* self_ptr = self.has_value() ? self.value().const_data_ptr<scalar_t>() : static_cast<const scalar_t*>(nullptr);


  const auto tuning_ctx = at::cuda::tunable::getTuningContext();
  if (tuning_ctx->IsTunableOpEnabled()) {
    if (launchTunableGemmAndBias<scalar_t>(
            args, alpha, self_ptr, activation_to_gemm_and_blas_arg(activation))) {
      return true;
    }
    // launchTunableGemmAndBias returned false: TunableOp is enabled but
    // there is no tuned entry for this shape and tuning is disabled.
    // Re-dispatch through launchGemmAndBiasNonTunable -- the exact same
    // code path taken when TunableOp is disabled at the call site. We do
    // NOT toggle the global TunableOp enable flag for this fallback,
    // because that flag is non-atomic global state and would race with
    // concurrent dispatches on other CPU threads (mts_gpu_benchmark uses
    // num_threads > 1 in some configs).
    return launchGemmAndBiasNonTunable<scalar_t, res_scalar_t>(
        args, self_ptr, alpha, activation);
  }

  return launchGemmAndBiasNonTunable<scalar_t, res_scalar_t>(
      args, self_ptr, alpha, activation);
}

template <typename scalar_t, typename res_scalar_t = scalar_t>
bool launchGemmCublas(
    // args contains result which is modified
    cublasCommonArgs& args,
    const Scalar& alpha,
    const Scalar& beta
) {
  // Re-push the mask remapped to BLAS frame so gemm_tunable (CUDABlas.cpp)
  // stamps it, since at::cuda::blas::gemm's ABI does not carry swapped_mn.
  // The guard is only emplaced when a dynamic mask is active AND the dispatch
  // swapped. The mask read itself is gated on IsTunableOpEnabled() because
  // gemm_tunable -- the only consumer of the guard -- is gated on it too, so
  // with TunableOp off this costs one bool read and never touches the
  // thread-local mask stack. See GetCurrentDynamicDimsMask() in Tunable.h.
  const auto raw_dyn_mask =
      at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()
      ? at::cuda::tunable::GetCurrentDynamicDimsMask()
      : at::cuda::tunable::DynamicDimsMask{};
  std::optional<at::cuda::tunable::TunableDynamicDimsGuard> dyn_guard;
  if (raw_dyn_mask.any() && args.swapped_mn) {
    dyn_guard.emplace(at::cuda::tunable::DynamicDimsMask(
        /*M=*/raw_dyn_mask.n(),
        /*N=*/raw_dyn_mask.m(),
        /*K=*/raw_dyn_mask.k(),
        /*BATCH=*/raw_dyn_mask.batch()));
  }
  at::cuda::blas::gemm<scalar_t, res_scalar_t>(
    args.transa,
    args.transb,
    args.m,
    args.n,
    args.k,
    alpha.to<at::opmath_type<scalar_t>>(),
    args.mata->const_data_ptr<scalar_t>(),
    args.lda,
    args.matb->const_data_ptr<scalar_t>(),
    args.ldb,
    beta.to<at::opmath_type<scalar_t>>(),
    args.result->data_ptr<res_scalar_t>(),
    args.result_ld
  );
  return true; // success!
}

template <typename scalar_t>
bool launchGemmWithDistinctCAndDCublasLt(
    cublasCommonArgs& args,
    const Tensor& self,
    const Scalar& alpha,
    const Scalar& beta) {
  // `self` is row-major (guarded), so its leading dimension is stride(0), which
  // is the same convention cublasCommonArgs uses to derive result_ld for the
  // row-major result this path requires.
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(self.stride(1) == 1);
  return at::cuda::blas::gemm_and_bias<scalar_t>(
    args.transa == 't',
    args.transb == 't',
    args.m,
    args.n,
    args.k,
    alpha.to<at::opmath_type<scalar_t>>(),
    args.mata->const_data_ptr<scalar_t>(),
    args.lda,
    args.matb->const_data_ptr<scalar_t>(),
    args.ldb,
    /*bias=*/nullptr,
    args.result->data_ptr<scalar_t>(),
    args.result_ld,
    at::cuda::blas::GEMMAndBiasActivationEpilogue::None,
    self.const_data_ptr<scalar_t>(),
    self.stride(0),
    beta.to<at::opmath_type<scalar_t>>()
  );
}

Tensor& addmm_out_cuda_impl(Tensor& result, const Tensor& self, const Tensor& mat1, const Tensor& mat2, const Scalar& beta, const Scalar& alpha, Activation activation=Activation::None, bool disable_addmm_cuda_lt_override=false) {
  // Shape checks {
  // Make sure to keep addmm_cuda below in sync with this code; it
  // preflights a check to try to avoid actually needing to call
  // expand().
  TORCH_CHECK(mat1.dim() == 2 && mat2.dim() == 2, "tensors must be 2-D");
  TORCH_CHECK(
    mat1.dtype() == mat2.dtype(),
    "expected mat1 and mat2 to have the same dtype, but got: ", mat1.dtype(), " != ", mat2.dtype()
  )

  if (result.is_same(self)) {
    TORCH_CHECK(result.dim() == 2, "tensors must be 2-D");
    TORCH_CHECK(self.sizes()[0] == mat1.sizes()[0], "self dim 0 must match mat1 dim 0");
    TORCH_CHECK(self.sizes()[1] == mat2.sizes()[1], "self dim 1 must match mat2 dim 1");
  }
  // } Shape checks

  // NOLINTNEXTLINE(*c-array*)
  TensorArg targs[]{{result, "out", 0}, {self, "self", 1}, {mat1, "mat1", 2}, {mat2, "mat2", 3}};
  checkAllSameGPU(__func__, targs);

  // Handle whether to use the Lt interface {
  // Not cached: on ROCm the answer depends on the device and on the preferred BLAS backend, which can change.
  // If the lt path fails, we recurse back into this function with disable_addmm_cuda_lt_override set.
  bool disable_addmm_cuda_lt = isGloballyDisabledAddmmCudaLt(self.device()) || disable_addmm_cuda_lt_override;
  // Everything above is a property of the build/device rather than the inputs.
  // The distinct-C/D path applies its own input checks, so it keys off this.
  const bool disable_addmm_cuda_lt_for_device = disable_addmm_cuda_lt;
  // Condition on the input
  disable_addmm_cuda_lt = disable_addmm_cuda_lt || !isInputCompliesAddmmCudaLt(result, self, mat1, mat2, beta, alpha, activation);

  at::ScalarType scalar_type = mat1.scalar_type();
  auto [gemm_mat1, gemm_mat2] =
      round_gfx942_tf32_operands_to_nearest_if_needed(mat1, mat2, alpha);
  bool is_float_output_with_half_input = (scalar_type == at::ScalarType::Half || scalar_type == at::ScalarType::BFloat16) && result.scalar_type() == at::ScalarType::Float;

  #ifdef USE_ROCM
  disable_addmm_cuda_lt = disable_addmm_cuda_lt || is_float_output_with_half_input;
  #endif

  bool use_bias_ptr_lt = (self.dim() == 1) && !disable_addmm_cuda_lt;
  // for float output with half input cublasLT with bias produces wrong results
  use_bias_ptr_lt &= !is_float_output_with_half_input;

  // Handle result/self shapes
  if (!result.is_same(self)) {
    at::native::resize_output(result, {mat1.sizes()[0], mat2.sizes()[1]});

      // We do not copy bias only when we need the bias ptr
    if (beta.toComplexDouble() != 0.0 && !use_bias_ptr_lt) {
      // alpha == 0 must not take this path. When alpha is 0 and beta is 1 the
      // operation reduces to D = C, and cuBLASLt then skips the write entirely:
      // a valid shortcut while C had already been copied into D and the two
      // pointers aliased, but it silently drops the term once they are
      // distinct. cuBLASLt does write beta * C for every other beta, so only
      // beta == 1 is actually affected; excluding all of alpha == 0 costs
      // nothing (there is no matmul to overlap with the avoided copy) and does
      // not rely on which algorithm the heuristic happens to return.
      const bool distinct_c_and_d_candidate =
          result.numel() != 0 && activation == Activation::None &&
          alpha.toComplexDouble() != 0.0 &&
          canUseAddmmCudaLtWithDistinctCAndD(
              result, self, mat1, mat2, disable_addmm_cuda_lt_for_device);
      if (distinct_c_and_d_candidate) {
        cublasCommonArgs args(gemm_mat1, gemm_mat2, result);
        // Returning early below skips the `result.copy_(*args.result)`
        // writeback, which is only correct because the guard keeps `result`
        // row-major and non-conj, so prepare_matrix_for_cublas() borrows it
        // instead of handing back an owned copy.
        TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
            !args.result->is_conj() && args.result->is_same(result) &&
            args.result_ld == result.stride(0));
        bool distinct_c_and_d_lt_success = false;
        AT_DISPATCH_FLOATING_TYPES_AND2(
          at::ScalarType::Half,
          at::ScalarType::BFloat16,
          scalar_type,
          "addmm_cuda_lt_distinct_c_and_d",
          [&] {
            distinct_c_and_d_lt_success = launchGemmWithDistinctCAndDCublasLt<scalar_t>(
                args, self, alpha, beta);
          }
        );
        if (distinct_c_and_d_lt_success) {
          return result;
        }
      }
      // NOTE: self should broadcast over result
      at::native::copy_(result, *expand_size(self, result.sizes(), "addmm"));
    }
  }

  // Short circuit on empty result
  if (result.numel() == 0) {
    return result;
  }

  // Short circuit if the reduction dim is empty
  if (mat1.sizes()[1] == 0) {
    // By definition, when beta==0, values in self should be ignored. nans and infs
    // should not propagate
    if (beta.toComplexDouble() == 0.) {
      return result.zero_();
    }
    // TODO: We could squeeze some perf by calling at::cuda::mul_out here instead, to bypass the dispatcher.
    // That requires some fixing some internal build dependencies though.
    return at::mul_out(
        result,
        self.expand(result.sizes()),
        at::native::scalar_tensor(
          beta,
          self.scalar_type(),
          std::nullopt /* layout */,
          at::kCPU,
          std::nullopt /* pin_memory */
        )
    );
  }

  cublasCommonArgs args(gemm_mat1, gemm_mat2, result);
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(!args.result->is_conj());

  // The Lt path
  if (!disable_addmm_cuda_lt) {
    bool lt_success = false;
    if (is_float_output_with_half_input) {
      #ifdef USE_ROCM
      TORCH_CHECK(false, "float output with half input is not enabled for ROCm");
      #else
      if (at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()) {
       TORCH_CHECK(false, "Tunable GEMM is not supported for float output with reduced float input");
      }
      AT_DISPATCH_REDUCED_FLOATING_TYPES(
        scalar_type,
        "addmm_cuda_lt",
        [&] {
          lt_success = launchGemmAndBiasCublasLt<scalar_t, float>(args, use_bias_ptr_lt ? std::make_optional(self) : std::nullopt, alpha, activation);
        }
      );
      #endif
    } else {
      // !is_float_output_with_half_input
      AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        scalar_type,
        "addmm_cuda_lt",
        [&] {
          lt_success = launchGemmAndBiasCublasLt<scalar_t>(args, use_bias_ptr_lt ? std::make_optional(self) : std::nullopt, alpha, activation);
        }
      );
    } // end is_float_output_with_half_input

    if (!lt_success) {
    // lt path failed; recurse but disable lt path
      return addmm_out_cuda_impl(result, self, mat1, mat2, beta, alpha, activation, true);
    }
    // end Lt path
  } else {
    // No Lt, we use a GEMM instead
    if (is_float_output_with_half_input) {
      AT_DISPATCH_REDUCED_FLOATING_TYPES(
        scalar_type,
        "addmm_cuda",
        [&] {
          launchGemmCublas<scalar_t, float>(args, alpha, beta);
        }
      );
    } else {
      AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        scalar_type,
        "addmm_cuda",
        [&] {
          launchGemmCublas<scalar_t>(args, alpha, beta);
        }
      );
    }

    // Apply epilogue
    switch (activation) {
      case Activation::RELU:
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        at::relu_(const_cast<Tensor&>(*args.result));
        break;
      case Activation::GELU:
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        at::gelu_(const_cast<Tensor&>(*args.result), "tanh");
        break;
      default: break;
    }
  } // end GEMM path

// Preprocessor gate here needs to match the inverse of the check
// gating activation_to_gemm_and_blas_arg above; here we are manually
// performing a post-GELU because we weren't able to use the GELU
// epilogue above.
#if !defined(CUDA_VERSION) && !defined(USE_ROCM)
  if (!disable_addmm_cuda_lt && activation == Activation::GELU) {
    at::gelu_(const_cast<Tensor&>(*args.result), "tanh");
  }
#endif

  if (!result.is_same(*args.result)) {
    result.copy_(*args.result);
  }
  return result;
}

const Tensor& baddbmm_out_cuda_impl(
    const Tensor& result,
    const Tensor& self,
    const Tensor& batch1,
    const Tensor& batch2,
    const Scalar& beta,
    const Scalar& alpha) {
  auto copy_self_to_result = [&]() {
    // Same view of the same memory (e.g. out=x.view_as(x)): copy_ would return
    // early, so skip the clone too.
    if (result.is_alias_of(self) &&
        result.storage_offset() == self.storage_offset() &&
        result.sizes().equals(self.sizes()) &&
        result.strides().equals(self.strides()) &&
        result.scalar_type() == self.scalar_type() &&
        result.is_conj() == self.is_conj() &&
        result.is_neg() == self.is_neg()) {
      return;
    }
    // Clone a self that shares result's memory (e.g. result[0].t()): the copy
    // would overwrite it while reading it.
    const Tensor self_safe = result.is_alias_of(self) ? self.clone() : self;
    result.copy_(*expand_size(self_safe, result.sizes(), "baddbmm"));
  };

  // handle pathological cases that blas may not like
  if (result.numel() == 0) {
    return result;
  } else if (batch1.size(2) == 0) {
    if (beta.to<c10::complex<double>>() == 0.0) {
      return result.zero_();
    } else {
      if (!result.is_same(self)) {
        copy_self_to_result();
      }
      return result.mul_(beta);
    }
  }

  // Try passing distinct C (`self`) and D (`result`) to cuBLASLt to skip
  // copying `self` into `result` (alpha == 0 excluded; see bgemm_with_distinct_c_and_d).
  if (!result.is_same(self) && beta.toComplexDouble() != 0.0) {
    if (alpha.toComplexDouble() != 0.0 &&
        canUseBaddbmmCudaLtWithDistinctCAndD(result, self, batch1, batch2)) {
      // Row-major D (M x N) is computed in column-major BLAS as
      // D^T = batch2^T @ batch1^T (m=N, n=M, k=K).
      IntArrayRef result_sizes = result.sizes();
      const int64_t m = result_sizes[2];
      const int64_t n = result_sizes[1];
      const int64_t k = batch2.sizes()[1];
      int64_t lda = 0, ldb = 0;
      bool transpose_a = false, transpose_b = false;
      auto mat_a = prepare_batch_matrix_for_cublas(
          batch2, transpose_a, lda, /*transpose_result=*/true, m, k);
      auto mat_b = prepare_batch_matrix_for_cublas(
          batch1, transpose_b, ldb, /*transpose_result=*/true, k, n);
      const int64_t num_batches = result_sizes[0];
      const int64_t ld_c = self.stride(1);
      const int64_t stride_c = self.stride(0);
      const int64_t ld_d = result.stride(1);
      const int64_t stride_d = result.stride(0);

      bool distinct_c_and_d_lt_success = false;
      AT_DISPATCH_REDUCED_FLOATING_TYPES(
          batch1.scalar_type(), "baddbmm_cuda_lt_distinct_c_and_d", [&] {
            using opmath_t = at::opmath_type<scalar_t>;
            const auto transa =
                transpose_a ? (mat_a->is_conj() ? 'c' : 't') : 'n';
            const auto transb =
                transpose_b ? (mat_b->is_conj() ? 'c' : 't') : 'n';
            distinct_c_and_d_lt_success =
                at::cuda::blas::bgemm_with_distinct_c_and_d<scalar_t>(
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    alpha.to<opmath_t>(),
                    mat_a->const_data_ptr<scalar_t>(),
                    lda,
                    mat_a->strides()[0],
                    mat_b->const_data_ptr<scalar_t>(),
                    ldb,
                    mat_b->strides()[0],
                    beta.to<opmath_t>(),
                    self.const_data_ptr<scalar_t>(),
                    ld_c,
                    stride_c,
                    result.mutable_data_ptr<scalar_t>(),
                    ld_d,
                    stride_d,
                    num_batches);
          });
      if (distinct_c_and_d_lt_success) {
        return result;
      }
    }

    copy_self_to_result();
  }

  bool transpose_result = false;
  c10::MaybeOwned<Tensor> result_;
  IntArrayRef result_strides = result.strides();
  IntArrayRef result_sizes = result.sizes();

  if ((result_strides[1] == 1) &&
      ((result_sizes[2] == 1) || (result_strides[2] >= std::max<int64_t>(1, result_sizes[1])))) {
    result_ = resolve_conj_if_indicated(result, true);
  } else if ((result_strides[2] == 1) &&
    (result_sizes[1] == 1 || (result_strides[1] >= std::max<int64_t>(1, result_sizes[2])))) {
    transpose_result = true;
    result_ = resolve_conj_if_indicated(result, true);
  } else {
    result_ = c10::MaybeOwned<Tensor>::owned(result.transpose(1, 2).clone(at::MemoryFormat::Contiguous).transpose(1, 2));
  }

  int leading_dim = transpose_result ? 1 : 2;

  int64_t m = result_sizes[transpose_result ? 2 : 1];
  int64_t n = result_sizes[leading_dim];
  int64_t k = (transpose_result ? batch2 : batch1).sizes()[leading_dim];

  int64_t lda = 0, ldb = 0, ldc = 0;
  bool transpose_batch1 = false, transpose_batch2 = false;
  auto [gemm_batch1, gemm_batch2] =
      round_gfx942_tf32_operands_to_nearest_if_needed(
          batch1, batch2, alpha);
  auto batch1_ = prepare_batch_matrix_for_cublas(transpose_result ? gemm_batch2 : gemm_batch1, transpose_batch1, lda, transpose_result, m, k);
  auto batch2_ = prepare_batch_matrix_for_cublas(transpose_result ? gemm_batch1 : gemm_batch2, transpose_batch2, ldb, transpose_result, k, n);

  ldc = result_->strides()[leading_dim];
  int64_t num_batches = result_->sizes()[0];

  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(!result_->is_conj());
  bool is_float_output_with_half_input = (batch1.scalar_type() == at::ScalarType::Half || batch1.scalar_type() == at::ScalarType::BFloat16) && result.scalar_type() == at::ScalarType::Float;

  // Re-push the mask remapped to BLAS frame so (b)gemm_tunable stamps it; the
  // batched dispatch transposes the result (M<->N) and carries no swapped_mn
  // flag. The guard is only emplaced when a dynamic mask is active AND the
  // result is transposed. The mask read itself is gated on
  // IsTunableOpEnabled() because (b)gemm_tunable -- the only consumer of the
  // guard -- is gated on it too, so with TunableOp off this costs one bool
  // read and never touches the thread-local mask stack. See
  // GetCurrentDynamicDimsMask() in Tunable.h.
  const auto raw_dyn_mask =
      at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()
      ? at::cuda::tunable::GetCurrentDynamicDimsMask()
      : at::cuda::tunable::DynamicDimsMask{};
  std::optional<at::cuda::tunable::TunableDynamicDimsGuard> baddbmm_dyn_guard;
  if (raw_dyn_mask.any() && transpose_result) {
    baddbmm_dyn_guard.emplace(at::cuda::tunable::DynamicDimsMask(
        /*M=*/raw_dyn_mask.n(),
        /*N=*/raw_dyn_mask.m(),
        /*K=*/raw_dyn_mask.k(),
        /*BATCH=*/raw_dyn_mask.batch()));
  }

  if (is_float_output_with_half_input) {
    AT_DISPATCH_REDUCED_FLOATING_TYPES(batch1.scalar_type(), "baddbmm_cuda", [&] {
      using opmath_t = at::opmath_type<scalar_t>;
      opmath_t alpha_val = alpha.to<opmath_t>();
      opmath_t beta_val = beta.to<opmath_t>();
      const scalar_t* batch1_ptr = batch1_->const_data_ptr<scalar_t>();
      const scalar_t* batch2_ptr = batch2_->const_data_ptr<scalar_t>();
      const auto transa = transpose_batch1 ? batch1_->is_conj() ? 'c' : 't' : 'n';
      const auto transb = transpose_batch2 ? batch2_->is_conj() ? 'c' : 't' : 'n';

      float* result_ptr = result_->mutable_data_ptr<float>();

      // If batch is 1 call gemm rather than bgemm
      if (num_batches == 1) {
          at::cuda::blas::gemm<scalar_t, float>(
              transa, transb,
              m, n, k,
              alpha_val,
              batch1_ptr, lda,
              batch2_ptr, ldb,
              beta_val,
              result_ptr, ldc);
        } else {
          at::cuda::blas::bgemm<scalar_t, float>(
            transa, transb,
            m, n, k,
            alpha_val,
            batch1_ptr, lda, batch1_->strides()[0],
            batch2_ptr, ldb, batch2_->strides()[0],
            beta_val,
            result_ptr, ldc, result_->strides()[0],
            num_batches
          );
        }
    });
  } else {
    AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, batch1.scalar_type(), "baddbmm_cuda", [&] {
      using opmath_t = at::opmath_type<scalar_t>;
      opmath_t alpha_val = alpha.to<opmath_t>();
      opmath_t beta_val = beta.to<opmath_t>();
      const scalar_t* batch1_ptr = batch1_->const_data_ptr<scalar_t>();
      const scalar_t* batch2_ptr = batch2_->const_data_ptr<scalar_t>();
      const auto transa = transpose_batch1 ? batch1_->is_conj() ? 'c' : 't' : 'n';
      const auto transb = transpose_batch2 ? batch2_->is_conj() ? 'c' : 't' : 'n';
      scalar_t* result_ptr = result_->mutable_data_ptr<scalar_t>();
      // If batch is 1 call gemm rather than bgemm
      if (num_batches == 1) {
        at::cuda::blas::gemm<scalar_t>(
            transa, transb,
            m, n, k,
            alpha_val,
            batch1_ptr, lda,
            batch2_ptr, ldb,
            beta_val,
            result_ptr, ldc);
      } else {
        at::cuda::blas::bgemm<scalar_t>(
          transa, transb,
          m, n, k,
          alpha_val,
          batch1_ptr, lda, batch1_->strides()[0],
          batch2_ptr, ldb, batch2_->strides()[0],
          beta_val,
          result_ptr, ldc, result_->strides()[0],
          num_batches
        );
      }
    });
  }
  if (!result.is_same(*result_)) {
    result.copy_(*result_);
  }
  return result;
}

} // anonymous namespace

TORCH_IMPL_FUNC(addmm_out_cuda)(const Tensor& self, const Tensor& mat1, const Tensor& mat2, const Scalar& beta, const Scalar& alpha, const Tensor& result) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  addmm_out_cuda_impl(const_cast<Tensor&>(result), self, mat1, mat2, beta, alpha);
}

TORCH_IMPL_FUNC(addmm_activation_out_cuda)(const Tensor& self, const Tensor& mat1, const Tensor& mat2, const Scalar& beta, const Scalar& alpha, bool use_gelu, const Tensor& result) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  addmm_out_cuda_impl(const_cast<Tensor&>(result), self, mat1, mat2, beta, alpha, use_gelu ? Activation::GELU : Activation::RELU);
}

TORCH_IMPL_FUNC(mm_out_cuda)(const Tensor& self, const Tensor& mat2, const Tensor& result) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  addmm_out_cuda_impl(const_cast<Tensor&>(result), result, self, mat2, 0, 1);
}

TORCH_IMPL_FUNC(baddbmm_out_cuda)(const Tensor& self, const Tensor& batch1, const Tensor& batch2, const Scalar& beta, const Scalar& alpha, const Tensor& result) {
  {
    baddbmm_out_cuda_impl(result, self, batch1, batch2, beta, alpha);
  }
}

TORCH_IMPL_FUNC(bmm_out_cuda)(const Tensor& batch1, const Tensor& batch2, const Tensor &result) {
  Scalar beta(0.0);
  Scalar alpha(1.0);
  {
    baddbmm_out_cuda_impl(result, result, batch1, batch2, beta, alpha);
  }
}

namespace {

inline void dot_check(const Tensor& self, const Tensor& other) {
  TORCH_CHECK(
      self.dim() == 1 && other.dim() == 1,
      "1D tensors expected, but got ",
      self.dim(),
      "D and ",
      other.dim(),
      "D tensors");
  TORCH_CHECK(
      self.scalar_type() == other.scalar_type(),
      "dot : expected both vectors to have same dtype, but found ",
      self.scalar_type(),
      " and ",
      other.scalar_type());
  TORCH_CHECK(
      self.numel() == other.numel(),
      "inconsistent tensor size, expected tensor [",
      self.numel(),
      "] and src [",
      other.numel(),
      "] to have the same number of elements, but got ",
      self.numel(),
      " and ",
      other.numel(),
      " elements respectively");
  TORCH_CHECK(
      (self.numel() <= INT_MAX) && (self.stride(0) <= INT_MAX) &&
          (other.stride(0) <= INT_MAX),
      "dot only supports n, incx, incy with the bound [val] <= ",
      INT_MAX);
}

} // anonymous namespace

Tensor dot_cuda(const Tensor& self, const Tensor& other) {
  if (self.is_complex()) {
    if (self.is_conj()) {
      if (other.is_conj()) {
        return (dot_cuda(self.conj(), other.conj())).conj();
       } else {
         return vdot_cuda(self.conj(), other);
       }
    } else if (other.is_conj()) {
      return vdot_cuda(other.conj(), self);
    }
  }

  dot_check(self, other);

  const int n = static_cast<int>(self.numel());
  int incx = static_cast<int>(self.stride(0));
  int incy = static_cast<int>(other.stride(0));
  if (n == 1) {
    incx = 1;
    incy = 1;
  }

  if (self._is_zerotensor() || other._is_zerotensor()) {
    return at::_efficientzerotensor({}, self.options());
  }

  return AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(
      ScalarType::Half, ScalarType::BFloat16,
      self.scalar_type(), "dot",
      [&] {
        Tensor result = at::empty({}, self.options());

        auto handle = at::cuda::getCurrentCUDABlasHandleWithWorkspace();
        at::cuda::blas::PointerModeGuard pointerModeGuard(handle, CUBLAS_POINTER_MODE_DEVICE);
        at::cuda::blas::dot<scalar_t>(
            handle,
            n,
            self.const_data_ptr<scalar_t>(),
            incx,
            other.const_data_ptr<scalar_t>(),
            incy,
            result.mutable_data_ptr<scalar_t>());

        return result;
      });
}

Tensor vdot_cuda(const Tensor& self, const Tensor& other) {
  if (!self.is_complex()) {
    return dot_cuda(self, other);
  }

  if (self.is_conj()) {
    if (other.is_conj()) {
      return vdot_cuda(other.conj(), self.conj());
    } else {
      return dot_cuda(self.conj(), other);
    }
  } else if (other.is_conj()) {
    return (dot_cuda(self, other.conj())).conj();
  }

  dot_check(self, other);

  if (self._is_zerotensor() || other._is_zerotensor()) {
    return at::_efficientzerotensor({}, self.options());
  }

  const int n = static_cast<int>(self.numel());
  int incx = static_cast<int>(self.stride(0));
  int incy = static_cast<int>(other.stride(0));
  if (n == 1) {
    incx = 1;
    incy = 1;
  }

  return AT_DISPATCH_COMPLEX_TYPES(self.scalar_type(), "vdot", [&] {
    Tensor result = at::empty({}, self.options());

    auto handle = at::cuda::getCurrentCUDABlasHandleWithWorkspace();
    at::cuda::blas::PointerModeGuard pointerModeGuard(
        handle, CUBLAS_POINTER_MODE_DEVICE);
    at::cuda::blas::vdot<scalar_t>(
        handle,
        n,
        self.const_data_ptr<scalar_t>(),
        incx,
        other.const_data_ptr<scalar_t>(),
        incy,
        result.mutable_data_ptr<scalar_t>());

    return result;
  });
}

TORCH_IMPL_FUNC(addmv_out_cuda)(const Tensor &self, const Tensor &mat, const Tensor &vec, const Scalar& beta_, const Scalar& alpha_, const Tensor& result) {
  c10::MaybeOwned<Tensor> self_ = expand_size(self, {mat.size(0)});
  auto betaval = beta_.toComplexDouble();
  if (mat.numel() == 0) {
    // shortcut for an empty matrix
    // By definition, when beta==0, values in self should be ignored. nans and infs
    // should not propagate
    if (betaval == 0.0) {
      result.zero_();
    } else {
      at::mul_out(
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<Tensor&>(result),
          self,
          at::native::scalar_tensor(
              beta_, self.scalar_type(), std::nullopt /* layout */, at::kCPU, std::nullopt /* pin_memory */));
    }
  } else {
    if (!result.is_same(*self_) && betaval != 0.0) { //if beta is 0, result contents will be zeroed later
                                                            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      at::native::copy_(const_cast<Tensor&>(result), *self_);
    }
    if (result.numel() != 0) {
      auto r_stride = result.stride(0);
      auto vec_stride = vec.stride(0);

      // Check for contiguity of `vec` and update `vec_stride` accordingly
      const auto vec_contiguous = vec_stride == 0 ? vec.contiguous() : vec;
      // A vector can be contiguous and have a stride of zero if it has it is of length 1
      vec_stride = std::max<int64_t>(vec_contiguous.stride(0), 1LL);

      AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, mat.scalar_type(), "addmv_impl_cuda", [&] {
        auto beta = beta_.to<scalar_t>();
        auto alpha = alpha_.to<scalar_t>();
        if (mat.stride(0) == 1 && mat.stride(1) >= std::max<int64_t>(1, mat.size(0))) {
          at::cuda::blas::gemv<scalar_t>('n',
            mat.size(0), mat.size(1), alpha, mat.const_data_ptr<scalar_t>(), mat.stride(1), vec_contiguous.const_data_ptr<scalar_t>(),
            vec_stride, beta, result.mutable_data_ptr<scalar_t>(), r_stride);
        }
        else if (mat.stride(1) == 1 && mat.stride(0) >= std::max<int64_t>(1, mat.size(1))) {
          at::cuda::blas::gemv<scalar_t>('t',
            mat.size(1), mat.size(0), alpha, mat.const_data_ptr<scalar_t>(), mat.stride(0),
            vec_contiguous.const_data_ptr<scalar_t>(), vec_stride, beta, result.mutable_data_ptr<scalar_t>(), r_stride);
        }
        else {
          Tensor cmat = mat.contiguous();
          at::cuda::blas::gemv<scalar_t>('t',
              mat.size(1), mat.size(0), alpha, cmat.const_data_ptr<scalar_t>(), cmat.stride(0),
              vec_contiguous.const_data_ptr<scalar_t>(), vec_stride, beta, result.mutable_data_ptr<scalar_t>(), r_stride);
        }
      });
    }
  }
}

Tensor& _int_mm_out_cuda(const Tensor& self, const Tensor& mat2, Tensor& result) {
  // NOTE: cuBLAS is currently broken for some combination of transposed inputs.
  check_mm_shapes(self, mat2, "_int_mm");
#ifndef USE_ROCM
  TORCH_CHECK(self.size(0) > 16, "self.size(0) needs to be greater than 16, but got ", self.size(0));
#endif
  TORCH_CHECK(self.size(1) > 0 && self.size(1) % 8 == 0, "self.size(1) needs to be greater than 0 and a multiple of 8, but got ", self.size(1));
  TORCH_CHECK(mat2.size(1) > 0 && mat2.size(1) % 8 == 0, "mat2.size(1) needs to be greater than 0 and a multiple of 8, but got ", mat2.size(1));

  TORCH_CHECK(result.dtype() == at::kInt, "Expected result dtype to be of type kInt but got ", result.dtype());
  TORCH_CHECK(result.size(0) == self.size(0), "Expected result.size(0) to be ", self.size(0), " but got ", result.size(0));
  TORCH_CHECK(result.size(1) == mat2.size(1), "Expected result.size(1) to be ", mat2.size(1), " but got ", result.size(1));

  TORCH_CHECK(result.dim() == 2, "Expected result to be of dimension 2 but got ", result.dim());

  TORCH_CHECK(result.is_contiguous(), "Expected result to be contiguous.");

  if (result.numel() == 0) {
    return result;
  }

  cublasCommonArgs args(self, mat2, result);

  at::cuda::blas::int8_gemm(
      args.transa == 't',
      args.transb == 't',
      args.m,
      args.n,
      args.k,
      args.mata->data_ptr<int8_t>(),
      args.lda,
      args.matb->data_ptr<int8_t>(),
      args.ldb,
      args.result->data_ptr<int32_t>(),
      args.result_ld);

  if (!result.is_same(*args.result)) {
    result.copy_(*args.result);
  }
  return result;
}

Tensor _int_mm_cuda(const Tensor& self, const Tensor& mat2) {
  Tensor result = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(at::kInt));
  return _int_mm_out_cuda(self, mat2, result);
}

static void baddbmm_bmm_out_dtype_checks(const Tensor& batch1, const Tensor& batch2, const Scalar& beta, const Scalar& alpha, const at::ScalarType out_dtype, const std::optional<Tensor>& self_baddbmm = std::nullopt) {
  // ref ATen/native/LinearAlgebra.cpp common_checks_baddbmm_bmm
  TORCH_CHECK(batch1.dim() == 3, "batch1 must be a 3D tensor");
  TORCH_CHECK(batch2.dim() == 3, "batch2 must be a 3D tensor");

  const auto batch1_sizes = batch1.sizes();
  const auto batch2_sizes = batch2.sizes();

  int64_t bs = batch1_sizes[0];
  int64_t contraction_size = batch1_sizes[2];
  int64_t res_rows = batch1_sizes[1];
  int64_t res_cols = batch2_sizes[2];
  std::vector<int64_t> output_size {bs, res_rows, res_cols};

  TORCH_CHECK(batch2_sizes[0] == bs && batch2_sizes[1] == contraction_size,
              "Expected size for first two dimensions of batch2 tensor to be: [",
              bs, ", ", contraction_size, "] but got: [", batch2_sizes[0], ", ", batch2_sizes[1], "].");

  TORCH_CHECK(batch1.scalar_type() == batch2.scalar_type(), "batch1 and batch2 must have the same dtype");

  TORCH_CHECK(out_dtype == batch1.scalar_type() ||
    (out_dtype == at::ScalarType::Float && (batch1.scalar_type() == at::ScalarType::Half || batch1.scalar_type() == at::ScalarType::BFloat16)),
    "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs");

  if (self_baddbmm.has_value()) {
    const auto& self = self_baddbmm.value();
    TORCH_CHECK(self.dim() == 3, "self must be a 3D tensor");
    TORCH_CHECK(self.sizes() == output_size, "self must have the same shape as the output");
  }
}

Tensor _bmm_dtype_cuda(const Tensor& batch1, const Tensor& batch2, const at::ScalarType out_dtype) {
  Tensor out = at::empty({batch1.size(0), batch1.size(1), batch2.size(2)}, batch1.options().dtype(out_dtype));
  return _bmm_out_dtype_cuda(batch1, batch2, out_dtype, out);
}

Tensor& _bmm_out_dtype_cuda(const Tensor& batch1, const Tensor& batch2, const at::ScalarType out_dtype, Tensor &out) {
  baddbmm_bmm_out_dtype_checks(batch1, batch2, 0.0, 1.0, out_dtype);
  TORCH_CHECK(out_dtype == out.scalar_type(), "out_dtype must be the same as the dtype of the provided out tensor");
  at::native::resize_output(out, {batch1.size(0), batch1.size(1), batch2.size(2)});
  Scalar beta(0.0);
  Scalar alpha(1.0);
  {
    baddbmm_out_cuda_impl(out, out, batch1, batch2, beta, alpha);
  }

  return out;
}

Tensor _baddbmm_dtype_cuda(const Tensor& self, const Tensor& batch1, const Tensor& batch2, const at::ScalarType out_dtype, const Scalar& beta, const Scalar& alpha) {
  Tensor out = at::empty({batch1.size(0), batch1.size(1), batch2.size(2)}, batch1.options().dtype(out_dtype));
  return _baddbmm_out_dtype_cuda(self, batch1, batch2, out_dtype, beta, alpha, out);
}

Tensor& _baddbmm_out_dtype_cuda(const Tensor& self, const Tensor& batch1, const Tensor& batch2, const at::ScalarType out_dtype, const Scalar& beta, const Scalar& alpha, Tensor &out) {
  baddbmm_bmm_out_dtype_checks(batch1, batch2, beta, alpha, out_dtype, out);
  TORCH_CHECK(out_dtype == out.scalar_type(), "out_dtype must be the same as the dtype of the provided out tensor");
  TORCH_CHECK(
      self.scalar_type() == out_dtype || self.scalar_type() == batch1.dtype(),
      "self dtype must match either out_dtype or batch1 dtype");

  // Check self's shape for every beta: baddbmm_out_cuda_impl reads self only
  // when beta != 0.
  TORCH_CHECK(
      at::is_expandable_to(self.sizes(), out.sizes()),
      "baddbmm: self of shape ", self.sizes(), " is not expandable to ", out.sizes());
  // Pass `self` directly, as _addmm_dtype_out_cuda does: same-dtype fp16/bf16
  // calls can use the distinct-C/D cuBLASLt path, and mixed-dtype calls copy
  // self into out inside baddbmm_out_cuda_impl.
  baddbmm_out_cuda_impl(out, self, batch1, batch2, beta, alpha);

  return out;
}

Tensor _mm_dtype_cuda(const Tensor& self, const Tensor& mat2, const at::ScalarType out_dtype) {
  Tensor result = at::empty({self.size(0), mat2.size(1)}, self.options().dtype(out_dtype));
  return _mm_dtype_out_cuda(self, mat2, out_dtype, result);
}

Tensor& _mm_dtype_out_cuda(const Tensor& self, const Tensor& mat2, const at::ScalarType out_dtype, Tensor &out) {
  check_mm_shapes(self, mat2, "_mm_dtype");

  TORCH_CHECK(out_dtype == out.scalar_type(), "out_dtype must be the same as the dtype of the provided out tensor");
  TORCH_CHECK(self.scalar_type() == mat2.scalar_type(), "input dtypes must be the same");
  TORCH_CHECK(out_dtype == self.scalar_type() ||
    (out_dtype == at::ScalarType::Float && (self.scalar_type() == at::ScalarType::Half || self.scalar_type() == at::ScalarType::BFloat16)),
    "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs");
  TORCH_CHECK(out_dtype == out.scalar_type(), "out_dtype must be the same as the dtype of the provided out tensor");
  at::native::resize_output(out, {self.size(0), mat2.size(1)});

  addmm_out_cuda_impl(out, out, self, mat2, 0, 1);

  return out;
}

Tensor _addmm_dtype_cuda(const Tensor& self, const Tensor& mat1, const Tensor& mat2, const at::ScalarType out_dtype, const Scalar& beta, const Scalar& alpha) {
  check_mm_shapes(mat1, mat2, "_addmm_dtype");
  Tensor result = at::empty({mat1.size(0), mat2.size(1)}, self.options().dtype(out_dtype));
  return _addmm_dtype_out_cuda(self, mat1, mat2, out_dtype, beta, alpha, result);
}

Tensor& _addmm_dtype_out_cuda(const Tensor& self, const Tensor& mat1, const Tensor& mat2, const at::ScalarType out_dtype, const Scalar& beta, const Scalar& alpha, Tensor &out) {
  check_mm_shapes(mat1, mat2, "_addmm_dtype");
  TORCH_CHECK(mat1.scalar_type() == mat2.scalar_type(), "mat1 and mat2 must have the same dtype, but got ", mat1.scalar_type(), " and ", mat2.scalar_type());
  TORCH_CHECK(out_dtype == mat1.scalar_type() ||
  (out_dtype == at::ScalarType::Float && (mat1.scalar_type() == at::ScalarType::Half || mat1.scalar_type() == at::ScalarType::BFloat16)),
  "out_dtype must be the same as input dtype or fp32 for fp16/bf16 inputs");

  TORCH_CHECK(out_dtype == out.scalar_type(), "out_dtype must be the same as the dtype of the provided out tensor");
  TORCH_CHECK(out_dtype == self.scalar_type() || self.scalar_type() == mat1.scalar_type(),
    "self dtype must match either out_dtype or mat1 dtype");

  addmm_out_cuda_impl(out, self, mat1, mat2, beta, alpha);

  return out;
}


} // namespace at::native
