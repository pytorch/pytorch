#include <algorithm>
#include <cstdint>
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
#include <ATen/native/LinearAlgebraUtils.h>
#include <ATen/native/ScaledBlasUtils.h>
#include <ATen/native/cuda/ScaledBlasDeviceUtils.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <ATen/cuda/tunable/TunableGemm.h>
#include <ATen/native/Resize.h>
#include <c10/util/MaybeOwned.h>
#include <c10/util/StringUtil.h>
#include <ATen/native/GroupedMMUtils.h>
#include <ATen/native/cuda/RowwiseScaledMM.h>
#include <ATen/native/cuda/cuBlasCommonArgs.h>
#include <ATen/ceil_div.h>

#ifdef USE_ROCM
#include <ATen/cuda/detail/ROCmArch.h>
#endif

#ifdef USE_MSLK
#include <mslk/gemm/gemm_torch.h>
#endif

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_addmm_activation_native.h>
#include <ATen/ops/_efficientzerotensor.h>
#include <ATen/ops/_scaled_addmm_native.h>
#include <ATen/ops/_scaled_mm_native.h>
#include <ATen/ops/_scaled_mm_v2_native.h>
#include <ATen/ops/abs.h>
#include <ATen/ops/addmm_native.h>
#include <ATen/ops/addmv_native.h>
#include <ATen/ops/baddbmm_native.h>
#include <ATen/ops/bmm_native.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/gelu.h>
#include <ATen/ops/max.h>
#include <ATen/ops/mm_native.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/scalar_tensor.h>
#endif

// forward declare
class cublasCommonArgs;

using at::blas::ScalingType;
using at::blas::SwizzleType;

namespace scaled_blas = at::native::scaled;
using scaled_blas::ScaledGemmImplementation;
using scaled_blas::convert_int_to_enum;
using scaled_blas::scaled_mm_arch_allowed;

namespace at::native {

namespace{

#ifdef USE_ROCM
bool _scaled_mm_is_fnuz() {
    return at::detail::getCUDAHooks().isGPUArch({"gfx942"});
}

#if ROCM_VERSION >= 70000
static void check_blockwise_e8m0fnu_arch_supported() {
  std::vector<std::string> mx_archs{"gfx950"};
#if ROCM_VERSION >= 71400
  mx_archs.push_back("gfx1250");
  mx_archs.push_back("gfx1250-strict");
#endif
  TORCH_CHECK_NOT_IMPLEMENTED(
      at::detail::getCUDAHooks().isGPUArch(mx_archs),
      "Block-wise scaling for Float8_e8m0fnu is only supported on ",
      c10::Join(",", mx_archs));
}
#endif
#endif

/*
 * Scaling Type Determination:
 * ---------------------------
 * Conditions and corresponding Scaling Types:
 *
 * - If scale tensor is `Float8_e8m0fnu` or `Float8_e4m3fn`:
 *   - Returns BlockWise (with additional size checks).
 *
 * - Else if scale.numel() == 1:
 *   - Returns TensorWise.
 *
 * - Else if scale.dim() == 2 && scale.size(0) == outer_dim && scale.size(1) == 1:
 *   - Returns RowWise.
 *
 * - Else if scale.dim() == 2 && scale.size(0) == outer_dim && scale.size(1) == inner_dim / 128:
 *   - Returns BlockWise 1x128.
 *
 * - Else if scale.dim() == 2 && scale.size(0) == outer_dim / 128 && scale.size(1) == inner_dim / 128:
 *   - Returns BlockWise 128x128.
 *
 * - Otherwise:
 *   - Returns Error.
 */

using at::blas::ScalingType;

bool is_tensorwise_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return isFloat8Type(t.scalar_type()) && scale.scalar_type() == kFloat && scale.numel() == 1;
}

bool is_rowwise_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return (isFloat8Type(t.scalar_type()) && scale.scalar_type() == kFloat && scale.dim() == 2
      && scale.size(0) == t.size(0) && scale.size(1) == 1
      && scale.is_contiguous());
}

bool check_size_stride(const at::Tensor& scale, int dim, int size, int stride) {
  // For Blockwise1x128 and Blockwise128x128,
  // when the scale tensor has a dimension of size 1, the stride is effectively
  // "meaningless", i.e. PyTorch decides to use a stride of 1. Thus, the regular
  // stride check fails. Here, we relax the stride check when the effective
  // stride is 1.

  return (
      scale.size(dim) == size && (size <= 1 || scale.stride(dim) == stride));
}

#ifdef USE_ROCM
bool is_gfx1250_mx_swizzle();
bool is_gfx1250_nvfp4();
int64_t blockwise_1x16_numel_gfx1250(int64_t rows, int64_t k_unpacked);
#endif

// 1x16 blocks for packed nvfp4 data and fp8_e4m3fn scales.
// t.size(1) is doubled to undo fp4x2 packing. get_joint_scaling passes b.t(),
// so t.size(0) is the scale's row count on both operands.
bool is_blockwise_1x16_scaling(const at::Tensor& t, const at::Tensor& scale) {
  if (t.scalar_type() != ScalarType::Float4_e2m1fn_x2 ||
      scale.scalar_type() != at::kFloat8_e4m3fn || !scale.is_contiguous()) {
    return false;
  }
  const int64_t rows = t.size(0);
  const int64_t k_unpacked = t.size(1) * 2;
#ifdef USE_ROCM
  if (is_gfx1250_nvfp4()) {
    return scale.numel() == blockwise_1x16_numel_gfx1250(rows, k_unpacked);
  }
#endif
  return scale.numel() == round_up<int64_t>(rows, 128) *
      round_up<int64_t>(ceil_div<int64_t>(k_unpacked, 16), 4);
}

#ifdef USE_ROCM
// Element count of the gfx950 32x8 tile.
int64_t blockwise_1x32_numel_32_8(int64_t rows, int64_t k_unpacked) {
  return round_up<int64_t>(rows, 32) *
      round_up<int64_t>(ceil_div<int64_t>(k_unpacked, 32), 8);
}

// gfx1250 MX scale count. K-blocks are padded up to a multiple of 4.
int64_t blockwise_1x32_numel_gfx1250(int64_t rows, int64_t k_unpacked) {
  constexpr int64_t k_group = 4;
  return rows * round_up<int64_t>(ceil_div<int64_t>(k_unpacked, 32), k_group);
}

// gfx1250 NVFP4 scale count. K-blocks are padded up to a multiple of 8.
int64_t blockwise_1x16_numel_gfx1250(int64_t rows, int64_t k_unpacked) {
  constexpr int64_t k_group = 8;
  return rows * round_up<int64_t>(ceil_div<int64_t>(k_unpacked, 16), k_group);
}

// gfx950 takes SWIZZLE_32_8 as the 32x8 tile: MX FP4 from ROCm 7.13, MX FP8
// from 7.14. gfx1250 requests SWIZZLE_128 for both MX and NVFP4.
bool prefers_swizzle_32_8([[maybe_unused]] const at::Tensor& t) {
#if ROCM_VERSION >= 71300
  const bool version_supported =
      ROCM_VERSION >= 71400 || t.scalar_type() == ScalarType::Float4_e2m1fn_x2;
  return version_supported && at::detail::getCUDAHooks().isGPUArch({"gfx950"});
#else
  return false;
#endif
}

bool is_gfx1250_mx_swizzle() {
#if ROCM_VERSION >= 71400
  return at::detail::getCUDAHooks().isGPUArch({"gfx1250", "gfx1250-strict"});
#else
  return false;
#endif
}

bool is_gfx1250_nvfp4() {
#if ROCM_VERSION >= 100000
  return at::detail::getCUDAHooks().isGPUArch({"gfx1250", "gfx1250-strict"});
#else
  return false;
#endif
}

// gfx950 accepts NO_SWIZZLE or SWIZZLE_32_8. gfx1250 only accepts
// SWIZZLE_128. SWIZZLE_32_4_4 has no ROCm equivalent and is rejected.
// The pair check comes first so a mismatch is not reported as a size error.
static void check_mx_swizzle(const at::Tensor& t, SwizzleType swizzle_a, SwizzleType swizzle_b) {
  TORCH_CHECK_VALUE(swizzle_a == swizzle_b,
      "For ROCM MX gemm, swizzle_a and swizzle_b must both be NO_SWIZZLE, SWIZZLE_32_8, or SWIZZLE_128, got swizzle_a=",
      static_cast<int>(swizzle_a), " and swizzle_b=", static_cast<int>(swizzle_b));
  TORCH_CHECK_VALUE(
      swizzle_a == SwizzleType::NO_SWIZZLE || swizzle_a == SwizzleType::SWIZZLE_32_8 ||
          swizzle_a == SwizzleType::SWIZZLE_128,
      "For ROCM MX gemm, block scales must use NO_SWIZZLE, SWIZZLE_32_8, or SWIZZLE_128, got ",
      static_cast<int>(swizzle_a));
  if (is_gfx1250_mx_swizzle()) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        swizzle_a == SwizzleType::SWIZZLE_128,
        "gfx1250/gfx1250-strict MX block scaling requires SWIZZLE_128 scales. "
        "Pass swizzle_a=swizzle_b=SwizzleType.SWIZZLE_128 and scales in the gfx1250/gfx1250-strict order.");
    return;
  }
  TORCH_CHECK_NOT_IMPLEMENTED(
      swizzle_a != SwizzleType::SWIZZLE_128,
      "SWIZZLE_128 block scales require gfx1250 or gfx1250-strict with ROCm 7.14");
  TORCH_CHECK_NOT_IMPLEMENTED(
      swizzle_a != SwizzleType::SWIZZLE_32_8 || prefers_swizzle_32_8(t),
      "SWIZZLE_32_8 block scales require gfx950 with ROCm 7.13 (MX FP4) or ROCm 7.14 (MX FP8)");
}

#if ROCM_VERSION >= 70000
// gfx1250 MX FP4 SWIZZLE_128 requires even M and N and K % 32. gfx1250 MX
// FP8 SWIZZLE_128 and gfx950 SWIZZLE_32_8 require K % 32. NO_SWIZZLE,
// including v1, keeps M and N multiples of 16 and K a multiple of 128.
static void check_mx_problem_size(
    int64_t m, int64_t n, int64_t k_unpacked, SwizzleType swizzle, ScalarType dtype) {
  if (swizzle == SwizzleType::SWIZZLE_128) {
    if (dtype == ScalarType::Float4_e2m1fn_x2 && is_gfx1250_mx_swizzle()) {
      TORCH_CHECK_VALUE(
          m % 2 == 0 && n % 2 == 0 && k_unpacked % 32 == 0,
          "M and N must be even and K must be a multiple of 32 for gfx1250 MX FP4 SWIZZLE_128 block-wise scaling, got M=",
          m, ", N=", n, ", K=", k_unpacked);
      return;
    }
    TORCH_CHECK_VALUE(
        k_unpacked % 32 == 0,
        "K must be a multiple of 32 for SWIZZLE_128 block-wise scaling, got K=",
        k_unpacked);
    return;
  }
  if (swizzle == SwizzleType::SWIZZLE_32_8) {
    TORCH_CHECK_VALUE(
        k_unpacked % 32 == 0,
        "K must be a multiple of 32 for SWIZZLE_32_8 block-wise scaling, got K=",
        k_unpacked);
    return;
  }
  TORCH_CHECK_VALUE(
      m % 16 == 0 && n % 16 == 0 && k_unpacked % 128 == 0,
      "M, N must be multiples of 16 and K must be a multiple of 128 for NO_SWIZZLE block-wise scaling, got M=",
      m, ", N=", n, ", K=", k_unpacked);
}
#endif
#endif

// Number of 1x32 e8m0 block scales in the layout v1 `_scaled_mm` accepts: rows
// padded to 128, K blocks padded to 4. v1 has no swizzle argument, so this is
// the only layout it takes, and it is not ROCm's NO_SWIZZLE v2 count, which
// pads differently (see `_scaled_mxfp8_mxfp8`). The count alone cannot identify
// a layout either: where the paddings coincide (e.g. rows=128, k_unpacked=256)
// a 32x8-tiled buffer has exactly this many elements and v1 reads it in the
// wrong order. Callers who need the gfx950 32x8 layout must use `_scaled_mm_v2`
// and pass SWIZZLE_32_8 explicitly.
int64_t blockwise_1x32_numel(int64_t rows, int64_t k_unpacked) {
  return round_up<int64_t>(rows, 128) *
      round_up<int64_t>(ceil_div<int64_t>(k_unpacked, 32), 4);
}

// K in elements for 1x32 block scaling: fp4 packs two values per element, and
// v1 takes packed fp4 for this recipe only on ROCm (NVIDIA fp4 arrives as
// 1x16 nvfp4 instead).
int64_t blockwise_1x32_k_unpacked(const at::Tensor& t, int64_t k_packed) {
#ifdef USE_ROCM
  if (t.scalar_type() == ScalarType::Float4_e2m1fn_x2) {
    return k_packed * 2;
  }
#endif
  return k_packed;
}

// 1x32 blocks for microscaled fp8/fp4 data and fp8_e8m0fnu scales
// TODO: We might want to enforce some structure on the shapes of the scale
// tensors
bool is_blockwise_1x32_scaling(const at::Tensor& t, const at::Tensor& scale) {
  if (scale.scalar_type() != at::kFloat8_e8m0fnu || !scale.is_contiguous()) {
    return false;
  }
#ifdef USE_ROCM
  const bool is_packed_fp4 = t.scalar_type() == ScalarType::Float4_e2m1fn_x2;
#else
  const bool is_packed_fp4 = false;
#endif
  if (!isFloat8Type(t.scalar_type()) && !is_packed_fp4) {
    return false;
  }
  return scale.numel() == blockwise_1x32_numel(t.size(0), blockwise_1x32_k_unpacked(t, t.size(1)));
}

bool is_blockwise_1x128_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return (
      isFloat8Type(t.scalar_type()) && scale.scalar_type() == kFloat &&
      scale.dim() == 2 && check_size_stride(scale, 0, t.size(0), 1) &&
      check_size_stride(
          scale, 1, ceil_div<int64_t>(t.size(1), 128), t.size(0)));
}

bool is_blockwise_128x128_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return (
      isFloat8Type(t.scalar_type()) && scale.scalar_type() == kFloat &&
      scale.dim() == 2 &&
      check_size_stride(
          scale,
          0,
          ceil_div<int64_t>(t.size(0), 128),
          ceil_div<int64_t>(t.size(1), 128)) &&
      check_size_stride(
          scale, 1, ceil_div<int64_t>(t.size(1), 128), 1));
}

bool is_desired_scaling(const at::Tensor& t, const at::Tensor& scale, ScalingType desired_scaling) {
  switch (desired_scaling) {
    case ScalingType::TensorWise:
      return is_tensorwise_scaling(t, scale);
    case ScalingType::RowWise:
      return is_rowwise_scaling(t, scale);
    case ScalingType::BlockWise1x16:
      return is_blockwise_1x16_scaling(t, scale);
    case ScalingType::BlockWise1x32:
      return is_blockwise_1x32_scaling(t, scale);
    case ScalingType::BlockWise1x128:
      return is_blockwise_1x128_scaling(t, scale);
    case ScalingType::BlockWise128x128:
      return is_blockwise_128x128_scaling(t, scale);
    default:
      TORCH_CHECK(false, "Unknown scaling type");
  }
}

std::pair<ScalingType, ScalingType> get_joint_scaling(
    std::initializer_list<std::pair<ScalingType, ScalingType>> options,
    const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& scale_a, const at::Tensor& scale_b) {
  int64_t nvfp4_a_elems = round_up<int64_t>(a.size(0), 128) *
      round_up<int64_t>(ceil_div<int64_t>(a.size(1) * 2, 16), 4);
  int64_t nvfp4_b_elems = round_up<int64_t>(b.size(1), 128) *
      round_up<int64_t>(ceil_div<int64_t>(b.size(0) * 2, 16), 4);
#ifdef USE_ROCM
  if (is_gfx1250_nvfp4()) {
    nvfp4_a_elems = blockwise_1x16_numel_gfx1250(a.size(0), a.size(1) * 2);
    nvfp4_b_elems = blockwise_1x16_numel_gfx1250(b.size(1), b.size(0) * 2);
  }
#endif
  for (auto [lhs, rhs] : options) {
    // For blockwise 1x16 and 1x32 scaling, the scale tensors are swizzled/blocked
    // and should not be transposed as their structure is based on the original tensor dimensions
    bool use_swizzled_scale = (rhs == ScalingType::BlockWise1x16 || rhs == ScalingType::BlockWise1x32);
    const at::Tensor& scale_b_check = use_swizzled_scale ? scale_b : scale_b.t();

    if (is_desired_scaling(a, scale_a, lhs) && is_desired_scaling(b.t(), scale_b_check, rhs)) {
      return {lhs, rhs};
    }
  }
  TORCH_CHECK(
    false,
    "Invalid scaling configuration.\n"
    "- For TensorWise scaling, a and b should be float8, scales should be float and singletons.\n"
    "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (", a.size(0), ", 1) and scale_b should be (1, ", b.size(1), "), and both should be contiguous.\n"
    "- For BlockWise 1x128 scaling, a and b should be float8, scales should be float, scale_a should be (", a.size(0), ", ", ceil_div<int64_t>(a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(b.size(0), 128), ", ", b.size(1), "), and both should be outer-dim-major.\n"
    "- For BlockWise 128x128 scaling, a and b should be float8, scales should be float, scale_a should be (", ceil_div<int64_t>(a.size(0), 128), ", ", ceil_div<int64_t>(a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(b.size(0), 128), ", ", ceil_div<int64_t>(b.size(1), 128), "), and both should be near-inner-dim-major (with 16-byte aligned strides).\n"
    "- For Blockwise 1x32 scaling, a and b should be float8, scales should be float8_e8m0fnu, scale_a should have ", blockwise_1x32_numel(a.size(0), blockwise_1x32_k_unpacked(a, a.size(1))), " elements and scale_b should have ", blockwise_1x32_numel(b.size(1), blockwise_1x32_k_unpacked(b, b.size(0))), " elements, and both should be contiguous.\n"
    "- For Blockwise 1x16 scaling, a and b should be float4 (packed 2x), scales should be float8_e4m3fn, scale_a should have ", nvfp4_a_elems, " elements and scale_b should have ", nvfp4_b_elems, " elements, and both should be contiguous.\n"
    "Got a.dtype()=", a.scalar_type(), ", scale_a.dtype()=", scale_a.scalar_type(), ", scale_a.size()=", scale_a.sizes(), ", scale_a.stride()=", scale_a.strides(), ", ",
    "b.dtype()=", b.scalar_type(), ", scale_b.dtype()=", scale_b.scalar_type(), ", scale_b.size()=", scale_b.sizes(), " and scale_b.stride()=", scale_b.strides()
  );
}

bool
_tunable_scaled_gemm(
          cublasCommonArgs& args,
          const Tensor& mat1, const Tensor& mat2,
          const Tensor& scale_a, const Tensor& scale_b,
          const ScalingType scaling_choice_a, const ScalingType scaling_choice_b,
          const std::optional<Tensor>& bias,
          const bool use_fast_accum,
          const at::ScalarType out_dtype,
          Tensor& out,
          const std::optional<Tensor>& alpha) {
  bool dispatched = false;
#ifdef USE_ROCM
  (void)alpha;
#define TUNABLE_DISPATCH(BLASOP_A, BLASOP_B)                            \
      if (mat1.scalar_type() == ScalarType::Float8_e4m3fnuz) {        \
        if (mat2.scalar_type() == ScalarType::Float8_e4m3fnuz) {      \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e4m3fnuz, at::Float8_e4m3fnuz, scalar_t,     \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
        else if (mat2.scalar_type() == ScalarType::Float8_e5m2fnuz) { \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e4m3fnuz, at::Float8_e5m2fnuz, scalar_t,     \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
      }                                                               \
      else if (mat1.scalar_type() == ScalarType::Float8_e5m2fnuz) {   \
        if (mat2.scalar_type() == ScalarType::Float8_e4m3fnuz) {      \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e5m2fnuz, at::Float8_e4m3fnuz, scalar_t,     \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
        else if (mat2.scalar_type() == ScalarType::Float8_e5m2fnuz) { \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e5m2fnuz, at::Float8_e5m2fnuz, scalar_t,     \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
      }                                                               \
      else if (mat1.scalar_type() == ScalarType::Float8_e4m3fn) {     \
        if (mat2.scalar_type() == ScalarType::Float8_e4m3fn) {        \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e4m3fn, at::Float8_e4m3fn, scalar_t,         \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
        else if (mat2.scalar_type() == ScalarType::Float8_e5m2) {     \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e4m3fn, at::Float8_e5m2, scalar_t,           \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
      }                                                               \
      else if (mat1.scalar_type() == ScalarType::Float8_e5m2) {       \
        if (mat2.scalar_type() == ScalarType::Float8_e4m3fn) {        \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e5m2, at::Float8_e4m3fn, scalar_t,           \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
        else if (mat2.scalar_type() == ScalarType::Float8_e5m2) {     \
          static at::cuda::tunable::ScaledGemmTunableOp<              \
              at::Float8_e5m2, at::Float8_e5m2, scalar_t,             \
              BLASOP_A, BLASOP_B> scaledgemm{};                       \
          dispatched = scaledgemm(&params) == at::cuda::tunable::OK;                              \
        }                                                             \
      }
#else
      // CUDA cuBLASLt dispatches on runtime dtypes in ScaledGemmParams, whose
      // signature also keys the tuning cache by dtype. AT/BT are placeholders.
#define TUNABLE_DISPATCH(BLASOP_A, BLASOP_B)                         \
      static at::cuda::tunable::ScaledGemmTunableOp<                 \
          at::Float8_e4m3fn, at::Float8_e4m3fn, scalar_t,            \
          BLASOP_A, BLASOP_B> scaledgemm{};                          \
      dispatched = scaledgemm(&params) == at::cuda::tunable::OK;
#endif
#ifdef USE_ROCM
#define TUNABLE_SCALED_GEMM_TYPES \
  kHalf, kBFloat16, AT_EXPAND(AT_FLOAT8_TYPES), AT_EXPAND(AT_FLOATING_TYPES)
#define TUNABLE_SET_ALPHA(params, alpha_val)
#else
#define TUNABLE_SCALED_GEMM_TYPES \
  kHalf, kBFloat16, kFloat, AT_EXPAND(AT_FLOAT8_TYPES)
#define TUNABLE_SET_ALPHA(params, alpha_val) (params).alpha = (alpha_val)
#endif
  AT_DISPATCH_V2(out_dtype, "_tunable_scaled_gemm", AT_WRAP([&] {
    bool transa_ = ((args.transa != 'n') && (args.transa != 'N'));
    bool transb_ = ((args.transb != 'n') && (args.transb != 'N'));
    at::cuda::tunable::ScaledGemmParams<scalar_t> params;
    // Stamp per-call dynamic-dims mask before invoking the TunableOp,
    // remapping to BLAS frame on swapped_mn (same logic as
    // launchTunableGemmAndBias in Blas.cpp). See GetCurrentDynamicDimsMask()
    // in ATen/cuda/tunable/Tunable.h for the frame and remap rationale.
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
    params.a = args.mata->data_ptr();
    params.a_scale_ptr = args.scale_mata_ptr;
    params.lda = args.lda;
    params.a_dtype = args.mata->scalar_type();
    params.a_scale_dtype = args.scale_mata_dtype.value();
    params.a_scaling_type = args.scaling_mata_type.value();
    params.a_swizzle_type = args.swizzle_mata_type;
    params.b = args.matb->data_ptr();
    params.b_scale_ptr = args.scale_matb_ptr;
    params.ldb = args.ldb;
    params.b_dtype = args.matb->scalar_type();
    params.b_scale_dtype = args.scale_matb_dtype.value();
    params.b_scaling_type = args.scaling_matb_type.value();
    params.b_swizzle_type = args.swizzle_matb_type;
    params.bias_ptr = bias ? bias->data_ptr(): nullptr;
    params.bias_dtype = bias ? bias->scalar_type() : isFloat8Type(out_dtype) ? at::ScalarType::Half : out_dtype;
    params.c = args.result->data_ptr();
    params.c_scale_ptr = args.scale_result_ptr;
    params.ldc = args.result_ld;
    params.c_dtype = out_dtype;
    params.use_fast_accum = use_fast_accum;
    TUNABLE_SET_ALPHA(params, alpha);
    // `dispatched` stays false if the selected kernel reports a non-OK status,
    // or if no branch of TUNABLE_DISPATCH matches this dtype pair; either way
    // the caller re-dispatches at::cuda::blas::scaled_gemm.
    if (transa_ && transb_) {
      TUNABLE_DISPATCH(at::cuda::tunable::BlasOp::T, at::cuda::tunable::BlasOp::T)
    }
    else if (transa_ && !transb_) {
      TUNABLE_DISPATCH(at::cuda::tunable::BlasOp::T, at::cuda::tunable::BlasOp::N)
    }
    else if (!transa_ && transb_) {
      TUNABLE_DISPATCH(at::cuda::tunable::BlasOp::N, at::cuda::tunable::BlasOp::T)
    }
    else if (!transa_ && !transb_) {
      TUNABLE_DISPATCH(at::cuda::tunable::BlasOp::N, at::cuda::tunable::BlasOp::N)
    }
    else {
      TORCH_CHECK(false, "unreachable");
    }
  }),
  TUNABLE_SCALED_GEMM_TYPES);
#undef TUNABLE_SET_ALPHA
#undef TUNABLE_SCALED_GEMM_TYPES
#undef TUNABLE_DISPATCH
  return dispatched;
}

struct ScaledGemmEpilogue {
  std::optional<Tensor> accumulator;
  float beta = 0.0f;
  float alpha = 1.0f;
};

Tensor&
_scaled_gemm(
          const Tensor& mat1, const Tensor& mat2,
          const Tensor& scale_a, const Tensor& scale_b,
          const ScalingType scaling_choice_a, const ScalingType scaling_choice_b,
          const SwizzleType swizzle_choice_a, const SwizzleType swizzle_choice_b,
          const std::optional<Tensor>& bias,
          const bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {},
          const std::optional<Tensor>& scale_result = std::nullopt,
          const std::optional<Tensor>& device_alpha = std::nullopt) {
  cublasCommonArgs args(
      mat1,
      mat2,
      out,
      scale_a,
      scale_b,
      isFloat8Type(out.scalar_type()) ? scale_result : std::nullopt,
      scaling_choice_a,
      scaling_choice_b,
      swizzle_choice_a,
      swizzle_choice_b);
  const auto out_dtype_ = args.result->scalar_type();
  if (swizzle_choice_a == SwizzleType::SWIZZLE_MN_K4 || swizzle_choice_b == SwizzleType::SWIZZLE_MN_K4) {
    TORCH_CHECK_VALUE(
        args.transa == 't' && args.transb == 'n',
        "packed MNxK4 scaling requires row-major mat_a and column-major mat_b");
  }
#ifdef USE_ROCM
  // hipBLASLt only has solutions for every layout permutation with tensorwise scaling;
  // row-wise and block-wise bind their scale vectors to the operand orientation and are
  // TN-only on all gfx archs. scaled_mm_arch_allowed() ignores sm90_only/sm100_only on
  // ROCm, so it cannot express this.
  const bool tn_only = scaling_choice_a != ScalingType::TensorWise ||
      scaling_choice_b != ScalingType::TensorWise;
  [[maybe_unused]] constexpr auto tn_only_msg = "Only multiplication of row-major and column-major matrices is supported by hipBLASLt for non-tensorwise scaling";
#else
  // H100 only supports row-major x column-major, but all permutations are supported on Blackwells
  const bool tn_only = scaled_mm_arch_allowed(/*sm90_only=*/true, /*sm100_only=*/false);
  [[maybe_unused]] constexpr auto tn_only_msg = "Only multiplication of row-major and column-major matrices is supported by cuBLASLt";
#endif
  if (tn_only) {
    TORCH_CHECK(args.transa == 't' && args.transb == 'n', tn_only_msg);
  }
#ifdef USE_ROCM
  // TODO: remove once hipBLASLt (measured on 8f131215) adds fast M % 8 != 0
  // row-wise FP8 kernels on gfx1250. For large N, non-aligned M falls back to
  // kernels up to 4x slower; for small N or tiny M (< 32), padding overhead
  // outweighs the gain. Allocates temporary mat1_padded and out_padded buffers
  // alongside out for the call; TunableOp keys on and times M_padded (GEMM
  // only, excluding padding copies).
  constexpr int64_t kGfx1250RowwiseMAlign = 8;
  constexpr int64_t kGfx1250RowwiseMAlignMinM = 32;
  constexpr int64_t kGfx1250RowwiseMAlignMinN = 4096;
  const int64_t M = mat1.size(0);
  if (scaling_choice_a == ScalingType::RowWise &&
      scaling_choice_b == ScalingType::RowWise && !epilogue.accumulator &&
      M >= kGfx1250RowwiseMAlignMinM && M % kGfx1250RowwiseMAlign != 0 &&
      mat2.size(1) >= kGfx1250RowwiseMAlignMinN &&
      at::cuda::detail::is_gfx1250(mat1.device().index())) {
    const int64_t M_padded = round_up<int64_t>(M, kGfx1250RowwiseMAlign);
    Tensor mat1_padded = at::empty({M_padded, mat1.size(1)}, mat1.options());
    mat1_padded.narrow(0, 0, M).copy_(mat1);
    mat1_padded.narrow(0, M, M_padded - M).zero_();
    Tensor scale_a_padded = at::ones({M_padded, 1}, scale_a.options());
    scale_a_padded.narrow(0, 0, M).copy_(scale_a.reshape({M, 1}));
    Tensor out_padded = at::empty({M_padded, out.size(1)}, out.options());
    _scaled_gemm(
        mat1_padded,
        mat2,
        scale_a_padded,
        scale_b,
        scaling_choice_a,
        scaling_choice_b,
        swizzle_choice_a,
        swizzle_choice_b,
        bias,
        use_fast_accum,
        out_padded,
        epilogue,
        scale_result,
        device_alpha);
    out.copy_(out_padded.narrow(0, 0, M));
    return out;
  }
#endif
  std::optional<Tensor> effective_accumulator = epilogue.accumulator;
  // Some cuBLASLt algorithms skip the D write for distinct C/D when M=1.
  if (effective_accumulator && mat1.size(0) == 1 &&
      effective_accumulator->const_data_ptr() != out.const_data_ptr()) {
    out.copy_(*effective_accumulator);
    effective_accumulator = out;
  }
  TORCH_CHECK(
      !effective_accumulator ||
          (effective_accumulator->stride(0) == args.result_ld &&
           effective_accumulator->scalar_type() == out_dtype_),
      "scaled_addmm: input and output must have the same dtype and leading dimension");
  auto tuning_ctx = at::cuda::tunable::getTuningContext();
  // TunableOp's ScaledGemmParams cannot represent the addmm accumulator/alpha/beta
  // yet, so bypass it for epilogues (ROCm blocks the accumulator upstream, CUDA-only).
  const bool tunable_supports_epilogue = !effective_accumulator &&
      epilogue.alpha == 1.0f && epilogue.beta == 0.0f;
  bool tunable_op_enabled =
      tuning_ctx->IsTunableOpEnabled() && tunable_supports_epilogue;
  if (tunable_op_enabled) {
      // Returns false when the tunable dispatch did
      // not run the GEMM -- the selected kernel reported a non-OK status, or
      // no TUNABLE_DISPATCH branch matched this dtype pair. Both cases fall
      // through to the non-tunable scaled_gemm below. Matches the addmm
      // fallback in launchGemmAndBiasCublasLt.
      if (_tunable_scaled_gemm(
              args,
              mat1, mat2,
              scale_a, scale_b,
              scaling_choice_a, scaling_choice_b,
              bias,
              use_fast_accum,
              out_dtype_,
              out,
              device_alpha)) {
        return out;
      }
  }
  {
      std::optional<Tensor> effective_device_alpha = device_alpha;
      std::optional<Tensor> device_beta;
      float alpha_multiplier = epilogue.alpha;
      if (device_alpha && device_alpha->is_cuda()) {
        if (alpha_multiplier != 1.0f) {
          effective_device_alpha = device_alpha->mul(alpha_multiplier);
        }
        alpha_multiplier = 1.0f;
        if (epilogue.beta != 0.0f) {
          device_beta = at::scalar_tensor(epilogue.beta, device_alpha->options());
        }
      }
      at::cuda::blas::scaled_gemm(
          args.transa,
          args.transb,
          args.m,
          args.n,
          args.k,
          args.mata->data_ptr(),
          args.scale_mata_ptr,
          args.lda,
          args.mata->scalar_type(),
          args.scale_mata_dtype.value(),
          args.scaling_mata_type.value(),
          args.swizzle_mata_type,
          args.matb->data_ptr(),
          args.scale_matb_ptr,
          args.ldb,
          args.matb->scalar_type(),
          args.scale_matb_dtype.value(),
          args.scaling_matb_type.value(),
          args.swizzle_matb_type,
          bias ? bias->data_ptr(): nullptr,
          bias ? bias->scalar_type() : isFloat8Type(out_dtype_) ? at::ScalarType::Half : out_dtype_,
          args.result->data_ptr(),
          args.scale_result_ptr,
          args.result_ld,
          out_dtype_,
          use_fast_accum,
          effective_device_alpha,
          effective_accumulator ? effective_accumulator->const_data_ptr() : nullptr,
          epilogue.beta,
          alpha_multiplier,
          device_beta ? &*device_beta : nullptr);
      return out;
  }
}


// NOTE(slayton58): This is defined as part of the _v2 code (way) below - declare the signature here
//                  to help cleanup v1 call structure.
Tensor&
_scaled_rowwise_rowwise(
          const Tensor& /*mat_a*/, const Tensor& /*mat_b*/,
          const Tensor& /*scale_a*/, const Tensor& /*scale_b*/,
          const std::optional<Tensor>& /*bias*/,
          const c10::ScalarType /*out_dtype*/,
          bool /*use_fast_accum*/,
          Tensor& /*out*/,
          const ScaledGemmEpilogue& /*epilogue*/ = {});

} // namespace


// Computes matrix multiply + bias while applying scaling to input and output matrices
// Scales are only applicable when matrices are of Float8 type and assumed to be equal to 1.0 by default.
// If output matrix type is 16 or 32-bit type, scale_result is not applied.
// Known limitations:
//  - Only row-major mat1 x column-major mat2 is supported on CUDA SM90, and on ROCm for
//    every scaling recipe other than tensorwise
//  - Only works if matrices sizes are divisible by 32
//  - If 1-dimensional tensors are used then scale_a should be size = mat1.size(0)
//    and scale_b should have size = to mat2.size(1)
//  Arguments:
//    - `mat1`: the first operand of the matrix multiply, can be type `torch.float8_e4m3fn` or `torch.float8_e5m2`
//    - `mat2`: the second operand of the matrix multiply, can be type `torch.float8_e4m3fn` or `torch.float8_e5m2`
//    - `bias`: the bias, can be type `torch.float16` or `torch.bfloat16`
//    - `out_dtype`: the output dtype, can either be a float8 or a higher precision floating point type
//    - `scale_a`: a tensor with the inverse scale of `mat1`, whose shape/strides/dtype depend on the scaling scheme
//    - `scale_b`: a tensor with the inverse scale of `mat2`, whose shape/strides/dtype depend on the scaling scheme
//    - `scale_result`: a scalar tensor with the scale of the output, only utilized if the output is a float8 type
//    - `use_fast_accum`: if true, enables fast float8 accumulation. Backends may ignore this option if not applicable.
//    - `out`: a reference to the output tensor

Tensor&
_scaled_mm_out_cuda(const Tensor& mat1, const Tensor& mat2,
          const Tensor& scale_a,
          const Tensor& scale_b,
          const std::optional<at::Tensor>& bias,
          const std::optional<at::Tensor>& scale_result,
          std::optional<c10::ScalarType> out_dtype,
          bool use_fast_accum,
          Tensor& out) {
  // Check sizes
  bool allowed_device = scaled_mm_arch_allowed();
  TORCH_CHECK(allowed_device, "torch._scaled_mm is only supported on CUDA devices with compute capability >= 9.0 or 8.9, or ROCm MI300+");
  check_mm_shapes(mat1, mat2, "_scaled_mm");

  // Check what type of scaling we are doing based on inputs. This list is sorted
  // by decreasing priority. We prefer "simpler" schemes as they are supported
  // more broadly (more GPU archs, more CUDA versions) and because they are more
  // efficient. This tends to matter only for small matmuls (e.g., 1x1x128).

  // List of supported BlockWise pairs for FP8:
  // https://docs.nvidia.com/cuda/cublas/#element-1d-and-128x128-2d-block-scaling-for-fp8-data-types

  auto [scaling_choice_a, scaling_choice_b] = get_joint_scaling(
    {
      std::make_pair(ScalingType::TensorWise, ScalingType::TensorWise),
      std::make_pair(ScalingType::RowWise, ScalingType::RowWise),
      std::make_pair(ScalingType::BlockWise128x128, ScalingType::BlockWise1x128),
      std::make_pair(ScalingType::BlockWise1x128, ScalingType::BlockWise128x128),
      std::make_pair(ScalingType::BlockWise1x128, ScalingType::BlockWise1x128),
      std::make_pair(ScalingType::BlockWise1x32, ScalingType::BlockWise1x32),
      std::make_pair(ScalingType::BlockWise1x16, ScalingType::BlockWise1x16)
    },
    mat1, mat2, scale_a, scale_b);

  TORCH_CHECK(!scale_result || (scale_result->numel() == 1 && scale_result->scalar_type() == kFloat),
       "scale_result must be a float scalar");
  TORCH_CHECK(!bias || bias->numel() == mat2.sizes()[1], "Bias must be size ", mat2.sizes()[1],
       " but got ", bias->numel());
  TORCH_CHECK(
      mat1.sizes()[1] % 16 == 0,
      "Expected trailing dimension of mat1 to be divisible by 16 ",
      "but got mat1 shape: (",
      mat1.sizes()[0],
      "x",
      mat1.sizes()[1],
      ").");
  TORCH_CHECK(mat2.sizes()[0] % 16 == 0 && mat2.sizes()[1] % 16 == 0, "mat2 shape (", mat2.sizes()[0], "x",
       mat2.sizes()[1], ") must be divisible by 16");
  // Check types
  TORCH_CHECK(!out_dtype || *out_dtype == out.scalar_type(), "out_dtype must match output matrix type");
  TORCH_CHECK(isFloat8Type(mat1.scalar_type()) || mat1.scalar_type() == ScalarType::Float4_e2m1fn_x2, "Expected mat1 to be Float8 or Float4_x2 matrix got ", mat1.scalar_type());
  TORCH_CHECK(isFloat8Type(mat2.scalar_type()) || mat2.scalar_type() == ScalarType::Float4_e2m1fn_x2, "Expected mat2 to be Float8 or Float4_x2 matrix got ", mat2.scalar_type());
#ifndef USE_ROCM
  // Type restrictions imposed by CuBLASLt as of CUDA-12.1
  TORCH_CHECK_VALUE(mat1.scalar_type() != ScalarType::Float8_e5m2 || mat2.scalar_type() != ScalarType::Float8_e5m2,
        "Multiplication of two Float8_e5m2 matrices is not supported");
#endif
  if (use_fast_accum) {
    TORCH_CHECK(mat1.scalar_type() != ScalarType::Float4_e2m1fn_x2 && mat2.scalar_type() != ScalarType::Float4_e2m1fn_x2, "`use_fast_accum` is not supported when `mat1` or `mat2` tensors have the `Float4_e2m1fn_x2` dtype.");
  }
#ifdef USE_ROCM
  if (mat1.scalar_type() == ScalarType::Float4_e2m1fn_x2 || mat2.scalar_type() == ScalarType::Float4_e2m1fn_x2) {
    TORCH_CHECK(ROCM_VERSION >= 70000, "Float4_e2m1fn_x2 is only supported for ROCm 7.0 and above");
  }
  if (mat1.scalar_type() == ScalarType::Float8_e5m2 || mat2.scalar_type() == ScalarType::Float8_e5m2) {
    TORCH_CHECK(ROCM_VERSION >= 60500, "Float8_e5m2 is only supported for ROCm 6.5 and above");
  }
  if (mat1.scalar_type() == ScalarType::Float8_e4m3fn || mat2.scalar_type() == ScalarType::Float8_e4m3fn) {
    TORCH_CHECK(ROCM_VERSION >= 60500, "Float8_e4m3fn is only supported for ROCm 6.5 and above");
  }
#endif
  if (bias) {
    TORCH_CHECK(out.scalar_type() != kFloat,
        "Bias is not supported when out_dtype is set to Float32");

    TORCH_CHECK(bias->scalar_type() == ScalarType::BFloat16 ||
                bias->scalar_type() == ScalarType::Half,
        "Bias must be BFloat16 or Half, but got ", bias->scalar_type());

    TORCH_CHECK((out.scalar_type() != kFloat &&
                 out.scalar_type() != ScalarType::BFloat16) ||
                bias->scalar_type() == ScalarType::BFloat16,
        "Bias must be BFloat16 to compute ", out.scalar_type(),
        " output, but got ", bias->scalar_type());

    TORCH_CHECK(out.scalar_type() != ScalarType::Half ||
                bias->scalar_type() == ScalarType::Half,
        "Bias must be Float16 to compute ", out.scalar_type(),
        " output, but got ", bias->scalar_type());
  }
  {
    auto bias_ = bias.value_or(Tensor());
    auto scale_result_ = scale_result.value_or(Tensor());

    // NOLINTNEXTLINE(*c-array*)
    TensorArg targs[]{{out, "out", 0}, {mat1, "mat1", 1}, {mat2, "mat2", 2},
                      {bias_, "bias", 3}, {scale_a, "scale_a", 4}, {scale_b, "scale_b", 5},
                      {scale_result_, "scale_result", 6}};
    checkAllSameGPU(__func__, targs);
  }
  // Validation checks have passed lets resize the output to actual size
  IntArrayRef mat1_sizes = mat1.sizes();
  IntArrayRef mat2_sizes = mat2.sizes();
  at::native::resize_output(out, {mat1_sizes[0], mat2_sizes[1]});

  // If any of M, K, N is 0 - return early (the tensorwise/rowwise float8 gemm kernels
  // do not support this case).
  if (mat1_sizes[0] == 0 || mat1_sizes[1] == 0 || mat2_sizes[1] == 0) {
    // `out` was created with `at::empty`. In the case where we are multiplying
    // MxK by KxN and K is the zero dim, we need to initialize here to properly
    // return a tensor of zeros.
    if (mat1_sizes[1] == 0) {
      out.zero_();
    }

    return out;
  }

  // NVIDIA's cuBLAS only started supporting row-wise scaling in version 12.9,
  // and only for compute capability 9.0+. In other cases we use CUTLASS.
  // We are doing row-wise scaling
  if (scaling_choice_a == ScalingType::RowWise && scaling_choice_b == ScalingType::RowWise) {
#ifndef USE_ROCM
    auto dprops = at::cuda::getCurrentDeviceProperties();
    if ((dprops->major < 9 || CUBLAS_VERSION < 120900 || cublasLtGetVersion() < 120900)
        // cuBLAS only supports tiled 1D factor layout for 1D block scaling, no 2D block scales
        ||  (dprops->major >= 10 && (!scale_a.sizes().empty() || !scale_b.sizes().empty()))) {
      TORCH_CHECK_VALUE(
          out.dtype() == kBFloat16 || out.dtype() == kHalf ||
              out.dtype() == kFloat,
          "Only bf16, fp16, and fp32 high precision output types are supported for row-wise scaling.");
      return _scaled_rowwise_rowwise(
          mat1,
          mat2,
          scale_a,
          scale_b,
          bias,
          out.scalar_type(),
          use_fast_accum,
          out);
    }
#else
    // For ROCm, match behavior of f8f8bf16_rowwise type checking, for unit test purposes.
    Tensor b = mat2;
    if (_scaled_mm_is_fnuz()) {
      TORCH_CHECK_VALUE(b.dtype() == at::kFloat8_e4m3fnuz,
          "Expected b.dtype() == at::kFloat8_e4m3fnuz, got: ", b.dtype());
    }
    else {
      TORCH_CHECK_VALUE(b.dtype() == at::kFloat8_e4m3fn,
          "Expected b.dtype() == at::kFloat8_e4m3fn, got: ", b.dtype());
    }
    // Until more than bf16 is supported.
    TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16,
         "hipblaslt rowwise _scaled_mm only supports BFloat16 output but got ", out.scalar_type());
#endif
  }
  else if (scaling_choice_a == ScalingType::BlockWise1x32 && scaling_choice_b == ScalingType::BlockWise1x32) {
#ifdef USE_ROCM
#if ROCM_VERSION >= 70000
    check_blockwise_e8m0fnu_arch_supported();
    // v1 hard-wires NO_SWIZZLE below. gfx1250 only reads the pre-swizzled
    // order, which v1 cannot name.
    TORCH_CHECK_NOT_IMPLEMENTED(
        !is_gfx1250_mx_swizzle(),
        "gfx1250/gfx1250-strict MX block scaling requires SWIZZLE_128 scales. "
        "torch._scaled_mm has no swizzle argument; use torch.nn.functional.scaled_mm");

    int packed_factor = 1;
    if (mat1.scalar_type() == ScalarType::Float4_e2m1fn_x2) {
      // For float4 data type, each byte stores two 4-bit floating-point values,
      // effectively packing two elements into one byte.
      packed_factor = 2;
    }
    check_mx_problem_size(
        mat1.size(0),
        mat2.size(1),
        mat1.size(1) * packed_factor,
        SwizzleType::NO_SWIZZLE,
        mat1.scalar_type());

    TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16 ||
                out.scalar_type() == ScalarType::Half,
                "Block-wise scaling only supports BFloat16 or Half output types");
#else
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Block-wise scaling for Float8_e8m0fnu requires ROCm 7.0 or later");
#endif
#endif
  }

  // v1 has no swizzle argument. ROCm NVFP4 has no NO_SWIZZLE layout on any
  // arch, so BlockWise1x16 must not reach the backend from this entry point.
#ifdef USE_ROCM
  if (scaling_choice_a == ScalingType::BlockWise1x16 &&
      scaling_choice_b == ScalingType::BlockWise1x16) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        false,
        "NVFP4 block scaling on ROCm requires SWIZZLE_128 scales. "
        "torch._scaled_mm has no swizzle argument; use torch.nn.functional.scaled_mm");
  }
#endif
  return _scaled_gemm(mat1, mat2, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, {}, scale_result);
}

Tensor
_scaled_mm_cuda(const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a,
          const Tensor& scale_b,
          const std::optional<at::Tensor>& bias,
          const std::optional<at::Tensor>& scale_result,
          std::optional<c10::ScalarType> out_dtype,
          bool use_fast_accum) {
  const auto out_dtype_ = out_dtype.value_or(mat_a.scalar_type());
  Tensor out = at::empty({0}, mat_a.options().dtype(out_dtype_));

  return _scaled_mm_out_cuda(mat_a, mat_b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out);
}

namespace {

using scaled_blas::ScaleKernelDispatchEntry;

std::array<ScaleKernelDispatchEntry, 11> scale_kernel_dispatch = {{
  { "tensorwise_tensorwise", scaled_blas::check_tensorwise_recipe, ScaledGemmImplementation::TENSORWISE_TENSORWISE },
  { "rowwise_rowwise", scaled_blas::check_rowwise_recipe, ScaledGemmImplementation::ROWWISE_ROWWISE},
  { "block_1x128_128x128", std::bind_front(scaled_blas::check_deepseek_recipe, ScalingType::BlockWise1x128, ScalingType::BlockWise128x128),
    ScaledGemmImplementation::BLOCK_1x128_128x128},
  { "block_128x128_1x128", std::bind_front(scaled_blas::check_deepseek_recipe, ScalingType::BlockWise128x128, ScalingType::BlockWise1x128),
    ScaledGemmImplementation::BLOCK_128x128_1x128},
  { "block_1x128_1x128", std::bind_front(scaled_blas::check_deepseek_recipe, ScalingType::BlockWise1x128, ScalingType::BlockWise1x128),
    ScaledGemmImplementation::BLOCK_1x128_1x128},
  { "mnk4_1x32_1x32", std::bind_front(scaled_blas::check_mnk4_recipe, ScalingType::BlockWise1x32),
    ScaledGemmImplementation::MNK4_1x32_1x32},
  { "mnk4_1x128_1x128", std::bind_front(scaled_blas::check_mnk4_recipe, ScalingType::BlockWise1x128),
    ScaledGemmImplementation::MNK4_1x128_1x128},
  { "nvfp4_nvfp4", scaled_blas::check_nvfp4_recipe, ScaledGemmImplementation::NVFP4_NVFP4},
  { "nvfp4_nvfp4_single_scale", scaled_blas::check_nvfp4_recipe_single_scale, ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE },
  { "mxfp8_mxfp8", scaled_blas::check_mxfp8_recipe, ScaledGemmImplementation::MXFP8_MXFP8},
  { "mxfp4_mxfp4", scaled_blas::check_mxfp4_recipe, ScaledGemmImplementation::MXFP4_MXFP4}}};

Tensor&
_scaled_tensorwise_tensorwise(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const Tensor& scale_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP8, scales are fp32
  //
  TORCH_CHECK_VALUE(isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()), "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());
  TORCH_CHECK_VALUE(scale_a.numel() == 1 && scale_a.scalar_type() == kFloat, "scale_a must have 1 Float element")
  TORCH_CHECK_VALUE(scale_b.numel() == 1 && scale_b.scalar_type() == kFloat, "scale_b must have 1 Float element")

  auto scaling_choice_a = ScalingType::TensorWise;
  auto scaling_choice_b = ScalingType::TensorWise;

  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, epilogue);

  return out;
}


bool rowwise_uses_cublas(
    const Tensor& scale_a,
    const Tensor& scale_b) {
#ifndef USE_ROCM
  auto dprops = at::cuda::getCurrentDeviceProperties();
  // Blackwell cuBLAS only accepts tiled 1D factors, not 2D block scales.
  return dprops->major >= 9 && CUBLAS_VERSION >= 120900 &&
      cublasLtGetVersion() >= 120900 &&
      (dprops->major < 10 ||
       (scale_a.sizes().empty() && scale_b.sizes().empty()));
#else
  return true;
#endif
}

Tensor&
_scaled_rowwise_rowwise(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const Tensor& scale_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue) {
  // Restrictions:
  // A, B are FP8, scales are fp32, shape M/N for A/B
  TORCH_CHECK_VALUE(isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()), "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());
  TORCH_CHECK_VALUE(scale_a.size(0) == mat_a.size(0) && scale_a.size(1) == 1, "scale_a must have shape [", mat_a.size(0), ", 1], got [", scale_a.sizes(), "]");
  TORCH_CHECK_VALUE(scale_a.numel() == mat_a.size(0) && scale_a.scalar_type() == kFloat, "scale_a must have ", mat_a.size(0), " Float elements, got ", scale_a.numel())
  TORCH_CHECK_VALUE(scale_b.numel() == mat_b.size(1) && scale_b.scalar_type() == kFloat, "scale_b must have ", mat_b.size(1), " Float elements, got ", scale_b.numel())

  // if we have a scale of shape [256, 1] (say), then stride can be [1, 0] - handle this case
  TORCH_CHECK_VALUE(
      scale_a.stride(1) == 1 ||
      scale_a.size(1) == 1,
      "expected scale_a.stride(1) to be 1, but got ", scale_a.stride(1)
  );
  TORCH_CHECK_VALUE(scale_b.stride(1) == 1, "expected scale_b.stride(1) to be 1, but got ", scale_b.stride(1));

  auto scaling_choice_a = ScalingType::RowWise;
  auto scaling_choice_b = ScalingType::RowWise;
  //
  // NVIDIA's cuBLAS only started supporting row-wise scaling in version 12.9,
  // and only for compute capability 9.0+. In other cases we use CUTLASS.
#ifndef USE_ROCM
  // We are doing row-wise scaling
  if (!rowwise_uses_cublas(scale_a, scale_b)) {
    TORCH_CHECK_VALUE(
        out.dtype() == kBFloat16 || out.dtype() == kHalf ||
            out.dtype() == kFloat,
        "Only bf16, fp16, and fp32 high precision output types are supported for row-wise scaling.");
    at::cuda::detail::f8f8bf16_rowwise(
        mat_a,
        mat_b,
        scale_a,
        scale_b,
        bias,
        use_fast_accum,
        out);
    return out;
  }
#else

  // For ROCm, match behavior of f8f8bf16_rowwise type checking, for unit test purposes.
  //Tensor b = mat_b;
  if (_scaled_mm_is_fnuz()) {
    TORCH_CHECK_VALUE(mat_b.dtype() == at::kFloat8_e4m3fnuz, "expected mat_b.dtype() to be at::kFloat8_e4m3fnuz, but got ", mat_b.dtype());
  }
  else {
    TORCH_CHECK_VALUE(mat_b.dtype() == at::kFloat8_e4m3fn, "expected mat_b.dtype() to be at::kFloat8_e4m3fn, but got ", mat_b.dtype());
  }
  // Until more than bf16 is supported.
  TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16,
       "hipblaslt rowwise _scaled_mm only supports BFloat16 output but got ", out.scalar_type());
#endif

  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, epilogue);

  return out;
}

void
_check_deepseek_support() {
#ifndef USE_ROCM
  auto dprops = at::cuda::getCurrentDeviceProperties();
  if (dprops->major != 9) {
    // Only on Hopper GPUs
    TORCH_CHECK_NOT_IMPLEMENTED(
      dprops->major == 9,
      "DeepSeek style (1x128, 128x128) scaling only supported in CUDA for SM90")
  }
  // Only in cublasLt >= 12.9
  TORCH_CHECK_NOT_IMPLEMENTED(
    CUBLAS_VERSION >= 120900 && cublasLtGetVersion() >= 120900,
    "DeepSeek style (1x128, 128x128) scaling requires cublasLt >= 12.9"
  );
#endif
}

Tensor& _scaled_mnk4_blockwise(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    ScalingType scaling_type,
    const std::optional<Tensor>& bias,
    bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  scaled_blas::check_mnk4_support();
  TORCH_CHECK_VALUE(
      out.scalar_type() == kBFloat16 || out.scalar_type() == kHalf || out.scalar_type() == kFloat,
      "packed MNxK4 output dtype must be BFloat16, Float16, or Float32, got ", out.scalar_type());
  const auto packed_k = scaling_type == ScalingType::BlockWise1x32 ? 128 : 512;
  // Min block size 16, M/N padded to 4, K padded to 128 for 1x32 mode or 512 for 1x128 mode
  const auto expected_a_elems = 16 * ceil_div<int64_t>(mat_a.size(0), 4) * ceil_div<int64_t>(mat_a.size(1), packed_k);
  const auto expected_b_elems = 16 * ceil_div<int64_t>(mat_b.size(1), 4) * ceil_div<int64_t>(mat_b.size(0), packed_k);
  TORCH_CHECK_VALUE(
      scale_a.scalar_type() == kFloat8_e8m0fnu && scale_a.is_contiguous() && scale_a.numel() == expected_a_elems,
      "For packed MNxK4 scaling scale_a must be a contiguous float8_e8m0fnu tensor with ", expected_a_elems, " elements");
  TORCH_CHECK_VALUE(
      scale_b.scalar_type() == kFloat8_e8m0fnu && scale_b.is_contiguous() && scale_b.numel() == expected_b_elems,
      "For packed MNxK4 scaling scale_b must be a contiguous float8_e8m0fnu tensor with ", expected_b_elems, " elements");
  TORCH_CHECK_VALUE(
      reinterpret_cast<uintptr_t>(scale_a.const_data_ptr()) % 16 == 0,
      "For packed MNxK4 scaling scale_a must have a 16-byte aligned data pointer");
  TORCH_CHECK_VALUE(
      reinterpret_cast<uintptr_t>(scale_b.const_data_ptr()) % 16 == 0,
      "For packed MNxK4 scaling scale_b must have a 16-byte aligned data pointer");
  return _scaled_gemm(
      mat_a, mat_b, scale_a, scale_b, scaling_type, scaling_type, SwizzleType::SWIZZLE_MN_K4, SwizzleType::SWIZZLE_MN_K4, bias, use_fast_accum, out, epilogue);
}

Tensor&
_scaled_block1x128_block1x128(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const Tensor& scale_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          const bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {}) {
#ifndef USE_ROCM
  // Restrictions:
  // A, B are FP8, scales are fp32, shape K//128
  // As: [M x K // 128], stride: [1, M]
  // Bs: [N x K // 128], stride: [1, N]
  _check_deepseek_support();

  // check types
  TORCH_CHECK_VALUE(
    isFloat8Type(mat_a.scalar_type()) &&
    isFloat8Type(mat_b.scalar_type()),
    "mat_a and mat_b must be fp8 types, got: ", mat_a.scalar_type(), mat_b.scalar_type()
  );

  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1];
  const int64_t N = mat_b.sizes()[1];

  // scale_a shape
  TORCH_CHECK_VALUE(
    scale_a.size(0) == M &&
    scale_a.size(1) == ceil_div<int64_t>(K, 128) &&
    scale_a.scalar_type() == kFloat,
    "scale_a must have shape ", M, " x ", ceil_div<int64_t>(K, 128), " Float elements, got ", scale_a.sizes()
  );
  // scale_a stride
  TORCH_CHECK_VALUE(
    scale_a.stride(0) == 1 &&
    (
      scale_a.stride(1) == M ||
      (scale_a.size(1) == 1 && scale_a.stride(1) == 1)
    ),
    "scale_a strides must be (", 1, ", ", M, "); got: ", scale_a.strides()
  );

  // scale_b shape
  TORCH_CHECK_VALUE(
    scale_b.size(0) == N &&
    scale_b.size(1) == ceil_div<int64_t>(K, 128) &&
    scale_b.scalar_type() == kFloat,
    "scale_b must have shape ", N, " x ", ceil_div<int64_t>(K, 128), " Float elements, got ", scale_b.sizes()
  );
  // scale_b stride
  TORCH_CHECK_VALUE(
    scale_b.stride(0) == 1 &&
    (
      scale_b.stride(1) == N ||
      (
        scale_b.size(1) == 1 &&
        scale_b.stride(1) == 1
      )
    ),
    "scale_b strides must be (", 1, ", ", N, "); got: ", scale_b.strides()
  );

  auto scaling_choice_a = ScalingType::BlockWise1x128;
  auto scaling_choice_b = ScalingType::BlockWise1x128;

  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, epilogue);

  return out;
#else
  TORCH_CHECK_NOT_IMPLEMENTED(
    false,
    "1x128 and 128x128 scaling not available with ROCm"
  );
#endif
}

Tensor&
_scaled_block128x128_block1x128(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const Tensor& scale_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          const bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {}) {
#ifndef USE_ROCM
  // Restrictions:
  _check_deepseek_support();

  // A: [M, K], B: [K, N] are FP8, scales are fp32
  // As: [round_up(K // 128, 4), M // 128], stride: [M // 128, 1]
  // Bs: [N x K // 128], stride: [1, N]
  TORCH_CHECK_VALUE(
    isFloat8Type(mat_a.scalar_type()) &&
    isFloat8Type(mat_b.scalar_type()),
    "mat_a and mat_b must be fp8 types, got: ",  mat_a.scalar_type(), mat_b.scalar_type()
  );

  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1];
  const int64_t N = mat_b.sizes()[1];

  // scale_a shape
  TORCH_CHECK_VALUE(
    scale_a.size(0) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) &&
    scale_a.size(1) == ceil_div<int64_t>(M, 128) &&
    scale_a.scalar_type() == kFloat,
    "scale_a must have shape ", round_up<int64_t>(ceil_div<int64_t>(K, 128), 4), " x ",
      ceil_div<int64_t>(M, 128), " Float elements, got ", scale_a.sizes()
  );
  // scale_a stride
  TORCH_CHECK_VALUE(
    scale_a.stride(0) == 1 &&
    (
      scale_a.stride(1) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) ||
      (
        scale_a.size(1) == 1 &&
        scale_a.stride(1) == 1
      )
    ),
    "scale_a must have strides (1, ", round_up<int64_t>(ceil_div<int64_t>(K, 128), 4), "); got ", scale_a.strides()
  );

  // scale_b shape
  TORCH_CHECK_VALUE(
    scale_b.size(0) == N &&
    scale_b.size(1) == ceil_div<int64_t>(K, 128) &&
    scale_b.scalar_type() == kFloat,
    "scale_b must have shape ", N, " x ", ceil_div<int64_t>(K, 128), " Float elements, got ", scale_b.sizes()
  );
  // scale_b stride
  TORCH_CHECK_VALUE(
    scale_b.stride(0) == 1 &&
    (
      scale_b.stride(1) == N ||
      (
        scale_b.size(1) == 1 &&
        scale_b.stride(1) == 1
      )
    ),
    "scale_b must have strides (1, ", N, "); got ", scale_b.strides()
  );

  auto scaling_choice_a = ScalingType::BlockWise128x128;
  auto scaling_choice_b = ScalingType::BlockWise1x128;

  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, epilogue);

  return out;
#else
  TORCH_CHECK_NOT_IMPLEMENTED(
    false,
    "1x128 and 128x128 scaling not available with ROCm"
  );
#endif
}

Tensor&
_scaled_block1x128_block128x128(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const Tensor& scale_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          const bool use_fast_accum,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {}) {
#ifndef USE_ROCM
  // Restrictions:
  _check_deepseek_support();
  // A: [M, K], B: [K, N] are FP8, scales are fp32
  // As: [M x K // 128], stride: [1, M]
  // Bs: [round_up(K // 128, 4) x N // 128], stride: [1, N // 128]
  TORCH_CHECK_VALUE(
    isFloat8Type(mat_a.scalar_type()) &&
    isFloat8Type(mat_b.scalar_type()),
    "mat_a and mat_b must be fp8 types, got: ", mat_a.scalar_type(), mat_b.scalar_type()
  );

  int64_t M = mat_a.size(0);
  int64_t K = mat_a.size(1);
  int64_t N = mat_b.size(1);

  // scale_a shape
  TORCH_CHECK_VALUE(
    scale_a.size(0) == M &&
    scale_a.size(1) == ceil_div<int64_t>(K, 128) &&
    scale_a.scalar_type() == kFloat,
    "scale_a must have shape ", M, " x ", ceil_div<int64_t>(K, 128), " Float elements, got ", scale_a.sizes()
  );
  // scale_a stride
  TORCH_CHECK_VALUE(
    scale_a.stride(0) == 1 &&
    (
      scale_a.stride(1) == M ||
      (
        scale_a.size(1) == 1 &&
        scale_a.stride(1) == 1
      )
    ),
    "scale_a must have strides (1, ", M, "); got ", scale_a.strides()
  );
  // scale_b shape
  TORCH_CHECK_VALUE(
    scale_b.size(0) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) &&
    scale_b.size(1) == ceil_div<int64_t>(N, 128) &&
    scale_b.scalar_type() == kFloat,
    "scale_b must have shape ", round_up<int64_t>(ceil_div<int64_t>(K, 128), 4), " x ", ceil_div<int64_t>(N, 128), " Float elements, got ", scale_b.sizes()
  );
  // scale_b stride
  TORCH_CHECK_VALUE(
    scale_b.stride(0) == 1 &&
    (
      scale_b.stride(1) == round_up<int64_t>(ceil_div<int64_t>(K, 128), 4) ||
      (
        scale_b.size(1) == 1 &&
        scale_b.stride(1) == 1
      )
    ),
    "scale_b must have strides (1, ", round_up<int64_t>(ceil_div<int64_t>(K, 128), 4), "); got ", scale_b.strides()
  );

  auto scaling_choice_a = ScalingType::BlockWise1x128;
  auto scaling_choice_b = ScalingType::BlockWise128x128;

  _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, SwizzleType::NO_SWIZZLE, SwizzleType::NO_SWIZZLE, bias, use_fast_accum, out, epilogue);

  return out;
#else
  TORCH_CHECK_NOT_IMPLEMENTED(
    false,
    "1x128 and 128x128 scaling not available with ROCm"
  );
#endif
}

Tensor&
_scaled_mxfp8_mxfp8(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const SwizzleType swizzle_a,
          const Tensor& scale_b, const SwizzleType swizzle_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          Tensor& out,
          const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP8, scales are e8m0, A: shape K//32, B: K, N//32
  // Scales must be swizzled
  TORCH_CHECK_VALUE(isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()), "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());

#ifdef USE_ROCM
  check_mx_swizzle(mat_a, swizzle_a, swizzle_b);
  int64_t scale_a_elems, scale_b_elems;
  [[maybe_unused]] const char* scale_layout;
  if (swizzle_a == SwizzleType::SWIZZLE_128) {
    scale_a_elems = blockwise_1x32_numel_gfx1250(mat_a.size(0), mat_a.size(1));
    scale_b_elems = blockwise_1x32_numel_gfx1250(mat_b.size(1), mat_b.size(0));
    scale_layout = "SWIZZLE_128";
  } else if (swizzle_a == SwizzleType::SWIZZLE_32_8) {
    scale_a_elems = blockwise_1x32_numel_32_8(mat_a.size(0), mat_a.size(1));
    scale_b_elems = blockwise_1x32_numel_32_8(mat_b.size(1), mat_b.size(0));
    scale_layout = "SWIZZLE_32_8";
  } else {
    scale_a_elems = ceil_div<int64_t>(mat_a.size(0), 32) * mat_a.size(1);
    scale_b_elems = ceil_div<int64_t>(mat_b.size(1), 32) * mat_b.size(0);
    scale_layout = "NO_SWIZZLE";
  }
#else
  auto scale_a_elems = round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_a.size(1), 32), 4);
  auto scale_b_elems = round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_b.size(0), 32), 4);
  [[maybe_unused]] const char* scale_layout = "SWIZZLE_32_4_4";
#endif
  TORCH_CHECK_VALUE(scale_a_elems == scale_a.numel(),
         "For Blockwise scaling with ", scale_layout, " scale_a should have ", scale_a_elems, " elements, got: ", scale_a.numel());
  TORCH_CHECK_VALUE(scale_b_elems == scale_b.numel(),
         "For Blockwise scaling with ", scale_layout, " scale_b should have ", scale_b_elems, " elements, got: ", scale_b.numel());

#ifndef USE_ROCM
  TORCH_CHECK_VALUE(swizzle_a == SwizzleType::SWIZZLE_32_4_4, "scale_a must be swizzled to SWIZZLE_32_4_4 format");
  TORCH_CHECK_VALUE(swizzle_b == SwizzleType::SWIZZLE_32_4_4, "scale_b must be swizzled to SWIZZLE_32_4_4 format");
#endif

  TORCH_CHECK_VALUE(scale_a.is_contiguous() && scale_b.is_contiguous(),
        "For Blockwise scaling both scales should be contiguous");

  TORCH_CHECK_VALUE(out.scalar_type() == out_dtype, "expected out.scalar_type() to be ", out_dtype, ", but got ", out_dtype);

  auto scaling_choice_a = ScalingType::BlockWise1x32;
  auto scaling_choice_b = ScalingType::BlockWise1x32;

#ifdef USE_ROCM
#if ROCM_VERSION >= 70000
  check_blockwise_e8m0fnu_arch_supported();

  check_mx_problem_size(mat_a.size(0), mat_b.size(1), mat_a.size(1), swizzle_a, mat_a.scalar_type());

  TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16 ||
              out.scalar_type() == ScalarType::Half,
              "Block-wise scaling only supports BFloat16 or Half output types");
  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, swizzle_a, swizzle_b, bias, false /* use_fast_accum */, out, epilogue);
#else
    TORCH_CHECK_NOT_IMPLEMENTED(false, "Block-wise scaling for Float8_e8m0fnu requires ROCm 7.0 or later");
#endif
#else
  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, swizzle_a, swizzle_b, bias, false /* use_fast_accum */, out, epilogue);
#endif
}

void
_check_mxfp4_support() {
#ifndef USE_ROCM
  auto dprops = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK_NOT_IMPLEMENTED(
    dprops->major == 10 || dprops->major == 11,
    "MXFP4 scaling only supported in CUDA on devices with compute capability 10.x or 11.x"
  );
#endif
}


Tensor&
_scaled_mxfp4_mxfp4(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const SwizzleType swizzle_a,
          const Tensor& scale_b, const SwizzleType swizzle_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          Tensor& out) {
#if defined(_WIN32) || (!defined(USE_ROCM) && !defined(USE_MSLK))
  TORCH_CHECK_NOT_IMPLEMENTED(false, "MXFP4 scaling supported on ROCM and CUDA+FBGEMM_GENAI only");
#else
  _check_mxfp4_support();
  // Restrictions:
  // A, B are FP4, scales are e8m0, A: shape K//32, B: K, N//32
  TORCH_CHECK_VALUE(mat_a.scalar_type() == at::kFloat4_e2m1fn_x2 && mat_b.scalar_type() == at::kFloat4_e2m1fn_x2, "mat_a and mat_b must be fp4 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());

  // Packed FP4 format means actual-K = 2 * reported-K -- adjust
  auto K_multiplier = 2;
#ifdef USE_ROCM
  // AMD
  check_mx_swizzle(mat_a, swizzle_a, swizzle_b);
  int64_t scale_a_elems, scale_b_elems;
  [[maybe_unused]] const char* scale_layout;
  if (swizzle_a == SwizzleType::SWIZZLE_128) {
    scale_a_elems = blockwise_1x32_numel_gfx1250(mat_a.size(0), K_multiplier * mat_a.size(1));
    scale_b_elems = blockwise_1x32_numel_gfx1250(mat_b.size(1), K_multiplier * mat_b.size(0));
    scale_layout = "SWIZZLE_128";
  } else if (swizzle_a == SwizzleType::SWIZZLE_32_8) {
    scale_a_elems = blockwise_1x32_numel_32_8(mat_a.size(0), K_multiplier * mat_a.size(1));
    scale_b_elems = blockwise_1x32_numel_32_8(mat_b.size(1), K_multiplier * mat_b.size(0));
    scale_layout = "SWIZZLE_32_8";
  } else {
    scale_a_elems = ceil_div<int64_t>(K_multiplier * mat_a.size(0), 32) * mat_a.size(1);
    scale_b_elems = ceil_div<int64_t>(K_multiplier * mat_b.size(1), 32) * mat_b.size(0);
    scale_layout = "NO_SWIZZLE";
  }
#else
  // NVIDIA
  auto scale_a_elems = round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(K_multiplier * mat_a.size(1), 32), 4);
  auto scale_b_elems = round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(K_multiplier * mat_b.size(0), 32), 4);
  [[maybe_unused]] const char* scale_layout = "SWIZZLE_32_4_4";
#endif
  TORCH_CHECK_VALUE(scale_a_elems == scale_a.numel(),
         "For Blockwise scaling with ", scale_layout, " scale_a should have ", scale_a_elems, " elements, got: ", scale_a.numel());
  TORCH_CHECK_VALUE(scale_b_elems == scale_b.numel(),
         "For Blockwise scaling with ", scale_layout, " scale_b should have ", scale_b_elems, " elements, got: ", scale_b.numel());

#ifndef USE_ROCM
  // NVIDIA
  TORCH_CHECK_VALUE(swizzle_a == SwizzleType::SWIZZLE_32_4_4, "scale_a must be swizzled to SWIZZLE_32_4_4 format");
  TORCH_CHECK_VALUE(swizzle_b == SwizzleType::SWIZZLE_32_4_4, "scale_b must be swizzled to SWIZZLE_32_4_4 format");
#endif

  TORCH_CHECK_VALUE(scale_a.is_contiguous() && scale_b.is_contiguous(),
        "For Blockwise scaling both scales should be contiguous");

  TORCH_CHECK_VALUE(out.scalar_type() == out_dtype, "expected out.scalar_type() to be ", out_dtype, ", but got ", out.scalar_type());

#ifdef USE_ROCM
  // AMD
  auto scaling_choice_a = ScalingType::BlockWise1x32;
  auto scaling_choice_b = ScalingType::BlockWise1x32;

#if ROCM_VERSION >= 70000
  check_blockwise_e8m0fnu_arch_supported();

  check_mx_problem_size(mat_a.size(0), mat_b.size(1), K_multiplier * mat_a.size(1), swizzle_a, mat_a.scalar_type());

  TORCH_CHECK_VALUE(out.scalar_type() == ScalarType::BFloat16 ||
              out.scalar_type() == ScalarType::Half,
              "Block-wise scaling only supports BFloat16 or Half output types");
#endif

  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, swizzle_a, swizzle_b, bias, false /* use_fast_accum */, out);
#else
  // NVIDIA: cuBLASLt has no MXFP4 kernel, so this path uses MSLK's f4f4bf16,
  // which writes row-major bf16 into out.data_ptr() and has no bias epilogue.
  TORCH_CHECK_VALUE(out_dtype == ScalarType::BFloat16,
      "MXFP4 scaled_mm on CUDA only supports bfloat16 output, got ", out_dtype);
  TORCH_CHECK_VALUE(!bias.has_value(), "MXFP4 scaled_mm on CUDA does not support bias");
  TORCH_CHECK_VALUE(out.is_contiguous(), "MXFP4 scaled_mm on CUDA requires a contiguous output tensor");
  mslk::gemm::f4f4bf16(
      mat_a,
      mat_b.transpose(-2, -1),
      scale_a,
      scale_b,
      out,
      std::nullopt /* global_scale */
  );
  return out;
#endif
#endif
}

Tensor&
_scaled_nvfp4_nvfp4(
          const Tensor& mat_a, const Tensor& mat_b,
          const Tensor& scale_a, const SwizzleType swizzle_a,
          const Tensor& scale_b, const SwizzleType swizzle_b,
          const std::optional<Tensor>& bias,
          const c10::ScalarType out_dtype,
          Tensor& out,
          const std::optional<Tensor>& global_scale_a = std::nullopt,
          const std::optional<Tensor>& global_scale_b = std::nullopt,
          const ScaledGemmEpilogue& epilogue = {}) {
  std::optional<Tensor> alpha = std::nullopt;
  // Note: "Or" here means that if only one scale is passed, we check for the other. Otherwise,
  //       if this is "And" we would silently do nothing in the case where one global scale is
  //       passed and not the other.
  if (global_scale_a.has_value() || global_scale_b.has_value()) {
    TORCH_CHECK_VALUE(global_scale_a.has_value(),
        "For two-level-scaled NVFP4, global_scale_a must have a value");
    TORCH_CHECK_VALUE(global_scale_b.has_value(),
        "For two-level-scaled NVFP4, global_scale_b must have a value");
    alpha = global_scale_a.value().mul(global_scale_b.value());
  }
  // A and B are packed fp4. The block scales are e4m3 with one value per 16
  // unpacked K elements, so the packed K is doubled when counting scales.
  TORCH_CHECK_VALUE(mat_a.scalar_type() == at::kFloat4_e2m1fn_x2 && mat_b.scalar_type() == at::kFloat4_e2m1fn_x2, "mat_a and mat_b must be fp4 types, got: ",
      mat_a.scalar_type(), mat_b.scalar_type());
  int64_t scale_a_elems = 0;
  int64_t scale_b_elems = 0;
#ifdef USE_ROCM
  TORCH_CHECK_NOT_IMPLEMENTED(
      is_gfx1250_nvfp4(),
      "NVFP4 scaling is only supported on gfx1250/gfx1250-strict with ROCm 10.0 or above");
  TORCH_CHECK_VALUE(
      out_dtype == at::kBFloat16 || out_dtype == at::kHalf,
      "NVFP4 scaled_mm only supports bf16 or fp16 output, got ", out_dtype);
  TORCH_CHECK_NOT_IMPLEMENTED(
      swizzle_a == SwizzleType::SWIZZLE_128 && swizzle_b == SwizzleType::SWIZZLE_128,
      "gfx1250/gfx1250-strict NVFP4 block scaling requires SWIZZLE_128 scales. "
      "Pass swizzle_a=swizzle_b=SwizzleType.SWIZZLE_128 and scales in the gfx1250/gfx1250-strict order.");
  const int64_t k_unpacked_a = mat_a.size(1) * 2;
  const int64_t k_unpacked_b = mat_b.size(0) * 2;
  // gfx1250 NVFP4 requires even M and N and K % 16.
  // The shared v2 path still requires N % 16.
  TORCH_CHECK_VALUE(
      mat_a.size(0) % 2 == 0 && mat_b.size(1) % 2 == 0 &&
          k_unpacked_a % 16 == 0 && k_unpacked_a == k_unpacked_b,
      "gfx1250 NVFP4 requires even M and N and K a multiple of 16, got mat_a=(",
      mat_a.size(0), "x", k_unpacked_a, "), mat_b=(", k_unpacked_b, "x", mat_b.size(1), ")");
  scale_a_elems = blockwise_1x16_numel_gfx1250(mat_a.size(0), k_unpacked_a);
  scale_b_elems = blockwise_1x16_numel_gfx1250(mat_b.size(1), k_unpacked_b);
#else
  TORCH_CHECK_VALUE(swizzle_a == SwizzleType::SWIZZLE_32_4_4, "scale_a must be swizzled to SWIZZLE_32_4_4 format");
  TORCH_CHECK_VALUE(swizzle_b == SwizzleType::SWIZZLE_32_4_4, "scale_b must be swizzled to SWIZZLE_32_4_4 format");
  scale_a_elems = round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_a.size(1) * 2, 16), 4);
  scale_b_elems = round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_b.size(0) * 2, 16), 4);
#endif
  TORCH_CHECK_VALUE(scale_a_elems == scale_a.numel(),
         "For Blockwise scaling scale_a should have ", scale_a_elems, " elements, got: ", scale_a.numel());
  TORCH_CHECK_VALUE(scale_b_elems == scale_b.numel(),
         "For Blockwise scaling scale_b should have ", scale_b_elems, " elements, got: ", scale_b.numel());
  TORCH_CHECK_VALUE(scale_a.is_contiguous() && scale_b.is_contiguous(),
        "For Blockwise scaling both scales should be contiguous");

#ifdef USE_ROCM
  if (alpha.has_value()) {
    // TBD: keep this product on device and pass it as the GEMM alpha pointer
    // (device pointer mode) instead of copying it to a host scalar.
    alpha = at::scalar_tensor(alpha->item<float>(), at::TensorOptions().dtype(at::kFloat));
  }
#endif

  auto scaling_choice_a = ScalingType::BlockWise1x16;
  auto scaling_choice_b = ScalingType::BlockWise1x16;
  return _scaled_gemm(mat_a, mat_b, scale_a, scale_b, scaling_choice_a, scaling_choice_b, swizzle_a, swizzle_b, bias, false /* use_fast_accum */, out, epilogue, std::nullopt, alpha);
}

void check_swizzle_lengths(ScaledGemmImplementation impl,
                           std::vector<SwizzleType>& swizzle_a,
                           std::vector<SwizzleType>& swizzle_b) {
  // Store implementations that care about swizzling, and how many swizzle arguments
  // they have to have
  // NOTE(slayton): auto here is unable to deduce the correct type..
  std::array<std::tuple<ScaledGemmImplementation, unsigned int>, 6> swizzled_impl = {{
    // {implementation, # required arguments}
    {ScaledGemmImplementation::MXFP8_MXFP8, 1},
    {ScaledGemmImplementation::NVFP4_NVFP4, 2},
    {ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE, 1},
    {ScaledGemmImplementation::MXFP4_MXFP4, 1},
    {ScaledGemmImplementation::MNK4_1x32_1x32, 1},
    {ScaledGemmImplementation::MNK4_1x128_1x128, 1}
  }};

  // Check implementations that consume swizzle metadata.
  for (auto [check_impl, num_args] : swizzled_impl) {
    if (impl != check_impl) {
      continue;
    }
#ifdef USE_ROCM
    if (
        check_impl == ScaledGemmImplementation::NVFP4_NVFP4 ||
        check_impl == ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE) {
      const bool two_level = check_impl == ScaledGemmImplementation::NVFP4_NVFP4;
      const size_t n = two_level ? 2 : 1;
      TORCH_CHECK_VALUE(
          swizzle_a.size() == n && swizzle_b.size() == n,
          "For ROCM NVFP4 gemm, swizzle_a and swizzle_b must each have ", n,
          " value", n == 1 ? "" : "s", ", got ", swizzle_a.size(), " and ", swizzle_b.size());
      // Same rejection as the v2 validator, for callers that skip meta.
      TORCH_CHECK_NOT_IMPLEMENTED(
          swizzle_a[0] == SwizzleType::SWIZZLE_128 && swizzle_b[0] == SwizzleType::SWIZZLE_128,
          "NVFP4 block scaling on ROCm requires gfx1250/gfx1250-strict with ROCm 10.0 and SWIZZLE_128 scales. "
          "Pass swizzle_a=swizzle_b=SwizzleType.SWIZZLE_128 and scales in the gfx1250/gfx1250-strict order.");
      if (two_level) {
        TORCH_CHECK_VALUE(
            swizzle_a[1] == SwizzleType::NO_SWIZZLE && swizzle_b[1] == SwizzleType::NO_SWIZZLE,
            "For ROCM NVFP4 gemm, the tensorwise scale swizzle must be NO_SWIZZLE");
      }
      break;
    }
    if (
        check_impl != ScaledGemmImplementation::MXFP8_MXFP8 &&
        check_impl != ScaledGemmImplementation::MXFP4_MXFP4) {
      break;
    }
    TORCH_CHECK_VALUE(
        swizzle_a.size() == 1 && swizzle_b.size() == 1,
        "For ROCM MX gemm, swizzle_a and swizzle_b must each have 1 value, got ",
        swizzle_a.size(),
        " and ",
        swizzle_b.size());
    // Arch support for SWIZZLE_32_8 is checked by the per-impl functions.
    TORCH_CHECK_VALUE(
        (swizzle_a[0] == SwizzleType::NO_SWIZZLE || swizzle_a[0] == SwizzleType::SWIZZLE_32_8 ||
            swizzle_a[0] == SwizzleType::SWIZZLE_128) &&
            swizzle_a[0] == swizzle_b[0],
        "For ROCM MX gemm, swizzle_a and swizzle_b must both be NO_SWIZZLE, SWIZZLE_32_8, or SWIZZLE_128");
#else
    TORCH_CHECK_VALUE(
        swizzle_a.size() == num_args,
        "swizzle_a must have ",
        num_args,
        " value",
        num_args == 1 ? "" : "s",
        ", got ",
        swizzle_a.size());
    TORCH_CHECK_VALUE(
        swizzle_b.size() == num_args,
        "swizzle_b must have ",
        num_args,
        " value",
        num_args == 1 ? "" : "s",
        ", got ",
        swizzle_b.size());
#endif

    // No need to check anything else
    break;
  }
}

// Shared v2 implementation for scaled_mm and scaled_addmm. The accumulator
// path is limited to recipes that execute through cuBLASLt.
void scaled_mm_cuda_v2_impl(
          const Tensor& mat_a, const Tensor& mat_b,
          const at::ITensorListRef& scale_a_list,
          IntArrayRef scale_recipe_a,
          IntArrayRef swizzle_a,
          const at::ITensorListRef& scale_b_list,
          IntArrayRef scale_recipe_b,
          IntArrayRef swizzle_b,
          const std::optional<Tensor>& bias,
          bool use_fast_accum,
          const Tensor& out,
          const std::optional<Tensor>& accumulator,
          const Scalar& beta,
          const Scalar& alpha) {
  const char* op_name = accumulator ? "torch._scaled_addmm" : "torch._scaled_mm";
  bool allowed_device = scaled_mm_arch_allowed();
  TORCH_CHECK_NOT_IMPLEMENTED(
      allowed_device,
      op_name,
      " is only supported on CUDA devices with compute capability >= 9.0 or 8.9, or ROCm MI300+");
#ifdef USE_ROCM
  TORCH_CHECK_NOT_IMPLEMENTED(
      !accumulator.has_value(), op_name, " is not implemented for ROCm");
#endif
  if (accumulator) {
    // Layout was validated by the meta function; cuBLASLt additionally needs
    // a 16-byte aligned C pointer, which in-place callers can violate.
    TORCH_CHECK_VALUE(
        reinterpret_cast<uintptr_t>(accumulator->const_data_ptr()) % 16 == 0,
        "input data pointer must be 16-byte aligned");
    TORCH_CHECK_VALUE(
        !accumulator->is_neg(), "input must not be a negative view");
  }

  // Materialize the scale lists so the existing acceptance helpers (which
  // take ArrayRef<Tensor>) work unchanged.
  std::vector<Tensor> scale_a(scale_a_list.begin(), scale_a_list.end());
  std::vector<Tensor> scale_b(scale_b_list.begin(), scale_b_list.end());
  ArrayRef<Tensor> scale_a_ref(scale_a);
  ArrayRef<Tensor> scale_b_ref(scale_b);

  // If any of M, K, N is 0 - return early (the float8/float4 gemm kernels
  // do not support this case). The output has already been sized by the
  // structured-op meta function; we only need to zero-fill when K=0.
  // scaled_addmm still owes `beta * input` for empty shapes, so it handles
  // this case together with alpha == 0 after recipe validation below.
  if (!accumulator &&
      (mat_a.size(0) == 0 || mat_a.size(1) == 0 || mat_b.size(1) == 0)) {
    if (mat_a.size(1) == 0) {
      const_cast<Tensor&>(out).zero_();
    }
    return;
  }

  // Handle fp4 packed-K dimension
  int K_multiplier = (mat_a.scalar_type() == ScalarType::Float4_e2m1fn_x2) ? 2 : 1;

  TORCH_CHECK_VALUE(
      K_multiplier * mat_a.sizes()[1] % 16 == 0,
      "Expected trailing dimension of mat1 to be divisible by 16 ",
      "but got mat1 shape: (",
      mat_a.sizes()[0],
      "x",
      K_multiplier * mat_a.sizes()[1],
      ").");
  TORCH_CHECK_VALUE(K_multiplier * mat_b.sizes()[0] % 16 == 0 && mat_b.sizes()[1] % 16 == 0, "mat2 shape (", mat_b.sizes()[0], "x",
       mat_b.sizes()[1], ") must be divisible by 16");

  TORCH_CHECK_VALUE(isFloat8Type(mat_a.scalar_type()) || mat_a.scalar_type() == ScalarType::Float4_e2m1fn_x2,
      "Expected mat_a to be Float8 or Float4_x2 matrix got ", mat_a.scalar_type());
  TORCH_CHECK_VALUE(isFloat8Type(mat_b.scalar_type()) || mat_b.scalar_type() == ScalarType::Float4_e2m1fn_x2,
      "Expected mat_b to be Float8 or Float4_x2 matrix got ", mat_b.scalar_type());
#ifndef USE_ROCM
  // Type restrictions imposed by CuBLASLt as of CUDA-12.1
  TORCH_CHECK_VALUE(mat_a.scalar_type() != ScalarType::Float8_e5m2 || mat_b.scalar_type() != ScalarType::Float8_e5m2,
        "Multiplication of two Float8_e5m2 matrices is not supported");
#endif
  if (use_fast_accum) {
    TORCH_CHECK_VALUE(mat_a.scalar_type() != ScalarType::Float4_e2m1fn_x2 && mat_b.scalar_type() != ScalarType::Float4_e2m1fn_x2, "`use_fast_accum` is not supported when `mat_a` or `mat_b` tensors have the `Float4_e2m1fn_x2` dtype.");
  }
#ifdef USE_ROCM
  if (mat_a.scalar_type() == ScalarType::Float4_e2m1fn_x2 || mat_b.scalar_type() == ScalarType::Float4_e2m1fn_x2) {
    TORCH_CHECK_NOT_IMPLEMENTED(ROCM_VERSION >= 70000,
        "Float4_e2m1fn_x2 is only supported for ROCm 7.0 and above");
  }
  if (mat_a.scalar_type() == ScalarType::Float8_e5m2 || mat_b.scalar_type() == ScalarType::Float8_e5m2) {
    TORCH_CHECK_NOT_IMPLEMENTED(ROCM_VERSION >= 60500,
        "Float8_e5m2 is only supported for ROCm 6.5 and above");
  }
  if (mat_a.scalar_type() == ScalarType::Float8_e4m3fn || mat_b.scalar_type() == ScalarType::Float8_e4m3fn) {
    TORCH_CHECK_NOT_IMPLEMENTED(ROCM_VERSION >= 60500,
        "Float8_e4m3fn is only supported for ROCm 6.5 and above");
  }
#endif
  if (bias.has_value()) {
    TORCH_CHECK_VALUE(out.scalar_type() != kFloat,
        "Bias is not supported when out_dtype is set to Float32");

    TORCH_CHECK_VALUE(bias->scalar_type() == ScalarType::BFloat16 ||
                bias->scalar_type() == ScalarType::Half,
        "Bias must be BFloat16 or Half, but got ", bias->scalar_type());

    TORCH_CHECK_VALUE((out.scalar_type() != kFloat &&
                 out.scalar_type() != ScalarType::BFloat16) ||
                bias->scalar_type() == ScalarType::BFloat16,
        "Bias must be BFloat16 to compute ", out.scalar_type(),
        " output, but got ", bias->scalar_type());

    TORCH_CHECK_VALUE(out.scalar_type() != ScalarType::Half ||
                bias->scalar_type() == ScalarType::Half,
        "Bias must be Float16 to compute ", out.scalar_type(),
        " output, but got ", bias->scalar_type());
  }
  {
    auto bias_ = bias.has_value() ? *bias : Tensor();
    auto global_scale_a = scale_a.size() > 1 ? scale_a[1] : Tensor();
    auto global_scale_b = scale_b.size() > 1 ? scale_b[1] : Tensor();
    auto accumulator_ = accumulator.value_or(Tensor());

    // NOLINTNEXTLINE(*c-array*)
    TensorArg targs[]{{out, "out", 0}, {mat_a, "mat_a", 1}, {mat_b, "mat_b", 2},
                      {bias_, "bias", 3}, {scale_a[0], "scale_a", 4}, {scale_b[0], "scale_b", 5},
                      {global_scale_a, "global_scale_a", 6}, {global_scale_b, "global_scale_b", 7},
                      {accumulator_, "input", 8}};
    checkAllSameGPU(__func__, targs);
  }

  auto out_dtype_ = out.scalar_type();
  Tensor& out_mut = const_cast<Tensor&>(out);

  // Conversion of implicitly-defined enums to explicit
  auto scale_recipe_a_enum = convert_int_to_enum<ScalingType>(scale_recipe_a);
  auto swizzle_a_enum = convert_int_to_enum<SwizzleType>(swizzle_a);
  auto scale_recipe_b_enum = convert_int_to_enum<ScalingType>(scale_recipe_b);
  auto swizzle_b_enum = convert_int_to_enum<SwizzleType>(swizzle_b);

  // at this point we can start working out what we want to be doing
  // Try to do as few steps as possible.
  // NOTE: support is deliberately sparse, can explicitly enumerate all combinations allowed.
  // Do this via a list of defined (name, acceptance, concrete_impl) tuples.
  ScaledGemmImplementation gemm_impl = scaled_blas::find_scaled_gemm_impl(
      scale_kernel_dispatch,
      mat_a.scalar_type(),
      scale_recipe_a_enum,
      scale_a_ref,
      swizzle_a_enum,
      mat_b.scalar_type(),
      scale_recipe_b_enum,
      scale_b_ref,
      swizzle_b_enum);
  TORCH_CHECK_VALUE(
    gemm_impl != ScaledGemmImplementation::NONE,
    "Invalid scaling configuration.\n"
    "- For TensorWise scaling, a and b should be float8, scales should be float and singletons.\n"
    "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (", mat_a.size(0), ", 1) and scale_b should be (1, ", mat_b.size(1), "), and both should be contiguous.\n"
    "- For BlockWise 1x128 scaling, a and b should be float8, scales should be float, scale_a should be (", mat_a.size(0), ", ", ceil_div<int64_t>(mat_a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(mat_b.size(0), 128), ", ", mat_b.size(1), "), and both should be outer-dim-major.\n"
    "- For BlockWise 128x128 scaling, a and b should be float8, scales should be float, scale_a should be (", ceil_div<int64_t>(mat_a.size(0), 128), ", ", ceil_div<int64_t>(mat_a.size(1), 128), ") and scale_b should be (", ceil_div<int64_t>(mat_b.size(0), 128), ", ", ceil_div<int64_t>(mat_b.size(1), 128), "), and both should be near-inner-dim-major (with 16-byte aligned strides).\n"
    "- For Blockwise 1x32 scaling, a and b should be float8, scales should be float8_e8m0fnu, scale_a should have ", round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_a.size(1), 32), 4), " elements and scale_b should have ", round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_b.size(0), 32), 4), " elements, and both should be contiguous.\n"
    "- For Blockwise 1x16 scaling, a and b should be float4 (packed 2x), scales should be float8_e4m3fn, scale_a should have ", round_up<int64_t>(mat_a.size(0), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_a.size(1) * 2, 16), 4), " elements and scale_b should have ", round_up<int64_t>(mat_b.size(1), 128) * round_up<int64_t>(ceil_div<int64_t>(mat_b.size(0) * 2, 16), 4), " elements, and both should be contiguous.\n"
    "- For BlockWise1x32 or BlockWise1x128 packed MNxK4 scaling, a and b should be float8 and both scales should be contiguous float8_e8m0fnu tensors with SWIZZLE_MN_K4.\n"
    "Got mat_a.dtype()=", mat_a.scalar_type(), ", scale_a[0].dtype()=", scale_a[0].scalar_type(), ", scale_a[0].size()=", scale_a[0].sizes(), ", scale_a[0].stride()=", scale_a[0].strides(), ", ",
    "mat_b.dtype()=", mat_b.scalar_type(), ", scale_b[0].dtype()=", scale_b[0].scalar_type(), ", scale_b[0].size()=", scale_b[0].sizes(), " and scale_b[0].stride()=", scale_b[0].strides()
  );

  check_swizzle_lengths(gemm_impl, swizzle_a_enum, swizzle_b_enum);

  ScaledGemmEpilogue epilogue;
  if (accumulator) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        gemm_impl != ScaledGemmImplementation::MXFP4_MXFP4,
        op_name,
        " does not support the selected non-cuBLAS implementation");
    if (gemm_impl == ScaledGemmImplementation::ROWWISE_ROWWISE) {
      TORCH_CHECK_NOT_IMPLEMENTED(
          rowwise_uses_cublas(scale_a[0], scale_b[0]),
          op_name,
          " does not support the row-wise CUTLASS fallback");
    }
    if (gemm_impl == ScaledGemmImplementation::BLOCK_128x128_1x128 ||
        gemm_impl == ScaledGemmImplementation::BLOCK_1x128_128x128 ||
        gemm_impl == ScaledGemmImplementation::BLOCK_1x128_1x128) {
      _check_deepseek_support();
    }
    if (gemm_impl == ScaledGemmImplementation::MNK4_1x32_1x32 ||
        gemm_impl == ScaledGemmImplementation::MNK4_1x128_1x128) {
      scaled_blas::check_mnk4_support();
    }
    epilogue.beta = beta.to<float>();
    epilogue.alpha = alpha.to<float>();
    if (mat_a.size(0) == 0 || mat_a.size(1) == 0 ||
        mat_b.size(1) == 0 || epilogue.alpha == 0.0f) {
      if (epilogue.beta == 0.0f) {
        out_mut.zero_();
      } else {
        at::mul_out(out_mut, *accumulator, beta);
      }
      return;
    }
    if (epilogue.beta != 0.0f) {
      epilogue.accumulator = accumulator;
    }
  }

  // dispatch to appropriate lower-level calls for error checking & execution
  if (gemm_impl == ScaledGemmImplementation::TENSORWISE_TENSORWISE) {
    _scaled_tensorwise_tensorwise(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::ROWWISE_ROWWISE) {
    _scaled_rowwise_rowwise(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::BLOCK_128x128_1x128) {
    _scaled_block128x128_block1x128(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::BLOCK_1x128_128x128) {
    _scaled_block1x128_block128x128(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::BLOCK_1x128_1x128) {
    _scaled_block1x128_block1x128(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MNK4_1x32_1x32) {
    _scaled_mnk4_blockwise(mat_a, mat_b, scale_a[0], scale_b[0], ScalingType::BlockWise1x32, bias, use_fast_accum, out_mut, epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MNK4_1x128_1x128) {
    _scaled_mnk4_blockwise(mat_a, mat_b, scale_a[0], scale_b[0], ScalingType::BlockWise1x128, bias, use_fast_accum, out_mut, epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MXFP8_MXFP8) {
    _scaled_mxfp8_mxfp8(mat_a, mat_b, scale_a[0], swizzle_a_enum[0], scale_b[0], swizzle_b_enum[0], bias, out_dtype_, out_mut, epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::NVFP4_NVFP4) {
    _scaled_nvfp4_nvfp4(
        mat_a,
        mat_b,
        scale_a[0],
        swizzle_a_enum[0],
        scale_b[0],
        swizzle_b_enum[0],
        bias,
        out_dtype_,
        out_mut,
        scale_a[1],
        scale_b[1],
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE) {
    _scaled_nvfp4_nvfp4(
        mat_a,
        mat_b,
        scale_a[0],
        swizzle_a_enum[0],
        scale_b[0],
        swizzle_b_enum[0],
        bias,
        out_dtype_,
        out_mut,
        std::nullopt,
        std::nullopt,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MXFP4_MXFP4) {
    _scaled_mxfp4_mxfp4(mat_a, mat_b, scale_a[0], swizzle_a_enum[0], scale_b[0], swizzle_b_enum[0], bias, out_dtype_, out_mut);
  } else {
    TORCH_CHECK_VALUE(false, "Invalid state - found an implementation, but not really");
  }

}

} // namespace

// V2: Computes matrix multiply + bias while applying scaling to input and output matrices.
// Shape inference + output allocation happens in TORCH_META_FUNC(_scaled_mm_v2);
// this impl handles dtype/recipe/swizzle validation and kernel dispatch.
TORCH_IMPL_FUNC(_scaled_mm_cuda_v2_out)(
          const Tensor& mat_a, const Tensor& mat_b,
          const at::ITensorListRef& scale_a_list,
          IntArrayRef scale_recipe_a,
          IntArrayRef swizzle_a,
          const at::ITensorListRef& scale_b_list,
          IntArrayRef scale_recipe_b,
          IntArrayRef swizzle_b,
          at::OptionalTensorRef bias,
          std::optional<c10::ScalarType> out_dtype,
          IntArrayRef contraction_dim,
          bool use_fast_accum,
          const Tensor& out) {
  std::optional<Tensor> bias_opt = bias.has_value()
      ? std::optional<Tensor>{*bias}
      : std::nullopt;
  scaled_mm_cuda_v2_impl(
      mat_a,
      mat_b,
      scale_a_list,
      scale_recipe_a,
      swizzle_a,
      scale_b_list,
      scale_recipe_b,
      swizzle_b,
      bias_opt,
      use_fast_accum,
      out,
      std::nullopt,
      Scalar(0),
      Scalar(1));
}

TORCH_IMPL_FUNC(_scaled_addmm_cuda_out)(
          const Tensor& self,
          const Tensor& mat1,
          const Tensor& mat2,
          const at::ITensorListRef& scale_a,
          IntArrayRef recipe_a,
          IntArrayRef swizzle_a,
          const at::ITensorListRef& scale_b,
          IntArrayRef recipe_b,
          IntArrayRef swizzle_b,
          IntArrayRef contraction_dim,
          const Scalar& beta,
          const Scalar& alpha,
          bool use_fast_accum,
          const Tensor& out) {
  scaled_mm_cuda_v2_impl(
      mat1,
      mat2,
      scale_a,
      recipe_a,
      swizzle_a,
      scale_b,
      recipe_b,
      swizzle_b,
      std::nullopt,
      use_fast_accum,
      out,
      std::optional<Tensor>{self},
      beta,
      alpha);
}

} // namespace at::native
