#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/BlasBackend.h>
#include <ATen/WrapDimUtilsMulti.h>
#include <ATen/ceil_div.h>
#include <ATen/native/LinearAlgebraUtils.h>
#include <ATen/native/Resize.h>
#include <ATen/native/ScaledBlasUtils.h>
#include <ATen/native/mkldnn/xpu/detail/oneDNN.h>
#include <ATen/native/xpu/Blas.h>
#include <torch/library.h>
#include <functional>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_addmm_activation_native.h>
#include <ATen/ops/_efficientzerotensor.h>
#include <ATen/ops/_scaled_addmm_native.h>
#include <ATen/ops/_scaled_mm_native.h>
#include <ATen/ops/_scaled_mm_v2_native.h>
#include <ATen/ops/_unsafe_view_native.h>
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
#include <ATen/ops/ones.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/scalar_tensor_native.h>
#include <ATen/ops/vdot_native.h>
#endif

namespace at::native {

using at::blas::ScalingType;
using at::blas::SwizzleType;

namespace {
/*
 * Scaling Type Determination (XPU):
 * -------------------------------------------
 * Most scale tensors are float32. The exceptions are BlockWise1x32
 * (MXFP8/MXFP4 microscaling), whose scales are Float8_e8m0fnu, and
 * BlockWise1x16 (NVFP4), whose scales are Float8_e4m3fn.
 * API shapes match CUDA for portability (Same shape [n, k], but strides may
 * differ). CUDA uses col-major because of swizzling purpose, but XPU expects
 * row-major order for oneDNN.
 *
 * For matrix A [M, K] and scale_a:
 *   - TensorWise:      scale_a is a singleton (numel==1)
 *   - RowWise:         scale_a has shape [M, 1]
 *   - BlockWise1x128:  scale_a has shape [M, K//128]
 *   - BlockWise1x32:   scale_a has shape [M, K//32]   (MXFP8/MXFP4)
 *   - BlockWise1x16:   scale_a has shape [M, K//16]   (NVFP4)
 *   - BlockWise128x128: scale_a has shape [M//128, K//128]
 *
 * For matrix B [K, N] and scale_b:
 *   - TensorWise:      scale_b is a singleton (numel==1)
 *   - RowWise:         scale_b has shape [1, N]
 *   - BlockWise1x128:  scale_b has shape [K//128, N]
 *   - BlockWise1x32:   scale_b has shape [K//32, N]   (MXFP8/MXFP4)
 *   - BlockWise1x16:   scale_b has shape [K//16, N]   (NVFP4)
 *   - BlockWise128x128: scale_b has shape [K//128, N//128]
 *
 * Supported (A, B) scaling combinations:
 *   - (TensorWise, TensorWise)
 *   - (RowWise, RowWise)
 *   - (BlockWise128x128, BlockWise1x128)  -- DeepSeek-style
 *   - (BlockWise1x128, BlockWise128x128)
 *   - (BlockWise1x128, BlockWise1x128)
 *   - (BlockWise1x32, BlockWise1x32)      -- MXFP8/MXFP4 microscaling
 *   - (BlockWise1x16, BlockWise1x16)      -- NVFP4
 */

bool is_tensorwise_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return at::isFloat8Type(t.scalar_type()) &&
      scale.scalar_type() == at::kFloat && scale.numel() == 1;
}

bool is_rowwise_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return (
      at::isFloat8Type(t.scalar_type()) && scale.scalar_type() == at::kFloat &&
      scale.dim() == 2 && scale.size(0) == t.size(0) && scale.size(1) == 1 &&
      scale.is_contiguous());
}

// Shared scale shape check for blockwise scaling.
// For a matrix t [rows, cols], scale must have shape
// [ceil_div(rows, block_rows), ceil_div(cols, block_cols)], where cols is the
// logical column count: packed FP4 stores two elements per byte, so its
// logical width is size(1) * 2.
// XPU accepts both row-major (contiguous) and column-major strides,
// since it internally calls .contiguous() for oneDNN. CUDA requires
// specific strides for cuBLAS swizzling; XPU is more permissive but
// still validates that strides form a valid contiguous layout.
bool is_blockwise_scaling(
    const at::Tensor& t,
    const at::Tensor& scale,
    at::ScalarType scale_dtype,
    int64_t block_rows,
    int64_t block_cols) {
  const int64_t cols = t.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2
      ? t.size(1) * 2
      : t.size(1);
  return (
      scale.scalar_type() == scale_dtype && scale.dim() == 2 &&
      scale.size(0) == ceil_div<int64_t>(t.size(0), block_rows) &&
      scale.size(1) == ceil_div<int64_t>(cols, block_cols) &&
      (scale.is_contiguous() || scale.t().is_contiguous()));
}

bool is_blockwise_1x128_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return at::isFloat8Type(t.scalar_type()) &&
      (is_blockwise_scaling(t, scale, at::kFloat, 1, 128) ||
       is_blockwise_scaling(t, scale, at::kFloat8_e8m0fnu, 1, 128));
}

bool is_blockwise_128x128_scaling(
    const at::Tensor& t,
    const at::Tensor& scale) {
  return at::isFloat8Type(t.scalar_type()) &&
      (is_blockwise_scaling(t, scale, at::kFloat, 128, 128) ||
       is_blockwise_scaling(t, scale, at::kFloat8_e8m0fnu, 128, 128));
}

// 1x32 blocks for microscaled fp8 or packed fp4 data and fp8_e8m0fnu scales
bool is_blockwise_1x32_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return (at::isFloat8Type(t.scalar_type()) ||
          t.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2) &&
      is_blockwise_scaling(t, scale, at::kFloat8_e8m0fnu, 1, 32);
}

// 1x16 blocks for packed nvfp4 data and float8_e4m3fn scales
bool is_blockwise_1x16_scaling(const at::Tensor& t, const at::Tensor& scale) {
  return t.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2 &&
      is_blockwise_scaling(t, scale, at::kFloat8_e4m3fn, 1, 16);
}

bool isFloatOrE8m0Type(at::ScalarType t) {
  return t == at::kFloat || t == at::kFloat8_e8m0fnu;
}

bool is_desired_scaling(
    const at::Tensor& t,
    const at::Tensor& scale,
    ScalingType desired_scaling) {
  switch (desired_scaling) {
    case ScalingType::TensorWise:
      return is_tensorwise_scaling(t, scale);
    case ScalingType::RowWise:
      return is_rowwise_scaling(t, scale);
    case ScalingType::BlockWise1x128:
      return is_blockwise_1x128_scaling(t, scale);
    case ScalingType::BlockWise128x128:
      return is_blockwise_128x128_scaling(t, scale);
    case ScalingType::BlockWise1x32:
      return is_blockwise_1x32_scaling(t, scale);
    case ScalingType::BlockWise1x16:
      return is_blockwise_1x16_scaling(t, scale);
    default:
      return false;
  }
}

std::pair<ScalingType, ScalingType> get_joint_scaling(
    std::initializer_list<std::pair<ScalingType, ScalingType>> options,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b) {
  for (auto [lhs, rhs] : options) {
    // Use the same b.t()/scale_b.t() convention as CUDA v1.
    // For b=[K,N]: b.t()=[N,K], scale_b.t() is checked against [N,K].
    // This gives API shapes matching CUDA:
    //   1x128:   scale_b = [K//128, N]
    //   128x128: scale_b = [K//128, N//128]
    if (is_desired_scaling(a, scale_a, lhs) &&
        is_desired_scaling(b.t(), scale_b.t(), rhs)) {
      return {lhs, rhs};
    }
  }
  TORCH_CHECK(
      false,
      "Invalid scaling configuration.\n"
      "- For TensorWise scaling, a and b should be float8, scales should be float and singletons.\n"
      "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (",
      a.size(0),
      ", 1) and scale_b should be (1, ",
      b.size(1),
      "), and both should be contiguous.\n",
      "- For BlockWise 1x128 scaling, a and b should be float8, scales should be float or float8_e8m0fnu, scale_a should be (",
      a.size(0),
      ", ",
      ceil_div<int64_t>(a.size(1), 128),
      ") and scale_b should be (",
      ceil_div<int64_t>(b.size(0), 128),
      ", ",
      b.size(1),
      ").\n"
      "- For BlockWise 128x128 scaling, a and b should be float8, scales should be float or float8_e8m0fnu, scale_a should be (",
      ceil_div<int64_t>(a.size(0), 128),
      ", ",
      ceil_div<int64_t>(a.size(1), 128),
      ") and scale_b should be (",
      ceil_div<int64_t>(b.size(0), 128),
      ", ",
      ceil_div<int64_t>(b.size(1), 128),
      ").\n"
      "- For MXFP8 1x32 scaling, a and b should be float8, scales should be float8_e8m0fnu, scale_a should be (",
      a.size(0),
      ", ",
      ceil_div<int64_t>(a.size(1), 32),
      ") and scale_b should be (",
      ceil_div<int64_t>(b.size(0), 32),
      ", ",
      b.size(1),
      ").\n"
      "- For MXFP4 1x32 scaling, a and b should be float4_e2m1fn_x2, scales should be float8_e8m0fnu, scale_a should be (",
      a.size(0),
      ", ",
      ceil_div<int64_t>(a.size(1) * 2, 32),
      ") and scale_b should be (",
      ceil_div<int64_t>(b.size(0) * 2, 32),
      ", ",
      b.size(1),
      ").\n"
      "- For NVFP4 1x16 scaling, a and b should be float4_e2m1fn_x2, scales should be float8_e4m3fn, scale_a should be (",
      a.size(0),
      ", ",
      ceil_div<int64_t>(a.size(1) * 2, 16),
      ") and scale_b should be (",
      ceil_div<int64_t>(b.size(0) * 2, 16),
      ", ",
      b.size(1),
      ").\n"
      "Got a.dtype()=",
      a.scalar_type(),
      ", scale_a.dtype()=",
      scale_a.scalar_type(),
      ", scale_a.size()=",
      scale_a.sizes(),
      ", scale_a.stride()=",
      scale_a.strides(),
      ", ",
      "b.dtype()=",
      b.scalar_type(),
      ", scale_b.dtype()=",
      scale_b.scalar_type(),
      ", scale_b.size()=",
      scale_b.sizes(),
      " and scale_b.stride()=",
      scale_b.strides());
}

// out = alpha * (A @ B) + beta * accumulator
struct ScaledGemmEpilogue {
  std::optional<Tensor> accumulator;
  float alpha = 1.0f;
  float beta = 0.0f;
};

Tensor& _scaled_gemm(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const ScalingType scaling_choice_a,
    const ScalingType scaling_choice_b,
    const std::optional<Tensor>& bias,
    const bool use_fast_accum,
    Tensor& out,
    const std::optional<Tensor>& alpha = std::nullopt,
    const ScaledGemmEpilogue& epilogue = {},
    const std::optional<Tensor>& scale_result = std::nullopt) {
  // Note: XPU does not support fast_accum for now, we will warn and always pass
  // false to the call.
  if (use_fast_accum) {
    TORCH_WARN(
        "scaled_mm: fast_accum is not supported in XPU for now. It would silently set use_fast_accum to false.");
  }
  // oneDNN's sum post-op accumulates into dst.
  if (epilogue.accumulator.has_value() && !out.is_same(*epilogue.accumulator)) {
    out.copy_(*epilogue.accumulator);
  }
  // FP8-out only (CUDA semantics); reciprocal since oneDNN DST scale divides.
  std::optional<Tensor> dst_scale = std::nullopt;
  if (scale_result && isFloat8Type(out.scalar_type())) {
    dst_scale = scale_result->reciprocal();
  }
  at::native::onednn::scaled_matmul(
      mat1,
      mat2,
      out,
      scale_a,
      scale_b,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      dst_scale,
      false /* use_fast_accum */,
      alpha,
      epilogue.alpha,
      epilogue.beta);

  return out;
}

} // namespace

// Computes matrix multiply + bias while applying scaling to input and output
// matrices. Scales are only applicable when matrices are of Float8 type.
// Scale tensors must be float32 with stride(1)==1 for blockwise modes.
// Known limitations:
//  - Only works if mat1 is row-major and mat2 is column-major
//  - Only works if matrices sizes are divisible by 16
//  Arguments:
//    - `mat1`: the first operand [M, K], type `torch.float8_e4m3fn` or
//    `torch.float8_e5m2`
//    - `mat2`: the second operand [K, N], type `torch.float8_e4m3fn` or
//    `torch.float8_e5m2`
//    - `bias`: optional bias of size N, type `torch.float16`, `torch.bfloat16`,
//    or `torch.float32`
//    - `out_dtype`: the output dtype
//    - `scale_a`: inverse scale of `mat1`; shape depends on scaling scheme:
//        TensorWise: scalar tensor;
//        RowWise: [M, 1];
//        BlockWise1x128: [M, K//128];
//        BlockWise1x32: [M, K//32] (MXFP8/MXFP4, Float8_e8m0fnu);
//        BlockWise1x16: [M, K//16] (NVFP4, Float8_e4m3fn);
//        BlockWise128x128: [M//128, K//128]
//    - `scale_b`: inverse scale of `mat2`; shape depends on scaling scheme:
//        TensorWise: scalar tensor;
//        RowWise: [1, N];
//        BlockWise1x128: [K//128, N];
//        BlockWise1x32: [K//32, N] (MXFP8/MXFP4, Float8_e8m0fnu);
//        BlockWise1x16: [K//16, N] (NVFP4, Float8_e4m3fn);
//        BlockWise128x128: [K//128, N//128]
//    - `scale_result`: a scalar tensor with the scale of the output, only
//    applied when the output is a Float8 type (ignored for 16/32-bit outputs)
//    - `use_fast_accum`: not supported on XPU, silently ignored
//    - `out`: a reference to the output tensor

Tensor& _scaled_mm_out_xpu(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    std::optional<c10::ScalarType> out_dtype,
    bool use_fast_accum,
    Tensor& out) {
  // Note: XPU does not support fast_accum for now, we will warn and always pass
  // false to the call.
  if (use_fast_accum) {
    TORCH_WARN(
        "scaled_mm: fast_accum is not supported in XPU for now. It would silently set use_fast_accum to false.");
  }

  check_mm_shapes(mat1, mat2, "_scaled_mm");

  // Check what type of scaling we are doing based on inputs. This list is
  // sorted by decreasing priority.

  // List of supported datatypes for XPU with oneDNN:
  // https://uxlfoundation.github.io/oneDNN/dev_guide_matmul.html#data-types
  auto [scaling_choice_a, scaling_choice_b] = get_joint_scaling(
      {
          std::make_pair(ScalingType::TensorWise, ScalingType::TensorWise),
          std::make_pair(ScalingType::RowWise, ScalingType::RowWise),
          std::make_pair(
              ScalingType::BlockWise128x128, ScalingType::BlockWise1x128),
          std::make_pair(
              ScalingType::BlockWise1x128, ScalingType::BlockWise128x128),
          std::make_pair(
              ScalingType::BlockWise1x128, ScalingType::BlockWise1x128),
          std::make_pair(
              ScalingType::BlockWise1x32, ScalingType::BlockWise1x32),
          std::make_pair(
              ScalingType::BlockWise1x16, ScalingType::BlockWise1x16),
      },
      mat1,
      mat2,
      scale_a,
      scale_b);
  if ((scaling_choice_a == ScalingType::BlockWise1x128 ||
       scaling_choice_a == ScalingType::BlockWise128x128) &&
      (scaling_choice_b == ScalingType::BlockWise1x128 ||
       scaling_choice_b == ScalingType::BlockWise128x128)) {
    TORCH_CHECK(
        scale_a.scalar_type() == scale_b.scalar_type(),
        "Both scale_a and scale_b must have the same dtype for blockwise "
        "(DeepSeek-style) scaling, got scale_a.dtype()=",
        scale_a.scalar_type(),
        " and scale_b.dtype()=",
        scale_b.scalar_type());
  }
  TORCH_CHECK(
      !scale_result ||
          (scale_result->numel() == 1 && scale_result->scalar_type() == kFloat),
      "scale_result must be a float scalar");
  TORCH_CHECK(
      !bias || bias->numel() == mat2.sizes()[1],
      "Bias must be size ",
      mat2.sizes()[1],
      " but got ",
      bias->numel());
  TORCH_CHECK(
      mat1.sizes()[1] % 16 == 0,
      "Expected trailing dimension of mat1 to be divisible by 16 ",
      "but got mat1 shape: (",
      mat1.sizes()[0],
      "x",
      mat1.sizes()[1],
      ").");
  TORCH_CHECK(
      mat2.sizes()[0] % 16 == 0 && mat2.sizes()[1] % 16 == 0,
      "mat2 shape (",
      mat2.sizes()[0],
      "x",
      mat2.sizes()[1],
      ") must be divisible by 16");
  // Check types
  TORCH_CHECK(
      !out_dtype || *out_dtype == out.scalar_type(),
      "out_dtype must match output matrix type");
  TORCH_CHECK(
      at::isFloat8Type(mat1.scalar_type()) ||
          mat1.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2,
      "Expected mat1 to be Float8 or Float4_e2m1fn_x2 matrix got ",
      mat1.scalar_type());
  TORCH_CHECK(
      at::isFloat8Type(mat2.scalar_type()) ||
          mat2.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2,
      "Expected mat2 to be Float8 or Float4_e2m1fn_x2 matrix got ",
      mat2.scalar_type());
  // TODO: oneDNN Currently only supports e4m3 with group scales on BMG. Not
  // support 2D scales, only 1D. Needs to add more checks there.

  if (bias) {
    TORCH_CHECK(
        bias->scalar_type() == kFloat ||
            bias->scalar_type() == c10::ScalarType::BFloat16 ||
            bias->scalar_type() == c10::ScalarType::Half,
        "Bias must be Float32 or BFloat16 or Half, but got ",
        bias->scalar_type());
  }

  {
    auto bias_ = bias.value_or(Tensor());
    auto scale_result_ = scale_result.value_or(Tensor());

    // NOLINTNEXTLINE(*c-array*)
    TensorArg targs[]{
        {out, "out", 0},
        {mat1, "mat1", 1},
        {mat2, "mat2", 2},
        {bias_, "bias", 3},
        {scale_a, "scale_a", 4},
        {scale_b, "scale_b", 5},
        {scale_result_, "scale_result", 6}};
    checkAllSameGPU(__func__, targs);
  }

  // Validation checks have passed lets resize the output to actual size
  IntArrayRef mat1_sizes = mat1.sizes();
  IntArrayRef mat2_sizes = mat2.sizes();
  at::native::resize_output(out, {mat1_sizes[0], mat2_sizes[1]});

  // If any of M, K, N is 0 - return early (the tensorwise/rowwise float8 gemm
  // kernels do not support this case).
  if (mat1_sizes[0] == 0 || mat1_sizes[1] == 0 || mat2_sizes[1] == 0) {
    // `out` was created with `at::empty`. In the case where we are multiplying
    // MxK by KxN and K is the zero dim, we need to initialize here to properly
    // return a tensor of zeros.
    if (mat1_sizes[1] == 0) {
      out.zero_();
    }

    return out;
  }

  // oneDNN does not support src scales grouped along both M and K, so we
  // have to compute out^T = mat2^T @ mat1^T to put the 128x128 scales on the
  // weights.
  if (scaling_choice_a == ScalingType::BlockWise128x128 &&
      scaling_choice_b == ScalingType::BlockWise1x128) {
    Tensor out_t = out.t();
    std::optional<Tensor> bias_t;
    if (bias) {
      bias_t = (bias->dim() == 1 ? bias->unsqueeze(0) : *bias).t();
    }
    _scaled_gemm(
        mat2.t(),
        mat1.t(),
        scale_b.t().contiguous(),
        scale_a.t().contiguous(),
        ScalingType::BlockWise1x128,
        ScalingType::BlockWise128x128,
        bias_t,
        false /* use_fast_accum */,
        out_t,
        /*alpha=*/std::nullopt,
        /*epilogue=*/{},
        scale_result);
    return out;
  }

  // API shapes match CUDA v1. oneDNN needs row-major contiguous.
  // scale_a: [M, K//128] or [M//128, K//128] or [M, K//32] or [M, K//16]
  // scale_b: [K//128, N] or [K//128, N//128] or [K//32, N] or [K//16, N]
  // Because the user might passed in the CUDA's stride (col-major because of
  // swizzling)
  // call a contiguous() to ensure row-major for oneDNN
  Tensor scale_a_internal = scale_a;
  Tensor scale_b_internal = scale_b;

  if (scaling_choice_a == ScalingType::BlockWise128x128 ||
      scaling_choice_a == ScalingType::BlockWise1x128 ||
      scaling_choice_a == ScalingType::BlockWise1x32 ||
      scaling_choice_a == ScalingType::BlockWise1x16) {
    scale_a_internal = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  }
  if (scaling_choice_b == ScalingType::BlockWise1x128 ||
      scaling_choice_b == ScalingType::BlockWise128x128 ||
      scaling_choice_b == ScalingType::BlockWise1x32 ||
      scaling_choice_b == ScalingType::BlockWise1x16) {
    // CUDA v1 shapes [K//128, N], [K//128, N//128], [K//32, N], or [K//16, N]
    // already match oneDNN's expected row-major layout. Just ensure contiguous.
    scale_b_internal = scale_b.is_contiguous() ? scale_b : scale_b.contiguous();
  }
  return _scaled_gemm(
      mat1,
      mat2,
      scale_a_internal,
      scale_b_internal,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      false /* use_fast_accum */,
      out,
      /*alpha=*/std::nullopt,
      /*epilogue=*/{},
      scale_result);
}

Tensor _scaled_mm_xpu(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    std::optional<c10::ScalarType> out_dtype,
    bool use_fast_accum) {
  const auto out_dtype_ = out_dtype.value_or(mat_a.scalar_type());
  Tensor out = at::empty({0}, mat_a.options().dtype(out_dtype_));
  return _scaled_mm_out_xpu(
      mat_a,
      mat_b,
      scale_a,
      scale_b,
      bias,
      scale_result,
      out_dtype,
      use_fast_accum,
      out);
}

namespace scaled_blas = at::native::scaled;
using scaled_blas::convert_int_to_enum;
using scaled_blas::ScaledGemmImplementation;
using scaled_blas::ScaleKernelDispatchEntry;

std::array<ScaleKernelDispatchEntry, 9> scale_kernel_dispatch = {{
    {"tensorwise_tensorwise",
     scaled_blas::check_tensorwise_recipe,
     ScaledGemmImplementation::TENSORWISE_TENSORWISE},
    {"rowwise_rowwise",
     scaled_blas::check_rowwise_recipe,
     ScaledGemmImplementation::ROWWISE_ROWWISE},
    {"block_1x128_128x128",
     std::bind_front(
         scaled_blas::check_deepseek_recipe,
         ScalingType::BlockWise1x128,
         ScalingType::BlockWise128x128),
     ScaledGemmImplementation::BLOCK_1x128_128x128},
    {"block_128x128_1x128",
     std::bind_front(
         scaled_blas::check_deepseek_recipe,
         ScalingType::BlockWise128x128,
         ScalingType::BlockWise1x128),
     ScaledGemmImplementation::BLOCK_128x128_1x128},
    {"block_1x128_1x128",
     std::bind_front(
         scaled_blas::check_deepseek_recipe,
         ScalingType::BlockWise1x128,
         ScalingType::BlockWise1x128),
     ScaledGemmImplementation::BLOCK_1x128_1x128},
    {"mxfp8_mxfp8",
     scaled_blas::check_mxfp8_recipe,
     ScaledGemmImplementation::MXFP8_MXFP8},
    {"mxfp4_mxfp4",
     scaled_blas::check_mxfp4_recipe,
     ScaledGemmImplementation::MXFP4_MXFP4},
    {"nvfp4_nvfp4",
     scaled_blas::check_nvfp4_recipe,
     ScaledGemmImplementation::NVFP4_NVFP4},
    {"nvfp4_nvfp4_single_scale",
     scaled_blas::check_nvfp4_recipe_single_scale,
     ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE},
}};

Tensor& _scaled_tensorwise_tensorwise(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP8, scales are fp32

  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());
  TORCH_CHECK_VALUE(
      scale_a.numel() == 1 && scale_a.scalar_type() == kFloat,
      "scale_a must have 1 Float element")
  TORCH_CHECK_VALUE(
      scale_b.numel() == 1 && scale_b.scalar_type() == kFloat,
      "scale_b must have 1 Float element")

  auto scaling_choice_a = ScalingType::TensorWise;
  auto scaling_choice_b = ScalingType::TensorWise;

  _scaled_gemm(
      mat_a,
      mat_b,
      scale_a,
      scale_b,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_rowwise_rowwise(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP8, scales are fp32, shape M/N for A/B
  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());
  TORCH_CHECK_VALUE(
      scale_a.size(0) == mat_a.size(0) && scale_a.size(1) == 1,
      "scale_a must have shape [",
      mat_a.size(0),
      ", 1], got [",
      scale_a.sizes(),
      "]");
  TORCH_CHECK_VALUE(
      scale_a.numel() == mat_a.size(0) && scale_a.scalar_type() == kFloat,
      "scale_a must have ",
      mat_a.size(0),
      " Float elements, got ",
      scale_a.numel())
  TORCH_CHECK_VALUE(
      scale_b.numel() == mat_b.size(1) && scale_b.scalar_type() == kFloat,
      "scale_b must have ",
      mat_b.size(1),
      " Float elements, got ",
      scale_b.numel())

  TORCH_CHECK_VALUE(
      scale_a.stride(1) == 1,
      "expected scale_a.stride(1) to be 1, but got ",
      scale_a.stride(1));
  TORCH_CHECK_VALUE(
      scale_b.stride(1) == 1,
      "expected scale_b.stride(1) to be 1, but got ",
      scale_b.stride(1));

  auto scaling_choice_a = ScalingType::RowWise;
  auto scaling_choice_b = ScalingType::RowWise;

  _scaled_gemm(
      mat_a,
      mat_b,
      scale_a,
      scale_b,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_block1x128_block1x128(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  //   scale_a: [M, K//128]
  //   scale_b: [N, K//128]

  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1];
  const int64_t N = mat_b.sizes()[1];

  TORCH_CHECK_VALUE(
      scale_a.size(0) == M && scale_a.size(1) == ceil_div<int64_t>(K, 128) &&
          isFloatOrE8m0Type(scale_a.scalar_type()),
      "scale_a must have shape ",
      M,
      " x ",
      ceil_div<int64_t>(K, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == N && scale_b.size(1) == ceil_div<int64_t>(K, 128) &&
          isFloatOrE8m0Type(scale_b.scalar_type()),
      "scale_b must have shape ",
      N,
      " x ",
      ceil_div<int64_t>(K, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_b.sizes());

  // Convert to oneDNN row-major layout:
  //   scale_a [M, K//128] → no transpose, just contiguous
  //   scale_b [N, K//128] → transpose to [K//128, N], then contiguous
  auto sa = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  auto sb_t = scale_b.t();
  auto sb = sb_t.is_contiguous() ? sb_t : sb_t.contiguous();

  auto scaling_choice_a = ScalingType::BlockWise1x128;
  auto scaling_choice_b = ScalingType::BlockWise1x128;

  _scaled_gemm(
      mat_a,
      mat_b,
      sa,
      sb,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_block128x128_block1x128(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  //   scale_a: [K//128, M//128]
  //   scale_b: [N, K//128]
  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1];
  const int64_t N = mat_b.sizes()[1];

  TORCH_CHECK_VALUE(
      scale_a.size(0) == ceil_div<int64_t>(K, 128) &&
          scale_a.size(1) == ceil_div<int64_t>(M, 128) &&
          isFloatOrE8m0Type(scale_a.scalar_type()),
      "scale_a must have shape ",
      ceil_div<int64_t>(K, 128),
      " x ",
      ceil_div<int64_t>(M, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == N && scale_b.size(1) == ceil_div<int64_t>(K, 128) &&
          isFloatOrE8m0Type(scale_b.scalar_type()),
      "scale_b must have shape ",
      N,
      " x ",
      ceil_div<int64_t>(K, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_b.sizes());

  // oneDNN does not support src scales grouped along both M and K, so we
  // have to compute out^T = mat_b^T @ mat_a^T. scale_b [N, K//128] and
  // scale_a [K//128, M//128] are then the src and weight scales as-is.
  auto src_scale = scale_b.is_contiguous() ? scale_b : scale_b.contiguous();
  auto wei_scale = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  Tensor out_t = out.t();
  std::optional<Tensor> bias_t;
  if (bias) {
    bias_t = (bias->dim() == 1 ? bias->unsqueeze(0) : *bias).t();
  }

  ScaledGemmEpilogue epilogue_t = epilogue;
  if (epilogue_t.accumulator.has_value()) {
    epilogue_t.accumulator = epilogue_t.accumulator->t();
  }

  _scaled_gemm(
      mat_b.t(),
      mat_a.t(),
      src_scale,
      wei_scale,
      ScalingType::BlockWise1x128,
      ScalingType::BlockWise128x128,
      bias_t,
      use_fast_accum,
      out_t,
      std::nullopt,
      epilogue_t);

  return out;
}

Tensor& _scaled_block1x128_block128x128(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  //   scale_a: [M, K//128]
  //   scale_b: [K//128, N//128]
  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  int64_t M = mat_a.size(0);
  int64_t K = mat_a.size(1);
  int64_t N = mat_b.size(1);

  TORCH_CHECK_VALUE(
      scale_a.size(0) == M && scale_a.size(1) == ceil_div<int64_t>(K, 128) &&
          isFloatOrE8m0Type(scale_a.scalar_type()),
      "scale_a must have shape ",
      M,
      " x ",
      ceil_div<int64_t>(K, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == ceil_div<int64_t>(K, 128) &&
          scale_b.size(1) == ceil_div<int64_t>(N, 128) &&
          isFloatOrE8m0Type(scale_b.scalar_type()),
      "scale_b must have shape ",
      ceil_div<int64_t>(K, 128),
      " x ",
      ceil_div<int64_t>(N, 128),
      " Float or Float8_e8m0fnu elements, got ",
      scale_b.sizes());

  // Convert to oneDNN row-major layout:
  //   scale_a [M, K//128] → no transpose, just contiguous
  //   scale_b [K//128, N//128] → no transpose, just contiguous
  auto sa = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  auto sb = scale_b.is_contiguous() ? scale_b : scale_b.contiguous();

  auto scaling_choice_a = ScalingType::BlockWise1x128;
  auto scaling_choice_b = ScalingType::BlockWise128x128;

  _scaled_gemm(
      mat_a,
      mat_b,
      sa,
      sb,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_mxfp8_mxfp8(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP8, scales are e8m0, scale_a: [M, K//32], scale_b: [N, K//32].
  // Unlike CUDA, oneDNN does not swizzle scales; it needs real row-major 2D
  // data, so scale_b is transposed to [K//32, N] below.
  TORCH_CHECK_VALUE(
      isFloat8Type(mat_a.scalar_type()) && isFloat8Type(mat_b.scalar_type()),
      "mat_a and mat_b must be fp8 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1];
  const int64_t N = mat_b.sizes()[1];

  TORCH_CHECK_VALUE(
      scale_a.size(0) == M && scale_a.size(1) == ceil_div<int64_t>(K, 32) &&
          scale_a.scalar_type() == kFloat8_e8m0fnu,
      "scale_a must have shape ",
      M,
      " x ",
      ceil_div<int64_t>(K, 32),
      " Float8_e8m0fnu elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == N && scale_b.size(1) == ceil_div<int64_t>(K, 32) &&
          scale_b.scalar_type() == kFloat8_e8m0fnu,
      "scale_b must have shape ",
      N,
      " x ",
      ceil_div<int64_t>(K, 32),
      " Float8_e8m0fnu elements, got ",
      scale_b.sizes());

  // Convert to oneDNN row-major layout:
  //   scale_a [M, K//32] -> no transpose, just contiguous
  //   scale_b [N, K//32] -> transpose to [K//32, N], then contiguous
  auto sa = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  auto sb_t = scale_b.t();
  auto sb = sb_t.is_contiguous() ? sb_t : sb_t.contiguous();

  auto scaling_choice_a = ScalingType::BlockWise1x32;
  auto scaling_choice_b = ScalingType::BlockWise1x32;

  _scaled_gemm(
      mat_a,
      mat_b,
      sa,
      sb,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_mxfp4_mxfp4(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP4, scales are e8m0, scale_a: [M, K//32], scale_b: [N, K//32].
  // Unlike CUDA, oneDNN does not swizzle scales; it needs real row-major 2D
  // data, so scale_b is transposed to [K//32, N] below.
  TORCH_CHECK_VALUE(
      mat_a.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2 &&
          mat_b.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2,
      "mat_a and mat_b must be Float4_e2m1fn_x2 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  // Packed FP4 format means actual-K = 2 * reported-K -- adjust
  constexpr int64_t K_multiplier = 2;
  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1] * K_multiplier;
  const int64_t N = mat_b.sizes()[1];

  TORCH_CHECK_VALUE(
      scale_a.size(0) == M && scale_a.size(1) == ceil_div<int64_t>(K, 32) &&
          scale_a.scalar_type() == kFloat8_e8m0fnu,
      "scale_a must have shape ",
      M,
      " x ",
      ceil_div<int64_t>(K, 32),
      " Float8_e8m0fnu elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == N && scale_b.size(1) == ceil_div<int64_t>(K, 32) &&
          scale_b.scalar_type() == kFloat8_e8m0fnu,
      "scale_b must have shape ",
      N,
      " x ",
      ceil_div<int64_t>(K, 32),
      " Float8_e8m0fnu elements, got ",
      scale_b.sizes());

  // Convert to oneDNN row-major layout:
  //   scale_a [M, K//32] -> no transpose, just contiguous
  //   scale_b [N, K//32] -> transpose to [K//32, N], then contiguous
  auto sa = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  auto sb_t = scale_b.t();
  auto sb = sb_t.is_contiguous() ? sb_t : sb_t.contiguous();

  auto scaling_choice_a = ScalingType::BlockWise1x32;
  auto scaling_choice_b = ScalingType::BlockWise1x32;

  _scaled_gemm(
      mat_a,
      mat_b,
      sa,
      sb,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      epilogue);

  return out;
}

Tensor& _scaled_nvfp4_nvfp4(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const Tensor& scale_a,
    const Tensor& scale_b,
    const std::optional<Tensor>& bias,
    const c10::ScalarType out_dtype,
    const bool use_fast_accum,
    Tensor& out,
    const std::optional<Tensor>& global_scale_a = std::nullopt,
    const std::optional<Tensor>& global_scale_b = std::nullopt,
    const ScaledGemmEpilogue& epilogue = {}) {
  // Restrictions:
  // A, B are FP4, block scales are float8_e4m3fn, scale_a: [M, K//16],
  // scale_b: [N, K//16]. Two-level scaling additionally takes per-tensor fp32
  // global scales; the product alpha = global_scale_a * global_scale_b is
  // applied to the matmul output (matching CUDA). Single-level scaling omits
  // the global scales. Unlike CUDA, oneDNN does not swizzle scales; it needs
  // real row-major 2D data, so scale_b is transposed to [K//16, N] below.
  TORCH_CHECK_VALUE(
      mat_a.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2 &&
          mat_b.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2,
      "mat_a and mat_b must be Float4_e2m1fn_x2 types, got: ",
      mat_a.scalar_type(),
      ", ",
      mat_b.scalar_type());

  // Note: "Or" here means that if only one global scale is passed, we still
  // require the other; otherwise we would silently ignore a provided scale.
  std::optional<Tensor> alpha = std::nullopt;
  if (global_scale_a.has_value() || global_scale_b.has_value()) {
    TORCH_CHECK_VALUE(
        global_scale_a.has_value(),
        "For two-level-scaled NVFP4, global_scale_a must have a value");
    TORCH_CHECK_VALUE(
        global_scale_b.has_value(),
        "For two-level-scaled NVFP4, global_scale_b must have a value");
    TORCH_CHECK_VALUE(
        global_scale_a->numel() == 1 && global_scale_a->scalar_type() == kFloat,
        "global_scale_a must be a single fp32 element, got ",
        global_scale_a->sizes(),
        " ",
        global_scale_a->scalar_type());
    TORCH_CHECK_VALUE(
        global_scale_b->numel() == 1 && global_scale_b->scalar_type() == kFloat,
        "global_scale_b must be a single fp32 element, got ",
        global_scale_b->sizes(),
        " ",
        global_scale_b->scalar_type());
    alpha = global_scale_a->mul(global_scale_b.value());
  }

  // Packed FP4 format means actual-K = 2 * reported-K -- adjust
  constexpr int64_t K_multiplier = 2;
  const int64_t M = mat_a.sizes()[0];
  const int64_t K = mat_a.sizes()[1] * K_multiplier;
  const int64_t N = mat_b.sizes()[1];

  TORCH_CHECK_VALUE(
      scale_a.size(0) == M && scale_a.size(1) == ceil_div<int64_t>(K, 16) &&
          scale_a.scalar_type() == kFloat8_e4m3fn,
      "scale_a must have shape ",
      M,
      " x ",
      ceil_div<int64_t>(K, 16),
      " Float8_e4m3fn elements, got ",
      scale_a.sizes());

  TORCH_CHECK_VALUE(
      scale_b.size(0) == N && scale_b.size(1) == ceil_div<int64_t>(K, 16) &&
          scale_b.scalar_type() == kFloat8_e4m3fn,
      "scale_b must have shape ",
      N,
      " x ",
      ceil_div<int64_t>(K, 16),
      " Float8_e4m3fn elements, got ",
      scale_b.sizes());

  // Convert to oneDNN row-major layout:
  //   scale_a [M, K//16] -> no transpose, just contiguous
  //   scale_b [N, K//16] -> transpose to [K//16, N], then contiguous
  auto sa = scale_a.is_contiguous() ? scale_a : scale_a.contiguous();
  auto sb_t = scale_b.t();
  auto sb = sb_t.is_contiguous() ? sb_t : sb_t.contiguous();

  auto scaling_choice_a = ScalingType::BlockWise1x16;
  auto scaling_choice_b = ScalingType::BlockWise1x16;

  _scaled_gemm(
      mat_a,
      mat_b,
      sa,
      sb,
      scaling_choice_a,
      scaling_choice_b,
      bias,
      use_fast_accum,
      out,
      alpha,
      epilogue);

  return out;
}

// Shared by _scaled_mm_v2 and _scaled_addmm; with `accumulator` set, computes
// out = alpha * (A @ B) + beta * accumulator.
static void _scaled_mm_xpu_v2_impl(
    const Tensor& mat_a,
    const Tensor& mat_b,
    const at::ITensorListRef& scale_a_list,
    IntArrayRef scale_recipe_a,
    IntArrayRef swizzle_a,
    const at::ITensorListRef& scale_b_list,
    IntArrayRef scale_recipe_b,
    IntArrayRef swizzle_b,
    at::OptionalTensorRef bias,
    bool use_fast_accum,
    const Tensor& out,
    const std::optional<Tensor>& accumulator,
    const Scalar& beta,
    const Scalar& alpha) {
  // Materialize the scale lists so the existing acceptance helpers (which
  // take ArrayRef<Tensor>) work unchanged.
  std::vector<Tensor> scale_a(scale_a_list.begin(), scale_a_list.end());
  std::vector<Tensor> scale_b(scale_b_list.begin(), scale_b_list.end());
  // Reject empty scale lists before accessing scale_a[0] and scale_b[0].
  TORCH_CHECK_VALUE(
      !scale_a.empty() && !scale_b.empty(),
      "scale_a and scale_b must each contain at least one tensor");
  ArrayRef<Tensor> scale_a_ref(scale_a);
  ArrayRef<Tensor> scale_b_ref(scale_b);

  // If any of M, K, N is 0 - return early (the tensorwise/rowwise float8 gemm
  // kernels do not support this case). The output has already been sized by
  // the structured-op meta function; we only need to zero-fill when K=0.
  // scaled_addmm handles empty matrices below to preserve beta * accumulator.
  if (!accumulator.has_value() &&
      (mat_a.size(0) == 0 || mat_a.size(1) == 0 || mat_b.size(1) == 0)) {
    if (mat_a.size(1) == 0) {
      const_cast<Tensor&>(out).zero_();
    }
    return;
  }

  if (bias.has_value()) {
    TORCH_CHECK_VALUE(
        bias->scalar_type() == kFloat ||
            bias->scalar_type() == c10::ScalarType::BFloat16 ||
            bias->scalar_type() == c10::ScalarType::Half,
        "Bias must be Float32 or BFloat16 or Half, but got ",
        bias->scalar_type());
  }
  {
    auto bias_ = bias.has_value() ? *bias : Tensor();
    std::vector<TensorArg> targs{
        {out, "out", 0},
        {mat_a, "mat_a", 1},
        {mat_b, "mat_b", 2},
        {bias_, "bias", 3},
        {scale_a[0], "scale_a", 4},
        {scale_b[0], "scale_b", 5}};
    // Two-level NVFP4 additionally passes per-tensor fp32 global scales as
    // scale_a[1]/scale_b[1].
    if (scale_a.size() > 1) {
      targs.emplace_back(scale_a[1], "scale_a_global", 6);
    }
    if (scale_b.size() > 1) {
      targs.emplace_back(scale_b[1], "scale_b_global", 7);
    }
    if (accumulator.has_value()) {
      targs.emplace_back(*accumulator, "input", 8);
    }
    checkAllSameGPU(__func__, targs);
  }

  std::optional<Tensor> bias_opt = bias.has_value()
      ? std::optional<Tensor>{*bias}
      : std::optional<Tensor>{std::nullopt};

  auto out_dtype_ = out.scalar_type();
  Tensor& out_mut = const_cast<Tensor&>(out);

  // Conversion of implicitly-defined enums to explicit
  auto scale_recipe_a_enum = convert_int_to_enum<ScalingType>(scale_recipe_a);
  auto swizzle_a_enum = convert_int_to_enum<SwizzleType>(swizzle_a);
  auto scale_recipe_b_enum = convert_int_to_enum<ScalingType>(scale_recipe_b);
  auto swizzle_b_enum = convert_int_to_enum<SwizzleType>(swizzle_b);

  // XPU does not support swizzle. swizzle_a/swizzle_b may be omitted (empty)
  // by Python callers (F.scaled_mm defaults swizzle to None); treat that as
  // NO_SWIZZLE. Otherwise they must match the recipe count and be all
  // NO_SWIZZLE.
  TORCH_CHECK_VALUE(
      (swizzle_a_enum.empty() ||
       swizzle_a_enum.size() == scale_recipe_a_enum.size()) &&
          (swizzle_b_enum.empty() ||
           swizzle_b_enum.size() == scale_recipe_b_enum.size()),
      "swizzle_a/swizzle_b must be empty or match the number of scale recipes, got ",
      swizzle_a_enum.size(),
      " and ",
      swizzle_b_enum.size());
  for (auto s : swizzle_a_enum) {
    TORCH_CHECK_VALUE(
        s == SwizzleType::NO_SWIZZLE,
        "For XPU MX/NVFP4 gemm, scale_a swizzle entries must all be NO_SWIZZLE");
  }
  for (auto s : swizzle_b_enum) {
    TORCH_CHECK_VALUE(
        s == SwizzleType::NO_SWIZZLE,
        "For XPU MX/NVFP4 gemm, scale_b swizzle entries must all be NO_SWIZZLE");
  }

  // at this point we can start working out what we want to be doing
  // Try to do as few steps as possible.
  // NOTE: support is deliberately sparse, can explicitly enumerate all
  // combinations allowed. Do this via a list of defined (name, acceptance,
  // concrete_impl) tuples.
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
      "- For RowWise scaling, a and b should be float8, scales should be float, scale_a should be (",
      mat_a.size(0),
      ", 1) and scale_b should be (1, ",
      mat_b.size(1),
      "), and both should be contiguous.\n"
      "- For BlockWise 1x128 scaling, a and b should be float8, scales should be float or float8_e8m0fnu, scale_a should be (",
      mat_a.size(0),
      ", ",
      ceil_div<int64_t>(mat_a.size(1), 128),
      ") and scale_b should be (",
      mat_b.size(1),
      ", ",
      ceil_div<int64_t>(mat_b.size(0), 128),
      ").\n"
      "- For BlockWise 128x128 scaling, a and b should be float8, scales should be float or float8_e8m0fnu, scale_a should be (",
      ceil_div<int64_t>(mat_a.size(1), 128),
      ", ",
      ceil_div<int64_t>(mat_a.size(0), 128),
      ") and scale_b should be (",
      ceil_div<int64_t>(mat_b.size(0), 128),
      ", ",
      ceil_div<int64_t>(mat_b.size(1), 128),
      ").\n"
      "- For MXFP8 BlockWise 1x32 scaling, a and b should be float8, scales should be float8_e8m0fnu, scale_a should be (",
      mat_a.size(0),
      ", ",
      ceil_div<int64_t>(mat_a.size(1), 32),
      ") and scale_b should be (",
      mat_b.size(1),
      ", ",
      ceil_div<int64_t>(mat_b.size(0), 32),
      ").\n"
      "- For MXFP4 BlockWise 1x32 scaling, a and b should be float4 (packed 2x), scales should be float8_e8m0fnu, scale_a should be (",
      mat_a.size(0),
      ", ",
      ceil_div<int64_t>(mat_a.size(1) * 2, 32),
      ") and scale_b should be (",
      mat_b.size(1),
      ", ",
      ceil_div<int64_t>(mat_b.size(0) * 2, 32),
      ").\n"
      "- For NVFP4 BlockWise 1x16 scaling, a and b should be float4 (packed 2x), scales should be float8_e4m3fn, scale_a should be (",
      mat_a.size(0),
      ", ",
      ceil_div<int64_t>(mat_a.size(1) * 2, 16),
      ") and scale_b should be (",
      mat_b.size(1),
      ", ",
      ceil_div<int64_t>(mat_b.size(0) * 2, 16),
      ").\n"
      "  For two-level NVFP4, additionally pass per-tensor fp32 global scales as scale_a[1] and scale_b[1] with recipe TensorWise.\n"
      "Got mat_a.dtype()=",
      mat_a.scalar_type(),
      ", scale_a[0].dtype()=",
      scale_a[0].scalar_type(),
      ", scale_a[0].size()=",
      scale_a[0].sizes(),
      ", scale_a[0].stride()=",
      scale_a[0].strides(),
      ", ",
      "mat_b.dtype()=",
      mat_b.scalar_type(),
      ", scale_b[0].dtype()=",
      scale_b[0].scalar_type(),
      ", scale_b[0].size()=",
      scale_b[0].sizes(),
      " and scale_b[0].stride()=",
      scale_b[0].strides());

  ScaledGemmEpilogue epilogue;
  if (accumulator.has_value()) {
    TORCH_CHECK_VALUE(
        reinterpret_cast<uintptr_t>(accumulator->const_data_ptr()) % 16 == 0,
        "input data pointer must be 16-byte aligned");
    TORCH_CHECK_VALUE(
        !accumulator->is_neg(), "input must not be a negative view");
    epilogue.alpha = alpha.to<float>();
    epilogue.beta = beta.to<float>();
    if (mat_a.size(0) == 0 || mat_a.size(1) == 0 || mat_b.size(1) == 0 ||
        epilogue.alpha == 0.0f) {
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

  if (gemm_impl == ScaledGemmImplementation::TENSORWISE_TENSORWISE) {
    _scaled_tensorwise_tensorwise(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias_opt,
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
        bias_opt,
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
        bias_opt,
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
        bias_opt,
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
        bias_opt,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MXFP8_MXFP8) {
    _scaled_mxfp8_mxfp8(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias_opt,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::MXFP4_MXFP4) {
    _scaled_mxfp4_mxfp4(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias_opt,
        out_dtype_,
        use_fast_accum,
        out_mut,
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::NVFP4_NVFP4) {
    _scaled_nvfp4_nvfp4(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias_opt,
        out_dtype_,
        use_fast_accum,
        out_mut,
        scale_a[1],
        scale_b[1],
        epilogue);
  } else if (gemm_impl == ScaledGemmImplementation::NVFP4_NVFP4_SINGLE_SCALE) {
    _scaled_nvfp4_nvfp4(
        mat_a,
        mat_b,
        scale_a[0],
        scale_b[0],
        bias_opt,
        out_dtype_,
        use_fast_accum,
        out_mut,
        std::nullopt,
        std::nullopt,
        epilogue);
  } else {
    TORCH_CHECK_VALUE(
        false, "Invalid state - found an implementation, but not really");
  }
}

// V2: Computes matrix multiply + bias while applying scaling to input and
// output matrices. Scales are applicable when matrices are of Float8 or
// Float4 (packed) type and assumed to be equal to 1.0 by default. If output
// matrix type is 16 or 32-bit type, scale_result is not applied.
// Known limitations:
//  - Only works if mat1 is row-major and mat2 is column-major
//  - Only works if matrices sizes are divisible by 32
//  - If 1-dimensional tensors are used then scale_a should be size =
//  mat1.size(0)
//    and scale_b should have size = to mat2.size(1)
//  Arguments:
//    - `mat_a`: the first operand of the matrix multiply, can be type
//    `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch.float4_e2m1fn_x2`
//    - `mat_b`: the second operand of the matrix multiply, can be type
//    `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch.float4_e2m1fn_x2`
//    - `scale_a`: a tensor with the inverse scale of `mat1`, whose
//    shape/strides/dtype depend on the scaling scheme
//    - `scale_recipe_a`: An integer corresponding to an enum describing the
//    scaling scheme used for `scale_a`
//    - `swizzle_a`: An integer corresponding to a `SwizzleType` enum describing
//    the swizzling scheme for `scale_a`.
//        Not supported for XPU for now.
//    - `scale_b`: a tensor with the inverse scale of `mat2`, whose
//    shape/strides/dtype depend on the scaling scheme
//    - `scale_recipe_b`: An integer corresponding to an enum describing the
//    scaling scheme used for `scale_b`
//    - `swizzle_b`: An integer corresponding to a `SwizzleType` enum describing
//    the swizzling scheme for `scale_b`.
//        Not supported for XPU for now.
//    - `bias`: the bias, can be type `torch.float16` or `torch.bfloat16`
//    - `out_dtype`: the output dtype, can either be a float8 or a higher
//    precision floating point type
//    - `contraction_dim`: describe which dimensions are `K` in the matmul.
//       Not supported for XPU. Should always be empty.
//    - `use_fast_accum`: Not supported for XPU, should always be false.
//    - `out`: a reference to the output tensor
// Note: The `contraction_dim` is not actually used in this kernel for now,
// but is accepted to keep the XPU/CUDA signatures aligned. Shape inference +
// output allocation happens in TORCH_META_FUNC(_scaled_mm_v2).
TORCH_IMPL_FUNC(_scaled_mm_xpu_v2_out)
(const Tensor& mat_a,
 const Tensor& mat_b,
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
  _scaled_mm_xpu_v2_impl(
      mat_a,
      mat_b,
      scale_a_list,
      scale_recipe_a,
      swizzle_a,
      scale_b_list,
      scale_recipe_b,
      swizzle_b,
      bias,
      use_fast_accum,
      out,
      std::nullopt,
      Scalar(0),
      Scalar(1));
}

TORCH_IMPL_FUNC(_scaled_addmm_xpu_out)
(const Tensor& self,
 const Tensor& mat1,
 const Tensor& mat2,
 const at::ITensorListRef& scale_a_list,
 IntArrayRef recipe_a,
 IntArrayRef swizzle_a,
 const at::ITensorListRef& scale_b_list,
 IntArrayRef recipe_b,
 IntArrayRef swizzle_b,
 IntArrayRef contraction_dim,
 const Scalar& beta,
 const Scalar& alpha,
 bool use_fast_accum,
 const Tensor& out) {
  _scaled_mm_xpu_v2_impl(
      mat1,
      mat2,
      scale_a_list,
      recipe_a,
      swizzle_a,
      scale_b_list,
      recipe_b,
      swizzle_b,
      at::OptionalTensorRef(),
      use_fast_accum,
      out,
      self,
      beta,
      alpha);
}

} // namespace at::native
