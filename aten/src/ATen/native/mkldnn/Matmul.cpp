#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/Config.h>
#include <ATen/Context.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/mkldnn/Matmul.h>

#if !AT_MKLDNN_ENABLED()


namespace at::native {

void mkldnn_matmul(
    const Tensor &mat1,
    const Tensor &mat2,
    const Tensor &result,
    float beta,
    float alpha) {
  TORCH_CHECK(false, "mkldnn_matmul: ATen not compiled with MKLDNN support");
}

bool use_mkldnn_bf16_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result_opt){
  return false;
}

bool use_mkldnn_fp16_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result_opt){
  return false;
}

bool mkldnn_bf16_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const c10::BFloat16 *a, int64_t lda,
    const c10::BFloat16 *b, int64_t ldb,
    float beta,
    c10::BFloat16 *c, int64_t ldc) {
  return false;
}

bool mkldnn_fp16_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const c10::Half *a, int64_t lda,
    const c10::Half *b, int64_t ldb,
    float beta,
    c10::Half *c, int64_t ldc) {
  return false;
}
bool mkldnn_reduced_f32_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const float *a, int64_t lda,
    const float *b, int64_t ldb,
    float beta,
    float *c, int64_t ldc){
      return false;
    }

bool use_mkldnn_bf32_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
    return false;
}

bool use_mkldnn_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
    return false;
}

void mkldnn_matmul_i8i8i32(
    const Tensor &mat1,
    const Tensor &mat2,
    const Tensor &result) {
  TORCH_INTERNAL_ASSERT(false, __func__, ": ATen not compiled with MKLDNN support");
}

bool use_mkldnn_tf32_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
    return false;
}

} // namespace at::native


#else // AT_MKLDNN_ENABLED

#include <ATen/native/mkldnn/MKLDNNCommon.h>
#include <ATen/native/mkldnn/Utils.h>
#include <ATen/native/mkldnn/detail/Matmul.h>

namespace at::native {

static bool use_mkldnn_bf16_matmul() {
  return at::globalContext().userEnabledMkldnn() && mkldnn_bf16_device_check();
}

static bool use_mkldnn_fp16_matmul() {
  return at::globalContext().userEnabledMkldnn() && mkldnn_fp16_device_check();
}

static bool use_mkldnn_bf32_matmul() {
  return use_mkldnn_bf16_matmul() && at::globalContext().float32Precision(at::Float32Backend::MKLDNN, at::Float32Op::MATMUL) == at::Float32Precision::BF16;
}


static bool use_mkldnn_tf32_matmul() {
#if defined(__x86_64__) || defined(_M_X64)
    return cpuinfo_has_x86_amx_fp16() && at::globalContext().float32Precision(at::Float32Backend::MKLDNN, at::Float32Op::MATMUL) == at::Float32Precision::TF32;
#else
    return false;  // TF32 not supported on power system
#endif
}

// returns an MkldnnMemory
// - dims: shape e.g: {M,N}
// - idtype: oneDNN data type e.g: (f32, bf16, f16)
// - strides: Memory layout
// - data: data pointer
template <typename scalar_t>
inline mkldnn::MkldnnMemory make_ideep_tensor(
    std::vector<int64_t> dims,
    dnnl::memory::data_type idtype,
    dnnl::memory::dims& strides,
    scalar_t *data){
    mkldnn::MkldnnMemory res({
      dims,
      idtype,
      strides
      },
    data);
    return res;
  }

template<typename scalar_t>
static inline typename std::enable_if_t<
    std::is_same_v<scalar_t, float> ||
    std::is_same_v<scalar_t, c10::Half> ||
    std::is_same_v<scalar_t, c10::BFloat16>,
    bool>
mkldnn_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const scalar_t *a_data, int64_t lda,
    const scalar_t *b_data, int64_t ldb,
    float beta,
    scalar_t *c_data, int64_t ldc) {
  bool bf16_usable = std::is_same_v<scalar_t, c10::BFloat16> && use_mkldnn_bf16_matmul();
  bool fp16_usable = std::is_same_v<scalar_t, c10::Half> && use_mkldnn_fp16_matmul();
  bool bf32_usable = std::is_same_v<scalar_t, float> && use_mkldnn_bf32_matmul();
  bool tf32_usable = std::is_same_v<scalar_t, float> && use_mkldnn_tf32_matmul();
  if ( !(bf16_usable || fp16_usable || bf32_usable || tf32_usable) ||
      (m * n * k <= 16 * 16 * 16) || (alpha == 0.0f)) {
    return false;
  }

  mkldnn::Attr op_attr;
  // Use mkldnn post ops to perform the add.
  if (beta != 0.0f) {
    op_attr = mkldnn::Attr::fuse_sum();
  }
  if (bf32_usable) op_attr.set_fpmath_mode(dnnl_fpmath_mode_bf16); // bf32 path
  if (tf32_usable) op_attr.set_fpmath_mode(dnnl_fpmath_mode_tf32); // tf32 path

  // NOTE: View as c-contiguous to avoid extra reordering in mkldnn
  // Use identity: C = AB <=> C^T = B^T A^T
  dnnl::memory::dims a_strides{{lda, 1}}, b_strides{{ldb, 1}}, c_strides{{ldc, 1}};
  if (transa != TransposeType::NoTranspose) {
    std::swap(a_strides[0], a_strides[1]);
  }
  if (transb != TransposeType::NoTranspose) {
    std::swap(b_strides[0], b_strides[1]);
  }

  auto idtype = dnnl::memory::data_type::bf16;
  if constexpr (std::is_same_v<scalar_t, c10::Half>) {
    idtype = dnnl::memory::data_type::f16;
  }
  if constexpr (std::is_same_v<scalar_t, float>) {
    idtype = dnnl::memory::data_type::f32;
  }

  mkldnn::MkldnnMemory a = make_ideep_tensor<scalar_t>({k, m}, idtype, a_strides, const_cast<scalar_t*>(a_data));
  mkldnn::MkldnnMemory b = make_ideep_tensor<scalar_t>({n, k}, idtype, b_strides, const_cast<scalar_t*>(b_data));
  mkldnn::MkldnnMemory c = make_ideep_tensor<scalar_t>({n, m}, idtype, c_strides, c_data);
  mkldnn::MkldnnMemory src = b;

#if defined(__aarch64__) && AT_MKLDNN_ACL_ENABLED()
  if constexpr (std::is_same_v<scalar_t, c10::Half>) {
    const bool src_is_dense = transb == TransposeType::NoTranspose
        ? n == 1 || ldb == k
        : k == 1 || ldb == n;
    // FP16 matmul on AArch64 requires a dense source tensor to pick up the optimized kernel
    // falls back to ref otherwise
    if (!src_is_dense) {
      src.init({n, k}, idtype);
      b.reorder_to(src);
    }
  }
#endif

  mkldnn::matmul_forward(src, a, c, alpha, beta, op_attr);

  if (c.get_data_handle() != c_data){
    // matmul_forward will query oneDNN expect format of output
    // if given output format is not expected, matmul_forward will re-init an output buffer
    // under this case, we need copy the re-inited buffer back to given buffer
    mkldnn::MkldnnMemory real_output = make_ideep_tensor<scalar_t>({n,m}, idtype, c_strides, c_data);
    c.reorder_to(real_output);
  }
  return true;
}

template<typename scalar_t>
inline typename std::enable_if_t<
    std::is_same_v<scalar_t, c10::BFloat16>,
    bool>
mkldnn_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const scalar_t *a_data, int64_t lda,
    const scalar_t *b_data, int64_t ldb,
    float beta,
    float* c_data, int64_t ldc) {
// introduce heuristic to validate dispatch to MKLDNN
// (m * n * k <= 16 * 16 * 16)
  bool bf16_usable = use_mkldnn_bf16_matmul();
  if (!bf16_usable) {
    return false;
  }

  mkldnn::Attr op_attr;
  // Use mkldnn post ops to perform the add.
  if (beta != 0.0f) {
    op_attr = mkldnn::Attr::fuse_sum();
  }

  // NOTE: View as c-contiguous to avoid extra reordering in mkldnn
  // Use identity: C = AB <=> C^T = B^T A^T
  dnnl::memory::dims a_strides{{lda, 1}}, b_strides{{ldb, 1}}, c_strides{{ldc, 1}};
  if (transa != TransposeType::NoTranspose) {
    std::swap(a_strides[0], a_strides[1]);
  }
  if (transb != TransposeType::NoTranspose) {
    std::swap(b_strides[0], b_strides[1]);
  }

  auto idtype = dnnl::memory::data_type::bf16;

  mkldnn::MkldnnMemory a = make_ideep_tensor<scalar_t>({k, m}, idtype, a_strides, const_cast<scalar_t*>(a_data));
  mkldnn::MkldnnMemory b = make_ideep_tensor<scalar_t>({n, k}, idtype, b_strides, const_cast<scalar_t*>(b_data));
  mkldnn::MkldnnMemory c = make_ideep_tensor<float>({n, m}, dnnl::memory::data_type::f32, c_strides, c_data);

  mkldnn::matmul_forward(b, a, c, alpha, beta, op_attr);

  if(c.get_data_handle() != c_data){
    // matmul_forward will query onednn expect format of output
    // if given output format is not expected, matmul_forward will re-init an output buffer
    // under this case, we need copy the re-inited buffer back to given buffer
    mkldnn::MkldnnMemory real_output = make_ideep_tensor<float>({n,m}, idtype, c_strides, c_data);
    c.reorder_to(real_output);
  }

  return true;
}

bool mkldnn_bf16_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const c10::BFloat16 *a, int64_t lda,
    const c10::BFloat16 *b, int64_t ldb,
    float beta,
    c10::BFloat16 *c, int64_t ldc) {
#if AT_MKLDNN_ACL_ENABLED()
  if (n == 1 && alpha == 1.0f && is_arm_neoverse()) {
    return false;
  }
#endif
  return mkldnn_gemm<c10::BFloat16>(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool mkldnn_bf16f32_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const c10::BFloat16 *a, int64_t lda,
    const c10::BFloat16 *b, int64_t ldb,
    float beta,
    float *c, int64_t ldc) {
  return mkldnn_gemm<c10::BFloat16>(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool mkldnn_fp16_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const c10::Half *a, int64_t lda,
    const c10::Half *b, int64_t ldb,
    float beta,
    c10::Half *c, int64_t ldc) {
#if AT_MKLDNN_ACL_ENABLED()
  if (n == 1 && alpha == 1.0f && transa != TransposeType::NoTranspose &&
      transb == TransposeType::NoTranspose && cpuinfo_initialize() &&
      cpuinfo_has_arm_sve()) {
    return false;
  }
#endif
  return mkldnn_gemm<c10::Half>(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

bool mkldnn_reduced_f32_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    float alpha,
    const float *a, int64_t lda,
    const float *b, int64_t ldb,
    float beta,
    float *c, int64_t ldc){
      return mkldnn_gemm<float>(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

void mkldnn_matmul(
    const Tensor &mat1,
    const Tensor &mat2,
    const Tensor &result,
    float beta,
    float alpha) {
  TORCH_CHECK((mat1.dim() == 2 && mat2.dim() == 2) || // aten::addmm
              (mat1.dim() == 3 && mat2.dim() == 3) || // aten::bmm, aten::baddbmm
              (mat1.dim() == 2 && mat2.dim() == 1) || // aten::mv
              (mat1.dim() == 1 && mat2.dim() == 1),  // aten::dot
              "mkldnn_matmul:  unsupported dims for mat and mat2");

#if defined(__aarch64__)
  // oneDNN fast-maths mode (enabled by setting the environment variable
  // ONEDNN_DEFAULT_FPMATH_MODE=BF16) will dispatch fp32 inputs to bf16 kernels
  // where HW permits. So, both fp32 and bf16 inputs are permitted.
  TORCH_CHECK(
      (mat1.scalar_type() == mat2.scalar_type()) &&
          (mat1.scalar_type() == result.scalar_type()) &&
          ((mat1.scalar_type() == at::kFloat) ||
           (mat1.scalar_type() == at::kBFloat16) ||
           (mat1.scalar_type() == at::kHalf)),
      "mkldnn_matmul:  only enabled for fp32, bf16 and fp16 path");
  // device needs to support bf16 if the inputs are of bf16 type
  if (mat1.scalar_type() == at::kBFloat16) {
    TORCH_CHECK(
        mkldnn_bf16_device_check_arm(),
        "mkldnn_matmul: mkldnn_matmul bf16 path needs a cpu with bf16 support");
  }
  // device needs to support fp16 if the inputs are of fp16 type
  if (mat1.scalar_type() == at::kHalf) {
    TORCH_CHECK(
        mkldnn_fp16_device_check_arm(),
        "mkldnn_matmul: mkldnn_matmul fp16 path needs a cpu with fp16 support");
  }
#else
  TORCH_CHECK(
      (mat1.scalar_type() == at::kBFloat16 ||
       mat1.scalar_type() == at::kHalf ||
       mat1.scalar_type() == at::kFloat) &&
          mat2.scalar_type() == mat1.scalar_type() &&
          result.scalar_type() == mat1.scalar_type(),
      "mkldnn_matmul:  only enabled for bf16 and fp16 path");
  if (mat1.scalar_type() == at::kBFloat16 || mat1.scalar_type() == at::kFloat) {
    TORCH_CHECK(
        mkldnn_bf16_device_check(),
        "mkldnn_matmul: mkldnn_matmul bf16 path needs the cpu support avx_ne_convert or avx512bw, avx512vl and avx512dq, or AWS Graviton3");
  } else {
    TORCH_INTERNAL_ASSERT(mat1.scalar_type() == at::kHalf);
    TORCH_CHECK(
        mkldnn_fp16_device_check(),
        "mkldnn_matmul: mkldnn_matmul fp16 path needs the cpu support avx_ne_convert or avx512_fp16");
  }
#endif

  auto mat1_unsqueezed = mat1.dim() == 1 ? mat1.unsqueeze(0) : mat1;
  auto mat2_unsqueezed = mat2.dim() == 1 ? mat2.unsqueeze(1) : mat2;
  auto result_unsqueezed = result.dim() == 1 ? result.unsqueeze(1) : result;
  bool bf32_usable = mat1.scalar_type() == at::kFloat && use_mkldnn_bf32_matmul();
  bool tf32_usable = mat1.scalar_type() == at::kFloat && use_mkldnn_tf32_matmul();

  mkldnn::Attr op_attr;
  // "addmm", "addbmm" "baddbmm" in pytorch allow bias to be 2-D or 3-D tensor
  // but mkldnn matmul primitive only support bias be 1-D tensors
  // to address their differences, we use mkldnn post ops to perform a fused "add" after matrix multiplication is over
  if (beta != 0.0f) op_attr = mkldnn::Attr::fuse_sum();
  if (bf32_usable) op_attr.set_fpmath_mode(dnnl_fpmath_mode_bf16); // bf32 path
  if (tf32_usable) op_attr.set_fpmath_mode(dnnl_fpmath_mode_tf32); // tf32 path
  // If alpha = 0, dose not need actually do gemm computation
  if (alpha == 0)
    return;

  auto is_mkldnn_optimized_format = [&](const Tensor& t) {
    if (t.is_contiguous()) return true;
    const auto sizes = t.sizes();
    const auto strides = t.strides();
    if (t.dim() == 2){
      return strides[0] == 1 && strides[1] == sizes[0];
    } else {
      // dim = 3
      return strides[0] == sizes[1] * sizes[2] && strides[1] == 1 && strides[2] == sizes[1];
    }
  };

  // Mkldnn only optimized for contiguous or transposed (transpose last 2 dim if 3-D tensor) format now
  // Will remove this "contiguous" after mkldnn have fully supported
  Tensor mat1_ = is_mkldnn_optimized_format(mat1_unsqueezed) ? mat1_unsqueezed : mat1_unsqueezed.contiguous();
  Tensor mat2_ = is_mkldnn_optimized_format(mat2_unsqueezed) ? mat2_unsqueezed : mat2_unsqueezed.contiguous();
  // Make sure mat1 and mat2 have default contiguous strides if they are contiguous tensors for better performance.
  mat1_ = may_convert_to_default_contiguous_strides(mat1_);
  mat2_ = may_convert_to_default_contiguous_strides(mat2_);

  // mkldnn_matmul only proceed CPU tensor
  const mkldnn::MkldnnMemory x = memory_view_from_const_dense(mat1_);
  const mkldnn::MkldnnMemory w = memory_view_from_const_dense(mat2_);
  mkldnn::MkldnnMemory y = memory_view_from_dense(result_unsqueezed);
  mkldnn::matmul_forward(x, w, y, alpha, beta, op_attr);
  if (y.get_data_handle() != result.const_data_ptr()){
    // matmul_forward will query onednn expect format of output
    // if given output format is not expected, matmul_forward will re-init an output buffer
    // under this case, we need copy the re-inited buffer back to given buffer
    mkldnn::MkldnnMemory public_y = memory_view_from_dense(result);
    y.reorder_to(public_y);
  }

  if (mat1.dim() == 1 && mat2.dim() == 1){
    // aten::dot
    result.squeeze_();
  }

}

static inline bool checksize(const Tensor& mat1, const Tensor& mat2){
  // if dim = 2, mat1's size = (m * n), mat2's size = (n * k)
  // else if dim = 3, mat1's size = (b * m * n), mat2's size = (b * n * k)
  // else called from aten::mv, mat1.size = (m * n), mat2.size = (n)
  // only m * n * b * k(if exist) are large enough we can get benefit from mkldnn optimized gemm kernel
  constexpr int64_t mkldnn_gemm_min_size = 16 * 16 * 16;
  if (mat1.dim() == 1 && mat2.dim() == 1) {
    // aten::dot
    return mat1.size(0) > mkldnn_gemm_min_size;
  } else if (mat1.dim() == 2 && mat2.dim() == 1) {
    // aten::mv
    return mat1.size(0) * mat1.size(1) > mkldnn_gemm_min_size;
  } else if (mat1.dim() == 2 && mat2.dim() == 2) {
    // aten::addmm
    return mat1.size(0) * mat1.size(1) * mat2.size(1) > mkldnn_gemm_min_size;
  } else {
    // aten::bmm, aten::baddbmm
    return mat1.size(0) * mat1.size(1) * mat1.size(2) * mat2.size(2) > mkldnn_gemm_min_size;
  }
}

bool use_mkldnn_bf16_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
#if defined(__aarch64__)
  if (mkldnn_bf16_device_check_arm()) {
    // onednn fastmath mode can leverage bf16 HW even for the fp32 input, e.g.
    // Arm Neoverse V1 so, don't restrict the mkldnn_matmul only for bf16
    // inputs, allow it for float as well
    return (
        use_mkldnn_bf16_matmul() &&
        (mat1.scalar_type() == mat2.scalar_type()) &&
        (!result.defined() || (mat1.scalar_type() == result.scalar_type())) &&
        ((mat1.scalar_type() == kFloat) || (mat1.scalar_type() == kBFloat16)) &&
        mat1.numel() != 0 && mat2.numel() != 0 && checksize(mat1, mat2));
  } else
#endif
  {
    return (
        use_mkldnn_bf16_matmul() && mat1.scalar_type() == kBFloat16 &&
        mat2.scalar_type() == kBFloat16 &&
        (!result.defined() || result.scalar_type() == kBFloat16) &&
        mat1.numel() != 0 && mat2.numel() != 0 && checksize(mat1, mat2));
  }
}

bool use_mkldnn_fp16_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
  return (
      use_mkldnn_fp16_matmul() && mat1.scalar_type() == kHalf &&
      mat2.scalar_type() == kHalf &&
      (!result.defined() || result.scalar_type() == kHalf) &&
      mat1.numel() != 0 && mat2.numel() != 0 && checksize(mat1, mat2));
}

bool use_mkldnn_bf32_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
  return (
      use_mkldnn_bf32_matmul() && mat1.scalar_type() == kFloat &&
      mat2.scalar_type() == kFloat &&
      (!result.defined() || result.scalar_type() == kFloat) &&
      mat1.numel() != 0 && mat2.numel() != 0 && checksize(mat1, mat2));
}

bool use_mkldnn_tf32_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
  return (
      use_mkldnn_tf32_matmul() && mat1.scalar_type() == kFloat &&
      mat2.scalar_type() == kFloat &&
      (!result.defined() || result.scalar_type() == kFloat) &&
      mat1.numel() != 0 && mat2.numel() != 0 && checksize(mat1, mat2));
}

bool use_mkldnn_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    const Tensor& result) {
  return (
      use_mkldnn_bf16_matmul(mat1, mat2, result) ||
      use_mkldnn_fp16_matmul(mat1, mat2, result) ||
      use_mkldnn_bf32_matmul(mat1, mat2, result) ||
      use_mkldnn_tf32_matmul(mat1, mat2, result));
}

#if defined(__aarch64__)
static void _mkldnn_matmul_i8i8i32_with_primitive(
    const Tensor &mat1,
    const Tensor &mat2,
    const Tensor &result) {
  // Create ITensors for oneDNN computation
  dnnl::memory::data_type src_dtype;
  if (mat1.scalar_type() == at::kByte) {
    src_dtype = dnnl::memory::data_type::u8;
  } else {
    src_dtype = dnnl::memory::data_type::s8;
  }
  auto src = mkldnn::MkldnnMemory(
      {mat1.sizes().vec(),
       src_dtype,
       mat1.strides().vec()},
      const_cast<void*>(mat1.const_data_ptr()));
  auto wei = mkldnn::MkldnnMemory(
      {mat2.sizes().vec(),
       dnnl::memory::data_type::s8,
       mat2.strides().vec()},
      const_cast<void*>(mat2.const_data_ptr()));
  auto dst = mkldnn::MkldnnMemory(
      {result.sizes().vec(),
       dnnl::memory::data_type::s32,
       result.strides().vec()},
      result.mutable_data_ptr());
  // Create primitive desc
  auto engine = mkldnn::Engine::cpu_engine();
  mkldnn::Attr op_attr;
  op_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
  auto src_desc = src.get_desc();
  auto wei_desc = dnnl::memory::desc(
      mat2.sizes().vec(), dnnl::memory::data_type::s8, dnnl::memory::format_tag::any);
  auto dst_desc = dst.get_desc();
  auto prim_desc = dnnl::matmul::primitive_desc(
      engine, src_desc, wei_desc, dst_desc, op_attr);
  // Reorder mat2 if needed
  auto expected_weight = wei.reorder_if_differ_in(prim_desc.weights_desc());
  // Prepare args for primitive
  mkldnn::MkldnnMemory scratchpad(prim_desc.scratchpad_desc());
  std::unordered_map<int, dnnl::memory> args;
  args.insert({DNNL_ARG_SRC, src});
  args.insert({DNNL_ARG_WEIGHTS, expected_weight});
  args.insert({DNNL_ARG_DST, dst});
  args.insert({DNNL_ARG_SCRATCHPAD, scratchpad});
  // Create primitive and execute
  auto primitive = dnnl::matmul(prim_desc);
  primitive.execute(mkldnn::IStream::default_stream(), args);
}
#else
// How oneDNN's row-major gemm can read `t` in place: as itself ('N') or as its
// transpose ('T'), with a leading dimension spanning a full row or column.
static std::optional<std::pair<char, int64_t>> _blas_layout(const Tensor& t) {
  const int64_t rows = t.size(0), cols = t.size(1);
  if ((cols == 1 || t.stride(1) == 1) && (rows == 1 || t.stride(0) >= cols)) {
    return std::make_pair('N', rows == 1 ? cols : t.stride(0));
  }
  if ((rows == 1 || t.stride(0) == 1) && (cols == 1 || t.stride(1) >= rows)) {
    return std::make_pair('T', cols == 1 ? rows : t.stride(1));
  }
  return std::nullopt;
}

template <typename a_type>
static void _mkldnn_gemm_i8i8i32_with_blas(
  const Tensor& self,
  const Tensor& mat2,
  const Tensor& result) {
    const int m = result.size(0);
    const int n = result.size(1);
    const int k = self.size(1);

    const auto [transa, lda] = _blas_layout(self).value();
    const auto [transb, ldb] = _blas_layout(mat2).value();
    const char offsetc = 'F';
    const int ldc = n;

    const float alpha = 1;
    const float beta = 0;

    a_type ao = 0;
    int8_t bo = 0;
    int32_t co = 0;

    #define CALL_DNNL_GEMM(gemm_func, a_ptr_type, a_data_ptr) \
      gemm_func(                                              \
        transa, transb, offsetc, m, n, k,                     \
        alpha,                                                \
        static_cast<a_ptr_type>(a_data_ptr), lda, ao,         \
        static_cast<int8_t*>(const_cast<void*>(mat2.const_data_ptr())), ldb, bo, \
        beta,                                                 \
        static_cast<int32_t*>(result.mutable_data_ptr()), ldc, &co)

    dnnl::status status;
    if (self.scalar_type() == at::kByte) { //uint8
      status = CALL_DNNL_GEMM(
          dnnl::gemm_u8s8s32,
          uint8_t*,
          const_cast<void*>(self.const_data_ptr()));
    } else { //int8
      status = CALL_DNNL_GEMM(
          dnnl::gemm_s8s8s32,
          int8_t*,
          const_cast<void*>(self.const_data_ptr()));
    }

    TORCH_CHECK(
      status == dnnl::status::success,
      "oneDNN i8i8i32 gemm failed, dnnl_status_t=", static_cast<int>(status),
      ", transa=", transa, ", transb=", transb,
      ", m=", m, ", n=", n, ", k=", k,
      ", lda=", lda, ", ldb=", ldb, ", ldc=", ldc,
      ", self sizes=", self.sizes(), " strides=", self.strides(),
      ", mat2 sizes=", mat2.sizes(), " strides=", mat2.strides());
  }
#endif

void mkldnn_matmul_i8i8i32(
    const Tensor &mat1,
    const Tensor &mat2,
    const Tensor &result) {
  // x:u8 or s8 * w:s8 -> y:s32
  // both inputs should be 2d
#if defined(__aarch64__)
  // oneDNN's int8 gemm API has no AArch64 kernel (it runs ref_gemm_s8x8s32), so
  // the fast path here is the matmul primitive rather than the x86 gemm route.
  // On AArch64 the matmul primitive dispatches to jit:int8, which only accepts
  // a row-major src (other layouts fall back to a much slower kernel).
  // contiguous() is a no-op when mat1 is already row-major.
  _mkldnn_matmul_i8i8i32_with_primitive(mat1.contiguous(), mat2, result);
#else
  // x86 has optimized int8 kernels behind the gemm API. Operands it cannot read
  // in place are copied, since the matmul primitive only has a reference kernel
  // for them (orders of magnitude slower).
  const Tensor a = _blas_layout(mat1) ? mat1 : mat1.clone(at::MemoryFormat::Preserve);
  const Tensor b = _blas_layout(mat2) ? mat2 : mat2.clone(at::MemoryFormat::Preserve);
  if (a.scalar_type() == at::kByte) {
    _mkldnn_gemm_i8i8i32_with_blas<uint8_t>(a, b, result);
  } else {
    _mkldnn_gemm_i8i8i32_with_blas<int8_t>(a, b, result);
  }
#endif
}

} // namespace at

#endif // AT_MKLDNN_ENABLED
