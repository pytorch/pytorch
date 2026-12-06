#include <ATen/BlasBackend.h>
#include <ATen/Context.h>
#include <ATen/ExpandUtils.h>
#include <ATen/Tensor.h>
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/mkldnn/xpu/detail/Attr.h>
#include <ATen/native/mkldnn/xpu/detail/DnnlExt.h>
#include <ATen/native/mkldnn/xpu/detail/oneDNN.h>
#include <ATen/native/mkldnn/xpu/detail/oneDNNContext.h>
#include <c10/core/ScalarType.h>
#include <c10/xpu/XPUFunctions.h>

#include <oneapi/dnnl/dnnl.hpp>
#include <cstdint>
#include <numeric>

namespace at::native::onednn {
static at::Tensor broadcast_bias2D(
    at::Tensor& dst,
    at::Tensor& bias,
    int64_t m,
    int64_t n) {
  switch (bias.dim()) {
    case 1:
      TORCH_CHECK(
          bias.size(0) == n || bias.size(0) == 1,
          "matmul supports [n] or [1] when bias dim is 1, but b.size() is:",
          bias.size(0));
      break;
    case 2:
      if ((bias.size(0) == m && bias.size(1) == n) ||
          (bias.size(0) == m && bias.size(1) == 1) ||
          (bias.size(0) == m && bias.size(1) == 1))
        return bias; // No need to broadcast
      TORCH_CHECK(
          bias.size(0) == 1 && bias.size(1) == 1,
          "matmul supports [m, n] or [1, n] or [m, 1] or [1, 1] when bias dim is 2 ...")
      break;
    case 0:
      TORCH_CHECK(
          bias.numel() == 1, "matmul supports 1 numel when bias dim is [] ...");
      break;
    default:
      TORCH_CHECK(0, "unsupported bias dim in matmul ...");
  }
  bias = bias.expand({1, n}).contiguous();
  return bias;
}

static at::Tensor broadcast_bias3D(
    at::Tensor& dst,
    at::Tensor bias,
    int64_t mb,
    int64_t m,
    int64_t n) {
  switch (bias.dim()) {
    case 1:
      TORCH_CHECK(
          bias.size(0) == n || bias.size(0) == 1,
          "matmul supports [n] or [1] when bias dim is 1, but b.size() is:",
          bias.size(0));
      break;
    case 3:
      TORCH_CHECK(
          are_expandable({mb, m, n}, bias.sizes()),
          "matmul bias must be expandable to:",
          dst.sizes(),
          " but got:",
          bias.sizes());
      break;
    case 0:
      TORCH_CHECK(
          bias.numel() == 1, "matmul supports 1 numel when bias dim is [] ...");
      break;
    default:
      TORCH_CHECK(0, "unsupported bias dim in matmul ...");
  }
  bias = bias.expand({mb, m, n}).contiguous();
  return bias;
}

static at::Tensor broadcast_bias(
    at::Tensor& dst,
    at::Tensor bias,
    int64_t mb,
    int64_t m,
    int64_t n) {
  if (dst.dim() == 2) {
    return broadcast_bias2D(dst, bias, m, n);
  } else {
    return broadcast_bias3D(dst, bias, mb, m, n);
  }
}

void quantized_matmul(
    const at::Tensor& mat1, // act
    double input_scale,
    int64_t input_zero_point,
    const at::Tensor& mat2, // weight
    at::Tensor& weight_scales,
    at::Tensor& weight_zero_points,
    at::Tensor& bias,
    const at::Tensor& result, // output
    double output_scale,
    int64_t output_zero_point,
    std::optional<c10::ScalarType> output_dtype,
    std::optional<at::Tensor> other, // extra input for binary-post-op
    double other_scale,
    int64_t other_zero_point,
    const std::string_view& binary_post_op,
    double binary_alpha,
    const std::string_view& unary_post_op,
    torch::List<std::optional<at::Scalar>>& unary_post_op_args,
    std::string_view unary_post_op_algorithm,
    bool m2_trans) {
  // [Note] Quantized Matrix Multiplication at XPU
  // The following code integrates oneDNN quantized gemm. The quantization
  // config we support:
  // activation: s8, u8, fp16, bf16, fp32; per tensor calibrated;
  // symmetric&asymmetric weight: s8; per_tensor/per_channel calibrated;
  // symmetric
  auto attr = Attr(static_cast<float>(1.0 / output_scale), output_zero_point);
  construct_attr_by_post_op(
      binary_post_op,
      binary_alpha,
      other_scale,
      other_zero_point,
      other,
      unary_post_op,
      unary_post_op_args,
      unary_post_op_algorithm,
      attr);

  size_t dims = result.dim();
  auto& engine = GpuEngineManager::Instance().get_engine();
  auto& stream = GpuStreamManager::Instance().get_stream();

  at::Tensor m1 = is_onednn_matmul_strides(mat1) ? mat1 : mat1.contiguous();
  at::Tensor m2 = is_onednn_matmul_strides(mat2) ? mat2 : mat2.contiguous();
  at::Tensor dst =
      is_onednn_matmul_strides(result) ? result : result.contiguous();

  int64_t m = dst.size(-2);
  int64_t n = dst.size(-1);
  int64_t k = m1.size(-1);
  int64_t mb = 1;

  if (dims == 3) {
    mb = dst.size(0);
    TORCH_CHECK(
        mb == m1.size(0) && mb == m2.size(0),
        "batch size mismatch, dst mb: ",
        mb,
        "m1 mb",
        m1.size(0),
        " m2 mb: ",
        m2.size(0));
  }

  bool with_bias = false;
  at::Tensor b = bias;
  if (b.defined()) {
    with_bias = true;
    b = broadcast_bias(dst, b, mb, m, n);
  }
  // bias is fused in post-op for quantized path
  b = b.contiguous(); // avoid reorder 2 times

  auto m1_usr_dt = get_onednn_dtype(m1);
  auto m2_usr_dt = get_onednn_dtype(m2);
  auto dst_usr_dt = get_onednn_dtype(dst);

  auto m1_dt = m1_usr_dt;
  auto m2_dt = m2_usr_dt;
  auto dst_dt = dst_usr_dt;
  dnnl::memory::data_type bias_dt = dnnl::memory::data_type::f32;

  dnnl::memory::desc m1_md, m1_usr_md;
  dnnl::memory::desc m2_md, m2_usr_md;
  dnnl::memory::desc dst_md, dst_usr_md;
  dnnl::memory::desc b_md;

  dnnl::memory::dims m1_dims, m2_dims, dst_dims, bias_dims;
  dnnl::memory::dims m1_strides, m2_strides, dst_strides, bias_strides;
  if (dims == 2) {
    m1_dims = {m, k};
    m2_dims = {k, n}; // (n, 1) (1, n)
    dst_dims = {m, n};

    m1_strides = {m1.stride(0), m1.stride(1)};
    if (m2_trans) {
      m2_strides = {m2.stride(0), m2.stride(1)};
    } else {
      m2_strides = {m2.stride(1), m2.stride(0)};
    }
    dst_strides = {dst.stride(0), dst.stride(1)};
  } else {
    m1_dims = {mb, m, k};
    m2_dims = {mb, k, n};
    dst_dims = {mb, m, n};

    m1_strides = {m1.stride(0), m1.stride(1), m1.stride(2)};
    if (m2_trans) {
      m2_strides = {m2.stride(0), m2.stride(1), m2.stride(2)};
    } else {
      m2_strides = {m2.stride(0), m2.stride(2), m2.stride(1)};
    }
    dst_strides = {dst.stride(0), dst.stride(1), dst.stride(2)};
  }

  if (with_bias) {
    bias_dims = get_onednn_dims(b);
    bias_dt = get_onednn_dtype(b);
    bias_strides = get_onednn_strides(b);
  }

  std::unordered_map<int, dnnl::memory> args;

  dnnl::post_ops po;
  po = attr.extract_post_ops(dst);
  bool m1_need_zp = (input_zero_point != 0);
  bool dst_need_zp = (output_zero_point != 0);
  bool wgh_is_per_channel = weight_scales.numel() > 1;

  dnnl::matmul matmul_p;
  dnnl::matmul::primitive_desc matmul_pd;

  m1_md = dnnl::memory::desc(m1_dims, m1_dt, m1_strides);
  m2_md = dnnl::memory::desc(m2_dims, m2_dt, m2_strides);
  dst_md = dnnl::memory::desc(dst_dims, dst_dt, dst_strides);
  dnnl::primitive_attr pattr;
  pattr.set_post_ops(po);
  pattr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

  at::Tensor m2_sc;
  if (!wgh_is_per_channel) {
    pattr.set_scales_mask(DNNL_ARG_WEIGHTS, 0);
  } else {
    pattr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
  }

  at::Tensor m1_sc;
  dnnl::memory::desc m1_sc_md = dnnl::memory::desc(
      {1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::x);
  int mask_ac = 0;
  pattr.set_scales_mask(DNNL_ARG_SRC, mask_ac);
  if (m1_need_zp) {
    pattr.set_zero_points_mask(DNNL_ARG_SRC, mask_ac);
  }
  pattr.set_scales_mask(DNNL_ARG_DST, mask_ac);
  if (dst_need_zp) {
    pattr.set_zero_points_mask(DNNL_ARG_DST, mask_ac);
  }

  if (with_bias) {
    b_md = dnnl::memory::desc(bias_dims, bias_dt, bias_strides);
    matmul_pd =
        dnnl::matmul::primitive_desc(engine, m1_md, m2_md, b_md, dst_md, pattr);
  } else {
    matmul_pd =
        dnnl::matmul::primitive_desc(engine, m1_md, m2_md, dst_md, pattr);
  }

  matmul_p = dnnl::matmul(matmul_pd);

  m1_usr_md = dnnl::memory::desc(m1_dims, m1_usr_dt, m1_strides);
  m2_usr_md = dnnl::memory::desc(m2_dims, m2_usr_dt, m2_strides);
  dst_usr_md = dnnl::memory::desc(dst_dims, dst_usr_dt, dst_strides);

  auto m1_usr_m = make_onednn_memory(m1_usr_md, engine, m1.const_data_ptr());
  auto m2_usr_m = make_onednn_memory(m2_usr_md, engine, m2.const_data_ptr());
  auto dst_usr_m =
      make_onednn_memory(dst_usr_md, engine, dst.mutable_data_ptr());

  auto expected_m1_md = matmul_pd.src_desc();
  auto expected_m2_md = matmul_pd.weights_desc();
  auto expected_dst_md = matmul_pd.dst_desc();

  dnnl::memory m1_m = m1_usr_m, m2_m = m2_usr_m, dst_m = dst_usr_m;
  at::Tensor m1_, m2_, dst_;

  int64_t scratchpad_size =
      static_cast<int64_t>(matmul_pd.scratchpad_desc().get_size());
  at::Tensor scratchpad_tensor =
      at::empty({scratchpad_size}, m1.options().dtype(at::kByte), std::nullopt);
  auto scratchpad_memory = make_onednn_memory(
      matmul_pd.scratchpad_desc(),
      engine,
      scratchpad_tensor.mutable_data_ptr());
  args.insert({DNNL_ARG_SCRATCHPAD, scratchpad_memory});

  if (attr.with_binary())
    attr.construct_post_binary(args);

  args.insert({DNNL_ARG_SRC, m1_m});
  args.insert({DNNL_ARG_WEIGHTS, m2_m});
  args.insert({DNNL_ARG_DST, dst_m});
  if (b.defined()) {
    auto b_m = make_onednn_memory(b_md, engine, b.const_data_ptr());
    args.insert({DNNL_ARG_BIAS, b_m});
  }

  // Add scale/zp md
  weight_scales = weight_scales.to(at::kFloat);
  dnnl::memory m2_sc_m, m2_zp_m;
  dnnl::memory::desc m2_sc_md = dnnl::memory::desc(
      get_onednn_dims(weight_scales),
      dnnl::memory::data_type::f32,
      dnnl::memory::format_tag::x);
  m2_sc_m =
      make_onednn_memory(m2_sc_md, engine, weight_scales.const_data_ptr());
  args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, m2_sc_m});

  dnnl::memory m1_sc_m, m1_zp_m;
  Tensor m1_sc_tensor, m1_zp_tensor;
  m1_sc_m = dnnl_memory_from_host_scalar(
      static_cast<float>(input_scale), m1_sc_tensor, engine);
  args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, m1_sc_m});
  if (m1_need_zp) {
    m1_zp_m = dnnl_memory_from_host_scalar(
        static_cast<int32_t>(input_zero_point), m1_zp_tensor, engine);
    args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, m1_zp_m});
  }

  dnnl::memory dst_sc_m, dst_zp_m;
  Tensor dst_sc_tensor, dst_zp_tensor;
  dst_sc_m = dnnl_memory_from_host_scalar(
      static_cast<float>(output_scale), dst_sc_tensor, engine);
  args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST, dst_sc_m});
  if (dst_need_zp) {
    dst_zp_m = dnnl_memory_from_host_scalar(
        static_cast<int32_t>(output_zero_point), dst_zp_tensor, engine);
    args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST, dst_zp_m});
  }

  auto qmatmul_event = dnnl::sycl_interop::execute(matmul_p, stream, args);

  if (!dst.is_same(result))
    result.copy_(dst);
}

// Describes how to configure oneDNN scales for a given role/ScalingType
struct ScaleSpec {
  // specifies the way scale values will be applied to an ARG tensor.
  int mask;
  // specifies how scales are grouped along dimensions where
  // multiple scale factors are used.
  dnnl::memory::dims groups;
  // specifies data type for scale factors.
  dnnl::memory::data_type dtype;

  // Helper to compute expected number of elements for scale tensors
  int64_t expected_numel(
      int64_t outer_dim,
      int64_t inner_dim,
      const std::string& arg_type) const {
    // TensorWise: mask=0, groups={} -> single scale
    if (groups.empty()) {
      TORCH_INTERNAL_ASSERT(
          mask == 0,
          "Empty groups only valid for TensorWise (mask=0), got mask=",
          mask);
      return 1; // tensorwise scaling
    }

    TORCH_CHECK(
        arg_type == "src" || arg_type == "wei",
        "Expected arg_type to be 'src' or 'wei', but got '",
        arg_type,
        "'");

    int64_t group_m = groups[0];
    int64_t group_k = groups[1];

    // For RowWise: groups={1, K} for SRC, {K, 1} for WEI
    //     This gives outer_dim scales (M for SRC, N for WEI)
    // For blockwise 1x128: groups = {1, 128} for SRC, {128, 1} for WEI
    //     scale shape: [outer_dim, ceil_div(inner_dim, 128)]
    // For blockwise 1x32 (MXFP8/MXFP4): groups = {1, 32} for SRC, {32, 1} for
    // WEI
    //     scale shape: [outer_dim, ceil_div(inner_dim, 32)]
    // For blockwise 1x16 (NVFP4): groups = {1, 16} for SRC, {16, 1} for WEI
    //     scale shape: [outer_dim, ceil_div(inner_dim, 16)]
    if (group_m == 1 && group_k > 1) {
      return outer_dim * at::ceil_div(inner_dim, group_k);
    } else if (group_m > 1 && group_k == 1) {
      return outer_dim * at::ceil_div(inner_dim, group_m);
    }

    // For blockwise 128x128: groups = {128, 128}
    // scale shape: [ceil_div(inner_dim, 128), ceil_div(outer_dim, 128)]
    // Note: XPU/oneDNN does not use L4 padding unlike CUDA cuBLAS.
    // So it won't have something like
    // `round_up<int64_t>(ceil_div<int64_t>(K, 128), 4)`
    if (group_m > 1 && group_k > 1) {
      return at::ceil_div(outer_dim, group_m) *
          at::ceil_div(inner_dim, group_k);
    }

    TORCH_INTERNAL_ASSERT(
        false,
        "Unexpected groups configuration: ",
        groups,
        " for arg_type: ",
        arg_type);
    return 0;
  }
};

// This function defines how to set scales mask and groups according to:
// - Official API:
// https://uxlfoundation.github.io/oneDNN/struct_dnnl_primitive_attr-2.html
// - Quantization Guide:
// https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_quantization.html
//
// The mask and groups parameters work together:
// - mask=0: per-tensor (single scale for whole tensor)
// - mask=(1<<0)|(1<<1): scale varies along both dimensions
// - groups: block sizes for grouping,
// e.g., {128, 1} means 128 elements grouped on dim0
//
// The returned value will be used in
// `set_scales(arg, mask, groups, data_type)`.
static inline ScaleSpec make_scale_spec(
    at::blas::ScalingType scaling_type,
    int64_t M,
    int64_t K,
    int64_t N,
    const std::string& arg_type,
    at::ScalarType scale_dtype = at::kFloat) {
  TORCH_CHECK(
      arg_type == "src" || arg_type == "wei",
      "Expected arg_type to be 'src' or 'wei', but got '",
      arg_type,
      "'");

  bool is_src = (arg_type == "src");

  switch (scaling_type) {
    case at::blas::ScalingType::TensorWise: {
      // Scale tensorwise. The same as `--attr-scales=common`.
      // mask=0: scale whole tensor, groups={}: no grouping needed
      return {0, {}, dnnl::memory::data_type::f32};
    }

    case at::blas::ScalingType::RowWise: {
      // Scale RowWise using block-wise style groups to achieve
      // per-column scaling.
      //   SRC: groups={1, K} -> one scale per row (M scales)
      //   WEI: groups={K, 1} -> one scale per column (N scales)
      return {
          (1 << 0) | (1 << 1),
          is_src ? dnnl::memory::dims{1, K} : dnnl::memory::dims{K, 1},
          dnnl::memory::data_type::f32};
    }

    case at::blas::ScalingType::BlockWise1x128: {
      // Blockwise 1x128 scaling (DeepSeek style)
      // For SRC (A): scale shape [M, ceil_div(K, 128)], groups = {1, 128}
      // For WEI (B): scale shape [ceil_div(K, 128), N], groups = {128, 1}
      int mask = (1 << 0) | (1 << 1); // mask: scale both dim0 and dim1
      auto dt = (scale_dtype == at::kFloat8_e8m0fnu)
          ? dnnl::memory::data_type::e8m0
          : dnnl::memory::data_type::f32;
      return {
          mask,
          is_src ? dnnl::memory::dims{1, 128} : dnnl::memory::dims{128, 1},
          dt};
    }

    case at::blas::ScalingType::BlockWise128x128: {
      // Blockwise 128x128 scaling (2D block scaling)
      // For SRC (A): scale shape [M // 128, K // 128], groups = {128, 128}
      // For WEI (B): scale shape [K // 128, N // 128], groups = {128, 128}
      int mask = (1 << 0) | (1 << 1); // mask: scale both dim0 and dim1
      auto dt = (scale_dtype == at::kFloat8_e8m0fnu)
          ? dnnl::memory::data_type::e8m0
          : dnnl::memory::data_type::f32;
      return {mask, dnnl::memory::dims{128, 128}, dt};
    }

    case at::blas::ScalingType::BlockWise1x32: {
      // Blockwise 1x32 scaling (MXFP8/MXFP4 microscaling)
      // For SRC (A): scale shape [M, ceil_div(K, 32)], groups = {1, 32}
      // For WEI (B): scale shape [ceil_div(K, 32), N], groups = {32, 1}
      // mask={(1 << 0) | (1 << 1)}: Scale on both dim0 and dim1
      // Scale dtype is e8m0
      return {
          (1 << 0) | (1 << 1),
          is_src ? dnnl::memory::dims{1, 32} : dnnl::memory::dims{32, 1},
          dnnl::memory::data_type::e8m0};
    }

    case at::blas::ScalingType::BlockWise1x16: {
      // Blockwise 1x16 scaling (NVFP4)
      // For SRC (A): scale shape [M, ceil_div(K, 16)], groups = {1, 16}
      // For WEI (B): scale shape [ceil_div(K, 16), N], groups = {16, 1}
      // mask={(1 << 0) | (1 << 1)}: Scale on both dim0 and dim1
      // Scale dtype is float8_e4m3fn -> oneDNN f8_e4m3
      return {
          (1 << 0) | (1 << 1),
          is_src ? dnnl::memory::dims{1, 16} : dnnl::memory::dims{16, 1},
          dnnl::memory::data_type::f8_e4m3};
    }

    default:
      TORCH_INTERNAL_ASSERT(
          false,
          "Unsupported scaling_type: ",
          static_cast<int>(scaling_type),
          ". Currently only support TensorWise, RowWise, BlockWise1x128, BlockWise128x128, BlockWise1x32, and BlockWise1x16");
  }
}

sycl::event scaled_matmul(
    const Tensor& mat1,
    const Tensor& mat2,
    Tensor& result,
    const Tensor& scale_a,
    const Tensor& scale_b,
    at::blas::ScalingType scaling_choice_a,
    at::blas::ScalingType scaling_choice_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result,
    bool use_fast_accum,
    const std::optional<at::Tensor>& alpha,
    float gemm_alpha,
    float beta) {
  auto& engine = GpuEngineManager::Instance().get_engine();
  auto& stream = GpuStreamManager::Instance().get_stream();

  // This function will do steps with following steps
  // 1. create memory descriptor
  // 2. call write_to_dnnl_memory() to actually write memory
  // 3. execute

  const int64_t M = mat1.size(0);
  const bool is_fp4 = (mat1.scalar_type() == at::ScalarType::Float4_e2m1fn_x2);
  if (is_fp4) {
    TORCH_INTERNAL_ASSERT(
        mat2.scalar_type() == at::ScalarType::Float4_e2m1fn_x2,
        "Both mat1 and mat2 must be Float4_e2m1fn_x2 when FP4 path is used");
  }
  // Packed FP4 format means actual-K = 2 * reported-K -- adjust
  const int64_t K_multiplier = is_fp4 ? 2 : 1;
  const int64_t K = mat1.size(1) * K_multiplier;
  const int64_t N = mat2.size(1);

  // 1.1 Create memory descriptors. get_onednn_md() respects the tensor's real
  // strides and unpacks Float4_e2m1fn_x2 (2 logical elements per byte) into the
  // logical shape oneDNN's f4_e2m1 descriptor expects.
  //
  // For packed FP4 the x2 packing is along the contraction (K) dim. Which dim
  // is K is fixed by the operand shapes that TORCH_META_FUNC(_scaled_mm_v2)
  // checks: mat1 is [M, K] so K is dim 1; mat2 is [K, N] so K is dim 0. We
  // pass those dims to get_onednn_md instead of re-deriving them from strides;
  // get_onednn_md separately requires the K dim to be contiguous (stride-1).
  std::optional<int> mat1_packed_dim;
  std::optional<int> mat2_packed_dim;
  if (is_fp4) {
    mat1_packed_dim = 1;
    mat2_packed_dim = 0;
  }
  dnnl::memory::desc src_md = get_onednn_md(mat1, mat1_packed_dim);
  dnnl::memory::desc weights_md = get_onednn_md(mat2, mat2_packed_dim);
  dnnl::memory::desc dst_md = get_onednn_md(result);

  dnnl::memory::desc bias_md;
  bool with_bias = bias.has_value();
  at::Tensor possible_reshaped_bias = bias.value_or(at::Tensor());
  if (with_bias) {
    if (possible_reshaped_bias.dim() == 1) {
      possible_reshaped_bias =
          possible_reshaped_bias.reshape({1, possible_reshaped_bias.size(0)});
      bias_md = get_onednn_md(possible_reshaped_bias);
    } else {
      bias_md = get_onednn_md(possible_reshaped_bias);
    }
  }

  // alpha applies a per-tensor multiplier to the matmul product (used by
  // two-level NVFP4 global scaling: alpha = global_scale_a * global_scale_b),
  // and gemm_alpha is the scaled_addmm scalar alpha.
  // CUDA computes alpha*(A@B)+bias. oneDNN applies DNNL_ARG_BIAS *before*
  // post-ops, so when either multiplier is present we apply bias as a
  // binary_add post-op *after* the multiply to preserve the same math.
  // Otherwise, bias stays on the native DNNL_ARG_BIAS path.
  bool with_alpha = alpha.has_value() && alpha->defined();
  bool with_gemm_alpha = gemm_alpha != 1.0f;
  bool bias_as_arg = with_bias && !with_alpha && !with_gemm_alpha;
  bool bias_as_post_op = with_bias && (with_alpha || with_gemm_alpha);

  // 1.2 Create primitive descriptor and set scales mask
  const ScaleSpec src_spec =
      make_scale_spec(scaling_choice_a, M, K, N, "src", scale_a.scalar_type());
  const ScaleSpec wei_spec =
      make_scale_spec(scaling_choice_b, M, K, N, "wei", scale_b.scalar_type());

  dnnl::primitive_attr op_attr = dnnl::primitive_attr();

#if ONEDNN_SUPPORT_DETERMINISTIC
  if (at::globalContext().deterministicAlgorithms() ||
      at::globalContext().deterministicMkldnn())
    op_attr.set_deterministic(true);
#endif

  std::vector<int64_t> default_groups;
  op_attr.set_scales(
      DNNL_ARG_SRC, src_spec.mask, src_spec.groups, src_spec.dtype);
  op_attr.set_scales(
      DNNL_ARG_WEIGHTS, wei_spec.mask, wei_spec.groups, wei_spec.dtype);
  // scale_result tensor currently only supports scalar(TensorWise Scaling).
  bool with_dst_scale = scale_result && scale_result->defined();
  if (with_dst_scale) {
    op_attr.set_scales(DNNL_ARG_DST, 0, {}, dnnl::memory::data_type::f32);
  }

  // Assemble post-ops: optional alpha (binary_mul), optional gemm_alpha
  // (eltwise_linear), optional bias (binary_add), optional beta (sum). Order
  // matters -- both multipliers must be applied to the product before bias is
  // added.
  dnnl::memory::desc alpha_md;
  dnnl::post_ops po;
  if (with_alpha) {
    alpha_md = dnnl::memory::desc(
        {1, 1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
    po.append_binary(dnnl::algorithm::binary_mul, alpha_md);
  }
  if (with_gemm_alpha) {
    po.append_eltwise(dnnl::algorithm::eltwise_linear, gemm_alpha, 0.0f);
  }
  if (bias_as_post_op) {
    po.append_binary(dnnl::algorithm::binary_add, bias_md);
  }
  if (beta != 0.0f) {
    po.append_sum(beta);
  }
  if (po.len() > 0) {
    op_attr.set_post_ops(po);
  }

  op_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

  // 1.3 Create the matmul primitive descriptor
  dnnl::matmul::primitive_desc matmul_pd = bias_as_arg
      ? dnnl::matmul::primitive_desc(
            engine, src_md, weights_md, bias_md, dst_md, op_attr)
      : dnnl::matmul::primitive_desc(
            engine, src_md, weights_md, dst_md, op_attr);

  // 1.4 (Possible) Additional Checks
  // TODO: In case there are memory desc does not align with the actual tensor,
  // we might need to reorder weights similar to CPU's reorder_if_differ_in()
  // call. For example, weights not the same as matmul_pd.weights_desc(),

  // 2. Prepare memory

  // Create memory
  auto src_usr_m = make_onednn_memory(src_md, engine, mat1.const_data_ptr());
  auto weights_usr_m =
      make_onednn_memory(weights_md, engine, mat2.const_data_ptr());
  auto dst_usr_m =
      make_onednn_memory(dst_md, engine, result.mutable_data_ptr());
  dnnl::memory b_usr_m;
  if (with_bias) {
    b_usr_m = make_onednn_memory(
        bias_md, engine, possible_reshaped_bias.const_data_ptr());
  }
  // Prepare scale memory for oneDNN.
  auto make_scale_mem_from_spec =
      [&](const ScaleSpec& spec,
          int64_t expected_numel,
          const at::Tensor& scale_tensor) -> dnnl::memory {
    TORCH_CHECK(
        scale_tensor.numel() == expected_numel,
        "Scale buffer length mismatch. Expected ",
        expected_numel,
        ", got ",
        scale_tensor.numel());
    dnnl::memory::desc scale_md(
        {scale_tensor.numel()}, spec.dtype, dnnl::memory::format_tag::x);
    return make_onednn_memory(scale_md, engine, scale_tensor.const_data_ptr());
  };

  auto scratchpad = make_onednn_memory(
      matmul_pd.scratchpad_desc(), engine, static_cast<void*>(nullptr));

  // 3. Setup Args for exec
  std::unordered_map<int, dnnl::memory> args;
  args.insert({DNNL_ARG_SRC, src_usr_m});
  args.insert({DNNL_ARG_WEIGHTS, weights_usr_m});
  args.insert({DNNL_ARG_DST, dst_usr_m});
  args.insert({DNNL_ARG_SCRATCHPAD, scratchpad});
  if (bias_as_arg) {
    args.insert({DNNL_ARG_BIAS, b_usr_m});
  }

  auto src_sc_mem = make_scale_mem_from_spec(
      src_spec, src_spec.expected_numel(M, K, "src"), scale_a);

  auto wei_sc_mem = make_scale_mem_from_spec(
      wei_spec, wei_spec.expected_numel(N, K, "wei"), scale_b);

  args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_sc_mem});
  args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_sc_mem});

  // Bind post-op operands in the same order they were appended above.
  at::Tensor alpha_f32;
  int post_op_idx = 0;
  if (with_alpha) {
    alpha_f32 = alpha->to(at::kFloat).contiguous();
    auto alpha_mem =
        make_onednn_memory(alpha_md, engine, alpha_f32.const_data_ptr());
    args.insert(
        {DNNL_ARG_ATTR_MULTIPLE_POST_OP(post_op_idx) | DNNL_ARG_SRC_1,
         alpha_mem});
    post_op_idx++;
  }
  if (with_gemm_alpha) {
    post_op_idx++;
  }
  if (bias_as_post_op) {
    args.insert(
        {DNNL_ARG_ATTR_MULTIPLE_POST_OP(post_op_idx) | DNNL_ARG_SRC_1,
         b_usr_m});
    post_op_idx++;
  }

  at::Tensor dst_scale_tensor;
  if (with_dst_scale) {
    // Bind single f32 scalar as DST scale
    dst_scale_tensor = scale_result->to(at::kFloat).contiguous();
    dnnl::memory::desc dst_sc_md(
        {1}, dnnl::memory::data_type::f32, dnnl::memory::format_tag::x);
    auto dst_sc_mem = make_onednn_memory(
        dst_sc_md, engine, dst_scale_tensor.const_data_ptr());
    args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST, dst_sc_mem});
  }

  dnnl::matmul matmul_p = dnnl::matmul(matmul_pd);
  sycl::event matmul_fwd_event =
      dnnl::sycl_interop::execute(matmul_p, stream, args);
  return matmul_fwd_event;
}

static inline void set_quant_primitive_attr(
    primitive_attr& pattr,
    const Tensor& scale,
    const Tensor& zero_point,
    const memory::dims& groups,
    bool is_wei) {
  const int arg = is_wei ? DNNL_ARG_WEIGHTS : DNNL_ARG_SRC;
  pattr.set_scales(
      arg, /* mask */ (1 << 0) + (1 << 1), groups, get_onednn_dtype(scale));
  pattr.set_zero_points(
      arg,
      /* mask */ (1 << 0) + (1 << 1),
      groups,
      get_onednn_dtype(zero_point));
}

void matmul_int4(
    Tensor& result,
    const Tensor& mat1,
    const Tensor& mat2,
    const std::optional<Tensor>& mat1_scale,
    const Tensor& mat2_scale,
    const std::optional<Tensor>& mat1_zero_point,
    const Tensor& mat2_zero_point,
    int64_t group_size,
    const std::optional<Tensor>& bias) {
  bool quantized_act = mat1_scale.has_value();
  TORCH_CHECK(
      quantized_act == mat1_zero_point.has_value(),
      "matmul_int4: mat1_scale and mat1_zero_point must be defined together");

  auto a_sz = mat1.sizes();
  auto c_sz = result.sizes();

  const int m =
      std::reduce(a_sz.begin(), a_sz.end() - 1, 1, std::multiplies<int64_t>());
  const int n = *(c_sz.end() - 1);
  const int k = *(a_sz.end() - 1);

  const int64_t ldb = mat2.strides()[mat2.dim() - 2] * 8; // for int4 matmul
  const int64_t lda = mat1.strides()[mat1.dim() - 2];
  const int64_t ldc = result.strides()[result.dim() - 2];

  bool with_bias = bias.has_value() && bias->defined();
  bias_type_t b_type = with_bias ? bias_type_t::n : bias_type_t::none;
  trans_type_t tt = trans_type_t::nt; // only support nt for int4 matmul

  joint_dtypes_t jd;
  if (mat1.scalar_type() == at::ScalarType::Half) {
    jd = joint_dtypes_t::f16_int4;
  } else if (mat1.scalar_type() == at::ScalarType::BFloat16) {
    jd = joint_dtypes_t::bf16_int4;
  } else if (mat1.scalar_type() == at::ScalarType::Char) {
    jd = joint_dtypes_t::s8_int4;
  } else if (mat1.scalar_type() == at::ScalarType::Byte) {
    jd = joint_dtypes_t::u8_int4;
  } else {
    TORCH_INTERNAL_ASSERT(
        false, "Unsupported data type for int4 matmul: ", mat1.scalar_type());
  }
  TORCH_CHECK(
      quantized_act ==
          (jd == joint_dtypes_t::s8_int4 || jd == joint_dtypes_t::u8_int4),
      "matmul_int4: mat1_scale/mat1_zero_point must be provided if and only if mat1 is int8 or uint8");

  auto f_attr = [&](primitive_attr& pattr) {
    pattr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

    if (jd == joint_dtypes_t::f16_int4) {
      pattr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);
    } else if (jd == joint_dtypes_t::bf16_int4) {
      pattr.set_fpmath_mode(dnnl::fpmath_mode::bf16, true);
    }

    set_quant_primitive_attr(
        pattr, mat2_scale, mat2_zero_point, {group_size, 1}, /* is_wei */ true);
    if (quantized_act) {
      set_quant_primitive_attr(
          pattr, *mat1_scale, *mat1_zero_point, {1, k}, /* is_wei */ false);
    }

#if ONEDNN_SUPPORT_DETERMINISTIC
    if (at::globalContext().deterministicAlgorithms() ||
        at::globalContext().deterministicMkldnn()) {
      pattr.set_deterministic(true);
    }
#endif
  };

  auto device_id = c10::xpu::current_device();
  auto& matmul_ext = matmul_primitive_create_and_cache(
      jd,
      tt,
      b_type,
      m,
      n,
      k,
      lda,
      ldb,
      ldc,
      device_id,
      f_attr,
      mat2_scale.scalar_type(),
      get_onednn_dtype(result),
      group_size);

  auto& engine = GpuEngineManager::Instance().get_engine();

  // set scale and zero point for matmul args
  matmul_ext.set_attribute(
      DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
      const_cast<void*>(mat2_scale.const_data_ptr()),
      [&]() {
        return make_onednn_memory(
            get_onednn_md(mat2_scale), engine, mat2_scale.const_data_ptr());
      });

  // set zp_md for asymmetric quantization
  matmul_ext.set_attribute(
      DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS,
      const_cast<void*>(mat2_zero_point.const_data_ptr()),
      [&]() {
        return make_onednn_memory(
            get_onednn_md(mat2_zero_point),
            engine,
            mat2_zero_point.const_data_ptr());
      });

  if (quantized_act) {
    matmul_ext.set_attribute(
        DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
        const_cast<void*>(mat1_scale->const_data_ptr()),
        [&]() {
          return make_onednn_memory(
              get_onednn_md(*mat1_scale), engine, mat1_scale->const_data_ptr());
        });

    matmul_ext.set_attribute(
        DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC,
        const_cast<void*>(mat1_zero_point->const_data_ptr()),
        [&]() {
          return make_onednn_memory(
              get_onednn_md(*mat1_zero_point),
              engine,
              mat1_zero_point->const_data_ptr());
        });
  }

  // set general args
  std::vector<std::pair<int, void*>> arg_handles;
  arg_handles.reserve(8);

  arg_handles.emplace_back(
      DNNL_ARG_SRC, const_cast<void*>(mat1.const_data_ptr()));
  arg_handles.emplace_back(
      DNNL_ARG_WEIGHTS, const_cast<void*>(mat2.const_data_ptr()));
  arg_handles.emplace_back(DNNL_ARG_DST, result.mutable_data_ptr());

  Tensor bias_contig;
  if (with_bias) {
    bias_contig = bias->contiguous();
    arg_handles.emplace_back(
        DNNL_ARG_BIAS, const_cast<void*>(bias_contig.const_data_ptr()));
  }

  int scratchpad_size = matmul_ext.get_scratchpad_size();
  Tensor scratchpad_tensor = at::empty(
      {scratchpad_size}, mat1.options().dtype(at::kByte), std::nullopt);
  arg_handles.emplace_back(
      DNNL_ARG_SCRATCHPAD, scratchpad_tensor.mutable_data_ptr());

  auto& strm = GpuStreamManager::Instance().get_stream();
  auto qint4_matmul_event =
      matmul_ext.execute(strm, engine, std::move(arg_handles));
}

void woq_matmul_int4(
    Tensor& result, // torchao: [M, K], dtype: fp16,bf16
    const Tensor& mat1_, // torchao: [M, K], dtype: fp16,bf16
    const Tensor& mat2_, // torchao quantized weight, [N, K/8], dtype: uint4x8
    const Tensor& scale, // torchao: [K/group_size, N], dtype: fp16,bf16,fp32
    const Tensor& zp, // torchao: [K/group_size, N], dtype: int8
    int64_t group_size) {
  size_t dims = result.dim();
  TORCH_CHECK(
      dims == 2, "INT4 matmul at XPU only works with 2D input, got ", dims);
  TORCH_CHECK(result.defined(), "oneDNN matmul result should be defined");

  const int device_id = c10::xpu::current_device();
  at::Device cur_device = at::Device(at::kXPU, device_id);
  TORCH_CHECK(
      cur_device == mat1_.device(),
      "_weight_int4pack_mm_with_scales_and_zeros input should be on current device.");

  matmul_int4(
      result,
      mat1_,
      mat2_,
      /*mat1_scale=*/std::nullopt,
      scale,
      /*mat1_zero_point=*/std::nullopt,
      zp,
      group_size,
      /*bias=*/std::nullopt);
}

} // namespace at::native::onednn
