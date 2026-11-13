#include <ATen/OpMathType.h>
#include <ATen/native/mkldnn/xpu/detail/Attr.h>
#include <ATen/native/mkldnn/xpu/detail/Utils.h>
#include <ATen/native/mkldnn/xpu/detail/oneDNN.h>
#include <ATen/ops/full.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/scalar_tensor.h>
#include <ATen/ops/where.h>
#include <oneapi/dnnl/dnnl.hpp>

namespace {

using namespace at::native::onednn;
using logical_tensor = dnnl::graph::logical_tensor;
using data_type = logical_tensor::data_type;
using dims = logical_tensor::dims;
using op = dnnl::graph::op;
using partition = dnnl::graph::partition;

constexpr logical_tensor::data_type sdpa_intermediate_dtype =
    logical_tensor::data_type::f32;

inline data_type to_logical_tensor_data_type(c10::ScalarType scalar_type) {
  return scalar_type == c10::ScalarType::Float        ? data_type::f32
      : scalar_type == c10::ScalarType::Half          ? data_type::f16
      : scalar_type == c10::ScalarType::BFloat16      ? data_type::bf16
      : scalar_type == c10::ScalarType::Float8_e4m3fn ? data_type::f8_e4m3
                                                      : data_type::undef;
}

namespace sdpa_forward {

struct SDPALogicalParams {
  enum class TensorID {
    query,
    key,
    scale,
    neg_inf,
    attn_mask,
    value,
    attention,
    logsumexp,
    dropout_probability,
    dropout_seed,
    dropout_offset,
    q_descale,
    k_descale,
    v_descale,
    p_scale,
    p_descale,
    end,
  };

  logical_tensor query{};
  logical_tensor key{};
  logical_tensor scale{};
  std::optional<logical_tensor> neg_inf;
  std::optional<logical_tensor> attn_mask;
  logical_tensor value{};
  logical_tensor attention{};
  std::optional<logical_tensor> logsumexp;
  std::optional<logical_tensor> dropout_probability;
  std::optional<logical_tensor> dropout_seed;
  std::optional<logical_tensor> dropout_offset;
  std::optional<logical_tensor> q_descale;
  std::optional<logical_tensor> k_descale;
  std::optional<logical_tensor> v_descale;
  std::optional<logical_tensor> p_scale;
  std::optional<logical_tensor> p_descale;

  bool is_causal;
  bool compute_logsumexp;
  bool enable_dropout;
  bool is_fp8;
  bool is_gqa;

  SDPALogicalParams(
      const at::Tensor& query_,
      const at::Tensor& key_,
      const at::Tensor& value_,
      const std::optional<at::Tensor>& q_descale_,
      const std::optional<at::Tensor>& k_descale_,
      const std::optional<at::Tensor>& v_descale_,
      const std::optional<at::Tensor>& attn_mask_,
      const at::Tensor& attention_,
      const at::Tensor& logsumexp_,
      int batch_size,
      int seq_len_q,
      int seq_len_kv,
      int num_head_q,
      int num_head_kv,
      int head_dim_qk,
      int head_dim_v,
      bool is_causal_,
      bool compute_logsumexp_,
      bool enable_dropout_)
      : is_causal(is_causal_),
        compute_logsumexp(compute_logsumexp_),
        enable_dropout(enable_dropout_),
        is_fp8(q_descale_.has_value()),
        is_gqa(num_head_q != num_head_kv) {
    const data_type dtype = to_logical_tensor_data_type(query_.scalar_type());
    TORCH_INTERNAL_ASSERT(
        (dtype != data_type::undef),
        "Only FP16/BF16/FP32/FP8_e4m3fn datatypes are currently supported");
    const data_type out_dtype =
        to_logical_tensor_data_type(attention_.scalar_type());
    TORCH_INTERNAL_ASSERT(
        (out_dtype != data_type::undef),
        "Only FP16/BF16/FP32/FP8_e4m3fn datatypes are currently supported");
    // FP8 dequantizes to f32 internally and casts the output to BF16, so only
    // the non-FP8 path requires query and attention to share a data type.
    TORCH_INTERNAL_ASSERT(
        is_fp8 || dtype == out_dtype,
        "scaled_dot_product_attention_xpu: query and attention tensors should have the same data type.");

    at::Tensor reshaped_query = query_;
    at::Tensor reshaped_key = key_;
    at::Tensor reshaped_value = value_;
    at::Tensor reshaped_q_descale = q_descale_.value_or(at::Tensor());
    at::Tensor reshaped_k_descale = k_descale_.value_or(at::Tensor());
    at::Tensor reshaped_v_descale = v_descale_.value_or(at::Tensor());
    at::Tensor reshaped_attention = attention_;
    at::Tensor reshaped_logsumexp =
        compute_logsumexp ? logsumexp_.unsqueeze(-1) : logsumexp_;
    at::Tensor reshaped_attn_mask = attn_mask_.value_or(at::Tensor());

    // handle broadcasted input tensors for OneDNN
    if (at::native::onednn::is_broadcast(reshaped_query)) {
      at::native::onednn::undo_broadcast(reshaped_query);
    }
    if (at::native::onednn::is_broadcast(reshaped_key)) {
      at::native::onednn::undo_broadcast(reshaped_key);
    }
    if (at::native::onednn::is_broadcast(reshaped_value)) {
      at::native::onednn::undo_broadcast(reshaped_value);
    }
    if (q_descale_.has_value()) {
      if (at::native::onednn::is_broadcast(reshaped_q_descale)) {
        at::native::onednn::undo_broadcast(reshaped_q_descale);
      }
    }
    if (k_descale_.has_value()) {
      if (at::native::onednn::is_broadcast(reshaped_k_descale)) {
        at::native::onednn::undo_broadcast(reshaped_k_descale);
      }
    }
    if (v_descale_.has_value()) {
      if (at::native::onednn::is_broadcast(reshaped_v_descale)) {
        at::native::onednn::undo_broadcast(reshaped_v_descale);
      }
    }
    if (attn_mask_.has_value() &&
        at::native::onednn::is_broadcast(reshaped_attn_mask)) {
      at::native::onednn::undo_broadcast(reshaped_attn_mask);
    }

    if (is_gqa) { // Check whether the attention is a
                  // Grouped-Query Attention (GQA)
      int group_num = num_head_kv;
      int group_size = num_head_q / num_head_kv;
      // oneDNN requires the shape of the query tensor to be represented as
      // [batch_size, num_head_q / num_head_kv, num_head_kv, seq_len_q,
      // head_dim_qk]. Please refer to
      // https://uxlfoundation.github.io/oneDNN/dev_guide_graph_gqa.html#gqa-pattern
      reshaped_query = reshaped_query.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_qk});
      reshaped_key = reshaped_key.unsqueeze(2);
      reshaped_value = reshaped_value.unsqueeze(2);
      reshaped_attention = reshaped_attention.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_v});
      if (compute_logsumexp) {
        reshaped_logsumexp = reshaped_logsumexp.view(
            {batch_size, group_num, group_size, seq_len_q, 1});
      }
      if (attn_mask_.has_value() && reshaped_attn_mask.dim() == 4) {
        // check_attn_mask_shape restricts a 4D mask's head
        // dim to 1 or num_head_q. GQA target shape is
        // [batch, group_num, group_size, seq_q, seq_k]. When mask head == 1
        // we rely on implicit broadcast; when mask head == num_head_q we must
        // split it into [group_num, group_size].
        if (reshaped_attn_mask.size(1) == num_head_q) {
          reshaped_attn_mask = reshaped_attn_mask.reshape(
              {reshaped_attn_mask.size(0),
               group_num,
               group_size,
               reshaped_attn_mask.size(2),
               reshaped_attn_mask.size(3)});
        } else {
          reshaped_attn_mask = reshaped_attn_mask.unsqueeze(2);
        }
      }
    }

#define LOGIC_TENSOR_DESC(name, dtype)     \
  name = {                                 \
      static_cast<size_t>(TensorID::name), \
      dtype,                               \
      reshaped_##name.sizes().vec(),       \
      reshaped_##name.strides().vec()}

#define LOGIC_SCALAR_TENSOR_DESC(name, dtype) \
  name = {                                    \
      static_cast<size_t>(TensorID::name),    \
      dtype,                                  \
      0,                                      \
      logical_tensor::layout_type::strided,   \
      logical_tensor::property_type::host_scalar}

    LOGIC_TENSOR_DESC(query, dtype);
    LOGIC_TENSOR_DESC(key, dtype);
    LOGIC_SCALAR_TENSOR_DESC(scale, logical_tensor::data_type::f32);
    if (is_causal) {
      LOGIC_SCALAR_TENSOR_DESC(neg_inf, logical_tensor::data_type::f32);
    }
    if (attn_mask_.has_value()) {
      const data_type mask_dtype =
          to_logical_tensor_data_type(attn_mask_->scalar_type());
      TORCH_INTERNAL_ASSERT(
          (mask_dtype != data_type::undef),
          "Only FP16/BF16/FP32 datatypes are currently supported for attn_mask");
      LOGIC_TENSOR_DESC(attn_mask, mask_dtype);
    }
    LOGIC_TENSOR_DESC(value, dtype);
    LOGIC_TENSOR_DESC(attention, out_dtype);
    if (compute_logsumexp) {
      TORCH_INTERNAL_ASSERT(
          logsumexp_.scalar_type() == at::kFloat,
          "scaled_dot_product_attention: Expected logsumexp data type in FP32, but got ",
          logsumexp_.scalar_type(),
          " instead.");
      LOGIC_TENSOR_DESC(logsumexp, sdpa_intermediate_dtype);
    }
    if (enable_dropout) {
      LOGIC_SCALAR_TENSOR_DESC(
          dropout_probability, logical_tensor::data_type::f32);
      LOGIC_SCALAR_TENSOR_DESC(dropout_seed, logical_tensor::data_type::s64);
      LOGIC_SCALAR_TENSOR_DESC(dropout_offset, logical_tensor::data_type::s64);
    }
    if (is_fp8) {
      LOGIC_TENSOR_DESC(q_descale, logical_tensor::data_type::f32);
      LOGIC_TENSOR_DESC(k_descale, logical_tensor::data_type::f32);
      LOGIC_TENSOR_DESC(v_descale, logical_tensor::data_type::f32);
      LOGIC_SCALAR_TENSOR_DESC(p_scale, logical_tensor::data_type::f32);
      LOGIC_SCALAR_TENSOR_DESC(p_descale, logical_tensor::data_type::f32);
    }
#undef LOGIC_TENSOR_DESC
#undef LOGIC_SCALAR_TENSOR_DESC
  }

  std::vector<logical_tensor> get_input() const {
    std::vector<logical_tensor> input = {query, key, scale};
    if (neg_inf.has_value()) {
      input.push_back(neg_inf.value());
    }
    if (attn_mask.has_value()) {
      input.push_back(attn_mask.value());
    }
    if (dropout_probability.has_value()) {
      input.push_back(dropout_probability.value());
      input.push_back(dropout_seed.value());
      input.push_back(dropout_offset.value());
    }
    input.push_back(value);
    if (q_descale.has_value()) {
      input.push_back(q_descale.value());
      input.push_back(k_descale.value());
      input.push_back(v_descale.value());
      input.push_back(p_scale.value());
      input.push_back(p_descale.value());
    }
    return input;
  }
  std::vector<logical_tensor> get_output() const {
    std::vector<logical_tensor> output;
    output.push_back(attention);
    if (logsumexp.has_value()) {
      output.push_back(logsumexp.value());
    }
    return output;
  }
};

partition create_sdpa_graph_partition(const SDPALogicalParams& params) {
  // graph building and partitioning
  bool is_causal = params.is_causal;
  bool compute_logsumexp = params.compute_logsumexp;
  bool enable_dropout = params.enable_dropout;
  bool is_fp8 = params.is_fp8;
  data_type dtype = params.query.get_data_type();

  size_t lt_id = static_cast<size_t>(SDPALogicalParams::TensorID::end);
  size_t op_id = 0;

  logical_tensor query = params.query;
  logical_tensor key = params.key;
  std::optional<op> query_dequantize;
  std::optional<op> key_dequantize;
  if (is_fp8) {
    query = logical_tensor(lt_id++, sdpa_intermediate_dtype);
    query_dequantize =
        op(op_id++, op::kind::DynamicDequantize, "query_dequantize");
    query_dequantize->add_inputs({params.query, params.q_descale.value()});
    query_dequantize->add_outputs({query});
    query_dequantize->set_attr<int64_t>(op::attr::mask, params.is_gqa ? 7 : 3);

    key = logical_tensor(lt_id++, sdpa_intermediate_dtype);
    key_dequantize = op(op_id++, op::kind::DynamicDequantize, "key_dequantize");
    key_dequantize->add_inputs({params.key, params.k_descale.value()});
    key_dequantize->add_outputs({key});
    key_dequantize->set_attr<int64_t>(op::attr::mask, 3);
  }

  // OneDNN graph has optimized implementation for `f16` or `bf16` SDPA with
  // `f32` intermediate data type on Intel Graphics Products with Intel(R) Xe
  // Matrix Extensions (Intel(R) XMX) support, which means the
  // Q/K/V tensors have bf16 or f16 data type while the output of the first
  // MatMul, Scale, Mask, and the input of SoftMax are in f32 data type.
  logical_tensor matmul_qk_out{lt_id++, sdpa_intermediate_dtype};
  op matmul_qk{
      op_id++, op::kind::MatMul, {query, key}, {matmul_qk_out}, "matmul_qk"};
  matmul_qk.set_attr<bool>(op::attr::transpose_b, true);

  logical_tensor scaled_qk_out{lt_id++, sdpa_intermediate_dtype};
  op scale_mul{
      op_id++,
      op::kind::Multiply,
      {matmul_qk_out, params.scale},
      {scaled_qk_out},
      "scale_mul"};

  std::optional<logical_tensor> masked_qk_out;

  // For optional additive mask
  std::optional<op> mask_add;

  // For optional implicit causal mask
  std::optional<op> mask_gen_idx_row;
  std::optional<logical_tensor> mask_row_idx;
  std::optional<op> mask_gen_idx_col;
  std::optional<logical_tensor> mask_col_idx;
  std::optional<op> mask_gt;
  std::optional<logical_tensor> mask_gt_out;
  std::optional<op> mask_select;

  if (params.attn_mask.has_value()) {
    TORCH_INTERNAL_ASSERT(
        !is_causal, "Additive mask cannot use with is_causal.");
    masked_qk_out = {lt_id++, sdpa_intermediate_dtype};
    mask_add = {
        op_id++,
        op::kind::Add,
        {scaled_qk_out, params.attn_mask.value()},
        {masked_qk_out.value()},
        "mask_add"};
  } else if (is_causal) {
#if (DNNL_VERSION_MAJOR >= 3 && DNNL_VERSION_MINOR >= 7)
    mask_row_idx = {lt_id++, data_type::s32};
    mask_gen_idx_row = {
        op_id++,
        op::kind::GenIndex,
        {scaled_qk_out},
        {mask_row_idx.value()},
        "mask_gen_idx_row"};
    mask_gen_idx_row->set_attr<int64_t>(op::attr::axis, -2);

    mask_col_idx = {lt_id++, data_type::s32};
    mask_gen_idx_col = {
        op_id++,
        op::kind::GenIndex,
        {scaled_qk_out},
        {mask_col_idx.value()},
        "mask_gen_idx_col"};
    mask_gen_idx_col->set_attr<int64_t>(op::attr::axis, -1);

    mask_gt_out = {lt_id++, data_type::boolean};
    mask_gt = {
        op_id++,
        op::kind::GreaterEqual,
        {mask_row_idx.value(), mask_col_idx.value()},
        {mask_gt_out.value()},
        "mask_gt"};

    masked_qk_out = {lt_id++, sdpa_intermediate_dtype};
    mask_select = {
        op_id++,
        op::kind::Select,
        {mask_gt_out.value(), scaled_qk_out, params.neg_inf.value()},
        {masked_qk_out.value()},
        "mask_select"};
#else
    TORCH_CHECK(
        false,
        "OneDNN v3.7 or later is required for implicit causal mask support.");
#endif
  }

  op softmax{op_id++, op::kind::SoftMax, "softmax"};
  softmax.set_attr<int64_t>(op::attr::axis, -1);
  softmax.set_attr<std::string>(op::attr::mode, "inf_as_zero");

  logical_tensor softmax_out{lt_id++, dtype};
  if (enable_dropout || is_fp8) {
    softmax_out = {lt_id++, sdpa_intermediate_dtype};
  }
  softmax.add_input(masked_qk_out.value_or(scaled_qk_out));
  softmax.add_output(softmax_out);
  if (compute_logsumexp) {
    softmax.add_output(params.logsumexp.value());
  }

  std::optional<op> dropout;
  std::optional<logical_tensor> dropout_softmax_out;
  std::optional<op> dropout_typecast;
  std::optional<logical_tensor> dropout_out;
  if (enable_dropout) {
    dropout_softmax_out = {lt_id++, sdpa_intermediate_dtype};
    dropout = {
        op_id++,
        op::kind::Dropout,
        {softmax_out,
         params.dropout_seed.value(),
         params.dropout_offset.value(),
         params.dropout_probability.value()},
        {dropout_softmax_out.value()},
        "dropout"};
    dropout_out = dropout_softmax_out;
    if (dtype != sdpa_intermediate_dtype) {
      dropout_out = {lt_id++, dtype};
      dropout_typecast = {
          op_id++,
          op::kind::TypeCast,
          {dropout_softmax_out.value()},
          {dropout_out.value()},
          "dropout_typecast"};
    }
  }

  TORCH_CHECK(
      !(enable_dropout && is_fp8),
      "Dropout and FP8 are not supported together.");
  logical_tensor probs;
  logical_tensor value = params.value;
  logical_tensor attention = params.attention;
  std::optional<op> probs_quantize;
  std::optional<op> probs_dequantize;
  std::optional<op> value_dequantize;
  if (enable_dropout) {
    probs = dropout_out.value();
  } else if (is_fp8) {
    // dynamically quantize the probs from f32 to quantized type
    logical_tensor probs_x8 = logical_tensor(lt_id++, dtype);
    probs_quantize = {
        op_id++,
        op::kind::DynamicQuantize,
        {softmax_out, params.p_scale.value()},
        {probs_x8},
        "probs_quantize"};
    probs_quantize->set_attr<std::string>(op::attr::qtype, "per_tensor");

    // dynamically dequant the probs from quantized type to f32
    logical_tensor probs_f32{lt_id++, sdpa_intermediate_dtype};
    probs_dequantize = {
        op_id++,
        op::kind::DynamicDequantize,
        {probs_x8, params.p_descale.value()},
        {probs_f32},
        "probs_dequantize"};
    probs_dequantize->set_attr<std::string>(op::attr::qtype, "per_tensor");
    probs = probs_f32;

    // dynamic dequant the value from quantized type to f32
    logical_tensor value_f32 = logical_tensor(lt_id++, sdpa_intermediate_dtype);
    value_dequantize = {
        op_id++,
        op::kind::DynamicDequantize,
        {value, params.v_descale.value()},
        {value_f32},
        "value_dequantize"};
    value_dequantize->set_attr<int64_t>(op::attr::mask, 3);
    value = value_f32;

    logical_tensor attention_f32 =
        logical_tensor(lt_id++, sdpa_intermediate_dtype);
    attention = attention_f32;
  } else {
    probs = softmax_out;
  }

  op matmul_v{
      op_id++, op::kind::MatMul, {probs, value}, {attention}, "matmul_v"};

  std::optional<op> attention_typecast;
  if (is_fp8) {
    attention_typecast = {
        op_id++,
        op::kind::TypeCast,
        {attention},
        {params.attention},
        "attention_typecast"};
  }

  constexpr auto ekind = dnnl::engine::kind::gpu;
  dnnl::graph::graph g(ekind);
  g.add_op(matmul_qk);
  g.add_op(scale_mul);
  if (mask_add.has_value()) {
    g.add_op(mask_add.value());
  }
  if (is_causal) {
    g.add_op(mask_gen_idx_row.value());
    g.add_op(mask_gen_idx_col.value());
    g.add_op(mask_gt.value());
    g.add_op(mask_select.value());
  }

  g.add_op(softmax);
  if (enable_dropout) {
    g.add_op(dropout.value());
    if (dropout_typecast.has_value()) {
      g.add_op(dropout_typecast.value());
    }
  }
  g.add_op(matmul_v);
  if (is_fp8) {
    g.add_op(query_dequantize.value());
    g.add_op(key_dequantize.value());
    g.add_op(probs_quantize.value());
    g.add_op(probs_dequantize.value());
    g.add_op(value_dequantize.value());
    g.add_op(attention_typecast.value());
  }
  g.finalize();
  auto partitions = g.get_partitions();
  TORCH_INTERNAL_ASSERT(
      (partitions.size() == 1) && partitions[0].is_supported(),
      "oneDNN doesn't support this fusion pattern. If you'd like its support, please submit a issue.");
  return partitions[0];
}

partition& find_or_create_graph_partition(const SDPALogicalParams& params) {
  thread_local PartitionCache cache;
  const data_type dtype = params.query.get_data_type();

  // cache key creation
  // patternID is determined on the basis of the arguments provided
  std::bitset<32> patternID;
  if (dtype == data_type::f16) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Float16), 1);
  }
  if (dtype == data_type::bf16) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Bfloat16), 1);
  }
  if (dtype == data_type::f32) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Float32), 1);
  }
  if (dtype == data_type::f8_e4m3) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Float8), 1);
  }
  // sdp pattern
  patternID.set(static_cast<uint8_t>(PartitionCache::BitType::SdpaPattern), 1);

  // Refer to comments in Utils.h. The first 8 bits are reserved
  int pos = 8;
  // attn_mask
  patternID.set(pos++, params.attn_mask.has_value());
  patternID.set(pos++, params.is_causal);
  // compute_logsumexp
  patternID.set(pos++, params.compute_logsumexp);
  // enable_dropout
  patternID.set(pos++, params.enable_dropout);
  // is_gqa
  patternID.set(pos++, params.is_gqa);

  auto partition_ = cache.find_partition(patternID);
  if (!partition_.has_value()) {
    // partition cache no hit
    // graph building and partitioning
    partition sdp_partition = create_sdpa_graph_partition(params);
    partition_ = cache.insert_partition_cache(patternID, sdp_partition);
  }
  return *partition_;
}
} // namespace sdpa_forward

namespace sdpa_backward {

struct SDPABackwardLogicalParams {
  enum class TensorID {
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    scale,
    neg_inf,
    attn_mask,
    dropout_probability,
    dropout_seed,
    dropout_offset,
    grad_query,
    grad_key,
    grad_value,
    end,
  };

  logical_tensor grad_out{};
  logical_tensor query{};
  logical_tensor key{};
  logical_tensor value{};
  logical_tensor out{};
  logical_tensor logsumexp{};
  logical_tensor scale{};
  std::optional<logical_tensor> neg_inf;
  std::optional<logical_tensor> attn_mask;
  std::optional<logical_tensor> dropout_probability;
  std::optional<logical_tensor> dropout_seed;
  std::optional<logical_tensor> dropout_offset;
  logical_tensor grad_query{};
  logical_tensor grad_key{};
  logical_tensor grad_value{};

  bool is_causal;
  bool is_gqa;
  bool enable_dropout;

  SDPABackwardLogicalParams(
      const at::Tensor& grad_out_,
      const at::Tensor& query_,
      const at::Tensor& key_,
      const at::Tensor& value_,
      const at::Tensor& out_,
      const at::Tensor& logsumexp_,
      const std::optional<at::Tensor>& attn_mask_,
      const at::Tensor& grad_query_,
      const at::Tensor& grad_key_,
      const at::Tensor& grad_value_,
      int batch_size,
      int num_head_q,
      int num_head_kv,
      int seq_len_q,
      int seq_len_kv,
      int head_dim_qk,
      int head_dim_v,
      bool is_causal_,
      bool enable_dropout_)
      : is_causal(is_causal_),
        is_gqa(num_head_q != num_head_kv),
        enable_dropout(enable_dropout_) {
    const data_type dtype = to_logical_tensor_data_type(query_.scalar_type());
    TORCH_INTERNAL_ASSERT(
        (dtype != data_type::undef),
        "Only FP16/BF16/FP32 datatypes are currently supported");
    TORCH_INTERNAL_ASSERT(
        grad_out_.scalar_type() == query_.scalar_type() &&
            grad_out_.scalar_type() == key_.scalar_type() &&
            grad_out_.scalar_type() == value_.scalar_type() &&
            grad_out_.scalar_type() == out_.scalar_type(),
        "scaled_dot_product_attention_backward_xpu: Expected grad_out, q, k, v and out to have the same data type, but got ",
        " grad_out: ",
        grad_out_.scalar_type(),
        ", q: ",
        query_.scalar_type(),
        ", k: ",
        key_.scalar_type(),
        ", v: ",
        value_.scalar_type(),
        ", out: ",
        out_.scalar_type());
    TORCH_INTERNAL_ASSERT(
        logsumexp_.defined() && logsumexp_.scalar_type() == at::kFloat,
        "scaled_dot_product_attention_backward_xpu: Expected logsumexp to be defined and have FP32 data type");

    at::Tensor reshaped_grad_out = grad_out_;
    at::Tensor reshaped_query = query_;
    at::Tensor reshaped_key = key_;
    at::Tensor reshaped_value = value_;
    at::Tensor reshaped_out = out_;
    at::Tensor reshaped_logsumexp = logsumexp_.unsqueeze(-1);
    at::Tensor reshaped_attn_mask = attn_mask_.value_or(at::Tensor());
    at::Tensor reshaped_grad_query = grad_query_;
    at::Tensor reshaped_grad_key = grad_key_;
    at::Tensor reshaped_grad_value = grad_value_;

    // handle broadcasted input tensors for OneDNN
    if (at::native::onednn::is_broadcast(reshaped_grad_out)) {
      at::native::onednn::undo_broadcast(reshaped_grad_out);
    }
    if (at::native::onednn::is_broadcast(reshaped_query)) {
      at::native::onednn::undo_broadcast(reshaped_query);
    }
    if (at::native::onednn::is_broadcast(reshaped_key)) {
      at::native::onednn::undo_broadcast(reshaped_key);
    }
    if (at::native::onednn::is_broadcast(reshaped_value)) {
      at::native::onednn::undo_broadcast(reshaped_value);
    }
    if (attn_mask_.has_value() &&
        at::native::onednn::is_broadcast(reshaped_attn_mask)) {
      at::native::onednn::undo_broadcast(reshaped_attn_mask);
    }

    if (is_gqa) { // Check whether the attention is a
                  // Grouped-Query Attention (GQA)
      int group_num = num_head_kv;
      int group_size = num_head_q / num_head_kv;
      // oneDNN requires the shape of the query tensor to be represented as
      // [batch_size, num_head_q / num_head_kv, num_head_kv, seq_len_q,
      // head_dim_qk]. Please refer to
      // https://uxlfoundation.github.io/oneDNN/dev_guide_graph_gqa.html#gqa-pattern
      reshaped_query = reshaped_query.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_qk});
      reshaped_grad_query = reshaped_grad_query.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_qk});
      reshaped_key = reshaped_key.unsqueeze(2);
      reshaped_grad_key = reshaped_grad_key.unsqueeze(2);
      reshaped_value = reshaped_value.unsqueeze(2);
      reshaped_grad_value = reshaped_grad_value.unsqueeze(2);
      reshaped_out = reshaped_out.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_v});
      reshaped_grad_out = reshaped_grad_out.view(
          {batch_size, group_num, group_size, seq_len_q, head_dim_v});
      reshaped_logsumexp = reshaped_logsumexp.view(
          {batch_size, group_num, group_size, seq_len_q, 1});
      if (attn_mask_.has_value() && reshaped_attn_mask.dim() == 4) {
        if (reshaped_attn_mask.size(1) == num_head_q) {
          reshaped_attn_mask = reshaped_attn_mask.reshape(
              {reshaped_attn_mask.size(0),
               group_num,
               group_size,
               reshaped_attn_mask.size(2),
               reshaped_attn_mask.size(3)});
        } else {
          reshaped_attn_mask = reshaped_attn_mask.unsqueeze(2);
        }
      }
    }

#define LOGIC_TENSOR_DESC(name, dtype)     \
  name = {                                 \
      static_cast<size_t>(TensorID::name), \
      dtype,                               \
      reshaped_##name.sizes().vec(),       \
      reshaped_##name.strides().vec()}

#define LOGIC_SCALAR_TENSOR_DESC(name, dtype) \
  name = {                                    \
      static_cast<size_t>(TensorID::name),    \
      dtype,                                  \
      0,                                      \
      logical_tensor::layout_type::strided,   \
      logical_tensor::property_type::host_scalar}

    LOGIC_TENSOR_DESC(grad_out, dtype);
    LOGIC_TENSOR_DESC(query, dtype);
    LOGIC_TENSOR_DESC(key, dtype);
    LOGIC_TENSOR_DESC(value, dtype);
    LOGIC_TENSOR_DESC(out, dtype);
    LOGIC_TENSOR_DESC(logsumexp, sdpa_intermediate_dtype);
    LOGIC_SCALAR_TENSOR_DESC(scale, logical_tensor::data_type::f32);
    if (is_causal) {
      LOGIC_SCALAR_TENSOR_DESC(neg_inf, logical_tensor::data_type::f32);
    }
    if (attn_mask_.has_value()) {
      const data_type mask_dtype =
          to_logical_tensor_data_type(attn_mask_->scalar_type());
      TORCH_INTERNAL_ASSERT(
          (mask_dtype != data_type::undef),
          "Only FP16/BF16/FP32 datatypes are currently supported for attn_mask");
      LOGIC_TENSOR_DESC(attn_mask, mask_dtype);
    }
    LOGIC_TENSOR_DESC(grad_query, dtype);
    LOGIC_TENSOR_DESC(grad_key, dtype);
    LOGIC_TENSOR_DESC(grad_value, dtype);
    if (enable_dropout) {
      LOGIC_SCALAR_TENSOR_DESC(
          dropout_probability, logical_tensor::data_type::f32);
      LOGIC_SCALAR_TENSOR_DESC(dropout_seed, logical_tensor::data_type::s64);
      LOGIC_SCALAR_TENSOR_DESC(dropout_offset, logical_tensor::data_type::s64);
    }
#undef LOGIC_TENSOR_DESC
  }
  std::vector<logical_tensor> get_input() const {
    std::vector<logical_tensor> input = {
        grad_out, query, key, value, out, logsumexp, scale};
    if (neg_inf.has_value()) {
      input.push_back(neg_inf.value());
    }
    if (attn_mask.has_value()) {
      input.push_back(attn_mask.value());
    }
    if (dropout_probability.has_value()) {
      input.push_back(dropout_probability.value());
      input.push_back(dropout_seed.value());
      input.push_back(dropout_offset.value());
    }
    return input;
  }
  std::vector<logical_tensor> get_output() const {
    std::vector<logical_tensor> output = {grad_query, grad_key, grad_value};
    return output;
  }
};

partition create_sdpa_backward_graph_partition(
    const SDPABackwardLogicalParams& params) {
  // graph building and partitioning
  bool is_causal = params.is_causal;
  bool is_gqa = params.is_gqa;
  bool enable_dropout = params.enable_dropout;
  data_type dtype = params.query.get_data_type();

  size_t lt_id = static_cast<size_t>(SDPABackwardLogicalParams::TensorID::end);
  size_t op_id = 0;

  // OneDNN graph has optimized implementation for `f16` or `bf16` SDPA with
  // `f32` intermediate data type on Intel Graphics Products with Intel(R) Xe
  // Matrix Extensions (Intel(R) XMX) support, which means the
  // Q/K/V tensors have bf16 or f16 data type while the output of the first
  // MatMul, Scale, Mask, and the input of SoftMax are in f32 data type.
  logical_tensor matmul_qk_out{lt_id++, sdpa_intermediate_dtype};
  op matmul_qk{
      op_id++,
      op::kind::MatMul,
      {params.query, params.key},
      {matmul_qk_out},
      "matmul_qk"};
  matmul_qk.set_attr<bool>(op::attr::transpose_b, true);

  logical_tensor scaled_qk_out{lt_id++, sdpa_intermediate_dtype};
  op scale_mul{
      op_id++,
      op::kind::Multiply,
      {matmul_qk_out, params.scale},
      {scaled_qk_out},
      "scale_mul"};

  std::optional<logical_tensor> masked_qk_out;

  // For optional additive mask
  std::optional<op> mask_add;

  // For optional implicit causal mask
  std::optional<op> mask_gen_idx_row;
  std::optional<logical_tensor> mask_row_idx;
  std::optional<op> mask_gen_idx_col;
  std::optional<logical_tensor> mask_col_idx;
  std::optional<op> mask_gt;
  std::optional<logical_tensor> mask_gt_out;
  std::optional<op> mask_select;

  if (params.attn_mask.has_value()) {
    TORCH_INTERNAL_ASSERT(
        !is_causal, "Additive mask cannot use with is_causal.");
    masked_qk_out = {lt_id++, sdpa_intermediate_dtype};
    mask_add = {
        op_id++,
        op::kind::Add,
        {scaled_qk_out, params.attn_mask.value()},
        {masked_qk_out.value()},
        "mask_add"};
  } else if (is_causal) {
    mask_row_idx = {lt_id++, data_type::s32};
    mask_gen_idx_row = {
        op_id++,
        op::kind::GenIndex,
        {scaled_qk_out},
        {mask_row_idx.value()},
        "mask_gen_idx_row"};
    mask_gen_idx_row->set_attr<int64_t>(op::attr::axis, -2);

    mask_col_idx = {lt_id++, data_type::s32};
    mask_gen_idx_col = {
        op_id++,
        op::kind::GenIndex,
        {scaled_qk_out},
        {mask_col_idx.value()},
        "mask_gen_idx_col"};
    mask_gen_idx_col->set_attr<int64_t>(op::attr::axis, -1);

    mask_gt_out = {lt_id++, data_type::boolean};
    mask_gt = {
        op_id++,
        op::kind::GreaterEqual,
        {mask_row_idx.value(), mask_col_idx.value()},
        {mask_gt_out.value()},
        "mask_gt"};

    masked_qk_out = {lt_id++, sdpa_intermediate_dtype};
    mask_select = {
        op_id++,
        op::kind::Select,
        {mask_gt_out.value(), scaled_qk_out, params.neg_inf.value()},
        {masked_qk_out.value()},
        "mask_select"};
  }

  // attention_probs = softmax(masked_score) = exp(masked_score - logsumexp)
  logical_tensor sub_out{lt_id++, sdpa_intermediate_dtype};
  op subtract{
      op_id++,
      op::kind::Subtract,
      {masked_qk_out.value_or(scaled_qk_out), params.logsumexp},
      {sub_out},
      "subtract"};
  logical_tensor prob{lt_id++, sdpa_intermediate_dtype};
  op exp{op_id++, op::kind::Exp, {sub_out}, {prob}, "exp"};

  // dropout_probs = dropout(probs)
  std::optional<op> dropout;
  std::optional<logical_tensor> dropout_prob;
  if (enable_dropout) {
    dropout_prob = {lt_id++, sdpa_intermediate_dtype};
    dropout = {
        op_id++,
        op::kind::Dropout,
        {prob,
         params.dropout_seed.value(),
         params.dropout_offset.value(),
         params.dropout_probability.value()},
        {dropout_prob.value()},
        "dropout"};
  }

  // The following matmul doesn't support different input dtypes, insert a
  // typecast
  logical_tensor prob_casted = dropout_prob.value_or(prob);
  op typecast = op(op_id++, op::kind::TypeCast, "typecast");
  if (dtype != sdpa_intermediate_dtype) {
    prob_casted = logical_tensor(lt_id++, dtype);
    typecast.add_inputs({dropout_prob.value_or(prob)});
    typecast.add_outputs({prob_casted});
  }

  // grad_value = prob^T * grad_out
  logical_tensor intermediate_grad_value{lt_id++, dtype};
  op matmul_grad_value{
      op_id++,
      op::kind::MatMul,
      {prob_casted, params.grad_out},
      {is_gqa ? intermediate_grad_value : params.grad_value},
      "matmul_grad_value"};
  matmul_grad_value.set_attr<bool>(op::attr::transpose_a, true);

  // prob^T * grad_out has shape (batch_size, num_head_q, seq_len_kv,
  // head_dim_v), which doesn't match the shape of grad_value
  // (batch_size, num_head_kv, seq_len_kv, head_dim_v) if gqa.
  // Need to do a reduction.
  op reduce_dv = op(op_id++, op::kind::ReduceSum, "reduce_dv");
  if (is_gqa) {
    reduce_dv.set_attr<std::vector<int64_t>>(op::attr::axes, {2});
    reduce_dv.set_attr<bool>(op::attr::keep_dims, true);
    reduce_dv.add_inputs({intermediate_grad_value});
    reduce_dv.add_outputs({params.grad_value});
  }

  // grad_prob = grad_out * value^T
  logical_tensor grad_prob{lt_id++, sdpa_intermediate_dtype};
  op matmul_grad_prob{
      op_id++,
      op::kind::MatMul,
      {params.grad_out, params.value},
      {grad_prob},
      "matmul_grad_prob"};
  matmul_grad_prob.set_attr<bool>(op::attr::transpose_b, true);

  // grad_prob = dropout_bwd(grad_prob) = dropout(grad_prob) if dropout enabled
  std::optional<op> dropout_bwd;
  std::optional<logical_tensor> dropout_grad_prob;
  if (enable_dropout) {
    dropout_grad_prob = {lt_id++, sdpa_intermediate_dtype};
    dropout_bwd = {
        op_id++,
        op::kind::Dropout,
        {grad_prob,
         params.dropout_seed.value(),
         params.dropout_offset.value(),
         params.dropout_probability.value()},
        {dropout_grad_prob.value()},
        "dropout"};
  }

  // grad_masked_score = softmaxbackward(grad_prob)
  // decompos softmax backward: dS = P * (dP - rowsum(O * dO))
  logical_tensor out_dot_gradout{lt_id++, sdpa_intermediate_dtype};
  op mul_odo{
      op_id++,
      op::kind::Multiply,
      {params.out, params.grad_out},
      {out_dot_gradout},
      "mul_odo"};

  logical_tensor reduced_odo{lt_id++, sdpa_intermediate_dtype};
  op reduce_odo{
      op_id++,
      op::kind::ReduceSum,
      {out_dot_gradout},
      {reduced_odo},
      "reducesum_odo"};
  reduce_odo.set_attr<std::vector<int64_t>>(op::attr::axes, {-1});
  reduce_odo.set_attr<bool>(op::attr::keep_dims, true);

  logical_tensor dp_sub_reduced_odo{lt_id++, sdpa_intermediate_dtype};
  op dp_sub{
      op_id++,
      op::kind::Subtract,
      {dropout_grad_prob.value_or(grad_prob), reduced_odo},
      {dp_sub_reduced_odo},
      "dp_sub"};

  logical_tensor grad_masked_score{lt_id++, sdpa_intermediate_dtype};
  op mul_softmax_backward{
      op_id++,
      op::kind::Multiply,
      {prob, dp_sub_reduced_odo},
      {grad_masked_score},
      "mul_softmax_backward"};

  // TODO: add output tensor grad_attn_mask = grad_masked_score once OneDNN
  // supports output grad_attn_mask.

  // grad_scaled_score = grad_masked_score * scale
  logical_tensor grad_scaled_score{lt_id++, sdpa_intermediate_dtype};
  op grad_scale_mul{
      op_id++,
      op::kind::Multiply,
      {grad_masked_score, params.scale},
      {grad_scaled_score},
      "grad_scale_mul"};

  // The following matmul doesn't support different input dtypes, insert a
  // typecast
  logical_tensor grad_scaled_score_cast = grad_scaled_score;
  op typecast2 = op(op_id++, op::kind::TypeCast, "typecast2");
  if (dtype != sdpa_intermediate_dtype) {
    grad_scaled_score_cast = logical_tensor(lt_id++, dtype);
    typecast2.add_inputs({grad_scaled_score});
    typecast2.add_outputs({grad_scaled_score_cast});
  }

  // grad_query = grad_scaled_score_cast * key
  op matmul_grad_query{
      op_id++,
      op::kind::MatMul,
      {grad_scaled_score_cast, params.key},
      {params.grad_query},
      "matmul_grad_query"};

  // grad_key = grad_scaled_score_cast^T * query
  logical_tensor intermediate_grad_key{lt_id++, dtype};
  op matmul_grad_key{
      op_id++,
      op::kind::MatMul,
      {grad_scaled_score_cast, params.query},
      {is_gqa ? intermediate_grad_key : params.grad_key},
      "matmul_grad_key"};
  matmul_grad_key.set_attr<bool>(op::attr::transpose_a, true);

  // same as grad_value, need to do a reduction if gqa
  op reduce_dk = op(op_id++, op::kind::ReduceSum, "reduce_dk");
  if (is_gqa) {
    reduce_dk.set_attr<std::vector<int64_t>>(op::attr::axes, {2});
    reduce_dk.set_attr<bool>(op::attr::keep_dims, true);
    reduce_dk.add_inputs({intermediate_grad_key});
    reduce_dk.add_outputs({params.grad_key});
  }

  constexpr auto ekind = dnnl::engine::kind::gpu;
  dnnl::graph::graph g(ekind);
  g.add_op(matmul_qk);
  g.add_op(scale_mul);
  if (mask_add.has_value()) {
    g.add_op(mask_add.value());
  }
  if (is_causal) {
    g.add_op(mask_gen_idx_row.value());
    g.add_op(mask_gen_idx_col.value());
    g.add_op(mask_gt.value());
    g.add_op(mask_select.value());
  }
  if (is_gqa) {
    g.add_op(reduce_dv);
    g.add_op(reduce_dk);
  }
  g.add_op(subtract);
  g.add_op(exp);
  if (enable_dropout) {
    g.add_op(dropout.value());
  }
  g.add_op(matmul_grad_value);
  g.add_op(matmul_grad_prob);
  if (enable_dropout) {
    g.add_op(dropout_bwd.value());
  }
  g.add_op(mul_odo);
  g.add_op(reduce_odo);
  g.add_op(dp_sub);
  g.add_op(mul_softmax_backward);
  g.add_op(grad_scale_mul);
  g.add_op(matmul_grad_query);
  g.add_op(matmul_grad_key);
  if (dtype != sdpa_intermediate_dtype) {
    g.add_op(typecast);
    g.add_op(typecast2);
  }
  g.finalize();
  auto partitions = g.get_partitions();
  TORCH_INTERNAL_ASSERT(
      (partitions.size() == 1) && partitions[0].is_supported(),
      "oneDNN doesn't support this fusion pattern. If you'd like its support, please submit a issue.");
  return partitions[0];
}

partition& find_or_create_backward_graph_partition(
    const SDPABackwardLogicalParams& params) {
  thread_local PartitionCache cache;
  const data_type dtype = params.query.get_data_type();

  // cache key creation
  // patternID is determined on the basis of the arguments provided
  std::bitset<32> patternID;
  if (dtype == data_type::f16) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Float16), 1);
  }
  if (dtype == data_type::bf16) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Bfloat16), 1);
  }
  if (dtype == data_type::f32) {
    patternID.set(static_cast<uint8_t>(PartitionCache::BitType::Float32), 1);
  }
  // sdpa backward pattern
  patternID.set(
      static_cast<uint8_t>(PartitionCache::BitType::SdpaBwdPattern), 1);

  // Refer to comments in Utils.h. The first 8 bits are reserved
  int pos = 8;
  // attn_mask
  patternID.set(pos++, params.attn_mask.has_value());
  patternID.set(pos++, params.is_causal);
  patternID.set(pos++, params.is_gqa);
  patternID.set(pos++, params.enable_dropout);

  auto partition_ = cache.find_partition(patternID);
  if (!partition_.has_value()) {
    // partition cache no hit
    // graph building and partitioning
    partition sdpa_backward_partition =
        create_sdpa_backward_graph_partition(params);
    partition_ =
        cache.insert_partition_cache(patternID, sdpa_backward_partition);
  }
  return *partition_;
}
} // namespace sdpa_backward
} // namespace

namespace at::native::onednn {

// Ensure tensor satisfies OneDNN Block 2D Copy 64-byte base address alignment
// requirement.
static at::Tensor ensure_alignment_for_sdpa(const at::Tensor& t) {
  if (is_64_bytes_aligned(t)) {
    return t;
  }
  at::Tensor out = t.contiguous();
  if (!is_64_bytes_aligned(out)) {
    out = out.clone();
  }
  return out;
}

void sdpa(
    int batch_size,
    int seq_len_q,
    int seq_len_kv,
    int num_head_q,
    int num_head_kv,
    int head_dim_qk,
    int head_dim_v,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    std::optional<at::Tensor> q_descale,
    std::optional<at::Tensor> k_descale,
    std::optional<at::Tensor> v_descale,
    std::optional<at::Tensor> attn_mask,
    bool is_causal,
    float softmax_scale,
    const Tensor& attention,
    bool compute_logsumexp,
    const Tensor& logsumexp,
    float dropout_probability,
    const Tensor& philox_seed,
    const Tensor& philox_offset) {
  auto& eng = GpuEngineManager::Instance().get_engine();
  auto& strm = GpuStreamManager::Instance().get_stream();

  // Ensure query, key, value, and attn_mask satisfy OneDNN Block 2D Copy
  // alignment requirements (64-byte base address). Attention and logsumexp are
  // guaranteed to be aligned because they are newly allocated.
  const Tensor query_aligned = ensure_alignment_for_sdpa(query);
  const Tensor key_aligned = ensure_alignment_for_sdpa(key);
  const Tensor value_aligned = ensure_alignment_for_sdpa(value);
  if (attn_mask.has_value()) {
    attn_mask = ensure_alignment_for_sdpa(*attn_mask);
  }
  std::optional<Tensor> q_descale_aligned = std::nullopt;
  std::optional<Tensor> k_descale_aligned = std::nullopt;
  std::optional<Tensor> v_descale_aligned = std::nullopt;
  if (q_descale.has_value()) {
    at::Tensor q_descale_grouped = q_descale.value();
    if (num_head_q != num_head_kv) {
      // oneDNN GQA expects one q scale per query head
      const int64_t group_size = num_head_q / num_head_kv;
      q_descale_grouped = q_descale_grouped.unsqueeze(-1)
                              .expand({batch_size, num_head_kv, group_size})
                              .contiguous();
    }
    q_descale_aligned = ensure_alignment_for_sdpa(q_descale_grouped);
    k_descale_aligned = ensure_alignment_for_sdpa(k_descale.value());
    v_descale_aligned = ensure_alignment_for_sdpa(v_descale.value());
  }

  const auto get_tril_mask = [&]() {
    auto opts = query_aligned.options();
    auto bool_tril =
        at::ones_symint({seq_len_q, seq_len_kv}, opts.dtype(at::kBool)).tril();
    return at::where(
        bool_tril,
        0.f,
        at::scalar_tensor(-std::numeric_limits<float>::infinity(), opts));
  };

  // OneDNN doesn't support fp32 ukernel for implicit causal mask,
  // and the reference implementation is worse than aten math + explicit causal
  // mask. Fall back to explicit causal mask until OneDNN v3.9 which has fp32
  // ukernel for implicit causal mask.
  if (is_causal && query_aligned.dtype() == at::kFloat) {
    attn_mask = get_tril_mask();
    is_causal = false;
  }
  const bool enable_dropout = dropout_probability > 0.0f;

  std::vector<dnnl::graph::logical_tensor> l_inputs, l_outputs;
  std::optional<dnnl::graph::compiled_partition> compiled_partition;

  const sdpa_forward::SDPALogicalParams logical_params(
      query_aligned,
      key_aligned,
      value_aligned,
      q_descale_aligned,
      k_descale_aligned,
      v_descale_aligned,
      attn_mask,
      attention,
      logsumexp,
      batch_size,
      seq_len_q,
      seq_len_kv,
      num_head_q,
      num_head_kv,
      head_dim_qk,
      head_dim_v,
      is_causal,
      compute_logsumexp,
      enable_dropout);
  auto& partition =
      sdpa_forward::find_or_create_graph_partition(logical_params);
  l_inputs = logical_params.get_input();
  l_outputs = logical_params.get_output();
  compiled_partition = partition.compile(l_inputs, l_outputs, eng);

  std::vector<dnnl::graph::tensor> outputs = {
      {l_outputs[0], eng, attention.mutable_data_ptr()},
  };
  if (compute_logsumexp) {
    outputs.emplace_back(l_outputs[1], eng, logsumexp.mutable_data_ptr());
  }

  size_t i = 0;
  std::vector<dnnl::graph::tensor> inputs;
  inputs.reserve(l_inputs.size());

#define ADD_INPUT(variable) \
  inputs.emplace_back(      \
      l_inputs[i++], eng, const_cast<void*>(variable.const_data_ptr()))

  ADD_INPUT(query_aligned);
  ADD_INPUT(key_aligned);
  inputs.emplace_back(
      dnnl::graph::tensor::make_scalar_tensor(l_inputs[i++], &softmax_scale));
  if (is_causal) {
    constexpr float neg_inf_val = -std::numeric_limits<float>::infinity();
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], const_cast<float*>(&neg_inf_val)));
  }
  if (attn_mask.has_value()) {
    ADD_INPUT((*attn_mask));
  }
  if (enable_dropout) {
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], &dropout_probability));
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], static_cast<uint64_t*>(philox_seed.data_ptr())));
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], static_cast<uint64_t*>(philox_offset.data_ptr())));
  }
  ADD_INPUT(value_aligned);

  std::optional<at::Tensor> p_scale;
  if (q_descale.has_value()) {
    ADD_INPUT((*q_descale_aligned));
    ADD_INPUT((*k_descale_aligned));
    ADD_INPUT((*v_descale_aligned));
    constexpr float p_scale = 1.0f / 256.f;
    constexpr float p_descale = 1.0f / 256.f;
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], const_cast<float*>(&p_scale)));
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], const_cast<float*>(&p_descale)));
  }
#undef ADD_INPUT

  compiled_partition->execute(strm, inputs, outputs);
}

void sdpa_backward(
    int batch_size,
    int num_head_q,
    int num_head_kv,
    int seq_len_q,
    int seq_len_kv,
    int head_dim_qk,
    int head_dim_v,
    const Tensor& grad_out,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& out,
    const Tensor& logsumexp,
    std::optional<at::Tensor> attn_mask,
    bool is_causal,
    float softmax_scale,
    Tensor& grad_query,
    Tensor& grad_key,
    Tensor& grad_value,
    float dropout_probability,
    const Tensor& philox_seed,
    const Tensor& philox_offset) {
  auto& eng = GpuEngineManager::Instance().get_engine();
  auto& strm = GpuStreamManager::Instance().get_stream();

  // Ensure grad_out, query, key, value satisfy OneDNN Block 2D Copy alignment
  // requirements (64-byte base address). Attention, logsumexp, grad_query,
  // grad_key, grad_value are guaranteed to be aligned because they are newly
  // allocated.
  Tensor grad_out_aligned = ensure_alignment_for_sdpa(grad_out);
  const Tensor query_aligned = ensure_alignment_for_sdpa(query);
  const Tensor key_aligned = ensure_alignment_for_sdpa(key);
  const Tensor value_aligned = ensure_alignment_for_sdpa(value);
  if (attn_mask.has_value()) {
    attn_mask = ensure_alignment_for_sdpa(*attn_mask);
  }

  // autograd may hand us an expanded grad: out.sum().backward() produces a
  // grad_out whose strides are all zero, out.mean(dim=1)...backward() one
  // that is only expanded over the head dim. undo_broadcast() would fold the
  // stride-0 dims to size 1, which oneDNN cannot broadcast on the M/N/K dims
  // of the MatMul grad_out feeds, and which breaks the GQA view of grad_out
  // as [batch, group_num, group_size, seq_len_q, head_dim_v] on the batch and
  // head dims. Materialize every expanded dim instead.
  if (is_broadcast(grad_out_aligned)) {
    grad_out_aligned = grad_out_aligned.contiguous();
  }

  const auto get_tril_mask = [&]() {
    auto opts = query_aligned.options();
    auto bool_tril =
        at::ones_symint({seq_len_q, seq_len_kv}, opts.dtype(at::kBool)).tril();
    return at::where(
        bool_tril,
        0.f,
        at::scalar_tensor(-std::numeric_limits<float>::infinity(), opts));
  };

  // OneDNN doesn't support fp32 ukernel for implicit causal mask,
  // and the reference implementation is worse than aten math + explicit causal
  // mask. Fall back to explicit causal mask until OneDNN v3.9 which has fp32
  // ukernel for implicit causal mask.
  if (is_causal && query_aligned.dtype() == at::kFloat) {
    attn_mask = get_tril_mask();
    is_causal = false;
  }
  const bool enable_dropout = dropout_probability > 0.0f;

  std::vector<dnnl::graph::logical_tensor> l_inputs, l_outputs;
  std::optional<dnnl::graph::compiled_partition> compiled_partition;

  const sdpa_backward::SDPABackwardLogicalParams logical_params(
      grad_out_aligned,
      query_aligned,
      key_aligned,
      value_aligned,
      out,
      logsumexp,
      attn_mask,
      grad_query,
      grad_key,
      grad_value,
      batch_size,
      num_head_q,
      num_head_kv,
      seq_len_q,
      seq_len_kv,
      head_dim_qk,
      head_dim_v,
      is_causal,
      enable_dropout);
  auto& partition =
      sdpa_backward::find_or_create_backward_graph_partition(logical_params);
  l_inputs = logical_params.get_input();
  l_outputs = logical_params.get_output();
  compiled_partition = partition.compile(l_inputs, l_outputs, eng);

  std::vector<dnnl::graph::tensor> outputs = {
      {l_outputs[0], eng, grad_query.mutable_data_ptr()},
      {l_outputs[1], eng, grad_key.mutable_data_ptr()},
      {l_outputs[2], eng, grad_value.mutable_data_ptr()},
  };

  size_t i = 0;
  std::vector<dnnl::graph::tensor> inputs;
  inputs.reserve(l_inputs.size());

#define ADD_INPUT(variable) \
  inputs.emplace_back(      \
      l_inputs[i++], eng, const_cast<void*>(variable.const_data_ptr()))

  ADD_INPUT(grad_out_aligned);
  ADD_INPUT(query_aligned);
  ADD_INPUT(key_aligned);
  ADD_INPUT(value_aligned);
  ADD_INPUT(out);
  ADD_INPUT(logsumexp);
  inputs.emplace_back(
      dnnl::graph::tensor::make_scalar_tensor(l_inputs[i++], &softmax_scale));
  if (is_causal) {
    constexpr float neg_inf_val = -std::numeric_limits<float>::infinity();
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], const_cast<float*>(&neg_inf_val)));
  }
  if (attn_mask.has_value()) {
    ADD_INPUT((*attn_mask));
  }
  if (enable_dropout) {
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], &dropout_probability));
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], static_cast<uint64_t*>(philox_seed.data_ptr())));
    inputs.emplace_back(dnnl::graph::tensor::make_scalar_tensor(
        l_inputs[i++], static_cast<uint64_t*>(philox_offset.data_ptr())));
  }
#undef ADD_INPUT

  compiled_partition->execute(strm, inputs, outputs);
}
} // namespace at::native::onednn
