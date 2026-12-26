#include <ATen/hipdnn/GraphSupport.h>

#if AT_HIPDNN_ENABLED()

#include <ATen/ExpandUtils.h>
#include <c10/core/DispatchKeySet.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/util/Exception.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/empty_strided.h>
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace at::native {
// Defined in native/cudnn/MHA.cpp: whether the dense SDPA graphs address q, k,
// v and o through ragged offsets (TORCH_CUDNN_SDPA_AVOID_RECOMPILE=1).
bool use_ragged_in_dense(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& o,
    bool has_bias,
    double dropout_probability,
    bool return_softmaxstats);
} // namespace at::native

namespace at::native::hipdnn {
namespace {

// The graphs are described from meta tensors laid out as the ones
// run_cudnn_SDP_fprop and run_cudnn_SDP_bprop receive, so nothing is allocated.
Tensor as_meta(const Tensor& t) {
  return at::empty_strided(
      t.sizes(), t.strides(), t.options().device(at::kMeta));
}

// alloc_with_matching_layout (transformers/sdp_utils.h): `shape` laid out in
// q's dim order, broadcast dims outermost.
Tensor alloc_matching_layout(
    const Tensor& q,
    const std::vector<int64_t>& shape) {
  if (q.sizes().equals(shape)) {
    return at::empty_like(q);
  }
  std::vector<int> fill_order(shape.size());
  std::iota(fill_order.begin(), fill_order.end(), 0);
  const auto q_strides = q.strides();
  std::stable_sort(
      fill_order.begin(), fill_order.end(), [&q_strides](int a, int b) {
        const int64_t sa = q_strides[a] ? q_strides[a] : INT64_MAX;
        const int64_t sb = q_strides[b] ? q_strides[b] : INT64_MAX;
        return sa < sb;
      });
  std::vector<int64_t> strides(shape.size());
  int64_t stride = 1;
  for (const int dim : fill_order) {
    strides[dim] = stride;
    stride *= shape[dim];
  }
  return at::empty_strided(shape, strides, q.options());
}

// The bias run_cudnn_SDP_fprop receives for `mask`:
// scaled_dot_product_attention turns a bool mask into an additive one in the
// query dtype (convert_boolean_attn_mask, an at::where that keeps the mask's
// dim order), and the cuDNN op expands it to [b, 1 or h, s_q, s_kv].
Tensor cudnn_bias(
    const Tensor& mask,
    const Tensor& q,
    int64_t b,
    int64_t s_q,
    int64_t s_kv) {
  TORCH_CHECK(
      mask.dim() >= 2 && mask.dim() <= 4,
      "cuDNN SDPA expects either a 2D, 3D, or 4D attn_bias but got ",
      mask.dim(),
      "D");
  const Tensor bias = mask.scalar_type() == kBool
      ? at::empty_strided(
            mask.sizes(),
            at::infer_dense_strides(mask.sizes(), mask.strides()),
            q.options())
      : as_meta(mask);
  const int64_t h = bias.dim() == 4 ? bias.size(1) : 1;
  return bias.expand({b, h, s_q, s_kv});
}

Graphs describe_mha(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool requires_grad) {
  TORCH_CHECK(
      query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
      "hipDNN SDPA expects 4-D query, key and value");
  // Scratch meta tensors exist only to describe sizes and strides to hipDNN;
  // bypass Python dispatch modes (e.g. SchemaCheckMode, FakeTensorMode),
  // autograd, functorch, autocast and tracing so internal ops dispatch straight
  // to Meta.
  const c10::impl::ExcludeDispatchKeyGuard no_mode_guard(
      c10::python_ks |
      c10::DispatchKeySet(
          {c10::DispatchKey::PythonDispatcher,
           c10::DispatchKey::PreDispatch,
           c10::DispatchKey::Functionalize,
           c10::DispatchKey::Tracer,
           c10::DispatchKey::Fake}) |
      c10::functorch_transforms_ks | c10::autocast_dispatch_keyset |
      c10::autograd_dispatch_keyset_with_ADInplaceOrView);
  const Tensor q = as_meta(query);
  const Tensor k = as_meta(key);
  const Tensor v = as_meta(value);
  const int64_t b = q.size(0);
  const int64_t h = q.size(1);
  const int64_t s_q = q.size(2);
  const int64_t s_kv = k.size(2);
  const int64_t d_qk = q.size(3);
  const int64_t d_v = v.size(3);
  std::optional<Tensor> bias;
  if (attn_mask.has_value()) {
    bias = cudnn_bias(*attn_mask, q, b, s_q, s_kv);
  }
  Tensor o = alloc_matching_layout(q, {b, h, s_q, d_v});
  // run_cudnn_SDP_fprop's softmax stats: BHSD, or BSHD viewed as BHSD when
  // ragged.
  const auto stats_options = q.options().dtype(kFloat);
  Tensor stats = use_ragged_in_dense(
                     q, k, v, o, bias.has_value(), dropout_p, requires_grad)
      ? at::empty({b, s_q, h, 1}, stats_options).transpose(1, 2)
      : at::empty({b, h, s_q, 1}, stats_options);
  // The cuDNN ops allocate the philox seed and offset as int64.
  const auto seed_options = q.options().dtype(kLong);
  Tensor seed = at::empty({}, seed_options);
  Tensor offset = at::empty({}, seed_options);
  // Only the scale's dtype reaches the graph.
  constexpr float kScale = 1.0f;

  Graphs graphs;
  graphs.push_back(describe_graph(
      b,
      h,
      s_q,
      s_kv,
      d_qk,
      d_v,
      kScale,
      /*return_softmaxstats=*/requires_grad,
      is_causal,
      dropout_p,
      q,
      k,
      v,
      bias,
      stats,
      o,
      seed,
      offset));
  if (requires_grad) {
    // grad_output in the output's layout, which run_cudnn_SDP_bprop produces
    // whenever grad_output's last dim is not contiguous.
    const Tensor d_o = at::empty_like(o);
    Tensor dq = at::empty_like(q);
    Tensor dk = at::empty_like(k);
    Tensor dv = at::empty_like(v);
    graphs.push_back(describe_graph_backward(
        b,
        h,
        s_q,
        s_kv,
        d_qk,
        d_v,
        kScale,
        is_causal,
        static_cast<float>(dropout_p),
        q,
        k,
        v,
        bias,
        o,
        d_o,
        stats,
        dq,
        dk,
        dv,
        seed,
        offset));
  }
  return graphs;
}

bool has_symbolic_layout(const Tensor& t) {
  return t.unsafeGetTensorImpl()->has_symbolic_sizes_strides();
}

} // namespace

bool check_support_mha(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool requires_grad,
    std::string* reason) {
  // Describing the graph would need concrete sizes and strides; guarding on
  // them here would specialize compiled graphs on every layout.
  if (has_symbolic_layout(q) || has_symbolic_layout(k) ||
      has_symbolic_layout(v) ||
      (attn_mask.has_value() && has_symbolic_layout(*attn_mask))) {
    return true;
  }
  GraphKey key("sdpa");
  key.add(q)
      .add(k)
      .add(v)
      .add(attn_mask)
      .add(static_cast<int64_t>(dropout_p != 0.0))
      .add(static_cast<int64_t>(is_causal))
      .add(static_cast<int64_t>(requires_grad));
  return check_support(
      std::move(key),
      [&]() {
        return describe_mha(
            q, k, v, attn_mask, dropout_p, is_causal, requires_grad);
      },
      reason);
}

} // namespace at::native::hipdnn

#endif // AT_HIPDNN_ENABLED()
