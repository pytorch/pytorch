#include <ATen/hipdnn/GraphSupport.h>

#if AT_HIPDNN_ENABLED()

#include <ATen/ExpandUtils.h>
#include <c10/hip/HIPFunctions.h>
#include <c10/util/Exception.h>
#include <c10/util/hash.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/empty_strided.h>
#endif

#include <algorithm>
#include <climits>
#include <exception>
#include <functional>
#include <numeric>
#include <shared_mutex>
#include <unordered_map>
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
    bool has_bias);
} // namespace at::native

namespace at::native::hipdnn {

GraphKey& GraphKey::add(const Tensor& tensor) {
  if (!tensor.defined()) {
    return add(-1);
  }
  add(static_cast<int64_t>(tensor.scalar_type()));
  add(tensor.dim());
  for (const auto size : tensor.sizes()) {
    add(size);
  }
  for (const auto stride : tensor.strides()) {
    add(stride);
  }
  return *this;
}

GraphKey& GraphKey::add(const std::optional<Tensor>& tensor) {
  return tensor.has_value() ? add(*tensor) : add(-1);
}

size_t GraphKey::hash() const {
  size_t seed = std::hash<std::string_view>{}(op_);
  for (const auto word : words_) {
    seed = c10::hash_combine(seed, static_cast<size_t>(word));
  }
  return seed;
}

namespace {

struct SupportEntry {
  bool supported;
  std::string reason;
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& key) const {
    return key.hash();
  }
};

// Entries are never erased, so a pointer to one stays valid after the lock is
// released.
class SupportCache {
 public:
  const SupportEntry* find(const GraphKey& key) const {
    std::shared_lock lock(mutex_);
    const auto it = entries_.find(key);
    return it == entries_.end() ? nullptr : &it->second;
  }

  // Keeps the first answer when two threads check the same key at once.
  const SupportEntry& insert(GraphKey key, SupportEntry entry) {
    std::unique_lock lock(mutex_);
    return entries_.try_emplace(std::move(key), std::move(entry)).first->second;
  }

 private:
  mutable std::shared_mutex mutex_;
  std::unordered_map<GraphKey, SupportEntry, GraphKeyHash> entries_;
};

SupportCache& support_cache() {
  // Leaked so that checks running during process teardown never see a
  // destroyed cache.
  static auto* cache = new SupportCache();
  return *cache;
}

SupportEntry query_support(
    c10::function_ref<Graphs()> describe,
    cudnnHandle_t handle) {
  try {
    for (auto& graph : describe()) {
      auto err = graph->validate();
      if (err.is_good()) {
        err = graph->is_supported_ext(handle, {cudnn_frontend::HeurMode_t::A});
      }
      if (!err.is_good()) {
        return {false, err.get_message()};
      }
    }
    return {true, {}};
  } catch (const c10::Error& e) {
    return {false, e.msg()};
  } catch (const std::exception& e) {
    return {false, e.what()};
  }
}

} // namespace

bool check_support(
    GraphKey key,
    c10::function_ref<Graphs()> describe,
    std::string* reason) {
  key.add(c10::cuda::current_device());
  auto& cache = support_cache();
  const SupportEntry* entry = cache.find(key);
  if (entry == nullptr) {
    cudnnHandle_t handle = nullptr;
    try {
      handle = getCudnnHandle();
    } catch (const c10::Error& e) {
      // Not cached: failing to get a handle says nothing about the graph.
      if (reason != nullptr) {
        *reason = e.msg();
      }
      return false;
    }
    entry = &cache.insert(std::move(key), query_support(describe, handle));
  }
  if (!entry->supported && reason != nullptr) {
    *reason = entry->reason;
  }
  return entry->supported;
}

// The SDPA graphs below repeat what build_graph and build_graph_backward in
// native/cudnn/MHA.cpp describe for the dense (non-nested) path, from the
// tensors run_cudnn_SDP_fprop and run_cudnn_SDP_bprop would receive. A change
// to those graphs must be made here too, or this check answers for a different
// graph than the one that runs.
namespace {

namespace fe = cudnn_frontend;
using TensorAttributes = std::shared_ptr<fe::graph::Tensor_attributes>;

// Only distinctness matters; the values follow MHA.cpp's UIDS.
enum Uid : int64_t {
  Q,
  K,
  V,
  O,
  BIAS,
  SCALE,
  SEED,
  OFFSET,
  LSE,
  DO,
  DQ,
  DK,
  DV,
  SEQ_LEN_Q,
  SEQ_LEN_KV,
  RAG_Q_OFF = 17,
  RAG_K_OFF,
  RAG_V_OFF,
  RAG_O_OFF = 23,
  RAG_LSE_OFF = 25,
};

struct TensorLayout {
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
};

struct MHAProblem {
  fe::DataType_t io_type;
  int64_t b;
  TensorLayout q, k, v, o, stats;
  // What at::empty_like gives the gradients of q, k and v.
  TensorLayout dq, dk, dv;
  std::optional<TensorLayout> bias;
  fe::DataType_t bias_type;
  double dropout_p;
  bool is_causal;
  bool requires_grad;
  bool ragged;
};

TensorLayout layout_of(const Tensor& t) {
  return {t.sizes().vec(), t.strides().vec()};
}

// at::empty_like(t) with the default (preserve) memory format.
TensorLayout empty_like_layout(const Tensor& t) {
  if (t.is_non_overlapping_and_dense()) {
    return layout_of(t);
  }
  return {t.sizes().vec(), at::infer_dense_strides(t.sizes(), t.strides())};
}

// alloc_with_matching_layout (transformers/sdp_utils.h): `shape` laid out in
// q's dim order, broadcast dims outermost.
TensorLayout matching_layout(const Tensor& q, std::vector<int64_t> shape) {
  if (q.sizes().equals(shape)) {
    return empty_like_layout(q);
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
  return {std::move(shape), std::move(strides)};
}

// The softmax stats run_cudnn_SDP_fprop allocates: BHSD, or BSHD transposed to
// BHSD when ragged.
TensorLayout stats_layout(int64_t b, int64_t h, int64_t s_q, bool ragged) {
  if (ragged) {
    return {{b, h, s_q, 1}, {s_q * h, 1, h, 1}};
  }
  return {{b, h, s_q, 1}, {h * s_q, s_q, 1, 1}};
}

fe::DataType_t bias_data_type(ScalarType dtype) {
  switch (dtype) {
    case kHalf:
      return fe::DataType_t::HALF;
    case kBFloat16:
      return fe::DataType_t::BFLOAT16;
    case kFloat:
      return fe::DataType_t::FLOAT;
    default:
      TORCH_CHECK(
          false,
          "cuDNN SDPA got attn_bias of unsupported dtype ",
          dtype,
          ", expected one of float, half, bfloat16.");
  }
}

// The bias run_cudnn_SDP_fprop receives for `mask`:
// scaled_dot_product_attention turns a bool mask into an additive one in the
// query dtype (convert_boolean_attn_mask, an at::where that keeps the mask's
// dim order), and the cuDNN op expands it to [b, 1 or h, s_q, s_kv].
TensorLayout bias_layout(
    const Tensor& mask,
    ScalarType q_dtype,
    int64_t b,
    int64_t s_q,
    int64_t s_kv,
    fe::DataType_t& type) {
  TORCH_CHECK(
      mask.dim() >= 2 && mask.dim() <= 4,
      "cuDNN SDPA expects either a 2D, 3D, or 4D attn_bias but got ",
      mask.dim(),
      "D");
  auto dtype = mask.scalar_type();
  auto strides = mask.strides().vec();
  if (dtype == kBool) {
    dtype = q_dtype;
    strides = at::infer_dense_strides(mask.sizes(), mask.strides());
  }
  type = bias_data_type(dtype);
  const int64_t h = mask.dim() == 4 ? mask.size(1) : 1;
  auto [sizes, expanded_strides] =
      at::inferExpandGeometry(mask.sizes(), strides, {b, h, s_q, s_kv});
  return {std::move(sizes), std::move(expanded_strides)};
}

MHAProblem make_mha_problem(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool requires_grad) {
  TORCH_CHECK(
      q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
      "hipDNN SDPA expects 4-D query, key and value");
  MHAProblem p{};
  p.io_type = q.scalar_type() == kBFloat16 ? fe::DataType_t::BFLOAT16
                                           : fe::DataType_t::HALF;
  p.b = q.size(0);
  const int64_t h = q.size(1);
  const int64_t s_q = q.size(2);
  const int64_t s_kv = k.size(2);
  p.q = layout_of(q);
  p.k = layout_of(k);
  p.v = layout_of(v);
  p.o = matching_layout(q, {p.b, h, s_q, v.size(3)});
  if (attn_mask.has_value()) {
    p.bias =
        bias_layout(*attn_mask, q.scalar_type(), p.b, s_q, s_kv, p.bias_type);
  }
  const auto o =
      at::empty_strided(p.o.sizes, p.o.strides, q.options().device(at::kMeta));
  p.ragged = use_ragged_in_dense(q, k, v, o, p.bias.has_value());
  p.stats = stats_layout(p.b, h, s_q, p.ragged);
  p.dq = empty_like_layout(q);
  p.dk = empty_like_layout(k);
  p.dv = empty_like_layout(v);
  p.dropout_p = dropout_p;
  p.is_causal = is_causal;
  p.requires_grad = requires_grad;
  return p;
}

// fixSizeOneDimStrideSDPA in MHA.cpp.
std::vector<int64_t> fix_size_one_dim_strides(const TensorLayout& layout) {
  auto strides = layout.strides;
  const auto dims = layout.sizes.size();
  for (size_t d = 0; d < dims; d++) {
    if (layout.sizes[d] == 1 && !strides[d]) {
      int64_t stride = 1;
      for (size_t d2 = d + 1; d2 < dims; d2++) {
        stride *= strides[d2];
      }
      strides[d] = stride;
    }
  }
  return strides;
}

int64_t roundup_power2(int64_t dim) {
  int64_t rounded = 1;
  while (rounded < dim) {
    rounded <<= 1;
  }
  return rounded;
}

// The ragged layout MHA.cpp describes: the sequence dim rounded up to a power
// of two, and BSHD strides behind an INT_MAX placeholder batch stride.
void set_ragged_layout(
    fe::graph::Tensor_attributes& t,
    const TensorLayout& layout) {
  auto dims = layout.sizes;
  dims[2] = roundup_power2(dims[2]);
  t.set_dim(dims).set_stride({INT_MAX, dims[3], dims[1] * dims[3], 1});
}

TensorAttributes int_tensor(
    fe::graph::Graph& graph,
    int64_t uid,
    const char* name,
    int64_t n,
    fe::DataType_t type) {
  return graph.tensor(
      fe::graph::Tensor_attributes()
          .set_uid(uid)
          .set_name(name)
          .set_dim({n, 1, 1, 1})
          .set_stride({1, 1, 1, 1})
          .set_data_type(type));
}

TensorAttributes named_tensor(
    fe::graph::Graph& graph,
    int64_t uid,
    const char* name) {
  return graph.tensor(
      fe::graph::Tensor_attributes().set_uid(uid).set_name(name));
}

// The tensors both directions create before the SDPA node.
struct MHAInputs {
  TensorAttributes scale, seq_len_q, seq_len_kv, bias, seed, offset;
};

std::unique_ptr<fe::graph::Graph> start_mha_graph(
    const MHAProblem& p,
    MHAInputs& in) {
  auto graph = std::make_unique<fe::graph::Graph>();
  graph->set_io_data_type(p.io_type)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);
  in.scale = graph->tensor(
      fe::graph::Tensor_attributes()
          .set_uid(SCALE)
          .set_name("Attn_scale")
          .set_dim({1, 1, 1, 1})
          .set_stride({1, 1, 1, 1})
          .set_is_pass_by_value(true)
          .set_data_type(fe::DataType_t::FLOAT));
  if (p.ragged) {
    in.seq_len_q =
        int_tensor(*graph, SEQ_LEN_Q, "Seq_q", p.b, fe::DataType_t::INT32);
    in.seq_len_kv =
        int_tensor(*graph, SEQ_LEN_KV, "Seq_kv", p.b, fe::DataType_t::INT32);
  }
  if (p.dropout_p != 0.0) {
    // The cuDNN ops allocate the philox seed and offset as int64.
    in.seed = int_tensor(*graph, SEED, "Seed", 1, fe::DataType_t::INT64);
    in.offset = int_tensor(*graph, OFFSET, "Offset", 1, fe::DataType_t::INT64);
  }
  if (p.bias.has_value()) {
    in.bias = graph->tensor(
        fe::graph::Tensor_attributes()
            .set_uid(BIAS)
            .set_name("bias")
            .set_dim(p.bias->sizes)
            .set_stride(p.bias->strides)
            .set_data_type(p.bias_type));
  }
  return graph;
}

template <typename Attributes>
void set_mha_options(
    Attributes& options,
    const MHAProblem& p,
    const MHAInputs& in) {
  options.set_causal_mask(p.is_causal).set_attn_scale(in.scale);
  if (p.ragged) {
    options.set_seq_len_q(in.seq_len_q)
        .set_seq_len_kv(in.seq_len_kv)
        .set_padding_mask(true);
  }
  if (in.bias) {
    options.set_bias(in.bias);
  }
  if (in.seed) {
    options.set_dropout(p.dropout_p, in.seed, in.offset);
  }
}

struct RaggedOffsets {
  TensorAttributes q, k, v, o, lse;
};

RaggedOffsets ragged_offsets(fe::graph::Graph& graph, int64_t b) {
  constexpr auto i32 = fe::DataType_t::INT32;
  return {
      int_tensor(graph, RAG_Q_OFF, "cum_seq_q", b + 1, i32),
      int_tensor(graph, RAG_K_OFF, "cum_seq_k", b + 1, i32),
      int_tensor(graph, RAG_V_OFF, "cum_seq_v", b + 1, i32),
      int_tensor(graph, RAG_O_OFF, "cum_seq_o", b + 1, i32),
      int_tensor(graph, RAG_LSE_OFF, "cum_seq_stats", b + 1, i32)};
}

// build_graph in MHA.cpp, without the build steps.
std::unique_ptr<fe::graph::Graph> describe_mha_fprop(const MHAProblem& p) {
  MHAInputs in;
  auto graph = start_mha_graph(p, in);
  auto options = fe::graph::SDPA_attributes()
                     .set_name("CUDNN_SDPA")
#if CUDNN_FRONTEND_VERSION <= 11200
                     .set_is_inference(!p.requires_grad);
#else
                     .set_generate_stats(p.requires_grad);
#endif
  set_mha_options(options, p, in);
  auto q = named_tensor(*graph, Q, "Q");
  auto k = named_tensor(*graph, K, "K");
  auto v = named_tensor(*graph, V, "V");
  auto [o, stats] = graph->sdpa(q, k, v, options);
  o->set_uid(O).set_output(true);
  if (stats) {
    stats->set_uid(LSE)
        .set_output(true)
        .set_data_type(fe::DataType_t::FLOAT)
        .set_stride(p.stats.strides);
  }
  if (p.ragged) {
    const auto off = ragged_offsets(*graph, p.b);
    q->set_ragged_offset(off.q);
    k->set_ragged_offset(off.k);
    v->set_ragged_offset(off.v);
    o->set_ragged_offset(off.o);
    set_ragged_layout(*q, p.q);
    set_ragged_layout(*k, p.k);
    set_ragged_layout(*v, p.v);
    set_ragged_layout(*o, p.o);
    if (stats) {
      stats->set_ragged_offset(off.lse);
      auto dims = p.stats.sizes;
      dims[2] = roundup_power2(dims[2]);
      stats->set_dim(dims);
    }
  } else {
    q->set_dim(p.q.sizes).set_stride(fix_size_one_dim_strides(p.q));
    k->set_dim(p.k.sizes).set_stride(fix_size_one_dim_strides(p.k));
    v->set_dim(p.v.sizes).set_stride(fix_size_one_dim_strides(p.v));
    o->set_dim(p.o.sizes).set_stride(fix_size_one_dim_strides(p.o));
    if (stats) {
      stats->set_dim(p.stats.sizes);
    }
  }
  return graph;
}

// build_graph_backward in MHA.cpp, without the build steps. grad_output is
// taken to have the output's layout, which run_cudnn_SDP_bprop produces
// whenever grad_output's last dim is not contiguous.
std::unique_ptr<fe::graph::Graph> describe_mha_bprop(const MHAProblem& p) {
  MHAInputs in;
  auto graph = start_mha_graph(p, in);
  auto options =
      fe::graph::SDPA_backward_attributes().set_name("CUDNN_SDPA_BACKWARD");
  set_mha_options(options, p, in);
  auto q = named_tensor(*graph, Q, "Q");
  auto k = named_tensor(*graph, K, "K");
  auto v = named_tensor(*graph, V, "V");
  auto o = named_tensor(*graph, O, "O");
  auto stats = graph->tensor(
      fe::graph::Tensor_attributes()
          .set_uid(LSE)
          .set_name("Stats")
          .set_stride(p.stats.strides)
          .set_data_type(fe::DataType_t::FLOAT));
  auto d_o = named_tensor(*graph, DO, "DO");
  auto [dq, dk, dv] = graph->sdpa_backward(q, k, v, o, d_o, stats, options);
  dq->set_uid(DQ).set_output(true);
  dk->set_uid(DK).set_output(true);
  dv->set_uid(DV).set_output(true);
  if (p.ragged) {
    const auto off = ragged_offsets(*graph, p.b);
    q->set_ragged_offset(off.q);
    k->set_ragged_offset(off.k);
    v->set_ragged_offset(off.v);
    o->set_ragged_offset(off.o);
    dq->set_ragged_offset(off.q);
    dk->set_ragged_offset(off.k);
    dv->set_ragged_offset(off.v);
    d_o->set_ragged_offset(off.o);
    set_ragged_layout(*q, p.q);
    set_ragged_layout(*k, p.k);
    set_ragged_layout(*v, p.v);
    set_ragged_layout(*o, p.o);
    set_ragged_layout(*dq, p.q);
    set_ragged_layout(*dk, p.k);
    set_ragged_layout(*dv, p.v);
    set_ragged_layout(*d_o, p.o);
    stats->set_ragged_offset(off.lse);
    auto dims = p.stats.sizes;
    dims[2] = roundup_power2(dims[2]);
    stats->set_dim(dims);
  } else {
    o->set_dim(p.o.sizes).set_stride(p.o.strides);
    q->set_dim(p.q.sizes).set_stride(p.q.strides);
    k->set_dim(p.k.sizes).set_stride(p.k.strides);
    v->set_dim(p.v.sizes).set_stride(p.v.strides);
    dq->set_dim(p.dq.sizes).set_stride(p.dq.strides);
    dk->set_dim(p.dk.sizes).set_stride(p.dk.strides);
    dv->set_dim(p.dv.sizes).set_stride(p.dv.strides);
    d_o->set_dim(p.o.sizes).set_stride(p.o.strides);
    stats->set_dim(p.stats.sizes);
  }
  return graph;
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
        const auto p = make_mha_problem(
            q, k, v, attn_mask, dropout_p, is_causal, requires_grad);
        Graphs graphs;
        graphs.push_back(describe_mha_fprop(p));
        if (requires_grad) {
          graphs.push_back(describe_mha_bprop(p));
        }
        return graphs;
      },
      reason);
}

} // namespace at::native::hipdnn

#endif // AT_HIPDNN_ENABLED()
