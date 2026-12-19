#pragma once

#include <ATen/hipdnn/cudnn_compat.h>

#if AT_HIPDNN_ENABLED()

#include <ATen/core/Tensor.h>
#include <c10/util/FunctionRef.h>
#include <c10/util/SmallVector.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace at::native::hipdnn {

// Identifies a hipDNN graph by the values it is built from, so a support check
// can be answered from the cache without describing the graph again. The values
// must determine the graph completely: two keys that compare equal must
// describe graphs hipDNN answers the same way for.
class GraphKey {
 public:
  // `op` names the graph family and must have static storage duration.
  explicit GraphKey(std::string_view op) : op_(op) {}

  GraphKey& add(int64_t value) {
    words_.push_back(value);
    return *this;
  }
  // dtype, rank, sizes and strides; an undefined tensor adds a marker.
  GraphKey& add(const Tensor& tensor);
  GraphKey& add(const std::optional<Tensor>& tensor);

  size_t hash() const;
  bool operator==(const GraphKey& other) const {
    return op_ == other.op_ && words_ == other.words_;
  }

 private:
  std::string_view op_;
  // Sized for the attention key, which then never allocates.
  c10::SmallVector<int64_t, 48> words_;
};

using Graphs =
    c10::SmallVector<std::unique_ptr<cudnn_frontend::graph::Graph>, 2>;

// Whether hipDNN has an engine on the current device for every graph
// `describe` returns. `describe` runs only when `key` has not been seen on this
// device; the answer is cached for the life of the process. Never throws: an
// error while describing or checking counts as unsupported. When the answer is
// no and `reason` is non-null, it receives hipDNN's explanation.
bool check_support(
    GraphKey key,
    c10::function_ref<Graphs()> describe,
    std::string* reason = nullptr);

// Whether hipDNN can run scaled_dot_product_attention through CUDNN_ATTENTION
// for these inputs: the forward graph, and the backward graph as well when
// `requires_grad`. Takes the inputs as scaled_dot_product_attention receives
// them (`attn_mask` may be a bool mask) and describes the graphs
// run_cudnn_SDP_fprop and run_cudnn_SDP_bprop in native/cudnn/MHA.cpp would
// build. Inputs with symbolic sizes or strides are not checked (returns true).
bool check_support_mha(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    bool requires_grad,
    std::string* reason = nullptr);

} // namespace at::native::hipdnn

namespace at::native {

// The SDPA graphs run_cudnn_SDP_fprop and run_cudnn_SDP_bprop build, described
// but not built (native/cudnn/MHA.cpp). check_support_mha asks hipDNN about
// them.
std::unique_ptr<cudnn_frontend::graph::Graph> describe_graph(
    int64_t b,
    int64_t h,
    int64_t s_q,
    int64_t s_kv,
    int64_t d_qk,
    int64_t d_v,
    float scaling_factor,
    bool return_softmaxstats,
    bool is_causal,
    double dropout_probability,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& attn_bias,
    Tensor& softmaxstats,
    Tensor& o,
    Tensor& dropoutseed,
    Tensor& dropoutoffset);

std::unique_ptr<cudnn_frontend::graph::Graph> describe_graph_backward(
    int64_t b,
    int64_t h,
    int64_t s_q,
    int64_t s_kv,
    int64_t d_qk,
    int64_t d_v,
    float scaling_factor,
    bool is_causal,
    float dropout_probability,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& attn_bias,
    const Tensor& o,
    const Tensor& dO,
    const Tensor& softmaxstats,
    Tensor& dQ,
    Tensor& dK,
    Tensor& dV,
    const Tensor& dropoutseed,
    const Tensor& dropoutoffset);

} // namespace at::native

#endif // AT_HIPDNN_ENABLED()
