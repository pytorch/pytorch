#pragma once
#include <ATen/Context.h>
#include <ATen/NestedTensorImpl.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <ATen/TensorUtils.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/grad_mode.h>
#include <ATen/native/DispatchStub.h>
#include <c10/core/DeviceType.h>
#include <c10/core/ScalarType.h>

#include <c10/util/Exception.h>
#include <c10/util/env.h>
#include <c10/util/irange.h>

#include <c10/core/SymBool.h>
#include <c10/core/SymInt.h>
#include <c10/core/SymFloat.h>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string_view>

namespace sdp {

constexpr int32_t num_backends = at::num_sdp_backends;
using SDPBackend = at::SDPBackend;

// Note that if this changed make sure to update
// the templated enum in mem_eff/kernel_forward.h and mem_eff/kernel_backward.h
enum class CustomMaskType {
  NoCustomMask = 0,
  CausalFromTopLeft = 1,
  CausalFromBottomRight = 2,
  NumCustomMaskTypes,
};

struct sdp_params {
  at::Tensor query;
  at::Tensor key;
  at::Tensor value;
  std::optional<at::Tensor> attn_mask;
  double dropout;
  bool is_causal;
  bool enable_gqa;
};

// Fused backends require a batch dimension. Give unbatched inputs a singleton
// batch dimension before selecting or running a fused backend.
inline sdp_params normalize_unbatched_input(sdp_params params) {
  if (!params.query.is_nested() && !params.key.is_nested() &&
      !params.value.is_nested() &&
      params.query.layout() == at::kStrided &&
      params.key.layout() == at::kStrided &&
      params.value.layout() == at::kStrided && params.query.dim() == 3 &&
      params.key.dim() == 3 && params.value.dim() == 3) {
    params.query = params.query.unsqueeze(0);
    params.key = params.key.unsqueeze(0);
    params.value = params.value.unsqueeze(0);
    while (params.attn_mask.has_value() && params.attn_mask->dim() < 4) {
      params.attn_mask = params.attn_mask->unsqueeze(0);
    }
  }
  return params;
}

SDPBackend select_sdp_backend_cpp(sdp_params const& kernel_params);

inline c10::SymFloat calculate_scale(
    const at::Tensor& query,
    std::optional<double> scale) {
  return scale.has_value()
      ? scale.value()
      : (c10::SymFloat(1.0) / (c10::SymFloat(query.sym_size(-1)).sqrt()));
}

inline bool input_requires_grad(sdp_params const& params) {
  const bool any_inputs_require_grad = params.query.requires_grad() ||
      params.key.requires_grad() || params.value.requires_grad();
  const bool gradmode_enabled = at::GradMode::is_enabled();
  return any_inputs_require_grad && gradmode_enabled;
}

inline bool has_for_nested_inputs(sdp_params const& params) {
  return
      (params.query.is_nested() && params.query.layout() == c10::kStrided) ||
      (params.key.is_nested() && params.key.layout() == c10::kStrided) ||
      (params.value.is_nested() && params.value.layout() == c10::kStrided);
}

inline bool has_for_dense_inputs(sdp_params const& params) {
  return !params.query.is_nested() || !params.key.is_nested() || !params.value.is_nested();
}

inline bool has_only_dense_inputs(sdp_params const& params) {
  return !params.query.is_nested() && !params.key.is_nested() && !params.value.is_nested();
}

// The CUDA caching allocator returns base pointers aligned to >= 256 bytes,
// which exceeds the alignment_bytes the kernels require. So pointer
// alignment is determined by storage_offset * element_size. Computing it
// symbolically avoids touching data_ptr() (which calls numel() and would
// throw on FakeTensors with symbolic shapes during tracing). Externally
// allocated storages (e.g. from DLPack) may have a misaligned base; the
// kernels' runtime checks reject those.
inline bool is_aligned_for_sdpa(
    const at::Tensor& tensor,
    int64_t alignment_bytes,
    bool check_strides) {
  const int64_t alignment_elements =
      alignment_bytes / std::gcd(alignment_bytes, tensor.element_size());
  if (alignment_elements <= 1) {
    return true;
  }
  // Empty tensors need no alignment. For symbolic offsets and strides
  // (FakeTensors), assume aligned so tracing does not regress; the eager
  // runtime call re-checks.
  if (TORCH_GUARD_OR_FALSE(tensor.sym_numel().sym_eq(0))) {
    return true;
  }
  const auto sym_is_aligned = [&](const c10::SymInt& elements) {
    return (elements % alignment_elements).sym_eq(0);
  };
  const auto is_aligned = [&](const c10::SymInt& elements) {
    return TORCH_GUARD_OR_TRUE(sym_is_aligned(elements));
  };
  if (!is_aligned(tensor.sym_storage_offset())) {
    return false;
  }
  // Every row, not just the first, must start at an aligned address.
  for (int64_t dim = 0; check_strides && dim < tensor.dim() - 1; ++dim) {
    if (TORCH_STATICALLY_KNOWN_TRUE(tensor.sym_size(dim).sym_le(1)) ||
        TORCH_STATICALLY_KNOWN_TRUE(sym_is_aligned(tensor.sym_stride(dim)))) {
      continue;
    }
    if (TORCH_GUARD_OR_FALSE(tensor.sym_size(dim).sym_gt(1)) &&
        !is_aligned(tensor.sym_stride(dim))) {
      return false;
    }
  }
  return true;
}

template <typename dtype_vector>
inline bool check_tensor_dtype(
    sdp_params const& params,
    dtype_vector allowed_dtypes,
    bool debug) {
  const auto query_dtype = params.query.dtype();
  if (!(query_dtype == params.key.dtype() &&
        query_dtype == params.value.dtype() &&
        (std::find(allowed_dtypes.begin(), allowed_dtypes.end(), query_dtype) !=
         allowed_dtypes.end()))) {
    if (debug) {
      TORCH_WARN(
          "Expected query, key and value to all be of dtype: {",
          c10::Join(", ", allowed_dtypes),
          "}. Got ",
          "Query dtype: ",
          params.query.dtype(),
          ", Key dtype: ",
          params.key.dtype(),
          ", and Value dtype: ",
          params.value.dtype(),
          " instead.");
    }
    return false;
  }
  return true;
}


inline bool try_broadcast_param_size(
    const c10::SymInt& q_size,
    const c10::SymInt& k_size,
    const c10::SymInt& v_size,
    std::string_view param_name,
    bool debug) {
  auto max_size = std::max({q_size, k_size, v_size});
  if ((q_size != max_size && q_size != 1) ||
      (k_size != max_size && k_size != 1) ||
      (v_size != max_size && v_size != 1)) {
    if (debug) {
      TORCH_WARN(
          "Both fused kernels require query, key and value to have broadcastable ",
          param_name,
          "got Query ",
          param_name,
          q_size,
          ", Key ",
          param_name,
          k_size,
          ", Value ",
          param_name,
          v_size,
          " instead.");
    }
    return false;
  }
  return true;
}

inline bool check_for_seq_len_0_and_consistent_head_dim_nested_tensor_helper(
    at::Tensor const& param,
    std::string_view param_name,
    bool debug) {
  const auto nt_tensor_impl = at::native::get_nested_tensor_impl(param);
  const at::Tensor& sizes = nt_tensor_impl->get_nested_sizes();
  auto num_head_dims = nt_tensor_impl->opt_size(1);
  if (!num_head_dims.has_value()) {
    // num_head_dims is ragged
    if (debug) {
      TORCH_WARN(
          "Fused kernels do not support ragged num_head_dims, ",
          param_name,
          "has a ragged num_heads.");
    }
    return false;
  }

  auto* sizes_ptr = sizes.const_data_ptr<int64_t>();
  const int64_t n_tensors = param.size(0);
  const int64_t size_tensor_stride = sizes.stride(0);

  // This is being called inside sdp with shape [batch, heads, {seq_len}, dim]
  for (const auto i : c10::irange(n_tensors)) {
    if (sizes_ptr[(i * size_tensor_stride) + 1] == 0) {
      if (debug) {
        TORCH_WARN(
            "Fused kernels do not support seq_len == 0, ",
            param_name,
            "has a seq len of 0.");
      }
      return false;
    }
  }
  return true;
}

inline bool check_for_seq_len_0_nested_tensor(sdp_params const& params, bool debug) {
  // When this function is called we are assured that the nt is dim==4
  bool q_is_safe = params.query.is_nested()
      ? check_for_seq_len_0_and_consistent_head_dim_nested_tensor_helper(
            params.query, "query ", debug)
      : true;
  // short circuit if any is unsafe
  if (!q_is_safe) {
    return false;
  }

  bool k_is_safe = params.key.is_nested()
      ? check_for_seq_len_0_and_consistent_head_dim_nested_tensor_helper(
            params.key, "key ", debug)
      : true;
  if (!k_is_safe) {
    return false;
  }

  bool v_is_safe = params.value.is_nested()
      ? check_for_seq_len_0_and_consistent_head_dim_nested_tensor_helper(
            params.value, "value ", debug)
      : true;
  if (!v_is_safe) {
    return false;
  }

  // We now know none of the inputs have ragged num_heads, so we can safely
  // access .size(1)
  auto q_num_heads = params.query.size(1);
  auto k_num_heads = params.key.size(1);
  auto v_num_heads = params.value.size(1);
  bool same_num_heads =
      q_num_heads == k_num_heads && q_num_heads == v_num_heads;

  if (!same_num_heads) {
    if (input_requires_grad(params)){
      if (debug) {
        TORCH_WARN(
              "Both fused kernels do not support training with broadcasted NT inputs.");
      }
      return false;
    }
    return try_broadcast_param_size(
        q_num_heads, k_num_heads, v_num_heads, "num heads ", debug);
  }

  return true;
}

inline bool check_nested_tensor(sdp_params const& params, bool debug) {
  // Return false if have nested tensor
  if (!has_only_dense_inputs(params)) {
    if (debug) {
      TORCH_WARN(
          "Both fused kernels of cpp version currently do not support Nested Tensor inputs.");
    }
    return false;
  }
  return true;
}

inline bool check_for_dropout(sdp_params const& params, bool debug) {
  if (params.dropout > 0.0) {
    if (debug) {
      TORCH_WARN("Both fused kernels do not support non-zero dropout.");
    }
    return false;
  }
  return true;
}

inline bool check_requires_grad_and_nested(sdp_params const& params, bool debug) {
  if (input_requires_grad(params)) {
    if (debug) {
      TORCH_WARN(
          "Memory efficient attention currently doesn't support training with NT inputs.");
    }
    return false;
  }
  return true;
}

inline bool check_for_attn_mask(sdp_params const& params, bool debug) {
  if (params.attn_mask.has_value()) {
    if (debug) {
      TORCH_WARN("Flash Attention does not support non-null attn_mask.");
    }
    return false;
  }
  return true;
}

inline bool check_attn_mask_shape(sdp_params const& params, bool debug) {
  const auto& attn_mask = params.attn_mask;
  if (!attn_mask.has_value()) {
    return true;
  }
  const auto& mask = attn_mask.value();
  if (mask.requires_grad()) {
    return false;
  }
  auto batchSize = params.query.sym_size(0);
  auto qSize = params.query.sym_size(2);
  auto kvSize = params.key.sym_size(2);
  auto num_head = params.query.sym_size(1);

  // Helper to check if a mask dim is compatible with a target dim.
  // Compatible means: symbolically equal, or the mask dim is concretely 1
  // (broadcast). Returns false (conservatively reject) when neither can be
  // determined without guarding on unbacked symbolic ints.
  auto dim_compatible = [](const c10::SymInt& mask_dim,
                           const c10::SymInt& target_dim) -> bool {
    if (TORCH_GUARD_OR_FALSE(mask_dim.sym_eq(target_dim))) {
      return true;
    }
    auto mask_int = mask_dim.maybe_as_int();
    return mask_int.has_value() && *mask_int == 1;
  };

  auto mask_qsize = mask.sym_size(-2);
  if (!dim_compatible(mask_qsize, qSize)) {
    return false;
  }
  auto mask_kvsize = mask.sym_size(-1);
  if (!dim_compatible(mask_kvsize, kvSize)) {
    return false;
  }
  if (mask.dim() == 2) {
    return true;
  } else if (mask.dim() == 4) {
    auto mask_b = mask.sym_size(0);
    auto mask_h = mask.sym_size(1);
    if (dim_compatible(mask_b, batchSize) &&
        dim_compatible(mask_h, num_head)) {
      return true;
    }
  }
  if (debug) {
    TORCH_WARN(
        "Please use the following attn mask shapes: ",
        "2d - ({Q_seq_len, 1}  x {KV_seq_len, 1}); ",
        "4d - ({Batch, 1} x {Num_heads, 1} x {Q_seq_len, 1}  x {KV_seq_len, 1})");
  }
  return false;
}

inline bool check_tensor_shapes(sdp_params const& params, bool debug) {
  auto query_dim = params.query.dim();
  if (!(query_dim == params.key.dim() && query_dim == params.value.dim() &&
        (query_dim == 4))) {
    if (debug) {
      TORCH_WARN(
          "All fused kernels requires query, key and value to be 4 dimensional, but got Query dim: ",
          query_dim,
          ", Key dim: ",
          params.key.dim(),
          ", Value dim: ",
          params.value.dim(),
          " instead.");
    }
    return false;
  }
  return true;
}

inline bool check_safe_kv_broadcast(at::Tensor const& param, bool debug) {
  const auto nt_tensor_impl = at::native::get_nested_tensor_impl(param);
  auto seq_len = nt_tensor_impl->opt_size(2);
  if (!seq_len.has_value()) {
    if (debug) {
      TORCH_WARN(
          "For both fused kernels, if one of key/value batch_size requires "
          "broadcasting and the other does not, then the other must have a ",
          "consistent seq_len dim.")
    }
    return false;
  }
  return true;
}

template <bool requires_same_num_heads=true>
inline bool check_grouped_query_attention(sdp_params const& params, bool debug) {
  const auto q_num_heads = params.query.sym_size(-3);
  const auto k_num_heads = params.key.sym_size(-3);
  const auto v_num_heads = params.value.sym_size(-3);

  if constexpr (requires_same_num_heads) {
    if (!TORCH_GUARD_OR_FALSE(k_num_heads.sym_eq(v_num_heads))) {
      if (debug) {
        TORCH_WARN(
            "Both fused kernels require key and value to have the same num_heads. Got Key num_heads: ",
            k_num_heads,
            ", Value num_heads: ",
            v_num_heads,
            ", Query num_heads: ",
            q_num_heads,
            " instead.");
      }
      return false;
    }
  }

  // Check if grouped query attention is supported and validate the number of
  // heads. An unbacked head count cannot prove that a fused kernel is legal,
  // so conservatively reject it and fall back to math.
  bool valid_num_heads =
      TORCH_GUARD_OR_FALSE(k_num_heads.sym_gt(0)) &&
      TORCH_GUARD_OR_FALSE((q_num_heads % k_num_heads).sym_eq(0));
  if constexpr (!requires_same_num_heads) {
    valid_num_heads = valid_num_heads &&
        TORCH_GUARD_OR_FALSE(v_num_heads.sym_gt(0)) &&
        TORCH_GUARD_OR_FALSE((q_num_heads % v_num_heads).sym_eq(0));
  }
  if (!valid_num_heads) {
    if (debug) {
      TORCH_WARN(
          "The number of heads in key/value must divide number of heads in query.",
          "Got Key num_heads: ",
          k_num_heads,
          ", Value num_heads: ",
          v_num_heads,
          ", Query num_heads: ",
          q_num_heads,
          " instead.");
    }
    return false;
  }
  return true;
}

template <
    bool supports_gqa,
    bool requires_same_num_heads = true,
    bool supports_mqa = false>
inline bool check_batch_size_and_num_heads_dense(sdp_params const& params, bool debug) {
  // This is expected to be called after check_tensor_shapes ensuring that the
  // size() calls won't error since the inputs are all 4 dimensional

  const auto q_batch_size = params.query.sym_size(0);
  const auto k_batch_size = params.key.sym_size(0);
  const auto v_batch_size = params.value.sym_size(0);

  const bool same_batch_size =
      TORCH_GUARD_OR_FALSE(q_batch_size.sym_eq(k_batch_size)) &&
      TORCH_GUARD_OR_FALSE(q_batch_size.sym_eq(v_batch_size));

  const auto q_num_heads = params.query.sym_size(-3);
  const auto k_num_heads = params.key.sym_size(-3);
  const auto v_num_heads = params.value.sym_size(-3);

  if (!same_batch_size){
    if(debug) {
      TORCH_WARN(
          "For dense inputs, both fused kernels require query, key and value to have the same batch_size. ",
          "Got Query batch_size: ",
          q_batch_size,
          ", Key batch_size: ",
          k_batch_size,
          ", Value batch_size: ",
          v_batch_size,
          " instead. To broadcast dense inputs, try using unsqueeze and expand_to before passing them into the kernel.");
    }
    return false;
  }

  if(params.enable_gqa && supports_gqa){
    return check_grouped_query_attention<requires_same_num_heads>(params, debug);
  }

  // same num heads condition for non-gqa case
  const bool same_num_heads =
      TORCH_GUARD_OR_FALSE(q_num_heads.sym_eq(k_num_heads)) &&
      TORCH_GUARD_OR_FALSE(q_num_heads.sym_eq(v_num_heads));
  if (!same_num_heads){
    if constexpr (supports_mqa) {
      const bool broadcastable_num_heads =
          TORCH_GUARD_OR_FALSE(q_num_heads.sym_gt(0)) &&
          TORCH_GUARD_OR_FALSE(k_num_heads.sym_eq(1)) &&
          TORCH_GUARD_OR_FALSE(v_num_heads.sym_eq(1));
      if (broadcastable_num_heads) {
        return true;
      }
    }
    if (debug) {
      TORCH_WARN(
          "For dense input, both fused kernels require query, key and value to have the same num_heads. ",
          "Got Query num_heads: ",
          q_num_heads,
          ", Key num_heads: ",
          k_num_heads,
          ", Value num_heads: ",
          v_num_heads,
          " instead. To broadcast dense inputs, try using unsqueeze and expand_to before passing them into the kernel.");
    }
    return false;
  }
  // If all checks pass, return true
  return true;
}

inline bool check_batch_size_nested(sdp_params const& params, bool debug) {
  // This is expected to be called after check_tensor_shapes ensuring that the
  // size() calls won't error since the inputs are all 4 dimensional
  auto q_batch_size = params.query.sym_size(0);
  auto k_batch_size = params.key.sym_size(0);
  auto v_batch_size = params.value.sym_size(0);

  bool same_batch_size =
      q_batch_size == k_batch_size && q_batch_size == v_batch_size;

  // num_heads logic for nested input is checked in
  // check_for_seq_len_0_nested_tensor as there is handling there to make sure
  // num_heads is not ragged
  bool broadcastable_batch_size = true;
  if (!same_batch_size) {
    if (input_requires_grad(params)){
      if (debug) {
        TORCH_WARN(
            "Both fused kernels do not support training with broadcasted NT inputs.");
      }
      return false;
    }
    // try to broadcast batchsize
    broadcastable_batch_size = try_broadcast_param_size(
        q_batch_size, k_batch_size, v_batch_size, "batch size ", debug);

    // if only one of k or v require broadcasting of batch size, the other
    // must have a consistent seq_len dim
    if (broadcastable_batch_size) {
      if (k_batch_size == 1 && v_batch_size != 1 &&
          !check_safe_kv_broadcast(params.value, debug)) {
        return false;
      }
      if (v_batch_size == 1 && k_batch_size != 1 &&
          !check_safe_kv_broadcast(params.key, debug)) {
        return false;
      }
    }
  }
  return broadcastable_batch_size;
}

inline bool check_nonzero_sequence_lengths_dense(sdp_params const& params, bool debug) {
  // In some cases people will pass in 0 sized tensors, this will
  // cause the fused path to error with unaligned mask
  const bool nonzero_seq_len_q =
      TORCH_GUARD_OR_FALSE(params.query.sym_size(-2).sym_ne(0));
  const bool nonzero_seq_len_k =
      TORCH_GUARD_OR_FALSE(params.key.sym_size(-2).sym_ne(0));
  if (!(nonzero_seq_len_q && nonzero_seq_len_k)) {
    if (debug) {
      TORCH_WARN(
          "All fused kernels do not support zero seq_len_q or seq_len_kv.");
    }
    return false;
  }
  return true;
}

template<bool ignore_singleton_dim>
inline bool check_last_dim_stride_equals_1_dense(sdp_params const& params, bool debug) {
  // The stride checking for NestedTensors is done within the kernel
  // And .contiguous will be called if needed

  // This function checks that the last dimension of the inputs to
  // fused_attention have stride 1
  bool qkv_strides_equal_1 =
      TORCH_GUARD_OR_FALSE(params.query.sym_stride(-1).sym_eq(1)) &&
      TORCH_GUARD_OR_FALSE(params.key.sym_stride(-1).sym_eq(1)) &&
      TORCH_GUARD_OR_FALSE(params.value.sym_stride(-1).sym_eq(1));

  // https://github.com/pytorch/pytorch/issues/116333
  // If the head_dim is size 1 the stride won't matter, but we
  // check this condition before padding the head_dim to 1
  if (ignore_singleton_dim){
    qkv_strides_equal_1 = qkv_strides_equal_1 ||
        TORCH_GUARD_OR_FALSE(params.query.sym_size(-1).sym_eq(1));
  }
  bool is_cpu = params.query.device().type() == c10::DeviceType::CPU;
  bool mask_stride_equal_1 = params.attn_mask.has_value()
      ? TORCH_GUARD_OR_FALSE(
            params.attn_mask.value().sym_stride(-1).sym_eq(1))
      : true;
  bool mask_stride_valid = is_cpu ? true : mask_stride_equal_1;
  if (!(qkv_strides_equal_1 && mask_stride_valid)) {
    if (debug) {
      std::ostringstream message;
      message
          << "All fused kernels require the last dimension of the input to have stride 1. ";
      message << "Got Query.stride(-1): " << params.query.sym_stride(-1)
              << ", Key.stride(-1): " << params.key.sym_stride(-1)
              << ", Value.stride(-1): " << params.value.sym_stride(-1);

      if (params.attn_mask.has_value()) {
        message
            << ", Attn_mask.stride(-1): "
            << params.attn_mask.value().sym_stride(-1)
            << " (GPU backends require attn_mask's last dimension to have stride 1 while the CPU does not).";
      }
      TORCH_WARN(std::move(message).str());
    }

    return false;
  }
  return true;
}

inline bool check_runtime_disabled_flash(sdp_params const& params, bool debug) {
  // We check the global context to see if user has explicitly turned of flash
  // sdp kernels
  if (!at::globalContext().userEnabledFlashSDP()) {
    if (debug) {
      TORCH_WARN("Flash attention has been runtime disabled.");
    }
    return false;
  }
  return true;
}

inline bool check_runtime_disabled_mem_efficient(sdp_params const& params, bool debug) {
  // We check the global context to see if user has explicitly turned of
  // mem_efficient sdp kernels
  if (!at::globalContext().userEnabledMemEfficientSDP()) {
    if (debug) {
      TORCH_WARN("Memory Efficient attention has been runtime disabled.");
    }
    return false;
  }
  return true;
}


} // namespace sdp
