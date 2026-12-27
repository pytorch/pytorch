#include <ATen/native/transformers/xpu/flash_attn/flash_api.h>
#include <ATen/native/transformers/xpu/sdp_utils.h>
#include <array>

namespace sdp {

bool is_flash_attention_available() {
  return sycltla::is_flash_attention_available();
}

inline bool is_flash_attention_available(sdp_params const& params, bool debug) {
  if (!is_flash_attention_available()) {
    if (debug) {
      TORCH_WARN("Torch XPU was not compiled with flash attention.");
    }
    return false;
  }
  return true;
}

bool check_flash_attention_hardware_support(
    sdp_params const& params,
    bool debug) {
  if (!at::xpu::is_available()) {
    if (debug) {
      TORCH_WARN("FlashAttentionXPU: XPU device is not available.");
    }
    return false;
  }

  constexpr auto supported_architectures =
      std::to_array<sycl::ext::oneapi::experimental::architecture>({
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc_vg,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31,
#if SYCL_COMPILER_VERSION >= 20260200
          sycl::ext::oneapi::experimental::architecture::intel_gpu_cri,
#endif
      });
  auto* device_prop = at::xpu::getCurrentDeviceProperties();
  auto device_architecture = device_prop->architecture;

  if (std::find(
          supported_architectures.begin(),
          supported_architectures.end(),
          device_architecture) == supported_architectures.end()) {
    if (debug) {
      TORCH_WARN(
#if SYCL_COMPILER_VERSION >= 20260200
          "XPU device architecture does not support flash attention. Supported "
          "architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, "
          "intel_gpu_bmg_g31, intel_gpu_cri."
#else
          "XPU device architecture does not support flash attention. Supported "
          "architectures are: intel_gpu_pvc, intel_gpu_pvc_vg, intel_gpu_bmg_g21, "
          "intel_gpu_bmg_g31."
#endif
      );
    }
    return false;
  }

  return true;
}

bool check_nested_causal_xpu(sdp_params const& params, bool debug) {
  if (!params.is_causal) {
    return true;
  }
  if (debug) {
    TORCH_WARN(
        "XPU nested attention fallback does not support the is_causal flag.");
  }
  return false;
}

bool check_nested_dropout_xpu(sdp_params const& params, bool debug) {
  if (params.dropout == 0.0) {
    return true;
  }
  if (debug) {
    TORCH_WARN(
        "XPU nested attention fallback does not support non-zero dropout.");
  }
  return false;
}

inline bool check_nested_flash_hardware_support(
    sdp_params const& params,
    bool debug) {
  constexpr auto supported_architectures =
      std::to_array<sycl::ext::oneapi::experimental::architecture>({
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g21,
          sycl::ext::oneapi::experimental::architecture::intel_gpu_bmg_g31,
#if SYCL_COMPILER_VERSION >= 20260200
          sycl::ext::oneapi::experimental::architecture::intel_gpu_cri,
#endif
      });
  auto* device_prop = at::xpu::getCurrentDeviceProperties();
  if (std::find(
          supported_architectures.begin(),
          supported_architectures.end(),
          device_prop->architecture) == supported_architectures.end()) {
    if (debug) {
      TORCH_WARN(
#if SYCL_COMPILER_VERSION >= 20260200
          "XPU nested flash attention fallback requires a BMG G21/G31 or CRI "
          "device. Supported architectures are: intel_gpu_bmg_g21, "
          "intel_gpu_bmg_g31, intel_gpu_cri."
#else
          "XPU nested flash attention fallback requires a BMG G21/G31 device. "
          "Supported architectures are: intel_gpu_bmg_g21, intel_gpu_bmg_g31."
#endif
      );
    }
    return false;
  }
  return true;
}

inline bool check_flash_attention_datatype(
    sdp_params const& params,
    bool debug) {
  constexpr auto supported_dtypes =
      std::to_array<at::ScalarType>({at::kHalf, at::kBFloat16});
  return check_tensor_dtype(params, supported_dtypes, debug);
}

inline bool check_flash_attention_head_dim_size(
    sdp_params const& params,
    bool debug) {
  // Use sym_size to preserve symbolic shapes during tracing.
  // Using concrete .size() would materialize symbolic dimensions into static
  // guards, preventing dynamic shape generalization across recompilations.
  const auto query_size_last = params.query.sym_size(-1);
  const auto key_size_last = params.key.sym_size(-1);
  const auto value_size_last = params.value.sym_size(-1);

  const bool head_dims_equal =
      TORCH_GUARD_OR_FALSE(query_size_last.sym_eq(key_size_last)) &&
      TORCH_GUARD_OR_FALSE(query_size_last.sym_eq(value_size_last));
  if (!head_dims_equal) {
    if (debug) {
      TORCH_WARN(
          "FlashAttentionXPU requires q,k,v to have the same last dimension.",
          " Got Query.size(-1): ",
          query_size_last,
          ", Key.size(-1): ",
          key_size_last,
          ", Value.size(-1): ",
          value_size_last,
          " instead.");
    }
    return false;
  }

  constexpr int64_t kXPUFlashAttentionMaxHeadDim = 256;
  const auto max_supported_headdim = c10::SymInt(kXPUFlashAttentionMaxHeadDim);
  if (!TORCH_GUARD_OR_FALSE(query_size_last.sym_le(max_supported_headdim))) {
    if (debug) {
      TORCH_WARN(
          "FlashAttentionXPU supports head dimension up to ",
          max_supported_headdim,
          ". ",
          "Got head dimension: ",
          query_size_last,
          " instead.");
    }
    return false;
  }
  return true;
}

inline bool check_flash_attention_layout(sdp_params const& params, bool debug) {
  return sycltla::check_flash_attention_layout(params, debug);
}

inline bool check_flash_causal_non_square_seqlens(
    sdp_params const& params,
    bool debug) {
  // FlashAttention 2 updated the default mask meaning for causal in this PR:
  // 9e5e8bc91e it is now aligned to lower_right which would be a BC break
  // for non-square masks. We will not support non-square masks for causal w/
  // FAV2
  if (params.is_causal && !params.query.is_nested() &&
      !params.key.is_nested()) {
    const auto query_seq_len = params.query.sym_size(-2);
    const auto key_seq_len = params.key.sym_size(-2);
    if (!TORCH_GUARD_OR_FALSE(query_seq_len.sym_eq(key_seq_len))) {
      if (debug) {
        TORCH_WARN(
            "Flash attention does not support the is_causal flag when seqlen_q != seqlen_k. ",
            "Got seqlen_q: ",
            query_seq_len,
            " seqlen_k: ",
            key_seq_len,
            ". If you would like to use causal attention with non-square masks, please see CausalAttnMask.");
      }
      return false;
    }
  }
  return true;
}

inline bool check_flash_attention_dropout(
    sdp_params const& params,
    bool debug) {
  if (params.dropout == 0.0) {
    return true;
  }
  auto* device_prop = at::xpu::getCurrentDeviceProperties();
  auto device_architecture = device_prop->architecture;
  if (device_architecture ==
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc ||
      device_architecture ==
          sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc_vg) {
    if (debug) {
      TORCH_WARN(
          "FlashAttentionXPU with dropout is disabled on PVC due to known "
          "accuracy issues with older IGC versions (requires IGC >= 2.27.10).");
    }
    return false;
  }
  return true;
}

inline bool check_flash_attention_deterministic(
    const sdp_params& params,
    bool debug) {
  auto& ctx = at::globalContext();
  if (ctx.deterministicAlgorithms()) {
    if (debug) {
      TORCH_WARN("Flash attention XPU is not deterministic.");
    }
    return false;
  }
  return true;
}

bool can_use_flash_attention(sdp_params const& params, bool debug) {
  // Constraints shared by dense and nested inputs. The head-dim bounds also
  // cover the nested fallback, which runs the dense kernel once per
  // constituent.
  constexpr auto general_constraints =
      std::to_array<bool (*)(sdp_params const&, bool)>({
          is_flash_attention_available,
          check_flash_attention_hardware_support,
          check_for_attn_mask,
          check_flash_attention_dropout,
          check_tensor_shapes,
          check_flash_causal_non_square_seqlens,
          check_flash_attention_datatype,
          check_flash_attention_head_dim_size,
          check_flash_attention_layout,
          check_flash_attention_deterministic});
  for (auto& constraint : general_constraints) {
    if (!constraint(params, debug)) {
      return false;
    }
  }

  // The nested branch below only covers strided nested tensors; the dense
  // checks below only cover dense tensors. Anything else - a jagged nested
  // tensor, for instance - stays on the math backend, as it did before the
  // nested registrations existed. CUDA routes jagged inputs to its varlen
  // flash kernel; the XPU nested fallback has no varlen support.
  if (!has_only_dense_inputs(params) && !has_for_nested_inputs(params)) {
    if (debug) {
      TORCH_WARN("XPU flash attention requires dense or strided nested inputs.");
    }
    return false;
  }

  if (has_for_nested_inputs(params)) {
    // The XPU nested flash fallback materializes the operands and runs the
    // dense SYCL-TLA kernel once per constituent, forward-only. Gate nested
    // flash to BMG to match PLATFORM_SUPPORTS_FLASH_ATTENTION_XPU: PVC AOT
    // builds with IGC 2.11 miscompile SYCL-TLA flash kernels (producing NaNs
    // and mismatches in test_native_mha and nested SDPA on PVC CI). Nested
    // mem-efficient attention remains enabled on all XPU architectures.
    constexpr auto nested_constraints =
        std::to_array<bool (*)(sdp_params const&, bool)>({
            check_nested_flash_hardware_support,
            check_nested_causal_xpu,
            check_nested_dropout_xpu,
            check_requires_grad_and_nested,
            check_batch_size_nested,
            check_for_seq_len_0_nested_tensor});
    for (auto& constraint : nested_constraints) {
      if (!constraint(params, debug)) {
        return false;
      }
    }
    return true;
  }

  constexpr auto dense_constraints =
      std::to_array<bool (*)(sdp_params const&, bool)>({
          check_batch_size_and_num_heads_dense<true /*supports GQA*/>,
          check_nonzero_sequence_lengths_dense,
          check_last_dim_stride_equals_1_dense<true /*ignore_singleton_dim*/>});
  for (auto& constraint : dense_constraints) {
    if (!constraint(params, debug)) {
      return false;
    }
  }
  return true;
}

} // namespace sdp
