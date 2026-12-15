#pragma once

#include <ATen/Config.h>
#include <ATen/Context.h>
#include <ATen/core/List.h>
#include <ATen/core/Tensor.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/strides.h>
#include <unordered_map>
#if !defined(__s390x__) && !defined(__powerpc__)
#include <cpuinfo.h>
#endif
#include <vector>

#if AT_MKLDNN_ENABLED()
#include <dnnl.hpp>
#include <ATen/native/mkldnn/detail/Attr.h>
#include <ATen/native/mkldnn/detail/IdeepUtils.h>
#endif // AT_MKLDNN_ENABLED()

namespace at { namespace native {

std::tuple<Tensor, Tensor, Tensor> mkldnn_layer_norm_last_index_weight_bias_f32(
    const Tensor& input,
    IntArrayRef normalized_shape, const Tensor& weight, const Tensor& bias,
    double eps, bool inplace = false);

std::vector<int64_t> pool_output_sizes(
    IntArrayRef input_size,
    IntArrayRef kernel_size,
    IntArrayRef stride,
    IntArrayRef padding_l,
    IntArrayRef padding_r,
    IntArrayRef dilation,
    bool ceil_mode);

void check_mkldnn_binary_fusion_inputs(
    const Tensor& input,
    const Tensor& other,
    const Tensor& weight,
    const Tensor& bias);

inline std::vector<int64_t> padding_r(
    IntArrayRef padding, IntArrayRef output_padding)
{
  // ConvTranspose padding adjustment
  //
  // PyTorch uses padding/output_padding:
  //   osize = (isize - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1
  //
  // MKLDNN uses padding_l/padding_r:
  //   osize = (isize - 1) * stride - padding_l - padding_r + dilation * (kernel_size - 1) + 1
  //
  // So: padding_l = padding, padding_r = padding - output_padding
  //
  auto dim = padding.size();
  std::vector<int64_t> pad_r(dim);
  for (const auto d : c10::irange(dim)) {
    pad_r[d] = padding[d] - output_padding[d];
  }
  return pad_r;
}

// Make sure input has default contiguous strides if it's contiguous tensors for better performance.
// For example, for tensor of size = [1, 1280], stride = [0, 1], we'll convert it to size = [1, 1280], stride = [1280, 1]
// before calling oneDNN for better performance.
inline Tensor may_convert_to_default_contiguous_strides(const Tensor& input) {
  auto input_size = input.sizes().vec();
  auto input_stride = input.strides().vec();
  auto input_default_contiguous_strides = c10::contiguous_strides(input_size);
  if (input.is_contiguous() && input_stride != c10::IntArrayRef(input_default_contiguous_strides)) {
     return input.as_strided(input_size, input_default_contiguous_strides);
  }
  return input;
}

#if AT_MKLDNN_ENABLED()

using AttrFunction = std::function<mkldnn::Attr(
    torch::List<std::optional<at::Scalar>>,
    std::optional<std::string_view>)>;

const std::unordered_map<std::string_view, AttrFunction>& fusion_unary_attr_map();

const std::unordered_map<std::string_view, dnnl::algorithm>& fusion_unary_alg_map();

const std::unordered_map<std::string_view, dnnl::algorithm>& fusion_binary_alg_map();

// oneDNN accumulates fp16 in f32 unless the attribute allows otherwise, so kernels that
// accumulate in fp16 are only eligible once the user opts in. x86 only: elsewhere the setting
// has no effect. A caller that reads the setting for something else in the same call passes
// that value as `allowed`, so both uses agree if another thread changes it.
inline void set_onednn_fp16_accumulation(
    [[maybe_unused]] mkldnn::Attr& attr,
    [[maybe_unused]] ScalarType dtype,
    [[maybe_unused]] bool allowed = at::globalContext().allowFP16AccumulationOneDNN()) {
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  if (dtype == kHalf && allowed) {
    attr.set_accumulation_mode(dnnl::accumulation_mode::any);
  }
#endif
}

#endif // AT_MKLDNN_ENABLED()
}

#if defined(__aarch64__)
// oneDNN relies on ACL for bf16/fp16 kernels on aarch64
inline bool mkldnn_bf16_device_check_arm() {
  return AT_MKLDNN_ACL_ENABLED() && cpuinfo_initialize() && cpuinfo_has_arm_bf16();
}

inline bool mkldnn_fp16_device_check_arm() {
  return AT_MKLDNN_ACL_ENABLED() && cpuinfo_initialize() && cpuinfo_has_arm_neon_fp16();
}

inline bool is_arm_neoverse() {
  return (cpuinfo_initialize() && cpuinfo_get_uarchs_count() == 1 &&
          (cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_v1 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_v2 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_n1 ||
           cpuinfo_get_uarch(0)->uarch == cpuinfo_uarch_neoverse_n2));
}
#else
constexpr bool mkldnn_bf16_device_check_arm() {
  return false;
}

inline bool mkldnn_fp16_device_check_arm() {
  return false;
}

constexpr bool is_arm_neoverse() {
  return false;
}
#endif

// Without ACL, oneDNN has no optimized kernels for aarch64 CPUs that lack SVE (e.g. Apple Silicon):
// convolutions run via gemm and the NEON-only JIT binary kernel fails to build
constexpr bool mkldnn_lacks_aarch64_kernels() {
#if defined(__aarch64__) && !AT_MKLDNN_ACL_ENABLED()
  return true;
#else
  return false;
#endif
}

#if AT_MKLDNN_ENABLED()
inline bool mkldnn_bf16_device_check() {
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  // Use oneDNN to check bf16 on X64 as cpuinfo has no avx_ne_convert check.
  return at::native::mkldnn::has_bf16_type_support();
#else
  return mkldnn_bf16_device_check_arm();
#endif
}

inline bool mkldnn_fp16_device_check() {
#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
  return at::native::mkldnn::has_fp16_type_support();
#else
  return mkldnn_fp16_device_check_arm();
#endif
}

#else
inline bool mkldnn_bf16_device_check() {
  return false;
}
inline bool mkldnn_fp16_device_check() {
  return false;
}
#endif

inline void mkldnn_check_low_precision(ScalarType input_t, std::string name) {
  if (input_t == ScalarType::BFloat16) {
    TORCH_CHECK(
        mkldnn_bf16_device_check(),
        name,
        ": bf16 path needs the cpu support avx_ne_convert or avx512bw, avx512vl and avx512dq");
  } else if (input_t == ScalarType::Half) {
    TORCH_CHECK(
        mkldnn_fp16_device_check(),
        name,
        ": fp16 path needs the cpu support avx_ne_convert or avx512_fp16");
  }
}

}
