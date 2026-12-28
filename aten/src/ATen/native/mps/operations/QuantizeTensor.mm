#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/BlasBackend.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/ScaledBlasUtils.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/QuantizeTensor.h>
#include <c10/util/safe_conv.h>
#include <fmt/format.h>
#include <algorithm>
#include <numeric>
#include <vector>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_quantize_tensor_native.h>
#include <ATen/ops/empty.h>
#endif

namespace at::native {
namespace mps {
namespace {

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/QuantizeTensor_metallib.h>
#endif

bool is_identity_perm(const std::vector<int64_t>& perm) {
  for (size_t i = 0; i < perm.size(); ++i) {
    if (perm[i] != static_cast<int64_t>(i)) {
      return false;
    }
  }
  return true;
}

// Mirrors _plan_matrix_input's physical batch-axis ordering for NO_SWIZZLE
// so output strides match meta_quantize_tensor / needs_exact_strides.
std::vector<int64_t> compute_batch_axes(const Tensor& input, int64_t row_axis, int64_t quant_axis) {
  const auto ndim = input.dim();
  std::vector<int64_t> physical_axes(ndim);
  std::iota(physical_axes.begin(), physical_axes.end(), 0);
  std::stable_sort(physical_axes.begin(), physical_axes.end(), [&](int64_t a, int64_t b) {
    return input.stride(a) > input.stride(b);
  });

  int64_t fast_pos = -1;
  for (int64_t pos = 0; pos < ndim; ++pos) {
    if (physical_axes[pos] == row_axis || physical_axes[pos] == quant_axis) {
      fast_pos = pos;
    }
  }
  const int64_t fast_axis = physical_axes[fast_pos];

  bool all_trailing_singleton = (fast_pos + 1 < ndim);
  for (int64_t pos = fast_pos + 1; pos < ndim; ++pos) {
    if (input.size(physical_axes[pos]) != 1) {
      all_trailing_singleton = false;
      break;
    }
  }
  if (all_trailing_singleton) {
    int64_t insert_at = 0;
    for (int64_t pos = 0; pos < fast_pos; ++pos) {
      const int64_t axis = physical_axes[pos];
      if (axis != row_axis && axis != quant_axis) {
        insert_at = pos + 1;
      }
    }
    std::vector<int64_t> reordered;
    reordered.reserve(ndim);
    for (int64_t pos = 0; pos < insert_at; ++pos) {
      reordered.push_back(physical_axes[pos]);
    }
    for (int64_t pos = fast_pos + 1; pos < ndim; ++pos) {
      reordered.push_back(physical_axes[pos]);
    }
    for (int64_t pos = insert_at; pos < fast_pos; ++pos) {
      reordered.push_back(physical_axes[pos]);
    }
    reordered.push_back(fast_axis);
    physical_axes = std::move(reordered);
  }

  std::vector<int64_t> batch_axes;
  batch_axes.reserve(ndim - 2);
  for (int64_t axis : physical_axes) {
    if (axis != row_axis && axis != quant_axis) {
      batch_axes.push_back(axis);
    }
  }
  return batch_axes;
}

Tensor restore_output(const Tensor& flat,
                      const std::vector<int64_t>& batch_shape,
                      const std::vector<int64_t>& inverse_perm) {
  Tensor out = flat;
  if (!batch_shape.empty()) {
    if (out.size(0) == 0) {
      std::vector<int64_t> sizes;
      std::vector<int64_t> strides;
      sizes.reserve(batch_shape.size() + 2);
      strides.reserve(batch_shape.size() + 2);
      const int64_t base_stride = out.stride(0);
      for (size_t i = 0; i < batch_shape.size(); ++i) {
        sizes.push_back(batch_shape[i]);
        int64_t trailing = 1;
        for (size_t j = i + 1; j < batch_shape.size(); ++j) {
          trailing *= batch_shape[j];
        }
        strides.push_back(base_stride * trailing);
      }
      sizes.push_back(out.size(1));
      sizes.push_back(out.size(2));
      strides.push_back(out.stride(1));
      strides.push_back(out.stride(2));
      out = out.as_strided(sizes, strides);
    } else if (batch_shape.size() > 1) {
      out = out.unflatten(0, batch_shape);
    }
  }
  if (!is_identity_perm(inverse_perm)) {
    out = out.permute(inverse_perm);
  }
  return out;
}

} // namespace
} // namespace mps

std::vector<Tensor> _quantize_tensor_mps(const Tensor& input,
                                         IntArrayRef dim,
                                         int64_t scaling_type,
                                         ScalarType qdata_dtype,
                                         int64_t scaling_algorithm,
                                         int64_t swizzle_type,
                                         bool scaling_type_use_square_block_size,
                                         std::optional<TensorList> precalculated_scale) {
  using namespace mps;
  using at::blas::ScalingType;
  using at::blas::SwizzleType;
  using at::native::scaled::ScalingAlgorithm;

  TORCH_CHECK_VALUE(input.scalar_type() == kFloat || input.scalar_type() == kHalf || input.scalar_type() == kBFloat16,
                    "quantize_tensor supports only fp16, bf16, and fp32 input");

  const auto ndim = input.dim();
  TORCH_CHECK_VALUE(ndim >= 2 && dim.size() == 2, "unsupported quantization dim: ", dim, " for ", ndim, "D input");
  TORCH_CHECK_VALUE(dim[0] >= -ndim && dim[0] < ndim && dim[1] >= -ndim && dim[1] < ndim,
                    "unsupported quantization dim: ",
                    dim,
                    " for ",
                    ndim,
                    "D input");
  const int64_t row_axis = (dim[0] + ndim) % ndim;
  const int64_t quant_axis = (dim[1] + ndim) % ndim;
  TORCH_CHECK_VALUE(row_axis != quant_axis, "expected two distinct quantization axes, got ", dim);

  const bool is_nvfp4 = scaling_type == static_cast<int64_t>(ScalingType::BlockWise1x16) &&
      qdata_dtype == kFloat4_e2m1fn_x2 && scaling_algorithm == static_cast<int64_t>(ScalingAlgorithm::NVFP4_E4M3_RN);
  TORCH_CHECK_NOT_IMPLEMENTED(is_nvfp4,
                              "MPS _quantize_tensor currently only supports NVFP4 "
                              "(BlockWise1x16, float4_e2m1fn_x2, NVFP4_E4M3_RN)");
  TORCH_CHECK_VALUE(!scaling_type_use_square_block_size, "NVFP4 does not support square scaling");
  TORCH_CHECK_VALUE(swizzle_type == static_cast<int64_t>(SwizzleType::NO_SWIZZLE) ||
                        swizzle_type == static_cast<int64_t>(SwizzleType::SWIZZLE_32_4_4),
                    "unsupported swizzle type");
  TORCH_CHECK_NOT_IMPLEMENTED(swizzle_type == static_cast<int64_t>(SwizzleType::NO_SWIZZLE),
                              "MPS _quantize_tensor does not support swizzle");

  const int64_t M = input.size(row_axis);
  const int64_t K = input.size(quant_axis);
  TORCH_CHECK_VALUE(K % quantize_nvfp4_block_size == 0,
                    "quantized axis ",
                    quant_axis,
                    " must be divisible by ",
                    quantize_nvfp4_block_size,
                    "; got size ",
                    K);

  TORCH_CHECK_VALUE(precalculated_scale.has_value(), "NVFP4 requires precalculated_scale to be supplied");
  TORCH_CHECK_VALUE(precalculated_scale->size() == 1,
                    "precalculated_scale must contain exactly one tensor for NVFP4; got ",
                    precalculated_scale->size());
  const Tensor& outer_scale_in = (*precalculated_scale)[0];
  TORCH_CHECK_VALUE(outer_scale_in.scalar_type() == kFloat, "precalculated_scale must have dtype float32");
  TORCH_CHECK_VALUE(outer_scale_in.device() == input.device(), "precalculated_scale must be on the input device");
  TORCH_CHECK_VALUE(outer_scale_in.dim() <= ndim, "precalculated_scale must be broadcastable to input");

  std::vector<int64_t> padded_scale_shape(ndim, 1);
  const int64_t scale_offset = ndim - outer_scale_in.dim();
  for (int64_t i = 0; i < outer_scale_in.dim(); ++i) {
    padded_scale_shape[scale_offset + i] = outer_scale_in.size(i);
  }
  for (int64_t axis = 0; axis < ndim; ++axis) {
    const int64_t s_size = padded_scale_shape[axis];
    if (axis == row_axis || axis == quant_axis) {
      TORCH_CHECK_VALUE(s_size == 1, "precalculated_scale must be singleton along both quantization axes");
    } else {
      TORCH_CHECK_VALUE(s_size == 1 || s_size == input.size(axis),
                        "precalculated_scale must be broadcastable to input");
    }
  }

  const bool is_empty = input.numel() == 0;
  const std::vector<int64_t> batch_axes = compute_batch_axes(input, row_axis, quant_axis);
  std::vector<int64_t> permutation;
  permutation.reserve(ndim);
  std::vector<int64_t> batch_shape;
  batch_shape.reserve(batch_axes.size());
  int64_t b_product = 1;
  for (int64_t axis : batch_axes) {
    permutation.push_back(axis);
    const int64_t sz = input.size(axis);
    batch_shape.push_back(sz);
    if (!is_empty) {
      b_product = c10::safe_conv<uint32_t>(
          static_cast<uint64_t>(b_product) * c10::safe_conv<uint32_t>(sz, "NVFP4 batch size"), "NVFP4 batch product");
    } else {
      b_product *= sz;
    }
  }
  permutation.push_back(row_axis);
  permutation.push_back(quant_axis);

  std::vector<int64_t> inverse_perm(ndim);
  for (int64_t i = 0; i < ndim; ++i) {
    inverse_perm[permutation[i]] = i;
  }

  const int64_t k_packed = K / 2;
  const int64_t k_blocks = K / quantize_nvfp4_block_size;

  uint32_t blocks_per_plane_u32 = 0;
  uint32_t total_blocks_u32 = 0;
  if (!is_empty) {
    const uint64_t m_u64 = c10::safe_conv<uint32_t>(M, "NVFP4 rows");
    const uint64_t k_blocks_u64 = c10::safe_conv<uint32_t>(k_blocks, "NVFP4 K blocks");
    blocks_per_plane_u32 = c10::safe_conv<uint32_t>(m_u64 * k_blocks_u64, "NVFP4 blocks per plane");
    total_blocks_u32 =
        c10::safe_conv<uint32_t>(static_cast<uint64_t>(b_product) * blocks_per_plane_u32, "NVFP4 total blocks");
  }

  const auto qdata_opts = input.options().dtype(kFloat4_e2m1fn_x2);
  const auto scale_opts = input.options().dtype(kFloat8_e4m3fn);

  Tensor qdata_flat =
      batch_axes.empty() ? at::empty({M, k_packed}, qdata_opts) : at::empty({b_product, M, k_packed}, qdata_opts);
  Tensor scales_flat =
      batch_axes.empty() ? at::empty({M, k_blocks}, scale_opts) : at::empty({b_product, M, k_blocks}, scale_opts);

  if (is_empty) {
    return {restore_output(qdata_flat, batch_shape, inverse_perm),
            restore_output(scales_flat, batch_shape, inverse_perm)};
  }

  const Tensor canonical_in =
      is_identity_perm(permutation) ? input.contiguous() : input.permute(permutation).contiguous();

  Tensor outer_scale_buf;
  uint32_t broadcast_outer_scale = 1;
  if (outer_scale_in.numel() == 1) {
    outer_scale_buf = outer_scale_in;
    broadcast_outer_scale = 1;
  } else {
    Tensor padded = outer_scale_in.reshape(padded_scale_shape);
    if (!is_identity_perm(permutation)) {
      padded = padded.permute(permutation);
    }
    std::vector<int64_t> scale_batch_shape;
    scale_batch_shape.reserve(batch_axes.size());
    for (int64_t axis : batch_axes) {
      scale_batch_shape.push_back(padded_scale_shape[axis]);
    }
    outer_scale_buf = padded.reshape(scale_batch_shape).expand(batch_shape).contiguous();
    broadcast_outer_scale = 0;
  }

  const QuantizeNVFP4Params params{
      .blocks_per_plane = blocks_per_plane_u32,
      .broadcast_outer_scale = broadcast_outer_scale,
  };

  const auto kernel_name = fmt::format("quantize_nvfp4_{}", scalarToMetalTypeString(canonical_in.scalar_type()));
  auto pso = lib.getPipelineStateForFunc(kernel_name);
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      getMPSProfiler().beginProfileKernel(pso, kernel_name, {canonical_in, outer_scale_buf}, stream);
      auto encoder = stream->commandEncoder();
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, canonical_in, qdata_flat, scales_flat, outer_scale_buf, params);
      mtl_dispatch1DJob(encoder, pso, static_cast<NSUInteger>(total_blocks_u32));
      getMPSProfiler().endProfileKernel(pso, stream);
    }
  });

  return {restore_output(qdata_flat, batch_shape, inverse_perm),
          restore_output(scales_flat, batch_shape, inverse_perm)};
}

} // namespace at::native
