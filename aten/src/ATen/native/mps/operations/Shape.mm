//  Copyright © 2022 Apple Inc.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/MemoryOverlap.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/Copy.h>
#include <ATen/native/Pool.h>
#include <ATen/native/TensorShape.h>
#include <ATen/native/TypeProperties.h>
#include <ATen/native/mps/Copy.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/Shape.h>
#include <c10/util/safe_conv.h>

#include <fmt/format.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/cat_native.h>
#endif

namespace at::native {

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = mps::MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Shape_metallib.h>
#endif

namespace mps {

static void check_shape_except_dim(const Tensor& first, const Tensor& second, int dimension, int index) {
  int first_dims = first.dim();
  int second_dims = second.dim();
  TORCH_CHECK(
      first_dims == second_dims, "Tensors must have same number of dimensions: got ", first_dims, " and ", second_dims);
  for (int dim = 0; dim < first_dims; dim++) {
    if (dim == dimension) {
      continue;
    }
    int64_t first_dim_size = first.size(dim);
    int64_t second_dim_size = second.size(dim);
    TORCH_CHECK(first_dim_size == second_dim_size,
                "Sizes of tensors must match except in dimension ",
                dim,
                ". Got ",
                static_cast<long long>(first_dim_size),
                " and ",
                static_cast<long long>(second_dim_size),
                " (The offending index is ",
                index,
                ")");
  }
}

template <typename T>
std::string get_type_str();

template <>
std::string get_type_str<int64_t>() {
  return "int64_t";
}

template <>
std::string get_type_str<int32_t>() {
  return "int32_t";
}

// Contiguous, same-dtype cat along any dim: copy each input's bytes into a
// strided blocks of the output via the shared inner_contiguous_scatter kernel. Uses a
// compute encoder, not an MTLBlit (issue #188198).
static void cat_out_mps_contiguous_impl(const ITensorListRef& inputs, int64_t dimension, const Tensor& output) {
  uint64_t inner_bytes = output.itemsize();
  for (const auto d : c10::irange(dimension + 1, output.dim())) {
    inner_bytes *= output.size(d);
  }
  uint64_t out_stride_bytes = output.size(dimension) * inner_bytes;

  int64_t cat_dim_offset = 0;
  for (const Tensor& input : inputs) {
    if (cat_should_skip_tensor(input)) {
      continue;
    }
    uint64_t slice_bytes = input.size(dimension) * inner_bytes;
    inner_contiguous_scatter_mps(input, output, slice_bytes, out_stride_bytes, cat_dim_offset * inner_bytes);
    cat_dim_offset += input.size(dimension);
  }
}

// float4_e2m1fn_x2 has no Metal type; cat_out_mps rejects casts to or from it, so its elements are moved as bytes
static std::string cat_type_str(const Tensor& t) {
  return t.scalar_type() == kFloat4_e2m1fn_x2 ? "uchar" : scalarToMetalTypeString(t);
}

// NOTE: `output` is expected to already have the correct size.
template <typename idx_type_t>
static void cat_out_mps_impl(const ITensorListRef& inputs, int64_t dimension, const Tensor& output) {
  const auto idx_type_name = get_type_str<idx_type_t>();
  CatSharedParams<idx_type_t> shared_params;

  shared_params.ndim = output.dim();
  shared_params.cat_dim = dimension;

  for (const auto dim : c10::irange(output.dim())) {
    shared_params.output_strides[dim] = c10::safe_conv<idx_type_t, int64_t>(output.stride(dim), idx_type_name.c_str());
    shared_params.output_sizes[dim] = c10::safe_conv<idx_type_t, int64_t>(output.size(dim), idx_type_name.c_str());
  }

  idx_type_t cat_dim_offset = 0;
  size_t input_idx = 0;
  MPSStream* stream = getCurrentMPSStream();

  // Launch a separate kernels for each input. This will produce some overhead.
  // In order to launch only one kernel to process all inputs, we would have to
  // copy all the input tensor data into a packed buffer, which would not be
  // ideal.
  for (const Tensor& input : inputs) {
    if (cat_should_skip_tensor(input)) {
      continue;
    }

    // Metal can only launch up to MAX_INT threads at one time. If the input has
    // more than that number of elements, launch multiple kernels with different
    // offsets into the data.
    const int64_t max_num_threads = static_cast<int64_t>(std::numeric_limits<int32_t>::max());

    for (int64_t numel_remaining = input.numel(); numel_remaining > 0; numel_remaining -= max_num_threads) {
      auto num_threads = std::min(max_num_threads, numel_remaining);
      CatInputParams<idx_type_t> input_params;

      input_params.cat_dim_offset = c10::safe_conv<idx_type_t, int64_t>(cat_dim_offset, idx_type_name.c_str());
      input_params.input_element_offset =
          c10::safe_conv<idx_type_t, int64_t>(input.numel() - numel_remaining, idx_type_name.c_str());

      for (const auto dim : c10::irange(input.dim())) {
        input_params.input_strides[dim] = c10::safe_conv<idx_type_t, int64_t>(input.stride(dim), idx_type_name.c_str());
        input_params.input_sizes[dim] = c10::safe_conv<idx_type_t, int64_t>(input.size(dim), idx_type_name.c_str());
      }

      dispatch_sync_with_rethrow(stream->queue(), ^() {
        @autoreleasepool {
          id<MTLComputeCommandEncoder> computeEncoder = stream->commandEncoder();
          auto pipeline_state = lib.getPipelineStateForFunc(
              fmt::format("cat_{}_{}_{}", get_type_str<idx_type_t>(), cat_type_str(input), cat_type_str(output)));
          getMPSProfiler().beginProfileKernel(pipeline_state, "cat", {input}, stream);
          [computeEncoder setComputePipelineState:pipeline_state];
          mtl_setArgs(computeEncoder, input, output, shared_params, input_params);
          mtl_dispatch1DJob(computeEncoder, pipeline_state, num_threads);
          getMPSProfiler().endProfileKernel(pipeline_state, stream);
        }
      });
    }

    cat_dim_offset += input.size(dimension);
    input_idx++;
  }
}
} // namespace mps

TORCH_IMPL_FUNC(cat_out_mps)
(const ITensorListRef& inputs,
 int64_t dimension,
 int64_t valid,
 bool all_contiguous,
 bool all_same_dtype,
 bool all_same_sizes_and_stride,
 MemoryFormat memory_format,
 const Tensor& out) {
  using namespace mps;

  if (out.numel() == 0) {
    return;
  }

  auto materialized_inputs = inputs.materialize();
  // cat converts each input to out's dtype without going through copy_, so reject the casts copy_ would
  for (const Tensor& t : materialized_inputs) {
    check_shell_dtype_cast(t.scalar_type(), out.scalar_type());
  }
  if (hasNonPowerOfTwoElementSize(out.scalar_type())) {
    cat_as_bytes(materialized_inputs, dimension, out);
    return;
  }
  // The int32 cat kernel needs each tensor's linear offset to fit in int32.
  bool has_large_tensor = isTooLargeForMPSGraph(out, /*useMPSStridedAPI=*/true, /*checkLinearOffset=*/true) ||
      std::any_of(materialized_inputs.begin(), materialized_inputs.end(), [](auto& t) {
                            return !cat_should_skip_tensor(t) &&
                                isTooLargeForMPSGraph(t, /*useMPSStridedAPI=*/true, /*checkLinearOffset=*/true);
                          });

  if (all_contiguous && all_same_dtype && (memory_format == MemoryFormat::Contiguous)) {
    return mps::cat_out_mps_contiguous_impl(materialized_inputs, dimension, out);
  } else if (has_large_tensor) {
    return mps::cat_out_mps_impl<int64_t>(materialized_inputs, dimension, out);
  } else {
    return mps::cat_out_mps_impl<int32_t>(materialized_inputs, dimension, out);
  }
}

} // namespace at::native
