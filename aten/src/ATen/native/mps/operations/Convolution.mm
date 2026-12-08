//  Copyright © 2022 Apple Inc.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/CanUse32BitIndexMath.h>
#include <ATen/native/ConvUtils.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/Conv2dGeneral.h>
#include <ATen/native/mps/kernels/Convolution.h>
#include <ATen/native/mps/operations/ConvolutionHeuristics.h>
#include <ATen/ops/_mps_convolution_native.h>
#include <ATen/ops/_mps_convolution_transpose_native.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/baddbmm.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/mps_convolution_backward_native.h>
#include <ATen/ops/mps_convolution_transpose_backward_native.h>
#include <fmt/format.h>
#include <utility>

#include <algorithm>
#include <bit>
#include <limits>

namespace at::native {

#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = mps::MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Convolution_metallib.h>
#endif

// `memory_format` selects NDHWC vs NCDHW; `use_dhwio` selects DHWIO vs OIDHW
// (caller must insert the matching in-graph weight transpose).
static void fill_conv3d_desc(MPSGraphConvolution3DOpDescriptor* descriptor_,
                             NSUInteger strideInX,
                             NSUInteger strideInY,
                             NSUInteger strideInZ,
                             NSUInteger dilationRateInX,
                             NSUInteger dilationRateInY,
                             NSUInteger dilationRateInZ,
                             NSUInteger paddingHorizontal,
                             NSUInteger paddingVertical,
                             NSUInteger paddingDepth,
                             c10::MemoryFormat memory_format,
                             bool use_dhwio,
                             NSUInteger groups) {
  descriptor_.strideInX = strideInX;
  descriptor_.strideInY = strideInY;
  descriptor_.strideInZ = strideInZ;
  descriptor_.dilationRateInX = dilationRateInX;
  descriptor_.dilationRateInY = dilationRateInY;
  descriptor_.dilationRateInZ = dilationRateInZ;

  // TODO: Program the padding style
  descriptor_.paddingStyle = MPSGraphPaddingStyleExplicit;

  descriptor_.paddingLeft = paddingHorizontal;
  descriptor_.paddingRight = paddingHorizontal;
  descriptor_.paddingTop = paddingVertical;
  descriptor_.paddingBottom = paddingVertical;
  descriptor_.paddingFront = paddingDepth;
  descriptor_.paddingBack = paddingDepth;

  descriptor_.dataLayout = (memory_format == at::MemoryFormat::ChannelsLast3d) ? MPSGraphTensorNamedDataLayoutNDHWC
                                                                               : MPSGraphTensorNamedDataLayoutNCDHW;
  descriptor_.weightsLayout = use_dhwio ? MPSGraphTensorNamedDataLayoutDHWIO : MPSGraphTensorNamedDataLayoutOIDHW;

  descriptor_.groups = groups; // not yet tested in Xcode/C++
}

// Exact-stride match: a sliced view of CL3d has CL-like strides but isn't
// NHWC-packed; the raw-buffer NDHWC path would misread it (#180984).
static bool is_packed_channels_last_3d(const Tensor& t) {
  return t.dim() == 5 &&
      t.suggest_memory_format(/*channels_last_strides_exact_match=*/true) == at::MemoryFormat::ChannelsLast3d;
}

static bool is_packed_channels_last_2d(const Tensor& t) {
  return t.dim() == 4 &&
      t.suggest_memory_format(/*channels_last_strides_exact_match=*/true) == at::MemoryFormat::ChannelsLast;
}

// `a` supplies the rank, so it has to be an activation
static at::MemoryFormat conv_backward_memory_format(const Tensor& a, const Tensor& b) {
  if (!mps_conv_use_channels_last(a, b)) {
    return at::MemoryFormat::Contiguous;
  }
  return a.dim() == 5 ? at::MemoryFormat::ChannelsLast3d : at::MemoryFormat::ChannelsLast;
}

// DHWIO costs one in-graph weight transpose per call; only worth it when
// Cin/groups is large enough and the kernel is not factorized.
static bool conv3d_dhwio_is_beneficial(IntArrayRef weight_size) {
  constexpr int64_t kMinCinPerGroup = 4; // skip first-layer Cin=3, depthwise Cin/g=1.
  constexpr int64_t kMinKernelDim = 2; // skip 1x3x3, 3x1x1, 1x1x1.
  return weight_size.size() == 5 && weight_size[1] >= kMinCinPerGroup && weight_size[2] >= kMinKernelDim &&
      weight_size[3] >= kMinKernelDim && weight_size[4] >= kMinKernelDim;
}

// Force the tensor's stride pattern to match `desc_layout`; MPSGraph's 3D
// conv path takes a slow strided route otherwise. 4D NCHW tensors pass through.
static Tensor materialize_for_conv(const Tensor& t, c10::MemoryFormat desc_layout) {
  if (desc_layout == at::MemoryFormat::ChannelsLast3d) {
    return t.contiguous(at::MemoryFormat::ChannelsLast3d);
  }
  if (desc_layout == at::MemoryFormat::ChannelsLast) {
    return t.contiguous(at::MemoryFormat::ChannelsLast);
  }
  if (t.dim() == 5) {
    return t.contiguous();
  }
  return t;
}

// CL3d needs the NDArray path for explicit NDHWC ordering; NCDHW takes the
// tensor-direct Placeholder. Caller must materialize_for_conv first.
static at::native::mps::Placeholder make_conv_placeholder(MPSGraphTensor* graphTensor,
                                                          const at::Tensor& t,
                                                          c10::MemoryFormat desc_layout) {
  if (desc_layout == at::MemoryFormat::Contiguous) {
    return at::native::mps::Placeholder(graphTensor, t);
  }
  return at::native::mps::Placeholder(graphTensor,
                                      at::native::mps::getMPSNDArray(t, at::native::mps::getMPSShape(t, desc_layout)));
}

// [batches][rows][columns] planes transposed into [batches][columns][rows]: the copies between NCHW and channels-last,
// for which the generic strided copy runs well below memory bandwidth.
static void transpose_planes(const Tensor& source,
                             const Tensor& output,
                             int64_t batches,
                             int64_t rows,
                             int64_t columns) {
  using namespace mps;
  const int row_tile = rows <= 16 ? 16 : 32;
  const int column_tile = rows <= 16 ? 64 : 32;
  // vec2 loads need the buffer base 2-element aligned too
  const bool vectorized_read = columns % 2 == 0 && source.storage_offset() % 2 == 0;
  const bool vectorized_write = rows % 2 == 0;
  auto pipeline = lib.getPipelineStateForFunc(fmt::format("nchw_to_nhwc_{}_{}_{}_{}_{}",
                                                          scalarToMetalTypeString(source),
                                                          row_tile,
                                                          column_tile,
                                                          vectorized_read,
                                                          vectorized_write));
  const std::array<int32_t, 2> dimensions = {static_cast<int32_t>(rows), static_cast<int32_t>(columns)};
  const auto threadgroups = MTLSizeMake(
      c10::metal::ceil_div(columns, int64_t(column_tile)), c10::metal::ceil_div(rows, int64_t(row_tile)), batches);
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pipeline, "nchw_to_nhwc", {source}, stream);
      [encoder setComputePipelineState:pipeline];
      mtl_setArgs(encoder, source, output, dimensions);
      [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      getMPSProfiler().endProfileKernel(pipeline, stream);
    }
  });
}

// NDHWC copy of a 5D tensor. Packed channels-last passes through; channels <= 8
// barely fills a transpose tile, so the plain strided copy wins there.
static Tensor conv3d_to_ndhwc(const Tensor& tensor) {
  if (tensor.is_contiguous(MemoryFormat::ChannelsLast3d)) {
    return tensor;
  }
  const auto channels = tensor.size(1);
  const int64_t spatial_size = tensor.size(2) * tensor.size(3) * tensor.size(4);
  if (channels <= 8 || !std::in_range<int32_t>(spatial_size)) {
    return tensor.contiguous(MemoryFormat::ChannelsLast3d);
  }
  auto output = at::empty(tensor.sizes(), tensor.options(), MemoryFormat::ChannelsLast3d);
  transpose_planes(tensor.contiguous(), output, tensor.size(0), channels, spatial_size);
  return output;
}

// The NCHW copy of a channels-last tensor (to_nchw) or the reverse, into `output`.
static void conv2d_relayout(const Tensor& source, const Tensor& output, bool to_nchw) {
  const int64_t channels = source.size(1), pixels = source.size(2) * source.size(3);
  if (pixels > std::numeric_limits<int32_t>::max()) {
    output.copy_(source);
    return;
  }
  transpose_planes(source, output, source.size(0), to_nchw ? pixels : channels, to_nchw ? channels : pixels);
}

// DHWIO weight copy; ATen's strided permute copy runs well below memory
// bandwidth for this permutation, 2-4x slower than the flat kernel.
static Tensor conv3d_weights_to_dhwio(const Tensor& weight) {
  using namespace mps;
  const auto output_channels = weight.size(0);
  const auto input_channels_per_group = weight.size(1);
  const auto kernel_depth = weight.size(2);
  const auto kernel_height = weight.size(3);
  const auto kernel_width = weight.size(4);
  auto output = at::empty({kernel_depth, kernel_height, kernel_width, input_channels_per_group, output_channels},
                          weight.options());
  const ConvWeightPermuteParams params{
      .output_channels = static_cast<uint32_t>(output_channels),
      .input_channels_per_group = static_cast<uint32_t>(input_channels_per_group),
      .kernel_height = static_cast<uint32_t>(kernel_height),
      .kernel_width = static_cast<uint32_t>(kernel_width),
      .output_channel_stride = static_cast<uint32_t>(weight.stride(0)),
      .input_channel_stride = static_cast<uint32_t>(weight.stride(1)),
      .depth_stride = static_cast<uint32_t>(weight.stride(2)),
      .height_stride = static_cast<uint32_t>(weight.stride(3)),
      .width_stride = static_cast<uint32_t>(weight.stride(4)),
  };
  auto pipeline = lib.getPipelineStateForFunc(fmt::format("conv_weight_to_dhwio_{}", scalarToMetalTypeString(weight)));
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pipeline, "conv_weight_to_dhwio", {weight}, stream);
      [encoder setComputePipelineState:pipeline];
      mtl_setArgs(encoder, weight, output, params);
      [encoder dispatchThreads:MTLSizeMake(output_channels, input_channels_per_group, kernel_depth * kernel_height)
          threadsPerThreadgroup:MTLSizeMake(std::min<int64_t>(output_channels, 256), 1, 1)];
      getMPSProfiler().endProfileKernel(pipeline, stream);
    }
  });
  return output;
}

struct Conv3dMppSpecialization {
  std::string dtype;
  int kernel_depth, kernel_height, kernel_width;
  int stride_depth, stride_height, stride_width;
  int dilation_depth, dilation_height, dilation_width;
  int src_channels, src_width, src_height;
  bool has_bias, out_ncdhw, grouped;
};

static id<MTLComputePipelineState> conv3d_mpp_pipeline(const Conv3dMppSpecialization& specialization,
                                                       const mps::Conv3dMppTile& tile) {
  if (specialization.src_width != 16384 || specialization.src_height != 16384) {
    return nil;
  }
  auto build_name = [&](const std::string& src_channels) {
    return fmt::format("conv3d_mpp_{}_b{}_w{}_h{}_s{}_k{}{}{}_s{}{}{}_d{}{}{}_c{}_{}_{}_{}",
                       specialization.dtype,
                       tile.output_channels,
                       tile.output_width,
                       tile.output_height,
                       tile.simdgroups,
                       specialization.kernel_depth,
                       specialization.kernel_height,
                       specialization.kernel_width,
                       specialization.stride_depth,
                       specialization.stride_height,
                       specialization.stride_width,
                       specialization.dilation_depth,
                       specialization.dilation_height,
                       specialization.dilation_width,
                       src_channels,
                       specialization.has_bias ? "bias" : "nobias",
                       specialization.out_ncdhw ? "ncdhw" : "ndhwc",
                       specialization.grouped ? "grouped" : "ungrouped");
  };
  if (specialization.src_channels >= 0) {
    const auto name = build_name(std::to_string(specialization.src_channels));
    if (lib.hasFunction(name)) {
      return lib.getPipelineStateForFunc(name);
    }
  }
  const auto name = build_name("dyn");
  return lib.hasFunction(name) ? lib.getPipelineStateForFunc(name) : nil;
}

MTLComputePipelineState_t mps::Conv3dSimdTile::pipeline_state(mps::MetalShaderLibrary& library,
                                                              const std::string& dtype,
                                                              bool use_long_index) const {
  const char* prefix = use_long_index ? "conv3d_simd_long" : "conv3d_simd";
  const auto name =
      fmt::format("{}_{}_{}_{}_{}_{}", prefix, dtype, block_rows, block_columns, simdgroups_rows, simdgroups_columns);
  return library.getPipelineStateForFunc(name);
}

static void conv3d_metal_launch(id<MTLComputePipelineState> pipeline,
                                const char* kernel_name,
                                const Tensor& activation,
                                const Tensor& weights,
                                const std::optional<Tensor>& bias,
                                const Tensor& output,
                                Conv3DParams params,
                                MTLSize threadgroups,
                                MTLSize threads_per_threadgroup) {
  using namespace mps;
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pipeline, kernel_name, {activation, weights}, stream);
      [encoder setComputePipelineState:pipeline];
      mtl_setArgs(encoder, activation, weights, output, params, bias ? *bias : activation);
      [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threads_per_threadgroup];
      getMPSProfiler().endProfileKernel(pipeline, stream);
    }
  });
}

// conv3d forward on the Metal kernels: MPP on macOS 26.2+, simdgroup otherwise;
// planes past int32 take the long-indexed simdgroup variant on any macOS.
static void conv3d_metal_forward(const Tensor& input_t,
                                 const Tensor& weight_t,
                                 const std::optional<Tensor>& bias_opt,
                                 IntArrayRef padding,
                                 IntArrayRef stride,
                                 IntArrayRef dilation,
                                 int64_t groups,
                                 const Tensor& output_t) {
  using namespace mps;
  const auto dtype = input_t.scalar_type();
  const bool bias_defined = bias_opt && bias_opt->defined();
  const bool out_ncdhw = output_t.is_contiguous();
  TORCH_INTERNAL_ASSERT(out_ncdhw || is_packed_channels_last_3d(output_t));
  const int64_t input_channels = input_t.size(1);
  const int64_t input_depth = input_t.size(2);
  const int64_t input_height = input_t.size(3);
  const int64_t input_width = input_t.size(4);
  const int64_t output_channels = output_t.size(1);
  const int64_t output_depth = output_t.size(2);
  const int64_t output_height = output_t.size(3);
  const int64_t output_width = output_t.size(4);
  if (input_channels == 0) {
    // reduction over an empty channel set: bias (or zeros)
    if (bias_defined) {
      output_t.copy_(bias_opt->reshape({1, output_channels, 1, 1, 1}).expand_as(output_t));
    } else {
      output_t.zero_();
    }
    return;
  }
  // The MPP path addresses one (batch, depth) activation plane and one output
  // plane with int32 tensor extents; larger planes run the long-indexed
  // simdgroup kernel.
  const bool use_long_index = !std::in_range<int32_t>(input_channels * input_height * input_width) ||
      !std::in_range<int32_t>(output_channels * output_height * output_width);
  const int64_t input_channels_per_group = input_channels / groups;
  TORCH_CHECK(std::in_range<int32_t>(weight_t.size(2) * weight_t.size(3) * weight_t.size(4) * input_channels_per_group),
              "conv3d: kernel volume times channels per group exceeds int32");
  const bool use_mpp = !use_long_index && has_mpp();

  const auto activation = conv3d_to_ndhwc(input_t); // NDHWC
  const auto weights = conv3d_weights_to_dhwio(weight_t); // DHWIO
  std::optional<Tensor> bias;
  if (bias_defined) {
    bias = bias_opt->scalar_type() == dtype ? bias_opt->contiguous() : bias_opt->to(dtype).contiguous();
  }

  const int64_t output_channels_per_group = output_channels / groups;
  Conv3DParams params;
  params.conv2d.N = static_cast<int32_t>(input_t.size(0));
  params.conv2d.C_in = static_cast<int32_t>(input_channels);
  params.conv2d.C_out = static_cast<int32_t>(output_channels);
  params.conv2d.H = static_cast<int32_t>(input_height);
  params.conv2d.W = static_cast<int32_t>(input_width);
  params.conv2d.outH = static_cast<int32_t>(output_height);
  params.conv2d.outW = static_cast<int32_t>(output_width);
  params.conv2d.kH = static_cast<int32_t>(weight_t.size(3));
  params.conv2d.kW = static_cast<int32_t>(weight_t.size(4));
  params.conv2d.sH = static_cast<int32_t>(stride[1]);
  params.conv2d.sW = static_cast<int32_t>(stride[2]);
  params.conv2d.padH = static_cast<int32_t>(padding[1]);
  params.conv2d.padW = static_cast<int32_t>(padding[2]);
  params.conv2d.dH = static_cast<int32_t>(dilation[1]);
  params.conv2d.dW = static_cast<int32_t>(dilation[2]);
  params.conv2d.C_in_per_group = static_cast<int32_t>(input_channels_per_group);
  params.conv2d.C_out_per_group = static_cast<int32_t>(output_channels_per_group);
  params.conv2d.has_bias = bias_defined;
  params.D = static_cast<int32_t>(input_depth);
  params.outD = static_cast<int32_t>(output_depth);
  params.kD = static_cast<int32_t>(weight_t.size(2));
  params.sD = static_cast<int32_t>(stride[0]);
  params.padD = static_cast<int32_t>(padding[0]);
  params.dD = static_cast<int32_t>(dilation[0]);
  params.out_ncdhw = out_ncdhw;

  const auto dtype_name = scalarToMetalTypeString(input_t);
  Conv3dMppSpecialization specialization;
  specialization.dtype = dtype_name;
  specialization.kernel_depth = params.kD;
  specialization.kernel_height = params.conv2d.kH;
  specialization.kernel_width = params.conv2d.kW;
  specialization.stride_depth = params.sD;
  specialization.stride_height = params.conv2d.sH;
  specialization.stride_width = params.conv2d.sW;
  specialization.dilation_depth = params.dD;
  specialization.dilation_height = params.conv2d.dH;
  specialization.dilation_width = params.conv2d.dW;
  specialization.src_channels = input_channels_per_group <= 64 ? static_cast<int>(input_channels_per_group) : -1;
  specialization.src_width = static_cast<int>(std::max<int64_t>(input_width, 16384));
  specialization.src_height = static_cast<int>(std::max<int64_t>(input_height, 16384));
  specialization.has_bias = bias_defined;
  specialization.out_ncdhw = out_ncdhw;
  specialization.grouped = groups > 1;

  const auto& conv2d = params.conv2d;
  if (use_mpp) {
    const auto tile = select_conv3d_mpp_tile(params, groups);
    if (auto pipeline = conv3d_mpp_pipeline(specialization, tile)) {
      const auto output_channel_tiles =
          c10::metal::ceil_div(int64_t(conv2d.C_out_per_group), int64_t(tile.output_channels));
      const auto width_tiles = c10::metal::ceil_div(int64_t(conv2d.outW), int64_t(tile.output_width));
      const auto height_tiles = c10::metal::ceil_div(int64_t(conv2d.outH), int64_t(tile.output_height));
      const auto threadgroups = MTLSizeMake(static_cast<NSUInteger>(output_channel_tiles * groups),
                                            static_cast<NSUInteger>(width_tiles),
                                            static_cast<NSUInteger>(height_tiles) * conv2d.N * params.outD);
      const auto threads_per_threadgroup = MTLSizeMake(tile.simdgroups * 32, 1, 1);
      conv3d_metal_launch(
          pipeline, "conv3d_mpp", activation, weights, bias, output_t, params, threadgroups, threads_per_threadgroup);
      return;
    }
  }

  const auto tile = select_conv3d_simd_tile(output_height, output_width, use_long_index);
  const auto pipeline = tile.pipeline_state(lib, dtype_name, use_long_index);
  const auto output_channel_tiles = c10::metal::ceil_div(int64_t(conv2d.C_out_per_group), int64_t(tile.block_columns));
  const auto output_position_tiles =
      c10::metal::ceil_div(int64_t(conv2d.outH) * conv2d.outW, static_cast<int64_t>(tile.block_rows));
  const auto threadgroups = MTLSizeMake(static_cast<NSUInteger>(output_channel_tiles * groups),
                                        static_cast<NSUInteger>(output_position_tiles),
                                        static_cast<NSUInteger>(conv2d.N) * params.outD);
  const auto threads_per_threadgroup =
      MTLSizeMake(static_cast<NSUInteger>(tile.simdgroups_rows) * tile.simdgroups_columns * 32, 1, 1);
  conv3d_metal_launch(
      pipeline, "conv3d_simd", activation, weights, bias, output_t, params, threadgroups, threads_per_threadgroup);
}

// A 1x1x1 stride-1 no-pad conv is a per-voxel GEMM over channels; both the
// direct kernel and im2col (which trivially matches the patch-embed gate here)
// lose to a plain matmul, so peel it off first.
static bool conv3d_is_pointwise(const Tensor& weight, IntArrayRef stride, IntArrayRef padding, int64_t groups) {
  return groups == 1 && weight.size(2) == 1 && weight.size(3) == 1 && weight.size(4) == 1 && stride[0] == 1 &&
      stride[1] == 1 && stride[2] == 1 && padding[0] == 0 && padding[1] == 0 && padding[2] == 0;
}

static void conv3d_pointwise_matmul(const Tensor& input,
                                    const Tensor& weight,
                                    const std::optional<Tensor>& bias_opt,
                                    const Tensor& output) {
  const int64_t batch_size = input.size(0);
  const int64_t input_channels = input.size(1);
  const int64_t output_channels = weight.size(0);
  const int64_t input_depth = input.size(2);
  const int64_t input_height = input.size(3);
  const int64_t input_width = input.size(4);
  const int64_t spatial_size = input_depth * input_height * input_width;
  // addmm fuses bias into each batch's output-channels x spatial-size matrix
  // in the GEMM epilogue (one kernel, no separate bias pass), so it beats a
  // batched baddbmm here. Written straight into the output buffer when possible.
  const auto input_matrix = input.contiguous().reshape({batch_size, input_channels, spatial_size});
  const auto weight_matrix = weight.reshape({output_channels, input_channels});
  const bool has_bias = bias_opt && bias_opt->defined();
  std::optional<Tensor> converted_bias;
  if (has_bias) {
    const auto& bias = *bias_opt;
    converted_bias = bias.scalar_type() == output.scalar_type() ? bias : bias.to(output.scalar_type());
  }
  if (output.is_contiguous()) {
    auto output_matrix = output.view({batch_size, output_channels, spatial_size});
    const auto bias_matrix = has_bias ? converted_bias->reshape({output_channels, 1}) : Tensor();
    for (const auto batch : c10::irange(batch_size)) {
      auto batch_output = output_matrix.select(0, batch);
      has_bias ? at::addmm_out(batch_output, bias_matrix, weight_matrix, input_matrix.select(0, batch))
               : at::mm_out(batch_output, weight_matrix, input_matrix.select(0, batch));
    }
  } else {
    // Channels-last output: matmul into a fresh buffer, then permute-copy.
    auto result = weight_matrix.unsqueeze(0).expand({batch_size, output_channels, input_channels}).bmm(input_matrix);
    if (has_bias) {
      result = result.add(converted_bias->reshape({1, output_channels, 1}));
    }
    output.copy_(result.reshape({batch_size, output_channels, input_depth, input_height, input_width}));
  }
}

// conv as unfold(im2col) + matmul; weight OIDHW flattens to output channels x reduction size.
static void conv3d_im2col_matmul(const Tensor& input,
                                 const Tensor& weight,
                                 const std::optional<Tensor>& bias_opt,
                                 IntArrayRef stride,
                                 IntArrayRef padding,
                                 const Tensor& output) {
  const int64_t batch_size = input.size(0);
  const int64_t input_channels = input.size(1);
  const int64_t output_channels = weight.size(0);
  const int64_t kernel_depth = weight.size(2);
  const int64_t kernel_height = weight.size(3);
  const int64_t kernel_width = weight.size(4);
  const auto padded_input =
      at::constant_pad_nd(input.contiguous(), {padding[2], padding[2], padding[1], padding[1], padding[0], padding[0]});
  const auto patches = padded_input.unfold(2, kernel_depth, stride[0])
                           .unfold(3, kernel_height, stride[1])
                           .unfold(4, kernel_width, stride[2]);
  const int64_t output_depth = patches.size(2);
  const int64_t output_height = patches.size(3);
  const int64_t output_width = patches.size(4);
  const int64_t output_positions = batch_size * output_depth * output_height * output_width;
  const int64_t reduction_size = input_channels * kernel_depth * kernel_height * kernel_width;
  const auto columns = patches.permute({0, 2, 3, 4, 1, 5, 6, 7}).reshape({output_positions, reduction_size});
  auto result = columns.matmul(weight.contiguous().reshape({output_channels, reduction_size}).t());
  if (bias_opt && bias_opt->defined()) {
    result =
        result.add(bias_opt->scalar_type() == result.scalar_type() ? *bias_opt : bias_opt->to(result.scalar_type()));
  }
  output.copy_(result.reshape({batch_size, output_depth, output_height, output_width, output_channels})
                   .permute({0, 4, 1, 2, 3}));
}

enum class Conv1dKernel {
  // kConv1dDepthwiseOutputsPerThread consecutive outputs per thread.
  Depthwise,
  // One matmul2d per tap over the NCL input.
  MppNcl,
  // One matmul2d per tap over a zero-padded NLC input.
  MppNlc,
  // One matmul2d over all taps of a zero-padded NLC input.
  MppNlcMerged,
  Im2colMatmul,
  // conv3d_metal_forward with unit depth and height.
  Conv3d,
};

static Conv1dKernel conv1d_pick_kernel(const Tensor& input,
                                       const Tensor& weight,
                                       const Tensor& output,
                                       int64_t padding,
                                       int64_t conv_stride,
                                       int64_t dilation,
                                       int64_t groups) {
  using namespace mps;
  // matmul2d on M1/M2 and on macOS 26.2 misreads operands whose row stride exceeds this many elements.
  constexpr int64_t kMppMaxStride = std::numeric_limits<uint16_t>::max();
  const auto channels = input.size(1);
  const auto length = input.size(3);
  const auto channels_per_group = weight.size(1);
  const auto kernel_size = weight.size(3);
  const auto out_channels = output.size(1);
  const auto out_length = output.size(3);
  // Conv2DParams sizes are int32, as are matmul2d offsets within a batch.
  if (!std::in_range<int32_t>((length + 2 * padding) * channels) ||
      !std::in_range<int32_t>(out_channels * out_length)) {
    return Conv1dKernel::Conv3d;
  }
  // Depthwise, or a single-channel conv whose output can't fill a 64x64 matmul2d tile.
  if (channels_per_group == 1 && (groups > 1 || std::min(out_channels, out_length) < 64)) {
    return Conv1dKernel::Depthwise;
  }
  // conv1d_mpp reduces over all of C_in * k inside each tile, so a short output with a large reduction leaves
  // most of the GPU idle, im2col + addmm splits the reduction. Measured cutoffs: the im2col copy pays off from a
  // 2048-element reduction and the tile shortage fades as L_out and N grow (N also adds addmm launches, hence N^2).
  const auto reduction = channels_per_group * kernel_size;
  if (groups == 1 && channels_per_group > 0 &&
      (out_length == 1 || (reduction >= 2048 && input.size(0) * input.size(0) * out_length * 32 <= reduction))) {
    return Conv1dKernel::Im2colMatmul;
  }
  // conv3d_metal_forward handles empty input channels.
  if (channels_per_group == 0 || !has_mpp()) {
    return Conv1dKernel::Conv3d;
  }
  // NLC is required for conv_stride > 1 and avoids a transpose for channels-last input.
  // Dilation > 1 or groups > 1 leave gaps between taps. merging into one matmul would need im2col.
  // With both 1, windows are contiguous and one matmul covers all taps, C_out >= 8 * C_in is the measured point
  // where that saves more than the NCL to NLC transpose costs.
  const bool nlc = conv_stride > 1 || input.is_contiguous(MemoryFormat::ChannelsLast) ||
      (dilation == 1 && groups == 1 && out_channels >= 8 * channels);
  const bool merged = nlc && dilation == 1 && groups == 1;
  // Largest operand row stride: input (NCL row or NLC position step) versus weight row.
  const auto operand_stride =
      std::max(nlc ? conv_stride * channels : length + padding, (merged ? kernel_size : 1) * channels_per_group);
  if (!is_apple_family_or_newer(AppleGPUFamily::APPLE_9_PLUS) && operand_stride > kMppMaxStride) {
    return Conv1dKernel::Conv3d;
  }
  TORCH_CHECK(operand_stride <= kMppMaxStride || is_macos_at_least(MacOSVersion::MACOS_26_3),
              "conv1d on MPS would return incorrect results for this input on macOS 26.2 because of a bug in Apple's "
              "Metal framework (matmul2d with a row stride of ",
              operand_stride,
              " > 65535 elements). Update to macOS 26.3 or newer to run this convolution on MPS.");
  return merged ? Conv1dKernel::MppNlcMerged : nlc ? Conv1dKernel::MppNlc : Conv1dKernel::MppNcl;
}

static void conv1d_metal_forward(const Tensor& input_t,
                                 const Tensor& weight_t,
                                 const std::optional<Tensor>& bias_opt,
                                 int64_t padding,
                                 int64_t stride,
                                 int64_t dilation,
                                 int64_t groups,
                                 const Tensor& output_t) {
  using namespace mps;
  const int64_t length = input_t.size(3);
  const int64_t kernel_size = weight_t.size(3);
  const auto padded_nlc_input = [&] {
    return padding > 0 ? at::constant_pad_nd(input_t.squeeze(2).transpose(1, 2), {0, 0, padding, padding})
                       : conv3d_to_ndhwc(input_t.unsqueeze(2));
  };
  const auto tap_major_weight = [&] {
    const auto tap_major = weight_t.permute({3, 0, 1, 2});
    return tap_major.is_contiguous() ? tap_major : conv3d_weights_to_dhwio(weight_t.transpose(0, 1).unsqueeze(2));
  };
  const auto dtype = scalarToMetalTypeString(input_t);
  const auto out_layout = output_t.is_contiguous() ? "ncl" : "nlc";
  Tensor input, weight;
  std::optional<Tensor> head;
  auto input_length = length;
  std::string kernel_name;
  const auto kernel = conv1d_pick_kernel(input_t, weight_t, output_t, padding, stride, dilation, groups);
  const auto out_channels_per_group = output_t.size(1) / groups;
  // The smallest tile that covers C_out per group, a 64-wide tile wastes most of the matmul on C_out <= 32.
  const auto small_tile = out_channels_per_group <= 16 ? 16 : 32;
  const auto out_tile = kernel == Conv1dKernel::MppNcl && out_channels_per_group <= 32 ? small_tile : 64;
  // Measured crossovers: a 16- or 32-channel tile is too little work to split 4 ways and from a 1536-element
  // reduction (24 K steps of 64) 2 simdgroups already keep a tile busy while 4 only add synchronization.
  const int simdgroups = out_tile < 64 || weight_t.size(1) * kernel_size >= 1536 ? 2 : 4;
  switch (kernel) {
    case Conv1dKernel::Depthwise:
      input = input_t.contiguous();
      weight = weight_t.contiguous();
      kernel_name = fmt::format("conv1d_depthwise_{}_{}", out_layout, dtype);
      break;
    case Conv1dKernel::MppNcl:
      input = input_t.contiguous();
      weight = tap_major_weight();
      if (padding > 0) {
        // Covers every 64-position tile that starts inside the left padding plus the taps reaching past it.
        const auto head_length =
            std::min(length + padding, c10::metal::ceil_div(padding, int64_t(64)) * 64 + (kernel_size - 1) * dilation);
        head = at::constant_pad_nd(input.narrow(3, 0, head_length - padding), {padding, 0});
      }
      kernel_name = fmt::format("conv1d_mpp_ncl_{}_b{}_s{}_{}", out_layout, out_tile, simdgroups, dtype);
      break;
    case Conv1dKernel::MppNlc:
      input = padded_nlc_input();
      input_length = length + 2 * padding;
      weight = tap_major_weight();
      kernel_name = fmt::format("conv1d_mpp_nlc_{}_b64_s{}_{}", out_layout, simdgroups, dtype);
      break;
    case Conv1dKernel::MppNlcMerged:
      input = padded_nlc_input();
      input_length = length + 2 * padding;
      weight = weight_t.squeeze(2).transpose(1, 2).contiguous();
      kernel_name = fmt::format("conv1d_mpp_nlc_{}_b64_s{}_{}", out_layout, simdgroups, dtype);
      break;
    case Conv1dKernel::Im2colMatmul: {
      const auto x = padding > 0 ? at::constant_pad_nd(input_t.select(2, 0), {padding, padding}) : input_t.select(2, 0);
      const auto batch = x.size(0);
      const auto out_length = output_t.size(3);
      const auto st = x.strides();
      const auto windows =
          x.as_strided({batch, out_length, x.size(1), kernel_size}, {st[0], stride * st[2], st[1], dilation * st[2]});
      const auto weights = weight_t.reshape({weight_t.size(0), -1});
      const bool has_bias = bias_opt && bias_opt->defined();
      const auto bias = has_bias ? bias_opt->to(input_t.scalar_type()) : Tensor();
      if (out_length == 1 || !output_t.is_contiguous()) {
        auto rows = output_t.select(2, 0).transpose(1, 2).view({-1, weights.size(0)});
        const auto columns = windows.reshape({rows.size(0), -1});
        has_bias ? at::addmm_out(rows, bias, columns, weights.t()) : at::mm_out(rows, columns, weights.t());
        return;
      }
      const auto columns = stride > 1 ? windows.flatten(2).mT() : windows.permute({0, 2, 3, 1}).flatten(1, 2);
      for (const auto n : c10::irange(batch)) {
        auto out = output_t.select(2, 0).select(0, n);
        has_bias ? at::addmm_out(out, bias.view({-1, 1}), weights, columns[n]) : at::mm_out(out, weights, columns[n]);
      }
      return;
    }
    case Conv1dKernel::Conv3d:
      conv3d_metal_forward(input_t.unsqueeze(2),
                           weight_t.unsqueeze(2),
                           bias_opt,
                           {0, 0, padding},
                           {1, 1, stride},
                           {1, 1, dilation},
                           groups,
                           output_t.unsqueeze(2));
      return;
  }
  const bool has_bias = bias_opt && bias_opt->defined();
  const auto bias = has_bias ? bias_opt->to(input_t.scalar_type()).contiguous() : input;
  const Conv2DParams params{
      .C_in = static_cast<int32_t>(input_t.size(1)),
      .C_out = static_cast<int32_t>(output_t.size(1)),
      .W = static_cast<int32_t>(input_length),
      .outW = static_cast<int32_t>(output_t.size(3)),
      .kW = static_cast<int32_t>(kernel_size),
      .sW = static_cast<int32_t>(stride),
      .padW = static_cast<int32_t>(padding),
      .dW = static_cast<int32_t>(dilation),
      .C_in_per_group = static_cast<int32_t>(weight_t.size(1)),
      .C_out_per_group = static_cast<int32_t>(output_t.size(1) / groups),
      .has_bias = has_bias,
  };
  auto pipeline = lib.getPipelineStateForFunc(kernel_name);
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pipeline, "conv1d", {input, weight}, stream);
      [encoder setComputePipelineState:pipeline];
      mtl_setArgs(encoder, input, weight, output_t, params, bias, head);
      if (kernel == Conv1dKernel::Depthwise) {
        const auto threads = c10::metal::ceil_div(params.outW, kConv1dDepthwiseOutputsPerThread);
        // 256-wide threadgroups, like the other flat kernels in this file.
        [encoder dispatchThreads:MTLSizeMake(threads, params.C_out, input_t.size(0))
            threadsPerThreadgroup:MTLSizeMake(std::min(threads, 256), 1, 1)];
      } else {
        [encoder dispatchThreadgroups:MTLSizeMake(c10::metal::ceil_div(params.C_out_per_group, out_tile) * groups,
                                                  c10::metal::ceil_div(params.outW, 64),
                                                  input_t.size(0))
                threadsPerThreadgroup:MTLSizeMake(simdgroups * 32, 1, 1)];
      }
      getMPSProfiler().endProfileKernel(pipeline, stream);
    }
  });
}

// A 32-bit kernel parameter: extents past it are not implemented.
static int32_t conv2d_i32(int64_t value) {
  TORCH_CHECK_NOT_IMPLEMENTED(static_cast<int32_t>(value) == value, "conv2d extent ", value, " past 2^31");
  return static_cast<int32_t>(value);
}

static Conv2DParams conv2d_params(const Tensor& input,
                                  const Tensor& weight,
                                  const Tensor& output,
                                  IntArrayRef padding,
                                  IntArrayRef stride,
                                  IntArrayRef dilation,
                                  int64_t groups,
                                  bool has_bias) {
  return Conv2DParams{
      .N = conv2d_i32(input.size(0)),
      .C_in = conv2d_i32(input.size(1)),
      .C_out = conv2d_i32(output.size(1)),
      .H = conv2d_i32(input.size(2)),
      .W = conv2d_i32(input.size(3)),
      .outH = conv2d_i32(output.size(2)),
      .outW = conv2d_i32(output.size(3)),
      .kH = conv2d_i32(weight.size(2)),
      .kW = conv2d_i32(weight.size(3)),
      .sH = conv2d_i32(stride[0]),
      .sW = conv2d_i32(stride[1]),
      .padH = conv2d_i32(padding[0]),
      .padW = conv2d_i32(padding[1]),
      .dH = conv2d_i32(dilation[0]),
      .dW = conv2d_i32(dilation[1]),
      .C_in_per_group = conv2d_i32(weight.size(1)),
      .C_out_per_group = conv2d_i32(output.size(1) / groups),
      .has_bias = has_bias,
  };
}

using namespace std::string_view_literals;

// A kernel launch: `size` threadgroups of `threads` each, or `size` threads when `flat`.
struct Conv2dGrid {
  MTLSize size;
  MTLSize threads;
  bool flat = false;
  int64_t shared_bytes = -1; // threadgroup memory at index 0
};

// One profiled dispatch of the bundled kernel `name`, within the stream's queue.
template <typename... Args>
static void conv2d_dispatch(MPSStream* stream,
                            const std::string& name,
                            const TensorList& profiled,
                            const Conv2dGrid& grid,
                            const Args&... args) {
  using namespace mps;
  auto pipeline = lib.getPipelineStateForFunc(name);
  getMPSProfiler().beginProfileKernel(pipeline, name, profiled, stream);
  auto encoder = stream->commandEncoder();
  [encoder setComputePipelineState:pipeline];
  mtl_setArgs(encoder, args...);
  if (grid.shared_bytes >= 0) {
    [encoder setThreadgroupMemoryLength:grid.shared_bytes atIndex:0];
  }
  if (grid.flat) {
    TORCH_CHECK_NOT_IMPLEMENTED(grid.size.width <= std::numeric_limits<uint32_t>::max(), name, " past 2^32 threads");
    [encoder dispatchThreads:grid.size threadsPerThreadgroup:grid.threads];
  } else {
    // A pipeline allows fewer threads per threadgroup on the M1 and M2; a larger dispatch does nothing.
    TORCH_INTERNAL_ASSERT(
        [pipeline maxTotalThreadsPerThreadgroup] >= grid.threads.width * grid.threads.height * grid.threads.depth,
        name);
    [encoder dispatchThreadgroups:grid.size threadsPerThreadgroup:grid.threads];
  }
  getMPSProfiler().endProfileKernel(pipeline, stream);
}

template <typename F>
static void conv2d_on_stream(F&& encode) {
  using namespace mps;
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      encode(stream);
    }
  });
}

template <typename... Args>
static void conv2d_launch(const std::string& name,
                          const TensorList& profiled,
                          const Conv2dGrid& grid,
                          const Args&... args) {
  conv2d_on_stream([&](MPSStream* stream) { conv2d_dispatch(stream, name, profiled, grid, args...); });
}

// gemm with the shifts and reciprocals its kernels divide with.
static Conv2dGemmParams conv2d_gemm_divisors(Conv2dGemmParams gemm) {
  TORCH_INTERNAL_ASSERT(std::has_single_bit(static_cast<uint32_t>(gemm.k_groups)) &&
                        std::has_single_bit(static_cast<uint32_t>(gemm.simd_n)));
  gemm.groups = gemm.conv.C_out / gemm.conv.C_out_per_group;
  gemm.k_groups_shift = std::countr_zero(static_cast<uint32_t>(gemm.k_groups));
  gemm.simd_n_shift = std::countr_zero(static_cast<uint32_t>(gemm.simd_n));
  gemm.inv_blocks = 1.0f / static_cast<float>(gemm.blocks);
  gemm.inv_positions = 1.0f / (static_cast<float>(gemm.conv.outH) * static_cast<float>(gemm.conv.outW));
  gemm.inv_out_w = 1.0f / static_cast<float>(gemm.conv.outW);
  return gemm;
}

// OHWI weights are read in place; other strided weights are copied.
static bool conv2d_weight_channels_last(const Tensor& weight) {
  return !weight.is_contiguous() && weight.is_contiguous(MemoryFormat::ChannelsLast);
}

// conv2d_gemm_folded: K = C_in kH kW packs like the weights of a 1x1 conv over K channels.
static void conv2d_folded_forward(const mps::Conv2dCall& call, const mps::Conv2dFoldedPlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const bool weight_channels_last = conv2d_weight_channels_last(weight_t);
  const auto weight = weight_channels_last ? weight_t : weight_t.contiguous();
  Conv2DParams conv = params;
  conv.outW = conv2d_i32(c10::metal::round_up(int64_t(params.outW), int64_t(plan.vector)));
  const int32_t reduction = params.C_in * params.kH * params.kW;
  const int32_t chunks = ceil_div(reduction, kConv2dGemmChunk);
  const Conv2dGemmFoldedParams folded{
      .gemm = conv2d_gemm_divisors({.conv = conv,
                                    .chunks = chunks,
                                    .blocks = ceil_div(conv.C_out, kConv2dGemmTile),
                                    .runs = chunks,
                                    .simd_m = conv2d_i32(plan.simd_m),
                                    .simd_n = conv2d_i32(plan.simd_n),
                                    .k_groups = 1,
                                    .col0 = 0,
                                    .out_w = params.outW,
                                    .weight_channels_last = weight_channels_last}),
      .input_strides = {conv2d_i32(input.stride(0)),
                        conv2d_i32(input.stride(1)),
                        conv2d_i32(input.stride(2)),
                        conv2d_i32(input.stride(3))},
      .inv_channels = 1.0f / static_cast<float>(params.C_in),
      .inv_taps = 1.0f / static_cast<float>(params.kH * params.kW),
      .inv_taps_w = 1.0f / static_cast<float>(params.kW),
  };
  Conv2dGemmParams packing = folded.gemm;
  packing.conv.kH = packing.conv.kW = 1;
  packing.conv.C_in_per_group = reduction;
  packing.weight_channels_last = false;
  const auto dtype = scalarToMetalTypeString(input);
  const auto fragments = plan.fragments16 ? "16x16"sv : "8x8"sv;
  const int64_t pack_threadgroups = int64_t(folded.gemm.blocks) * chunks;
  auto packed = plan.direct
      ? weight
      : at::empty({pack_threadgroups * c10::metal::simdgroup_size * kConv2dGemmChunk}, weight.options());
  const auto pack_name =
      fmt::format("conv2d_gemm_pack_{}{}_{}", plan.channels_last ? "rows_nhwc_"sv : ""sv, dtype, fragments);
  const auto name = fmt::format("conv2d_gemm_folded_{}_{}_{}_v{}{}",
                                plan.channels_last ? "nhwc"sv : "nchw"sv,
                                dtype,
                                fragments,
                                plan.vector,
                                plan.direct ? "_direct"sv : ""sv);
  const int64_t positions = int64_t(conv.N) * conv.outH * conv.outW;
  const Conv2dGrid grid{MTLSizeMake(ceil_div(int64_t(folded.gemm.blocks), int64_t(plan.simd_m)),
                                    ceil_div(positions, int64_t(plan.simd_n) * kConv2dGemmTile),
                                    1),
                        MTLSizeMake(int64_t(plan.simd_m) * plan.simd_n * c10::metal::simdgroup_size, 1, 1)};
  conv2d_on_stream([&](MPSStream* stream) {
    if (!plan.direct) {
      const Conv2dGrid pack{MTLSizeMake(pack_threadgroups, 1, 1), MTLSizeMake(kConv2dGemmPackThreads, 1, 1)};
      conv2d_dispatch(stream, pack_name, {weight}, pack, weight, packed, packing);
    }
    conv2d_dispatch(stream, name, {input, weight}, grid, input, packed, output, folded, call.bias());
  });
}

// conv2d_gemm_pointwise: one dispatch over the position tiles (x), the output channel blocks (y) and the images (z).
static void conv2d_pointwise_forward(const mps::Conv2dCall& call, const mps::Conv2dPointwisePlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight, bias_opt, output, groups] = call;
  const int32_t chunks = params.C_in / kConv2dGemmChunk;
  const auto gemm = conv2d_gemm_divisors({.conv = params,
                                          .chunks = chunks,
                                          .blocks = params.C_out / kConv2dGemmTile,
                                          .runs = chunks,
                                          .simd_m = conv2d_i32(plan.simd_m),
                                          .simd_n = conv2d_i32(plan.simd_n),
                                          .k_groups = 1,
                                          .col0 = 0,
                                          .out_w = params.outW,
                                          .weight_channels_last = false});
  const auto name = fmt::format("conv2d_gemm_pointwise_{}_t{}", scalarToMetalTypeString(input), plan.tiles);
  const int64_t plane = int64_t(params.H) * params.W;
  const Conv2dGrid grid{MTLSizeMake(ceil_div(plane, int64_t(plan.simd_n) * plan.tiles * kConv2dGemmTile),
                                    ceil_div(int64_t(gemm.blocks), int64_t(plan.simd_m)),
                                    params.N),
                        MTLSizeMake(int64_t(plan.simd_m) * plan.simd_n * c10::metal::simdgroup_size, 1, 1)};
  conv2d_launch(name, {input, weight}, grid, input, weight, output, gemm, call.bias());
}

// conv2d_gemm: "same" padding from a column origin shifted into the input, over output rows rounded up to sub-runs.
static void conv2d_gemm_forward(const mps::Conv2dCall& call, const mps::Conv2dGemmPlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  using c10::metal::round_up;
  const auto& [params, input_t, weight_t, bias_opt, output, groups] = call;
  const bool weight_channels_last = conv2d_weight_channels_last(weight_t);
  const auto weight = weight_channels_last ? weight_t : weight_t.contiguous();
  // The padding keeps an input's channels-last strides, which a 1x1 input of an NCHW plan may have.
  const bool padded = plan.padded_width > 0;
  const auto input = padded
      ? at::constant_pad_nd(input_t, {0, plan.padded_width - params.W})
            .contiguous(plan.channels_last ? MemoryFormat::ChannelsLast : MemoryFormat::Contiguous)
      : input_t;
  Conv2DParams conv = params;
  conv.W = padded ? conv2d_i32(plan.padded_width) : params.W;
  conv.padW = conv2d_i32(plan.pad_w);
  conv.outW = conv2d_i32(round_up(int64_t(params.outW), int64_t(plan.vector)));
  // A run per tap: a chunk into a block, or a pair of chunks into half a block for the narrow blocks.
  const int32_t chunks = ceil_div(conv.C_in_per_group, plan.narrow ? 2 * kConv2dGemmChunk : kConv2dGemmChunk);
  const auto gemm = conv2d_gemm_divisors({
      .conv = conv,
      .chunks = chunks,
      .blocks = ceil_div(conv.C_out_per_group, plan.narrow ? kConv2dGemmNarrowOutputs : kConv2dGemmTile),
      .runs = conv.kH * conv.kW * chunks,
      .simd_m = conv2d_i32(plan.simd_m),
      .simd_n = conv2d_i32(plan.simd_n),
      .k_groups = conv2d_i32(plan.k_groups),
      .col0 = conv2d_i32(plan.shift_w),
      .out_w = params.outW,
      .weight_channels_last = weight_channels_last,
  });
  const auto dtype = scalarToMetalTypeString(input);
  const auto fragments = plan.fragments16 ? "16x16"sv : "8x8"sv;
  // The channels-last kernel reads its padding from zeros after the packed runs, zeroed a pack threadgroup at a time.
  constexpr int64_t zero_step = 2 * kConv2dGemmPackThreads;
  const int64_t window_pixels = (kConv2dGemmNhwcPositions - 1) * plan.stride_w + plan.taps_w;
  const int64_t zeros = plan.channels_last
      ? round_up(window_pixels * conv.C_in + round_up(int64_t(conv.C_in_per_group), 2 * int64_t(kConv2dGemmChunk)),
                 zero_step)
      : 0;
  const int64_t packed_elements = groups * gemm.runs * gemm.blocks * c10::metal::simdgroup_size * kConv2dGemmChunk;
  auto packed = at::empty({packed_elements + zeros}, weight.options());
  const auto tile = plan.narrow ? fmt::format("narrow{}_{}", plan.fragments16 ? ""sv : "8"sv, dtype)
                                : fmt::format("{}_{}", dtype, fragments);
  const auto pack_name = fmt::format("conv2d_gemm_pack_{}{}", plan.channels_last ? "nhwc_"sv : ""sv, tile);
  const auto single = groups == 1 && plan.taps_w <= kConv2dGemmSingleMaxTaps ? "_single"sv : ""sv;
  const auto name = plan.channels_last
      ? fmt::format("conv2d_gemm_nhwc{}_{}_s{}_k{}_p{}", single, tile, plan.stride_w, plan.taps_w, plan.pad_w)
      : fmt::format("conv2d_gemm_{}_s{}_k{}_p{}_v{}", tile, plan.stride_w, plan.taps_w, plan.pad_w, plan.vector);
  const int64_t positions = int64_t(conv.N) * conv.outH * conv.outW;
  const int64_t simdgroups = int64_t(plan.simd_m) * plan.simd_n * plan.k_groups;
  // The channels-last pack takes the square tile's chunks in pairs.
  const int64_t pack_chunks = plan.channels_last && !plan.narrow ? 2 : 1;
  const int64_t pack_threadgroups = groups * gemm.blocks * ceil_div(int64_t(gemm.chunks), pack_chunks) *
          ceil_div(int64_t(params.kH) * params.kW, int64_t(kConv2dGemmPackTaps)) +
      zeros / zero_step;
  const Conv2dGrid pack{MTLSizeMake(pack_threadgroups, 1, 1), MTLSizeMake(kConv2dGemmPackThreads, 1, 1)};
  // K groups 1.. hand their partial blocks to group 0 through threadgroup memory.
  const Conv2dGrid grid{.size = MTLSizeMake(ceil_div(groups * gemm.blocks, int64_t(plan.simd_m)),
                                            ceil_div(positions, int64_t(plan.simd_n) * kConv2dGemmTile),
                                            1),
                        .threads = MTLSizeMake(simdgroups * c10::metal::simdgroup_size, 1, 1),
                        .shared_bytes = static_cast<int64_t>((plan.k_groups - 1) * int64_t(plan.simd_m) * plan.simd_n *
                                                             kConv2dGemmBlockFloats * sizeof(float))};
  conv2d_on_stream([&](MPSStream* stream) {
    conv2d_dispatch(stream, pack_name, {weight}, pack, weight, packed, gemm);
    conv2d_dispatch(stream, name, {input, weight}, grid, input, packed, output, gemm, call.bias());
  });
}

static bool conv2d_gemm_enabled(c10::ScalarType dtype) {
  return mps::has_mpp() && (dtype == kFloat || dtype == kHalf || dtype == kBFloat16);
}

// out = a @ b via ATen matmul, plus the bias viewed as bias_shape.
static void conv2d_gemm_product(const Tensor& a,
                                const Tensor& b,
                                Tensor out,
                                const std::optional<Tensor>& bias_opt,
                                IntArrayRef bias_shape) {
  const bool has_bias = bias_opt && bias_opt->defined();
  const auto bias = has_bias
      ? (bias_opt->scalar_type() == out.scalar_type() ? *bias_opt : bias_opt->to(out.scalar_type())).view(bias_shape)
      : Tensor();
  if (a.dim() == 2) {
    if (has_bias) {
      at::addmm_out(out, bias, a, b);
    } else {
      at::mm_out(out, a, b);
    }
  } else if (has_bias) {
    at::baddbmm_out(out, bias, a, b);
  } else {
    at::bmm_out(out, a, b);
  }
}

// A 1x1 stride-1 conv of one group is W[O, C] @ X[n][C, HW] per image via ATen matmul.
static void conv2d_pointwise_gemm(const Tensor& input,
                                  const Tensor& weight,
                                  const std::optional<Tensor>& bias_opt,
                                  const Tensor& output) {
  const int64_t batch = input.size(0), inputs = input.size(1), outputs = weight.size(0);
  const int64_t positions = input.size(2) * input.size(3);
  const auto w = weight.reshape({outputs, inputs});
  if (!input.is_contiguous()) {
    // Channels last: X[N HW, C] @ W^T, or W @ X^T into a transposed copy where the GEMM runs that faster.
    const auto x = input.permute({0, 2, 3, 1}).reshape({batch * positions, inputs});
    const auto out = output.permute({0, 2, 3, 1}).reshape({batch * positions, outputs});
    const bool transposed = input.scalar_type() == kFloat && outputs < mps::kPointwiseTransposedMaxOutputs32 &&
        inputs >= mps::kPointwiseTransposedMinInputs32 && positions >= mps::kPointwiseTransposedMinPositions32;
    if (!transposed) {
      conv2d_gemm_product(x, w.t(), out, bias_opt, {1, outputs});
      return;
    }
    auto product = at::empty({outputs, batch * positions}, input.options());
    conv2d_gemm_product(w, x.t(), product, bias_opt, {outputs, 1});
    out.copy_(product.t());
    return;
  }
  if (batch == 1) {
    conv2d_gemm_product(w, input.view({inputs, positions}), output.view({outputs, positions}), bias_opt, {outputs, 1});
    return;
  }
  conv2d_gemm_product(w.expand({batch, outputs, inputs}),
                      input.view({batch, inputs, positions}),
                      output.view({batch, outputs, positions}),
                      bias_opt,
                      {1, outputs, 1});
}

// A single input chunk stays on conv2d_gemm: the GEMM planner's small-K kernel runs slower there.
static bool conv2d_is_pointwise(const Conv2DParams& p, int64_t groups) {
  return p.kH == 1 && p.kW == 1 && p.padH == 0 && p.padW == 0 && groups == 1 && p.C_in > kConv2dGemmChunk;
}

// A strided 1x1 product is the product of the subsampled input.
static Tensor conv2d_pointwise_input(const Tensor& input, const Conv2DParams& p) {
  if (p.sH == 1 && p.sW == 1) {
    return input;
  }
  const auto strided = input.slice(2, 0, p.outH * p.sH, p.sH).slice(3, 0, p.outW * p.sW, p.sW);
  return strided.contiguous(input.is_contiguous() ? MemoryFormat::Contiguous : MemoryFormat::ChannelsLast);
}

static void conv2d_pointwise_reduce_forward(const mps::Conv2dCall& call) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const auto weight = weight_t.contiguous();
  const Conv2dReduceParams reduce{.C = params.C_in, .H = params.H, .W = params.W, .has_bias = params.has_bias};
  const int64_t positions = int64_t(params.H) * params.W;
  const bool channels_last = !input.is_contiguous();
  constexpr int64_t simdgroup = c10::metal::simdgroup_size;
  const int64_t lanes = params.C_in / kConv2dReduceVector;
  const auto name =
      fmt::format("conv2d_pointwise_reduce_{}_{}", channels_last ? "nhwc"sv : "nchw"sv, scalarToMetalTypeString(input));
  const int64_t threadgroups = channels_last
      ? ceil_div(ceil_div(positions, simdgroup / lanes * kConv2dReduceLoads), int64_t(kConv2dReduceSimdgroups))
      : ceil_div(ceil_div(positions, int64_t(kConv2dReducePositions)), int64_t(kConv2dReduceLanes));
  const int64_t threads = channels_last ? kConv2dReduceSimdgroups * simdgroup : int64_t(kConv2dReduceLanes);
  const Conv2dGrid grid{MTLSizeMake(threadgroups, 1, 1), MTLSizeMake(threads, 1, 1)};
  conv2d_launch(name, {input, weight}, grid, input, weight, call.bias(), output, reduce);
}

static void conv2d_stem_forward(const mps::Conv2dCall& call) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const auto weight = weight_t.contiguous();
  const int64_t pairs = ceil_div(int64_t(params.outW), int64_t(kConv2dStemPixels));
  const Conv2dStemParams stem{.H = params.H,
                              .W = params.W,
                              .O = params.C_out,
                              .outH = params.outH,
                              .outW = params.outW,
                              .pairs = conv2d_i32(pairs),
                              .has_bias = params.has_bias};
  const auto name = fmt::format("conv2d_stem_k3_p{}_{}", params.padH, scalarToMetalTypeString(input));
  const Conv2dGrid grid{MTLSizeMake(ceil_div(int64_t(params.outH) * pairs, int64_t(kConv2dStemLanes)),
                                    1,
                                    ceil_div(int64_t(params.C_out), int64_t(kConv2dStemOutputs))),
                        MTLSizeMake(kConv2dStemLanes, 1, 1)};
  conv2d_launch(name, {input, weight}, grid, input, weight, call.bias(), output, stem);
}

static void conv2d_gemv_forward(const Tensor& input,
                                const Tensor& weight,
                                const std::optional<Tensor>& bias_opt,
                                const mps::Conv2dGemvPlan& plan,
                                const Tensor& output) {
  using namespace mps;
  const bool has_bias = bias_opt && bias_opt->defined();
  const auto bias = has_bias ? bias_opt->to(input.scalar_type()).contiguous() : input;
  const int64_t batch = input.size(0), outputs = weight.size(0);
  const Conv2dGemvParams gemv{.C = conv2d_i32(input.size(1)), .O = conv2d_i32(outputs), .has_bias = has_bias};
  const auto name = fmt::format("conv2d_gemv_l{}_v{}_{}", plan.lanes, plan.vector, scalarToMetalTypeString(input));
  const Conv2dGrid grid{MTLSizeMake(c10::metal::ceil_div(outputs, int64_t(kConv2dGemvThreads / plan.lanes)), 1, batch),
                        MTLSizeMake(kConv2dGemvThreads, 1, 1)};
  conv2d_launch(name, {input, weight}, grid, input, weight, bias, output, gemv);
}

// The weights are transposed to [c][kh][kw][O8] first, as MPS's PreG13 reads them.
static void conv2d_stem_wide_forward(const mps::Conv2dCall& call) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const auto weight = weight_t.contiguous();
  const int64_t outputs = c10::metal::round_up(int64_t(params.C_out), int64_t(kConv2dStemOutputs));
  const int32_t taps = params.C_in * params.kH * params.kW;
  const auto transposed = at::empty({taps * outputs}, input.options());
  const int64_t lanes = conv2d_stem_wide_lanes(params.sH), output_groups = conv2d_stem_wide_groups(params.sH);
  const int64_t groups_w = ceil_div(int64_t(params.outW), int64_t(conv2d_stem_wide_pixels(params.sH)));
  const Conv2dStemWideParams wide{.H = params.H,
                                  .W = params.W,
                                  .O = params.C_out,
                                  .O8 = conv2d_i32(outputs),
                                  .outH = params.outH,
                                  .outW = params.outW,
                                  .groups = conv2d_i32(params.outH * groups_w),
                                  .has_bias = params.has_bias};
  const auto dtype = scalarToMetalTypeString(input);
  const auto name =
      fmt::format("conv2d_stem_wide_c{}_k{}_s{}_p{}_{}", params.C_in, params.kH, params.sH, params.padH, dtype);
  const Conv2dGrid transpose{
      .size = MTLSizeMake(taps * outputs, 1, 1), .threads = MTLSizeMake(kConv2dFlatThreads, 1, 1), .flat = true};
  const Conv2dGrid grid{
      MTLSizeMake(
          1, ceil_div(int64_t(wide.groups), lanes), ceil_div(outputs, int64_t(kConv2dStemOutputs) * output_groups)),
      MTLSizeMake(lanes, 1, output_groups)};
  conv2d_on_stream([&](MPSStream* stream) {
    conv2d_dispatch(stream, "conv2d_stem_wide_weights_" + dtype, {weight}, transpose, weight, transposed, wide, taps);
    conv2d_dispatch(stream, name, {input, weight}, grid, input, transposed, call.bias(), output, wide);
  });
}

// The weights are packed in fragment order first; the folded form also packs the table that gathers its activations.
static void conv2d_mma_forward(const mps::Conv2dCall& call, const mps::Conv2dMmaPlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const bool weight_ohwi = conv2d_weight_channels_last(weight_t);
  const auto weight = weight_ohwi ? weight_t : weight_t.contiguous();
  const int64_t taps = int64_t(params.kH) * params.kW;
  const int64_t reduction = int64_t(params.C_in) * taps;
  constexpr int64_t fragment = kConv2dMmaFragment;
  const int64_t blocks = plan.folded ? ceil_div(reduction, fragment) : params.C_in / fragment;
  const int64_t packed_blocks = plan.folded ? blocks : taps * blocks;
  const int64_t fragments = c10::metal::round_up(ceil_div(int64_t(params.C_out), fragment), int64_t(plan.fragments));
  const auto packed = at::empty({packed_blocks * fragments * fragment * fragment}, input.options());
  // An offset and a (kh, kw) word per element of the reduction.
  const auto table = plan.folded ? at::empty({blocks * fragment * 2}, input.options().dtype(kInt)) : Tensor();
  const Conv2dMmaParams mma{.C = params.C_in,
                            .H = params.H,
                            .W = params.W,
                            .O = params.C_out,
                            .outH = params.outH,
                            .outW = params.outW,
                            .stride = params.sH,
                            .pad = params.padH,
                            .ksize = params.kH,
                            .taps = conv2d_i32(taps),
                            .blocks = conv2d_i32(blocks),
                            .reduction = conv2d_i32(reduction),
                            .fragments = conv2d_i32(fragments),
                            .pixels = params.outH * params.outW,
                            .has_bias = params.has_bias,
                            .weight_ohwi = weight_ohwi,
                            .channels_last = plan.channels_last,
                            .pixel_first = plan.pixel_first};
  const auto dtype = scalarToMetalTypeString(input);
  const auto loads = plan.two_blocks ? "_u2"sv : plan.unguarded ? "_u"sv : ""sv;
  const auto name = plan.folded
      ? fmt::format("conv2d_mma_folded_n{}_h{:d}_{}", plan.fragments, plan.channels_last, dtype)
      : fmt::format(
            "conv2d_mma_m{}_n{}_h{:d}{}_{}", plan.pixel_fragments, plan.fragments, plan.channels_last, loads, dtype);
  const int64_t channel_tiles = ceil_div(fragments, int64_t(plan.fragments));
  const int64_t pixel_tiles = ceil_div(int64_t(mma.pixels), fragment * plan.pixel_fragments);
  // The folded kernel's NCHW tiles walk the pixels of a plane first.
  const bool pixel_first = (plan.folded && !plan.channels_last) || plan.pixel_first;
  const Conv2dGrid grid{
      pixel_first ? MTLSizeMake(pixel_tiles, channel_tiles, 1) : MTLSizeMake(channel_tiles, pixel_tiles, 1),
      MTLSizeMake(c10::metal::simdgroup_size, 1, 1)};
  const Conv2dGrid pack{.size = MTLSizeMake(packed_blocks * fragments * c10::metal::simdgroup_size, 1, 1),
                        .threads = MTLSizeMake(kConv2dFlatThreads, 1, 1),
                        .flat = true};
  conv2d_on_stream([&](MPSStream* stream) {
    if (plan.folded) {
      conv2d_dispatch(stream, "conv2d_mma_folded_pack_" + dtype, {weight}, pack, weight, packed, table, mma);
      conv2d_dispatch(stream, name, {input, packed}, grid, input, packed, call.bias(), output, mma, table);
    } else {
      conv2d_dispatch(stream, "conv2d_mma_pack_weights_" + dtype, {weight}, pack, weight, packed, mma);
      conv2d_dispatch(stream, name, {input, packed}, grid, input, packed, call.bias(), output, mma);
    }
  });
}

static void conv2d_winograd_ik_forward(const mps::Conv2dCall& call, const mps::Conv2dWinogradPlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  constexpr int64_t patch = kConv2dWinogradInTile, tile = kConv2dWinogradOutTile, strip = kConv2dWinogradPadColumns;
  const bool channels_last_weights = !input.is_contiguous() && conv2d_weight_channels_last(weight_t);
  const int64_t tiles_w = ceil_div(int64_t(params.outW), tile);
  const int64_t tiles = ceil_div(int64_t(params.outH), tile) * tiles_w;
  const bool weight_ohwi = channels_last_weights && conv2d_winograd_weights_in_place(call, plan);
  const bool specialize_oihw = plan.specialize_oihw && !weight_ohwi;
  const bool repack = channels_last_weights && !weight_ohwi;
  const auto weight = repack ? at::empty(weight_t.sizes(), weight_t.options())
      : weight_ohwi          ? weight_t
                             : weight_t.contiguous();
  // A padded plan reads a zero-padded copy of the NCHW input (one more row and column for an odd output).
  const int64_t pad = plan.padded ? 0 : params.padH;
  const int64_t height = plan.padded ? params.H + 2 * params.padH + params.outH % 2 : params.H;
  const int64_t width = plan.padded ? params.W + 2 * params.padW + params.outW % 2 : params.W;
  const auto source = plan.padded ? at::empty({params.N, params.C_in, height, width}, input.options()) : input;
  const Conv2dWinogradPadParams padding{
      .H = params.H,
      .W = params.W,
      .Hp = conv2d_i32(height),
      .Wp = conv2d_i32(width),
      .top = params.padH,
      .left = params.padW,
      .row_vectors = conv2d_i32(ceil_div(width, strip)),
      .count = conv2d_i32(int64_t(params.N) * params.C_in * height * ceil_div(width, strip))};
  Conv2dWinogradParams winograd{.C_in = params.C_in,
                                .C_out = params.C_out,
                                .H = conv2d_i32(height),
                                .W = conv2d_i32(width),
                                .outH = params.outH,
                                .outW = params.outW,
                                .pad = conv2d_i32(pad),
                                .tiles_w = conv2d_i32(tiles_w),
                                .tiles = conv2d_i32(tiles),
                                .has_bias = params.has_bias,
                                .weight_channels_last = weight_ohwi,
                                .tiles_w_rcp = 1.0f / float(tiles_w)};
  if (plan.lean || specialize_oihw) {
    // The tiles whose patch lies inside the image are a rectangle of tile rows and columns.
    const int64_t tiles_h = tiles / tiles_w;
    const int64_t lo = (pad + 1) / tile;
    const auto hi = [&](int64_t extent, int64_t count) {
      return extent - patch + pad < 0 ? int64_t(-1) : std::min((extent - patch + pad) / tile, count - 1);
    };
    const int64_t row_hi = hi(height, tiles_h), col_hi = hi(width, tiles_w);
    const int64_t interior_h = row_hi - lo + 1, interior_w = col_hi - lo + 1;
    if (interior_h <= 0 || interior_w <= 0) {
      winograd.border_tiles = winograd.top_tiles = winograd.tiles;
      winograd.interior_w = 1;
      winograd.interior_w_rcp = 1.0f;
    } else {
      winograd.border_tiles = tiles - interior_h * interior_w;
      winograd.top_tiles = lo * tiles_w;
      winograd.bottom_tiles = (tiles_h - 1 - row_hi) * tiles_w;
      winograd.side_tiles = lo + tiles_w - 1 - col_hi;
      winograd.interior_row = winograd.interior_col = lo;
      winograd.interior_w = interior_w;
      winograd.bottom_row = row_hi + 1;
      winograd.right_col = col_hi + 1;
      winograd.interior_w_rcp = 1.0f / float(interior_w);
    }
  }
  const auto dtype = scalarToMetalTypeString(input);
  const auto layout = input.is_contiguous() ? "nchw"sv : "nhwc"sv;
  const auto channel_blocks = ceil_div(int64_t(params.C_out), int64_t(plan.rows));
  const auto tile_blocks = ceil_div(tiles, int64_t(plan.columns));
  // Walking spatial tiles first lets successive groups reuse the same weights on large channels-last maps.
  constexpr int64_t kMaxTileFirstChannelBlocks = 8, kMinTileFirstSpatialBlocks = 96;
  const bool tile_first = (plan.lean && !plan.packed) ||
      (specialize_oihw && channel_blocks <= kMaxTileFirstChannelBlocks && tile_blocks >= kMinTileFirstSpatialBlocks);
  std::string name;
  if (plan.lean) {
    name = plan.packed ? fmt::format("conv2d_winograd_ik32_{}{}_{}", layout, weight_ohwi ? "_ohwi"sv : ""sv, dtype)
                       : "conv2d_winograd_ik32_nchw_vec_bfloat";
  } else if (specialize_oihw) {
    name = tile_first ? "conv2d_winograd_ik_nhwc_32x32_bfloat_oihw_tile_first"
                      : "conv2d_winograd_ik_nhwc_32x32_bfloat_oihw";
  } else {
    name = fmt::format(
        "conv2d_winograd_ik_{}_{}x{}_{}{}", layout, plan.rows, plan.columns, dtype, plan.packed ? "_packed"sv : ""sv);
  }
  const Conv2dGrid grid{.size = tile_first ? MTLSizeMake(tile_blocks, channel_blocks, params.N)
                                           : MTLSizeMake(channel_blocks, tile_blocks, params.N),
                        .threads = MTLSizeMake(conv2d_winograd_ik_threads(plan.rows, plan.columns), 1, 1),
                        .shared_bytes = plan.lean && plan.packed ? kConv2dWinogradIk32SharedBytes : -1};
  const auto flat = [](int64_t count) {
    return Conv2dGrid{.size = MTLSizeMake(count, 1, 1), .threads = MTLSizeMake(kConv2dFlatThreads, 1, 1), .flat = true};
  };
  conv2d_on_stream([&](MPSStream* stream) {
    if (plan.padded) {
      conv2d_dispatch(stream, "conv2d_winograd_pad_" + dtype, {input}, flat(padding.count), input, source, padding);
    }
    if (repack) {
      const auto all = flat(weight_t.numel());
      conv2d_dispatch(stream, "conv2d_winograd_ik_weights_" + dtype, {weight_t}, all, weight_t, weight, params.C_in);
    }
    conv2d_dispatch(stream, name, {input, weight}, grid, source, weight, call.bias(), output, winograd);
  });
}

// 32-row and 16x32 tiles read weights transformed once per call; the others transform them per chunk.
static void conv2d_winograd_forward(const mps::Conv2dCall& call, const mps::Conv2dWinogradPlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  if (plan.in_kernel) {
    conv2d_winograd_ik_forward(call, plan);
    return;
  }
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  constexpr int64_t threads = kConv2dWinogradSimdgroups * c10::metal::simdgroup_size;
  constexpr int64_t coefficients = kConv2dWinogradCoefficients, tile = kConv2dWinogradOutTile;
  const bool weight_channels_last = conv2d_weight_channels_last(weight_t);
  const auto weight = weight_channels_last ? weight_t : weight_t.contiguous();
  const int64_t chunk = threads / plan.columns;
  const int64_t tiles_w = ceil_div(int64_t(params.outW), tile);
  const int64_t tiles = ceil_div(int64_t(params.outH), tile) * tiles_w;
  const int64_t chunks = ceil_div(int64_t(params.C_in), chunk);
  const Conv2dWinogradParams winograd{.C_in = params.C_in,
                                      .C_out = params.C_out,
                                      .H = params.H,
                                      .W = params.W,
                                      .outH = params.outH,
                                      .outW = params.outW,
                                      .pad = params.padH,
                                      .tiles_w = conv2d_i32(tiles_w),
                                      .tiles = conv2d_i32(tiles),
                                      .c_blocks = conv2d_i32(chunks),
                                      .has_bias = params.has_bias,
                                      .weight_channels_last = weight_channels_last};
  const bool pretransformed = conv2d_winograd_pretransformed(plan.rows, plan.columns);
  constexpr int64_t block_rows = kConv2dWinogradPretransformedRows;
  const int64_t weight_blocks = ceil_div(int64_t(params.C_out), block_rows);
  // The transformed weights, staged in fp32; without pretransformed weights the buffer is bound but never read.
  const auto transformed = pretransformed
      ? at::empty({weight_blocks * chunks * coefficients * block_rows * chunk}, input.options().dtype(kFloat))
      : weight;
  const auto dtype = scalarToMetalTypeString(input);
  const auto name = fmt::format(
      "conv2d_winograd_{}_{}x{}_{}", input.is_contiguous() ? "nchw"sv : "nhwc"sv, plan.rows, plan.columns, dtype);
  const Conv2dGrid transform{.size = MTLSizeMake(chunks * chunk, weight_blocks * block_rows, 1),
                             .threads = MTLSizeMake(chunk, threads / chunk, 1),
                             .flat = true};
  const Conv2dGrid grid{
      MTLSizeMake(
          ceil_div(int64_t(params.C_out), int64_t(plan.rows)), ceil_div(tiles, int64_t(plan.columns)), params.N),
      MTLSizeMake(threads, 1, 1)};
  conv2d_on_stream([&](MPSStream* stream) {
    if (pretransformed) {
      const auto weights_name = fmt::format("conv2d_winograd_weights_{}_{}", chunk, dtype);
      conv2d_dispatch(stream, weights_name, {weight}, transform, weight, transformed, winograd);
    }
    conv2d_dispatch(stream, name, {input, weight}, grid, input, weight, transformed, call.bias(), output, winograd);
  });
}

static void conv2d_depthwise_forward(const mps::Conv2dCall& call, const mps::Conv2dDepthwisePlan& plan) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight_t, bias_opt, output, groups] = call;
  const auto weight = weight_t.contiguous();
  const auto geometry =
      fmt::format("{}_k{}_s{}_c{}", scalarToMetalTypeString(input), plan.taps, plan.stride_w, plan.columns);
  const auto name = plan.channels_last ? fmt::format("conv2d_depthwise_nhwc_{}_l{}", geometry, plan.lane_channels)
      : plan.vectors                   ? fmt::format("conv2d_depthwise_nchw_vec_{}_p{}", geometry, params.padW)
      : plan.rows > 1 || plan.tiled    ? fmt::format("conv2d_depthwise_nchw_rows_{}_r{}", geometry, plan.rows)
                                       : fmt::format("conv2d_depthwise_nchw_{}", geometry);
  const int64_t threads = int64_t(params.N) * (params.C_out / plan.lane_channels) *
      ceil_div(int64_t(params.outH), int64_t(plan.rows)) * ceil_div(int64_t(params.outW), int64_t(plan.columns));
  const Conv2dGrid grid{.size = MTLSizeMake(threads, 1, 1),
                        .threads = MTLSizeMake(std::min<int64_t>(threads, kConv2dFlatThreads), 1, 1),
                        .flat = true};
  conv2d_launch(name, {input, weight}, grid, input, weight, output, params, call.bias());
}

// im2col (columns[position][c][kh][kw]) for one group, then a GEMM over K = C_in kH kW.
static void conv2d_im2col_gemm(const mps::Conv2dCall& call) {
  using namespace mps;
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  const int64_t batch = p.N, outputs = p.C_out, inner = int64_t(p.C_in) * p.kH * p.kW;
  const int64_t positions = int64_t(p.outH) * p.outW, rows = batch * positions;
  auto columns = at::empty({rows, inner}, input.options());
  Conv2dGeneralParams general{.conv = p};
  for (const auto i : c10::irange(4)) {
    general.input_strides[i] = input.stride(i);
  }
  const bool i32 =
      canUse32BitIndexMath(input) && canUse32BitIndexMath(columns) && rows <= std::numeric_limits<int32_t>::max();
  const auto name = fmt::format("conv2d_im2col_{}_{}", scalarToMetalTypeString(input), i32 ? "i32"sv : "i64"sv);
  const Conv2dGrid grid{.size = MTLSizeMake(rows, p.C_in, 1),
                        .threads = MTLSizeMake(std::min<int64_t>(rows, kConv2dFlatThreads), 1, 1),
                        .flat = true};
  conv2d_launch(name, {input}, grid, input, columns, general);
  const auto w = weight.reshape({outputs, inner});
  if (!output.is_contiguous()) {
    const auto out = output.permute({0, 2, 3, 1}).reshape({rows, outputs});
    conv2d_gemm_product(columns, w.t(), out, bias_opt, {1, outputs});
  } else if (batch == 1) {
    conv2d_gemm_product(w, columns.t(), output.view({outputs, positions}), bias_opt, {outputs, 1});
  } else {
    const auto x = columns.view({batch, positions, inner}).transpose(1, 2);
    conv2d_gemm_product(
        w.expand({batch, outputs, inner}), x, output.view({batch, outputs, positions}), bias_opt, {1, outputs, 1});
  }
}

// conv2d_direct for a single output channel per group, conv2d_simd (weights packed [kH][kW][C_in][C_out]) otherwise.
static void conv2d_general_forward(const mps::Conv2dCall& call) {
  using namespace mps;
  using c10::metal::ceil_div;
  const auto& [params, input, weight, bias_opt, output, groups] = call;
  Conv2dGeneralParams general{.conv = params};
  for (const auto i : c10::irange(4)) {
    general.input_strides[i] = input.stride(i);
    general.weight_strides[i] = weight.stride(i);
    general.output_strides[i] = output.stride(i);
  }
  const int64_t positions = int64_t(params.N) * params.outH * params.outW;
  const bool i32 = canUse32BitIndexMath(input) && canUse32BitIndexMath(weight) && canUse32BitIndexMath(output) &&
      positions <= std::numeric_limits<int32_t>::max();
  const auto dtype = scalarToMetalTypeString(input);
  const auto index = i32 ? "i32"sv : "i64"sv;
  if (!conv2d_direct_wins(params)) {
    const auto tile = conv2d_simd_tile(params, groups);
    const auto name = fmt::format("conv2d_simd_{}_{}_{}x{}", dtype, index, tile.rows, tile.columns);
    const int64_t blocks = ceil_div(int64_t(params.C_out_per_group), int64_t(tile.columns));
    const Conv2dGrid grid{MTLSizeMake(groups * blocks, ceil_div(positions, int64_t(tile.rows)), 1),
                          MTLSizeMake(kConv2dSimdgroupsM * kConv2dSimdgroupsN * c10::metal::simdgroup_size, 1, 1)};
    TORCH_CHECK_NOT_IMPLEMENTED(weight.numel() <= std::numeric_limits<uint32_t>::max(), name, " past 2^32 weights");
    const auto packed = conv3d_weights_to_dhwio(weight.unsqueeze(2));
    conv2d_launch(name, {input, weight}, grid, input, packed, output, general, call.bias());
    return;
  }
  // Strips of several columns quarter the thread count; one column per thread keeps a small grid full.
  const int64_t strips = ceil_div(int64_t(params.outW), int64_t(kConv2dDirectColumns));
  const int64_t strip_threads = int64_t(params.N) * params.C_out * params.outH * strips;
  const bool strip = strip_threads >= kConv2dDirectMinStripThreads;
  const auto name = fmt::format("conv2d_direct_{}_{}_c{}", dtype, index, strip ? kConv2dDirectColumns : 1);
  const auto bias = call.bias();
  conv2d_on_stream([&](MPSStream* stream) {
    auto pipeline = lib.getPipelineStateForFunc(name);
    getMPSProfiler().beginProfileKernel(pipeline, name, {input, weight}, stream);
    auto encoder = stream->commandEncoder();
    [encoder setComputePipelineState:pipeline];
    mtl_setArgs(encoder, input, weight, output, general, bias);
    mtl_dispatch1DJob(encoder, pipeline, strip ? strip_threads : output.numel());
    getMPSProfiler().endProfileKernel(pipeline, stream);
  });
}

// Channels-last shapes the NHWC kernels decline run as NCHW between two layout transposes.
static bool conv2d_transposed_forward(const mps::Conv2dCall& call) {
  using namespace mps;
  auto input = at::empty(call.input.sizes(), call.input.options());
  auto output = at::empty(call.output.sizes(), call.output.options());
  const Conv2dCall nchw{call.params, input, call.weight, call.bias_opt, output, call.groups};
  const auto winograd = plan_conv2d_winograd(nchw);
  const auto gemm = winograd ? std::nullopt : plan_conv2d_gemm(nchw);
  if (!winograd && !gemm) {
    return false;
  }
  conv2d_relayout(call.input, input, true);
  if (winograd) {
    conv2d_winograd_forward(nchw, *winograd);
  } else {
    conv2d_gemm_forward(nchw, *gemm);
  }
  conv2d_relayout(output, call.output, false);
  return true;
}

static void fill_depthwise_conv_desc(MPSGraphDepthwiseConvolution3DOpDescriptor* descriptor_,
                                     NSUInteger strideInX,
                                     NSUInteger strideInY,
                                     NSUInteger dilationRateInX,
                                     NSUInteger dilationRateInY,
                                     NSUInteger paddingHorizontal,
                                     NSUInteger paddingVertical) {
  descriptor_.strides =
      @[ @1, [[NSNumber alloc] initWithInteger:strideInY], [[NSNumber alloc] initWithInteger:strideInX] ];
  descriptor_.dilationRates =
      @[ @1, [[NSNumber alloc] initWithInteger:dilationRateInY], [[NSNumber alloc] initWithInteger:dilationRateInX] ];

  descriptor_.paddingStyle = MPSGraphPaddingStyleExplicit;
  descriptor_.paddingValues = @[
    @0,
    @0,
    [[NSNumber alloc] initWithInteger:paddingVertical],
    [[NSNumber alloc] initWithInteger:paddingVertical],
    [[NSNumber alloc] initWithInteger:paddingHorizontal],
    [[NSNumber alloc] initWithInteger:paddingHorizontal]
  ];
  descriptor_.channelDimensionIndex = -3LL;
}

// Create convolution descriptor
static void fill_conv_desc(MPSGraphConvolution2DOpDescriptor* descriptor_,
                           NSUInteger strideInX,
                           NSUInteger strideInY,
                           NSUInteger dilationRateInX,
                           NSUInteger dilationRateInY,
                           NSUInteger paddingHorizontal,
                           NSUInteger paddingVertical,
                           c10::MemoryFormat memory_format,
                           bool use_hwio,
                           NSUInteger groups) {
  descriptor_.strideInX = strideInX;
  descriptor_.strideInY = strideInY;
  descriptor_.dilationRateInX = dilationRateInX;
  descriptor_.dilationRateInY = dilationRateInY;

  // TODO: Program the padding style
  descriptor_.paddingStyle = MPSGraphPaddingStyleExplicit;

  descriptor_.paddingLeft = paddingHorizontal;
  descriptor_.paddingRight = paddingHorizontal;
  descriptor_.paddingTop = paddingVertical;
  descriptor_.paddingBottom = paddingVertical;

  descriptor_.dataLayout = (memory_format == at::MemoryFormat::Contiguous) ? MPSGraphTensorNamedDataLayoutNCHW
                                                                           : MPSGraphTensorNamedDataLayoutNHWC;

  // HWIO only for the weights-gradient output; PyTorch weight tensors are always OIHW.
  descriptor_.weightsLayout = use_hwio ? MPSGraphTensorNamedDataLayoutHWIO : MPSGraphTensorNamedDataLayoutOIHW;
  descriptor_.groups = groups;
}

static Tensor _mps_convolution_impl(const Tensor& input_t,
                                    const Tensor& weight_t,
                                    const std::optional<Tensor>& bias_opt,
                                    IntArrayRef padding,
                                    IntArrayRef stride,
                                    IntArrayRef dilation,
                                    int64_t groups,
                                    std::optional<IntArrayRef> input_shape) {
  constexpr auto kChannelsLast = MemoryFormat::ChannelsLast;
  constexpr auto kChannelsLast3d = MemoryFormat::ChannelsLast3d;
  constexpr auto kContiguous = MemoryFormat::Contiguous;

  // A 1x1 conv over a single position (SE blocks) is a matrix-vector product per image.
  const bool single_position = input_t.dim() == 4 && !input_shape.has_value() && input_t.size(2) == 1 &&
      input_t.size(3) == 1 && weight_t.size(2) == 1 && weight_t.size(3) == 1 && padding[0] == 0 && padding[1] == 0 &&
      groups == 1;
  if (single_position) {
    TORCH_CHECK(isFloatingType(input_t.scalar_type()), "Convolution is supported only for Floating types");
    const int64_t batch = input_t.size(0), channels = input_t.size(1), outputs = weight_t.size(0);
    auto output = at::empty({batch, outputs, 1, 1},
                            input_t.options(),
                            mps_conv_use_channels_last(input_t, weight_t) ? kChannelsLast : kContiguous);
    if (const auto plan = mps::plan_conv2d_gemv(input_t, weight_t)) {
      conv2d_gemv_forward(input_t, weight_t, bias_opt, *plan, output);
      return output;
    }
    const auto x = input_t.reshape({batch, channels}), w = weight_t.reshape({outputs, channels});
    auto rows = output.view({batch, outputs});
    if (bias_opt && bias_opt->defined()) {
      at::addmm_out(rows, *bias_opt, x, w.t());
    } else {
      at::mm_out(rows, x, w.t());
    }
    return output;
  }

  const bool is3DConv = input_t.dim() == 5;
  const bool is1DConv = input_t.dim() == 4 && input_t.size(2) == 1 && weight_t.size(2) == 1 && padding[0] == 0;
  // Allocate output in the user-requested layout regardless of fast-path gate.
  const bool is_channels_last = mps_conv_use_channels_last(input_t, weight_t);
  const bool bias_defined = bias_opt ? bias_opt->defined() : false;

  TORCH_CHECK(isFloatingType(input_t.scalar_type()), "Convolution is supported only for Floating types");

  using namespace at::native::mps;
  CheckedFrom c = "mps_convolution";
  TensorArg input{input_t, "input", 1}, weight{weight_t, "weight", 2};
  checkAllSameType(c, {input, weight});
  checkAllSameGPU(c, {input, weight});

  auto output_t =
      at::empty(input_shape.has_value() ? input_shape.value()
                                        : conv_output_size(input->sizes(), weight->sizes(), padding, stride, dilation),
                input->scalar_type(),
                std::nullopt,
                kMPS,
                std::nullopt,
                is_channels_last ? (is3DConv ? kChannelsLast3d : kChannelsLast) : kContiguous);
  if (output_t.numel() == 0) {
    return output_t;
  }
  TensorArg output{output_t, "result", 0};

  convolution_shape_check(c, input, weight, output, padding, stride, dilation, groups);

  if (is3DConv) {
    if (conv3d_is_pointwise(weight_t, stride, padding, groups)) {
      conv3d_pointwise_matmul(input_t, weight_t, bias_opt, output_t);
    } else if (conv3d_prefer_im2col(input_t, weight_t, stride, padding, dilation, groups, output_t)) {
      conv3d_im2col_matmul(input_t, weight_t, bias_opt, stride, padding, output_t);
    } else {
      conv3d_metal_forward(input_t, weight_t, bias_opt, padding, stride, dilation, groups, output_t);
    }
    return output_t;
  }
  if (is1DConv) {
    conv1d_metal_forward(input_t, weight_t, bias_opt, padding[1], stride[1], dilation[1], groups, output_t);
    return output_t;
  }
  const auto conv_input = input_t.contiguous(is_channels_last ? kChannelsLast : kContiguous);
  const auto params = conv2d_params(conv_input, weight_t, output_t, padding, stride, dilation, groups, bias_defined);
  const Conv2dCall call{params, conv_input, weight_t, bias_opt, output_t, groups};
  const bool m1pro = conv2d_m1pro_bfloat16(input_t.scalar_type());
  // The first route that takes the call runs it.
  if (m1pro && conv2d_pointwise_reduce_wins(call)) {
    conv2d_pointwise_reduce_forward(call);
  } else if (m1pro && conv2d_stem_wins(call)) {
    conv2d_stem_forward(call);
  } else if (m1pro && conv2d_stem_wide_wins(call)) {
    conv2d_stem_wide_forward(call);
  } else if (const auto mma = m1pro ? plan_conv2d_mma(call) : std::nullopt) {
    conv2d_mma_forward(call, *mma);
  } else if (const auto folded = plan_conv2d_folded(call)) {
    conv2d_folded_forward(call, *folded);
  } else if (const auto depthwise = plan_conv2d_depthwise(call)) {
    conv2d_depthwise_forward(call, *depthwise);
  } else if (const auto winograd = plan_conv2d_winograd(call)) {
    conv2d_winograd_forward(call, *winograd);
  } else if (const auto pointwise = plan_conv2d_pointwise(call)) {
    conv2d_pointwise_forward(call, *pointwise);
  } else if (!conv2d_pointwise_reads_strides(params) && conv2d_is_pointwise(params, groups) &&
             conv2d_gemm_enabled(input_t.scalar_type())) {
    conv2d_pointwise_gemm(conv2d_pointwise_input(conv_input, params), weight_t, bias_opt, output_t);
  } else if (const auto gemm = plan_conv2d_gemm(call)) {
    conv2d_gemm_forward(call, *gemm);
  } else if (conv2d_im2col_wins(params, groups) && conv2d_gemm_enabled(input_t.scalar_type())) {
    conv2d_im2col_gemm(call);
  } else if (!is_channels_last || !conv2d_transposed_forward(call)) {
    conv2d_general_forward(call);
  }
  return output_t;
}

Tensor _mps_convolution(const Tensor& input_t,
                        const Tensor& weight_t,
                        const std::optional<Tensor>& bias_opt,
                        IntArrayRef padding,
                        IntArrayRef stride,
                        IntArrayRef dilation,
                        int64_t groups) {
  return _mps_convolution_impl(input_t, weight_t, bias_opt, padding, stride, dilation, groups, std::nullopt);
}

static Tensor mps_convolution_backward_input(IntArrayRef input_size,
                                             const Tensor& grad_output_t,
                                             const Tensor& weight_t,
                                             IntArrayRef padding,
                                             IntArrayRef stride,
                                             IntArrayRef dilation,
                                             int64_t groups,
                                             bool bias_defined,
                                             at::MemoryFormat output_memory_format) {
  using namespace at::native::mps;
  using namespace mps;
  bool is3DConv = grad_output_t.dim() == 5;
  if (!is_macos_at_least(MacOSVersion::MACOS_15_1)) {
    // On macOS < 15.1, MPS convolution kernel does not support output channels > 2^16
    for (auto elem : grad_output_t.sizes()) {
      TORCH_CHECK_NOT_IMPLEMENTED(elem <= (1 << 16), "Output channels > 65536 not supported at the MPS device. ");
    }
  }

  TORCH_CHECK(isFloatingType(grad_output_t.scalar_type()), "Convolution is supported only for Floating types");
  CheckedFrom c = "mps_convolution_backward_input";
  TensorArg grad_output{grad_output_t, "grad_output", 1}, weight{weight_t, "weight", 2};
  checkAllSameType(c, {grad_output, weight});
  checkAllSameGPU(c, {grad_output, weight});
  constexpr auto kChannelsLast = at::MemoryFormat::ChannelsLast;
  constexpr auto kChannelsLast3d = at::MemoryFormat::ChannelsLast3d;
  constexpr auto kContiguous = at::MemoryFormat::Contiguous;
  // Backward uses NDHWC+DHWIO only when the full fast path is beneficial; for
  // factorized kernels / small Cin / depthwise the NCDHW+OIDHW fallback wins.
  const bool use_dhwio =
      is3DConv && is_packed_channels_last_3d(grad_output_t) && conv3d_dhwio_is_beneficial(weight_t.sizes());
  const bool use_nhwc = !is3DConv && is_packed_channels_last_2d(grad_output_t);
  const auto desc_layout = use_dhwio ? kChannelsLast3d : use_nhwc ? kChannelsLast : kContiguous;
  // Allocate grad_input in the caller-supplied layout so it matches input.
  const bool is_channels_last = output_memory_format == kChannelsLast || output_memory_format == kChannelsLast3d;
  // Depthwise conv is input feature channels = groups. So I in OIHW has to be 1.
  // The depthwise op is NCHW-only, hence the desc_layout condition.
  const bool isDepthwiseConv = groups > 1 && weight_t.dim() >= 4 && weight_t.size(1) == 1 &&
      grad_output_t.ndimension() >= 4 && desc_layout == kContiguous;
  // The graph computes in desc_layout, which is chosen from grad_output; transpose
  // back in-graph when the caller asked for a different layout.
  const bool transpose_grad_input = (use_nhwc || use_dhwio) && !is_channels_last;
  auto grad_input_t =
      at::empty(input_size,
                grad_output_t.options(),
                is_channels_last ? std::optional(is3DConv ? kChannelsLast3d : kChannelsLast) : std::nullopt);

  // Avoid "grad_input" when this is being used as transposed convolution
  TensorArg grad_input{grad_input_t, "result", 0};
  convolution_shape_check(c, grad_input, weight, grad_output, padding, stride, dilation, groups);
  if (!is3DConv && grad_output_t.size(0) > UINT16_MAX) {
    const auto grad_outputs = grad_output_t.split(UINT16_MAX);
    const auto grad_inputs = grad_input_t.split(UINT16_MAX);
    for (size_t i = 0; i < grad_outputs.size(); i++) {
      const auto chunk_size = grad_inputs[i].sizes();
      const auto chunk = mps_convolution_backward_input(
          chunk_size, grad_outputs[i], weight_t, padding, stride, dilation, groups, bias_defined, output_memory_format);
      grad_inputs[i].copy_(chunk);
    }
    return grad_input_t;
  }

  // Contig scratch when graph emits NCDHW but grad_input is CL3d -- covers
  // the macOS-14 fallback and the 3D NCDHW fallback on macOS 15+.
  std::optional<Tensor> grad_input_c;
  const bool needs_contig_scratch = is_channels_last && (is3DConv && !use_dhwio);
  if (needs_contig_scratch) {
    grad_input_c = at::empty_like(grad_input_t, grad_input_t.options().memory_format(MemoryFormat::Contiguous));
  }

  // Derive from MPSCachedGraph
  struct CachedGraph : public MPSCachedGraph {
    CachedGraph(MPSGraph* graph) : MPSCachedGraph(graph) {}
    MPSGraphTensor* gradOutputTensor_ = nil;
    MPSGraphTensor* weightTensor_ = nil;
    MPSGraphTensor* gradInputTensor_ = nil;
  };

  // Add backward with input
  @autoreleasepool {
    MPSStream* stream = getCurrentMPSStream();
    MPSShape* mps_input_shape = getMPSShape(input_size, desc_layout);
    std::string key = fmt::format("mps_{}_convolution_backward_input:{}:{}:{}:{}:{}:{}:{}:{}:{}",
                                  is3DConv ? "3d_" : "",
                                  getArrayRefString(stride),
                                  getArrayRefString(dilation),
                                  getArrayRefString(padding),
                                  groups,
                                  is_channels_last,
                                  use_dhwio,
                                  use_nhwc,
                                  getArrayRefString(input_size),
                                  getTensorsStringKey({grad_output_t, weight_t}));
    auto cachedGraph = LookUpOrCreateCachedGraph<CachedGraph>(key, [&](auto mpsGraph, auto newCachedGraph) {
      auto gradOutputShape = getMPSShape(grad_output_t, desc_layout);
      auto gradOutputTensor = mpsGraphRankedPlaceHolder(mpsGraph, getMPSScalarType(grad_output_t), gradOutputShape);
      auto weightTensor = mpsGraphRankedPlaceHolder(mpsGraph, weight_t);

      MPSGraphTensor* gradInputTensor;

      if (is3DConv) {
        MPSGraphConvolution3DOpDescriptor* conv3dDescriptor_ = [[MPSGraphConvolution3DOpDescriptor new] autorelease];
        fill_conv3d_desc(conv3dDescriptor_,
                         stride[2],
                         stride[1],
                         stride[0],
                         dilation[2],
                         dilation[1],
                         dilation[0],
                         padding[2],
                         padding[1],
                         padding[0],
                         desc_layout,
                         use_dhwio,
                         groups);
        MPSGraphTensor* convWeightTensor = use_dhwio
            ? [mpsGraph transposeTensor:weightTensor permutation:@[ @2, @3, @4, @1, @0 ] name:nil]
            : weightTensor;
        gradInputTensor = [mpsGraph convolution3DDataGradientWithIncomingGradientTensor:gradOutputTensor
                                                                          weightsTensor:convWeightTensor
                                                                            outputShape:mps_input_shape
                                                           forwardConvolutionDescriptor:conv3dDescriptor_
                                                                                   name:nil];
      } else if (isDepthwiseConv) {
        MPSGraphDepthwiseConvolution3DOpDescriptor* depthWiseConv3dDescriptor_ =
            [[MPSGraphDepthwiseConvolution3DOpDescriptor new] autorelease];
        fill_depthwise_conv_desc(
            depthWiseConv3dDescriptor_, stride[1], stride[0], dilation[1], dilation[0], padding[1], padding[0]);
        MPSGraphTensor* weightTransposeTensor = [mpsGraph transposeTensor:weightTensor
                                                                dimension:-3
                                                            withDimension:-4
                                                                     name:nil];
        gradInputTensor =
            [mpsGraph depthwiseConvolution3DDataGradientWithIncomingGradientTensor:gradOutputTensor
                                                                     weightsTensor:weightTransposeTensor
                                                                       outputShape:mps_input_shape
                                                                        descriptor:depthWiseConv3dDescriptor_
                                                                              name:nil];
      } else {
        MPSGraphConvolution2DOpDescriptor* conv2dDescriptor_ = [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        fill_conv_desc(conv2dDescriptor_,
                       stride[1],
                       stride[0],
                       dilation[1],
                       dilation[0],
                       padding[1],
                       padding[0],
                       desc_layout,
                       false,
                       groups);

        gradInputTensor = [mpsGraph convolution2DDataGradientWithIncomingGradientTensor:gradOutputTensor
                                                                          weightsTensor:weightTensor
                                                                            outputShape:mps_input_shape
                                                           forwardConvolutionDescriptor:conv2dDescriptor_
                                                                                   name:nil];
      }

      if (transpose_grad_input) {
        MPSShape* to_nchw = is3DConv ? @[ @0, @4, @1, @2, @3 ] : @[ @0, @3, @1, @2 ];
        gradInputTensor = [mpsGraph transposeTensor:gradInputTensor permutation:to_nchw name:nil];
      }

      newCachedGraph->gradOutputTensor_ = gradOutputTensor;
      newCachedGraph->weightTensor_ = weightTensor;
      newCachedGraph->gradInputTensor_ = gradInputTensor;
    });

    const auto grad_out_for_graph =
        grad_input_c ? grad_output_t.contiguous() : materialize_for_conv(grad_output_t, desc_layout);
    auto gradOutputPlaceholder = make_conv_placeholder(cachedGraph->gradOutputTensor_, grad_out_for_graph, desc_layout);
    // MPSGraph conv miscomputes for non-dense (offset/gapped) weight views; gather instead of using the strided API.
    auto weightsPlaceholder =
        Placeholder(cachedGraph->weightTensor_, weight_t, nil, true, MPSDataTypeInvalid, /*useMPSStridedAPI=*/false);
    const auto& grad_input_out = grad_input_c ? *grad_input_c : grad_input_t;
    auto outputPlaceholder = grad_input_c || transpose_grad_input
        ? Placeholder(cachedGraph->gradInputTensor_, grad_input_out)
        : make_conv_placeholder(cachedGraph->gradInputTensor_, grad_input_t, desc_layout);

    auto feeds = dictionaryFromPlaceholders(gradOutputPlaceholder, weightsPlaceholder);
    runMPSGraph(stream, cachedGraph->graph(), feeds, outputPlaceholder);
  }
  if (grad_input_c) {
    grad_input_t.copy_(*grad_input_c);
  }
  return grad_input_t;
}

static Tensor mps_convolution_backward_weights(IntArrayRef weight_size,
                                               const Tensor& grad_output_t,
                                               const Tensor& input_t,
                                               IntArrayRef padding,
                                               IntArrayRef stride,
                                               IntArrayRef dilation,
                                               int64_t groups,
                                               bool bias_defined,
                                               at::MemoryFormat output_memory_format) {
  using namespace at::native::mps;
  using namespace mps;
  const bool is3DConv = input_t.dim() == 5;
  TORCH_CHECK(isFloatingType(grad_output_t.scalar_type()), "Convolution is supported only for Floating types");
  CheckedFrom c = "mps_convolution_backward_weights";
  constexpr auto kChannelsLast = at::MemoryFormat::ChannelsLast;
  constexpr auto kChannelsLast3d = at::MemoryFormat::ChannelsLast3d;
  constexpr auto kContiguous = at::MemoryFormat::Contiguous;
  // Half-precision WG regresses on NDHWC+DHWIO; force NCDHW+OIDHW.
  const bool half_precision_wg =
      grad_output_t.scalar_type() == at::kBFloat16 || grad_output_t.scalar_type() == at::kHalf;
  // Require BOTH inputs CL3d-packed; otherwise we'd permute the non-packed one each call.
  const bool use_dhwio = is3DConv && !half_precision_wg && is_packed_channels_last_3d(input_t) &&
      is_packed_channels_last_3d(grad_output_t) && conv3d_dhwio_is_beneficial(weight_size);
  const bool use_hwio = !is3DConv && (is_packed_channels_last_2d(input_t) || is_packed_channels_last_2d(grad_output_t));
  const auto desc_layout = use_dhwio ? kChannelsLast3d : use_hwio ? kChannelsLast : kContiguous;
  // grad_weight allocation: 2D follows the caller-supplied layout; 3D always
  // stays contiguous OIDHW (the graph already transposes DHWIO -> OIDHW).
  const bool allocate_grad_weight_cl = output_memory_format == kChannelsLast && !is3DConv;

  // MPSGraph's 2D and 3D convolution weight gradients go wrong once the batch
  // reaches 2^16 (#96225), so accumulate over batch chunks below that.
  constexpr int64_t kMaxBatch = std::numeric_limits<uint16_t>::max();
  if (input_t.size(0) > kMaxBatch) {
    const int64_t N = input_t.size(0);
    auto acc = at::zeros(weight_size, grad_output_t.options());
    for (int64_t i = 0; i < N; i += kMaxBatch) {
      int64_t end = std::min(i + kMaxBatch, N);
      acc += mps_convolution_backward_weights(weight_size,
                                              grad_output_t.narrow(0, i, end - i),
                                              input_t.narrow(0, i, end - i),
                                              padding,
                                              stride,
                                              dilation,
                                              groups,
                                              bias_defined,
                                              output_memory_format);
    }
    return acc;
  }

  // For uniformity with everything else, although it seems grad_weight
  // would be unambiguous too.
  TensorArg grad_output{grad_output_t, "grad_output", 1};
  TensorArg input{input_t, "input", 2};

  checkAllSameType(c, {grad_output, input});
  checkAllSameGPU(c, {grad_output, input});

  auto grad_weight_t = at::empty(
      weight_size, grad_output_t.options(), allocate_grad_weight_cl ? std::optional(kChannelsLast) : std::nullopt);

  TensorArg grad_weight{grad_weight_t, "result", 0};

  convolution_shape_check(c, input, grad_weight, grad_output, padding, stride, dilation, groups);

  // Derive from MPSCachedGraph
  struct CachedGraph : public MPSCachedGraph {
    CachedGraph(MPSGraph* graph) : MPSCachedGraph(graph) {}
    MPSGraphTensor* gradOutputTensor_ = nil;
    MPSGraphTensor* inputTensor_ = nil;
    MPSGraphTensor* gradWeightTensor_ = nil;
  };

  // Strided-API binding of a CL grad_weight is slow, and with packed NHWC feeds it asserts in
  // MPSNDArrayConvolutionA18.mm ("Weights tensor and ndArray input channel mismatch").
  std::optional<Tensor> grad_weight_c;
  if (allocate_grad_weight_cl) {
    grad_weight_c = at::empty_like(grad_weight_t, grad_weight_t.options().memory_format(MemoryFormat::Contiguous));
  }

  @autoreleasepool {
    MPSStream* stream = getCurrentMPSStream();

    // Under DHWIO the graph emits weight grad in DHWIO order; the op output
    // shape must match, and we transpose back to OIDHW after.
    MPSShape* mps_weight_shape = use_dhwio
        ? @[ @(weight_size[2]), @(weight_size[3]), @(weight_size[4]), @(weight_size[1]), @(weight_size[0]) ]
        : use_hwio ? @[ @(weight_size[2]), @(weight_size[3]), @(weight_size[1]), @(weight_size[0]) ]
                   : getMPSShape(weight_size);
    std::string key = fmt::format("mps_{}convolution_backward_weights:{}:{}:{}:{}:{}:{}:{}:{}",
                                  is3DConv ? "3d_" : "",
                                  getArrayRefString(stride),
                                  getArrayRefString(dilation),
                                  getArrayRefString(padding),
                                  groups,
                                  allocate_grad_weight_cl,
                                  use_dhwio,
                                  use_hwio,
                                  getTensorsStringKey({grad_output_t, input_t, grad_weight_t}));
    auto cachedGraph = LookUpOrCreateCachedGraph<CachedGraph>(key, [&](auto mpsGraph, auto newCachedGraph) {
      MPSShape* inputShape = getMPSShape(input_t, desc_layout);
      MPSShape* gradOutputShape = getMPSShape(grad_output_t, desc_layout);
      // For the non-CL path the depthwise heuristic inspects the OIHW weight shape.
      MPSShape* weight_shape_OIDHW = getMPSShape(weight_size);
      bool isDepthwiseConv = ((groups > 1 && (weight_shape_OIDHW[1].intValue == 1)) && inputShape.count >= 4 &&
                              weight_shape_OIDHW.count >= 4 && !use_hwio);

      MPSGraphTensor* gradOutputTensor =
          mpsGraphRankedPlaceHolder(mpsGraph, getMPSScalarType(grad_output_t), gradOutputShape);
      MPSGraphTensor* inputTensor = mpsGraphRankedPlaceHolder(mpsGraph, getMPSScalarType(input_t), inputShape);

      MPSGraphTensor* gradWeightTensor;
      if (is3DConv) {
        MPSGraphConvolution3DOpDescriptor* conv3dDescriptor_ = [[MPSGraphConvolution3DOpDescriptor new] autorelease];
        fill_conv3d_desc(conv3dDescriptor_,
                         stride[2],
                         stride[1],
                         stride[0],
                         dilation[2],
                         dilation[1],
                         dilation[0],
                         padding[2],
                         padding[1],
                         padding[0],
                         desc_layout,
                         use_dhwio,
                         groups);
        gradWeightTensor = [mpsGraph convolution3DWeightsGradientWithIncomingGradientTensor:gradOutputTensor
                                                                               sourceTensor:inputTensor
                                                                                outputShape:mps_weight_shape
                                                               forwardConvolutionDescriptor:conv3dDescriptor_
                                                                                       name:nil];
        if (use_dhwio) {
          gradWeightTensor = [mpsGraph transposeTensor:gradWeightTensor permutation:@[ @4, @3, @0, @1, @2 ] name:nil];
        }
      } else if (isDepthwiseConv) {
        MPSGraphDepthwiseConvolution3DOpDescriptor* depthWiseConv3dDescriptor_ =
            [[MPSGraphDepthwiseConvolution3DOpDescriptor new] autorelease];
        fill_depthwise_conv_desc(
            depthWiseConv3dDescriptor_, stride[1], stride[0], dilation[1], dilation[0], padding[1], padding[0]);
        NSNumber* outputFeatChannelDim = mps_weight_shape[0];
        MPSShape* weightShapeTranspose = @[ @1, outputFeatChannelDim, mps_weight_shape[2], mps_weight_shape[3] ];
        MPSGraphTensor* gradWeightTensorTranspose =
            [mpsGraph depthwiseConvolution3DWeightsGradientWithIncomingGradientTensor:gradOutputTensor
                                                                         sourceTensor:inputTensor
                                                                          outputShape:weightShapeTranspose
                                                                           descriptor:depthWiseConv3dDescriptor_
                                                                                 name:nil];
        gradWeightTensor = [mpsGraph transposeTensor:gradWeightTensorTranspose dimension:-3 withDimension:-4 name:nil];
      } else {
        MPSGraphConvolution2DOpDescriptor* conv2dDescriptor_ = [[MPSGraphConvolution2DOpDescriptor new] autorelease];
        fill_conv_desc(conv2dDescriptor_,
                       stride[1],
                       stride[0],
                       dilation[1],
                       dilation[0],
                       padding[1],
                       padding[0],
                       desc_layout,
                       use_hwio,
                       groups);

        gradWeightTensor = [mpsGraph convolution2DWeightsGradientWithIncomingGradientTensor:gradOutputTensor
                                                                               sourceTensor:inputTensor
                                                                                outputShape:mps_weight_shape
                                                               forwardConvolutionDescriptor:conv2dDescriptor_
                                                                                       name:nil];
        if (use_hwio) {
          gradWeightTensor = [mpsGraph transposeTensor:gradWeightTensor permutation:@[ @3, @2, @0, @1 ] name:nil];
        }
      }

      newCachedGraph->gradOutputTensor_ = gradOutputTensor;
      newCachedGraph->inputTensor_ = inputTensor;
      newCachedGraph->gradWeightTensor_ = gradWeightTensor;
    });

    const bool contig_feeds = grad_weight_c.has_value() && desc_layout == kContiguous;
    const auto grad_out_for_graph =
        contig_feeds ? grad_output_t.contiguous() : materialize_for_conv(grad_output_t, desc_layout);
    const auto input_for_graph = contig_feeds ? input_t.contiguous() : materialize_for_conv(input_t, desc_layout);
    auto gradOutputPlaceholder = make_conv_placeholder(cachedGraph->gradOutputTensor_, grad_out_for_graph, desc_layout);
    auto inputPlaceholder = make_conv_placeholder(cachedGraph->inputTensor_, input_for_graph, desc_layout);
    auto outputPlaceholder =
        Placeholder(cachedGraph->gradWeightTensor_, grad_weight_c ? *grad_weight_c : grad_weight_t);

    auto feeds = dictionaryFromPlaceholders(gradOutputPlaceholder, inputPlaceholder);
    runMPSGraph(stream, cachedGraph->graph(), feeds, outputPlaceholder);
  }

  if (grad_weight_c) {
    grad_weight_t.copy_(*grad_weight_c);
  }
  return grad_weight_t;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> mps_convolution_backward(const at::Tensor& input,
                                                                        const at::Tensor& grad_output,
                                                                        const at::Tensor& weight,
                                                                        IntArrayRef padding,
                                                                        IntArrayRef stride,
                                                                        IntArrayRef dilation,
                                                                        int64_t groups,
                                                                        std::array<bool, 3> output_mask) {
  Tensor grad_input, grad_weight, grad_bias;
  if (input.numel() == 0) {
    if (output_mask[0]) {
      grad_input = at::empty_like(input, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    }
    if (output_mask[1]) {
      grad_weight = at::zeros_like(weight, LEGACY_CONTIGUOUS_MEMORY_FORMAT);
    }
  } else {
    // Decide the layout once from input and weight; both gradients must share it.
    const auto memory_format = conv_backward_memory_format(input, weight);
    if (output_mask[0]) {
      grad_input = mps_convolution_backward_input(
          input.sizes(), grad_output, weight, padding, stride, dilation, groups, output_mask[2], memory_format);
    }
    if (output_mask[1]) {
      grad_weight = mps_convolution_backward_weights(
          weight.sizes(), grad_output, input, padding, stride, dilation, groups, output_mask[2], memory_format);
    }
  }

  return std::tuple<Tensor, Tensor, Tensor>{grad_input, grad_weight, grad_bias};
}

static Tensor mps_convolution_transpose_forward(const Tensor& grad_output,
                                                const Tensor& weight,
                                                IntArrayRef padding,
                                                IntArrayRef output_padding,
                                                IntArrayRef stride,
                                                IntArrayRef dilation,
                                                int64_t groups) {
  auto input_size =
      conv_input_size(grad_output.sizes(), weight.sizes(), padding, output_padding, stride, dilation, groups);
  const auto output_memory_format = conv_backward_memory_format(grad_output, weight);
  return mps_convolution_backward_input(
      input_size, grad_output, weight, padding, stride, dilation, groups, false, output_memory_format);
}

Tensor _mps_convolution_transpose(const Tensor& input_t,
                                  const Tensor& weight_t,
                                  IntArrayRef padding,
                                  IntArrayRef output_padding,
                                  IntArrayRef stride,
                                  IntArrayRef dilation,
                                  int64_t groups) {
  bool is_unsupported_3d_dtype =
      (input_t.dim() == 5 && (input_t.scalar_type() == kHalf || input_t.scalar_type() == kBFloat16));
  TORCH_CHECK(!is_unsupported_3d_dtype, "ConvTranspose 3D with BF16 or FP16 types is not supported on MPS");

  auto output_t =
      mps_convolution_transpose_forward(input_t, weight_t, padding, output_padding, stride, dilation, groups);
  return output_t;
}

static Tensor mps_convolution_transpose_backward_input(const Tensor& grad_output_t,
                                                       const Tensor& weight_t,
                                                       IntArrayRef padding,
                                                       IntArrayRef stride,
                                                       IntArrayRef dilation,
                                                       int64_t groups,
                                                       IntArrayRef input_shape) {
  return _mps_convolution_impl(grad_output_t, weight_t, std::nullopt, padding, stride, dilation, groups, input_shape);
}

static Tensor mps_convolution_transpose_backward_weight(IntArrayRef weight_size,
                                                        const Tensor& grad_output_t,
                                                        const Tensor& input_t,
                                                        IntArrayRef padding,
                                                        IntArrayRef stride,
                                                        IntArrayRef dilation,
                                                        int64_t groups) {
  const auto output_memory_format = conv_backward_memory_format(input_t, grad_output_t);
  return mps_convolution_backward_weights(
      weight_size, input_t, grad_output_t, padding, stride, dilation, groups, false, output_memory_format);
}

std::tuple<Tensor, Tensor> mps_convolution_transpose_backward(const Tensor& input,
                                                              const Tensor& grad_output,
                                                              const Tensor& weight,
                                                              IntArrayRef padding,
                                                              IntArrayRef output_padding,
                                                              IntArrayRef stride,
                                                              IntArrayRef dilation,
                                                              int64_t groups,
                                                              std::array<bool, 2> output_mask) {
  Tensor grad_input, grad_weight;
  if (output_mask[0]) {
    grad_input =
        mps_convolution_transpose_backward_input(grad_output, weight, padding, stride, dilation, groups, input.sizes());
  }
  if (output_mask[1]) {
    grad_weight = mps_convolution_transpose_backward_weight(
        weight.sizes(), grad_output, input, padding, stride, dilation, groups);
  }

  return std::tuple<Tensor, Tensor>{grad_input, grad_weight};
}

} // namespace at::native
