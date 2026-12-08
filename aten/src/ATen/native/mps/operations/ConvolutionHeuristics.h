#pragma once

#include <ATen/Tensor.h>
#include <ATen/native/mps/MetalShaderLibrary.h>
#include <ATen/native/mps/kernels/Conv2dDepthwise.h>
#include <ATen/native/mps/kernels/Conv2dGemm.h>
#include <ATen/native/mps/kernels/Conv2dGemv.h>
#include <ATen/native/mps/kernels/Conv2dGeneral.h>
#include <ATen/native/mps/kernels/Conv2dMma.h>
#include <ATen/native/mps/kernels/Conv2dReduce.h>
#include <ATen/native/mps/kernels/Conv2dStem.h>
#include <ATen/native/mps/kernels/Conv2dWinograd.h>
#include <ATen/native/mps/kernels/Convolution.h>

#include <cstdint>
#include <optional>
#include <string>

namespace at::native::mps {

struct Conv3dMppTile {
  int output_channels;
  int output_width;
  int output_height;
  int simdgroups;

  float cost(const Conv3DParams& params, int64_t groups, int64_t cores) const;
};

struct Conv3dSimdTile {
  int block_rows;
  int block_columns;
  int simdgroups_rows;
  int simdgroups_columns;

  MTLComputePipelineState_t pipeline_state(
      MetalShaderLibrary& library,
      const std::string& dtype,
      bool use_long_index) const;
};

Conv3dMppTile select_conv3d_mpp_tile(
    const Conv3DParams& params,
    int64_t groups);
Conv3dSimdTile select_conv3d_simd_tile(
    int64_t output_height,
    int64_t output_width,
    bool use_long_index);
bool conv3d_prefer_im2col(
    const Tensor& input,
    const Tensor& weight,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    int64_t groups,
    const Tensor& output);

// A forward conv2d as the planners and kernels see it: `input` and `output` are
// NCHW or channels-last contiguous.
struct Conv2dCall {
  const Conv2DParams& params;
  const Tensor& input;
  const Tensor& weight;
  const std::optional<Tensor>& bias_opt;
  const Tensor& output;
  int64_t groups;

  // The buffer bound as the bias: the input stands in when there is none.
  Tensor bias() const {
    return params.has_bias ? bias_opt->to(input.scalar_type()).contiguous()
                           : input;
  }
};

bool conv2d_m1pro_bfloat16(c10::ScalarType dtype);
bool conv2d_pointwise_reduce_wins(const Conv2dCall& call);
bool conv2d_stem_wins(const Conv2dCall& call);
bool conv2d_stem_wide_wins(const Conv2dCall& call);
bool conv2d_im2col_wins(const Conv2DParams& p, int64_t groups);
bool conv2d_pointwise_reads_strides(const Conv2DParams& p);
bool conv2d_direct_wins(const Conv2DParams& p);

struct Conv2dGemvPlan {
  int lanes; // per output
  int vector; // elements per load of a lane
};

struct Conv2dMmaPlan {
  int pixel_fragments; // fragments of 8 pixels per simdgroup
  int fragments; // fragments of 8 output channels per simdgroup
  bool folded = false; // conv2d_mma_folded
  bool channels_last = false;
  bool unguarded = false; // a block's activation loads in flight together
  bool two_blocks = false; // two channel blocks per step
  bool pixel_first = false; // the grid walks the pixel tiles first
};

struct Conv2dGemmPlan {
  int stride_w, taps_w, pad_w; // SW, KW, PAD of the instantiation
  int vector; // positions per sub-run of a lane (VEC)
  bool fragments16; // 16x16 cooperative fragments (16-bit on Apple10)
  bool channels_last;
  bool narrow; // blocks of kConv2dGemmNarrowOutputs output channels
  int64_t shift_w; // columns the "same" window starts into the input rows
  int64_t padded_width; // columns of the zero-padded input copy (0: none)
  int simd_m, simd_n, k_groups; // simdgroups by channels, positions and K
};

struct Conv2dFoldedPlan {
  int vector; // positions per sub-run of a lane (VEC)
  bool fragments16;
  bool channels_last;
  bool direct; // weights read in place, without the packing dispatch
  int simd_m, simd_n;
};

struct Conv2dPointwisePlan {
  int tiles; // position tiles per simdgroup (TILES)
  int simd_m, simd_n;
};

struct Conv2dWinogradPlan {
  int rows, columns; // output channels x 2x2 tiles of a threadgroup
  bool in_kernel = false; // conv2d_winograd_ik transforms the weights
  bool packed = false; // packed bfloat vector loads (Apple7)
  bool lean = false; // conv2d_winograd_ik32
  bool padded = false; // conv2d_winograd_pad copies the input first
  bool specialize_oihw = false;
};

bool conv2d_winograd_weights_in_place(
    const Conv2dCall& call,
    const Conv2dWinogradPlan& plan);

struct Conv2dDepthwisePlan {
  int taps; // K: square taps
  int stride_w; // S
  int columns, rows; // outputs per thread
  int lane_channels; // channels per channels-last lane (1 for NCHW)
  bool vectors; // conv2d_depthwise_nchw_vec
  bool channels_last;
  bool tiled = false; // conv2d_depthwise_nchw_rows for a single row too
};

// conv2d_simd's block: flattened positions x output channels.
struct Conv2dSimdTile {
  int rows, columns;
};

// The plan of a route, or none when another route serves the call.
std::optional<Conv2dGemvPlan> plan_conv2d_gemv(
    const Tensor& input,
    const Tensor& weight);
std::optional<Conv2dMmaPlan> plan_conv2d_mma(const Conv2dCall& call);
std::optional<Conv2dGemmPlan> plan_conv2d_gemm(const Conv2dCall& call);
std::optional<Conv2dFoldedPlan> plan_conv2d_folded(const Conv2dCall& call);
std::optional<Conv2dPointwisePlan> plan_conv2d_pointwise(
    const Conv2dCall& call);
std::optional<Conv2dWinogradPlan> plan_conv2d_winograd(const Conv2dCall& call);
std::optional<Conv2dDepthwisePlan> plan_conv2d_depthwise(
    const Conv2dCall& call);
Conv2dSimdTile conv2d_simd_tile(const Conv2DParams& p, int64_t groups);

// A fp32 channels-last 1x1 product of few outputs and many inputs runs faster
// with the channels as the GEMM's rows, into a transposed copy of the output.
constexpr int64_t kPointwiseTransposedMaxOutputs32 = 256;
constexpr int64_t kPointwiseTransposedMinInputs32 = 512;
constexpr int64_t kPointwiseTransposedMinPositions32 = 1024;

// conv2d_direct takes strips of kConv2dDirectColumns columns per thread from
// this many threads on; below, one column per thread keeps the grid full.
constexpr int64_t kConv2dDirectMinStripThreads = 32768;

} // namespace at::native::mps
