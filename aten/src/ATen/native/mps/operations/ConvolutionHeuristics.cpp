#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/operations/ConvolutionHeuristics.h>
#include <c10/metal/common.h>

#include <algorithm>
#include <limits>
#include <optional>

namespace at::native::mps {

// Estimate padded work adjusted for staging efficiency and device occupancy.
// Lower-cost tiles do less wasted work while keeping enough threadgroups active.
float Conv3dMppTile::cost(const Conv3DParams& params, int64_t groups, int64_t cores) const {
  constexpr float kOccupancyFill = 300.0f;
  constexpr float kSimdgroupOverhead = 8.0f;
  constexpr float kOutputChannelOverhead = 90.0f;
  constexpr float kWeightLoadCost = 0.15f;
  constexpr float kStagingOverhead = 0.4f;

  const auto& conv2d = params.conv2d;
  const auto output_channel_tiles =
      c10::metal::ceil_div(int64_t(conv2d.C_out_per_group), int64_t(output_channels));
  const auto width_tiles = c10::metal::ceil_div(int64_t(conv2d.outW), int64_t(output_width));
  const auto height_tiles = c10::metal::ceil_div(int64_t(conv2d.outH), int64_t(output_height));
  const auto threadgroups =
      int64_t(output_channel_tiles) * groups * width_tiles * height_tiles * conv2d.N * params.outD;
  const auto kernel_elements = params.kD * conv2d.kH * conv2d.kW;
  const auto padded_output = float(threadgroups) * output_channels * output_width * output_height;

  const auto outputs_per_simdgroup = float(output_width * output_height) / simdgroups;
  const auto input_tile_width =
      int64_t(output_width - 1) * conv2d.sW + (conv2d.kW - 1) * conv2d.dW + 1;
  const auto input_tile_height =
      int64_t(output_height - 1) * conv2d.sH + (conv2d.kH - 1) * conv2d.dH + 1;
  const auto staging_ratio = float(output_width * output_height) /
      (float(input_tile_width * input_tile_height) + kWeightLoadCost * output_channels * kernel_elements);
  const auto tile_efficiency = outputs_per_simdgroup / (outputs_per_simdgroup + kSimdgroupOverhead) *
      (output_channels / (output_channels + kOutputChannelOverhead)) *
      (staging_ratio / (staging_ratio + kStagingOverhead));
  const auto device_utilization = float(threadgroups) / (threadgroups + cores * kOccupancyFill);
  return padded_output / (tile_efficiency * device_utilization);
}

Conv3dMppTile select_conv3d_mpp_tile(const Conv3DParams& params, int64_t groups) {
  static const int64_t cores = []() {
    const unsigned device_cores = at::mps::MPSDevice::getInstance()->getCoreCount();
    return device_cores > 0 ? static_cast<int64_t>(device_cores) : 16;
  }();
  // Keep in sync with INSTANTIATE_CONV3D_MPP_TILES in Convolution.metal.
  const Conv3dMppTile candidates[] = {
      {.output_channels = 32, .output_width = 8, .output_height = 8, .simdgroups = 2},
      {.output_channels = 32, .output_width = 16, .output_height = 8, .simdgroups = 4},
      {.output_channels = 64, .output_width = 8, .output_height = 8, .simdgroups = 2},
      {.output_channels = 64, .output_width = 16, .output_height = 8, .simdgroups = 4},
      {.output_channels = 128, .output_width = 8, .output_height = 8, .simdgroups = 4},
  };
  auto best_tile = candidates[0];
  auto best_cost = std::numeric_limits<float>::max();
  for (const auto& candidate : candidates) {
    const auto candidate_cost = candidate.cost(params, groups, cores);
    if (candidate_cost < best_cost) {
      best_cost = candidate_cost;
      best_tile = candidate;
    }
  }
  return best_tile;
}

Conv3dSimdTile select_conv3d_simd_tile(int64_t output_height, int64_t output_width, bool use_long_index) {
  if (use_long_index) {
    return {.block_rows = 64, .block_columns = 64, .simdgroups_rows = 2, .simdgroups_columns = 2};
  }
  if (output_height * output_width < 48) {
    return {.block_rows = 32, .block_columns = 64, .simdgroups_rows = 1, .simdgroups_columns = 2};
  }
  return {.block_rows = 64, .block_columns = 64, .simdgroups_rows = 2, .simdgroups_columns = 2};
}

// Materializing im2col only wins for patch embeddings and occupancy-starved
// single-batch convolutions with a large reduction.
bool conv3d_prefer_im2col(const Tensor& input,
                          const Tensor& weight,
                          IntArrayRef stride,
                          IntArrayRef padding,
                          IntArrayRef dilation,
                          int64_t groups,
                          const Tensor& output) {
  if (groups != 1 || dilation[0] != 1 || dilation[1] != 1 || dilation[2] != 1) {
    return false;
  }
  const int64_t kernel_depth = weight.size(2);
  const int64_t kernel_height = weight.size(3);
  const int64_t kernel_width = weight.size(4);
  const int64_t reduction_size = weight.size(1) * kernel_depth * kernel_height * kernel_width;

  // The long-indexed direct kernel owns oversized planes, and the im2col
  // matrix must fit MPSGraph's int32 element limit.
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  const int64_t output_positions = output.size(0) * output.size(2) * output.size(3) * output.size(4);
  if (input.size(1) * input.size(3) * input.size(4) > kInt32Max ||
      output.size(1) * output.size(3) * output.size(4) > kInt32Max ||
      output_positions > kInt32Max / std::max<int64_t>(reduction_size, 1)) {
    return false;
  }
  const bool patch_embedding = padding[0] == 0 && padding[1] == 0 && padding[2] == 0 &&
      stride[0] == kernel_depth && stride[1] == kernel_height && stride[2] == kernel_width;
  if (patch_embedding) {
    return reduction_size >= 256;
  }
  const int64_t output_volume = output.size(2) * output.size(3) * output.size(4);
  return input.scalar_type() == kFloat && input.size(0) == 1 && output_volume <= 256 && reduction_size >= 4096;
}

namespace {

// Keep in sync with INSTANTIATE_CONV2D_GEMM_LAYOUT in Convolution.metal.
bool conv2d_gemm_variant(int stride_w, int taps_w) {
  return stride_w == 1 ? taps_w <= 3 || taps_w == 5 || taps_w == 7
                       : stride_w == 2 && (taps_w == 1 || taps_w == 3 || taps_w == 7);
}

// Grids under this many simdgroups per core split K over a threadgroup's simdgroups.
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
constexpr int64_t kConv2dGemmSimdgroupsPerCore = 32;
constexpr int64_t kConv2dGemmMaxKGroups = kConv2dGemmMaxSimdgroups / 2;
constexpr int kConv2dGemmNhwcSimdgroupsApple10 = 2;
// Fewer input channels than half a chunk are mostly padding: such stems fold their taps into K.
constexpr int64_t kConv2dGemmStemInputs = kConv2dGemmChunk / 2;

// 2x2 output tiles of an image on the Winograd kernels.
int64_t conv2d_winograd_tiles(const Conv2DParams& p) {
  using c10::metal::ceil_div;
  return ceil_div(int64_t(p.outH), int64_t(kConv2dWinogradOutTile)) *
      ceil_div(int64_t(p.outW), int64_t(kConv2dWinogradOutTile));
}

bool conv2d_channels_last(const Tensor& input, const Tensor& output) {
  return input.is_contiguous(MemoryFormat::ChannelsLast) && output.is_contiguous(MemoryFormat::ChannelsLast) &&
      !input.is_contiguous() && !output.is_contiguous();
}

// Queried once: a message to the device per conv shows on 3 us products.
struct ConvGpu {
  bool mpp, apple9, apple10, m1pro, m2, m4;
  int64_t cores;
};

// The M1 and M2 families share the simdgroup-matrix lane layout used by conv2d_mma.
const ConvGpu& conv_gpu() {
  static const ConvGpu gpu = [] {
    const auto name = at::mps::MPSDevice::getInstance()->getName();
    return ConvGpu{
        .mpp = at::mps::has_mpp(),
        .apple9 = at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_9_PLUS),
        .apple10 = at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_10_PLUS),
        // A bare "Apple M1" prefix would also match a hypothetical "Apple M10".
        .m1pro = name == "Apple M1" || name.starts_with("Apple M1 ") || name == "Apple M2" ||
            name.starts_with("Apple M2 "),
        .m2 = name == "Apple M2",
        .m4 = name == "Apple M4",
        .cores = static_cast<int64_t>(at::mps::MPSDevice::getInstance()->getCoreCount())};
  }();
  return gpu;
}

bool conv2d_winograd_wins(const Conv2DParams& p, c10::ScalarType dt, int64_t groups) {
  const bool shape = p.kH == 3 && p.kW == 3 && p.sH == 1 && p.sW == 1 && p.dH == 1 && p.dW == 1 && groups == 1 &&
      p.padH == p.padW && p.padH <= 1;
  return shape && (dt == kFloat || !conv_gpu().apple10);
}

bool conv2d_stem(const Conv2DParams& p, int64_t groups) {
  return groups == 1 && p.C_in_per_group < kConv2dGemmStemInputs && (p.kH > 1 || p.kW > 1);
}

// Non-overlapping unpadded windows (patch embeddings): their im2col is a plain copy.
bool conv2d_patches(const Conv2DParams& p) {
  return p.padH == 0 && p.padW == 0 && p.dH == 1 && p.dW == 1 && p.sH >= p.kH && p.sW >= p.kW;
}

// The folded kernel regathers activations per output block: past this many runs (blocks x chunks) per tile im2col
// and a GEMM win.
constexpr int64_t kConv2dFoldedMaxRuns = 24;
constexpr int64_t kConv2dFoldedMaxRunsNhwc = 4;
// Apple9: more runs pay off, and channels-last up to this many output blocks.
constexpr int64_t kConv2dFoldedMaxRunsApple9 = 64;
constexpr int64_t kConv2dFoldedMaxBlocksNhwcApple9 = 4;

// conv2d_gemm_pointwise wins memory-bound NCHW 1x1 products: streams past the cache, few FLOP per byte moved, more
// than one GEMM K step.
constexpr int64_t kConv2dPointwiseGemmStep = 64;
constexpr int64_t kConv2dPointwiseMinOutputs = 128;
constexpr int64_t kConv2dPointwiseFlopPerByte = 160;
constexpr int64_t kConv2dPointwiseStreamBytes = int64_t{40} << 20;
constexpr int kConv2dPointwiseBlocks = 4; // output channel blocks per threadgroup

// 32-bit element offsets and float-reciprocal divisions bound the extents (implicit_gemm::divide).
bool conv2d_gemm_indexable(const Conv2DParams& p, int64_t groups, int64_t input_width) {
  using c10::metal::round_up;
  const int64_t input = int64_t(p.N) * p.C_in * p.H * input_width;
  const int64_t output = int64_t(p.N) * p.C_out * p.outH * p.outW;
  // Whole chunk pairs by whole blocks per tap, and the channels-last zeros.
  const int64_t packed = groups * p.kH * p.kW * round_up(int64_t(p.C_in_per_group), int64_t(2 * kConv2dGemmChunk)) *
      round_up(int64_t(p.C_out_per_group), int64_t(kConv2dGemmTile));
  return input <= kInt32Max && output <= kInt32Max && packed <= kInt32Max / 2 &&
      std::max<int64_t>({p.N, p.outH, groups}) < kConv2dGemmMaxQuotient;
}

} // namespace

bool conv2d_m1pro_bfloat16(c10::ScalarType dtype) {
  return dtype == kBFloat16 && conv_gpu().m1pro;
}

// Thresholds of the dense 3x3 stride-1 routes, fitted per device and layout against MPS.
struct Conv2dWinogradTuning {
  int64_t lean_tiles = 25; // lean kernel from this many 2x2 image tiles
  int64_t lean_groups; // and this many 32 outputs x 32 tiles groups
  int64_t fused32_products = 0; // 32 outputs x 16 tiles on maps under 49 tiles of this many channel products (0: never)
  int64_t in_place_bytes = 0; // the lean kernel reads channels-last weights of this many bytes ...
  int64_t in_place_tiles = 0; // ... on grids of at most this many 2x2 image tiles in place, not repacked (0: never)
};

static Conv2dWinogradTuning conv2d_winograd_tuning(bool channels_last) {
  constexpr int64_t kMiB = 1 << 20; // bytes
  using Tuning = Conv2dWinogradTuning;
  if (conv_gpu().m2) {
    return channels_last
        ? Tuning{.lean_groups = 12, .fused32_products = 500000, .in_place_bytes = kMiB, .in_place_tiles = 169}
        : Tuning{.lean_groups = 9, .fused32_products = 65536};
  }
  return channels_last ? Tuning{.lean_groups = 16, .in_place_bytes = kMiB, .in_place_tiles = 64}
                       : Tuning{.lean_groups = 32};
}

// Copying channels-last weights to OIHW costs more than their strided loads on small maps: under kInPlacePixels
// pixels on Apple9, few tiles of heavy weights for the lean kernel.
bool conv2d_winograd_weights_in_place(const Conv2dCall& call, const Conv2dWinogradPlan& plan) {
  constexpr int64_t kInPlacePixels = 8192;
  // The specialized M4 kernel recovers the compact OIHW copy on smaller maps.
  constexpr int64_t kM4InPlacePixels = 4096, kM4RepackBytes = 4 << 20;
  const auto& p = call.params;
  const auto tuning = conv2d_winograd_tuning(true);
  const int64_t tiles = conv2d_winograd_tiles(p);
  const bool compact = plan.specialize_oihw && int64_t(call.weight.nbytes()) <= kM4RepackBytes;
  return plan.lean ? tuning.in_place_tiles > 0 && int64_t(call.weight.nbytes()) >= tuning.in_place_bytes &&
          tiles <= tuning.in_place_tiles
                   : int64_t(p.H) * p.W < (compact ? kM4InPlacePixels : kInPlacePixels);
}

// A single-output 1x1 over a large image is a streaming reduction, which the matrix units tile poorly.
bool conv2d_pointwise_reduce_wins(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  constexpr int64_t kMinPositions = 4096; // output positions of a large image
  const bool shape = conv2d_m1pro_bfloat16(input.scalar_type()) && groups == 1 && p.N == 1 && p.kH == 1 && p.kW == 1 &&
      p.sH == 1 && p.sW == 1 && p.padH == 0 && p.padW == 0 && p.C_out == 1 && p.C_in <= kConv2dReduceMaxChannels &&
      int64_t(p.outH) * p.outW >= kMinPositions && output.is_contiguous();
  if (!shape) {
    return false;
  }
  if (input.is_contiguous()) {
    return true;
  }
  const int64_t lanes = p.C_in / kConv2dReduceVector;
  return input.is_contiguous(MemoryFormat::ChannelsLast) && p.C_in % kConv2dReduceVector == 0 &&
      (lanes & (lanes - 1)) == 0;
}

// An output gets kLaneTarget / O lanes: a power of two, no more than the vectors of a row.
std::optional<Conv2dGemvPlan> plan_conv2d_gemv(const Tensor& input, const Tensor& weight) {
  constexpr int64_t kLaneTarget = 16384;
  constexpr int kMinLanes = 4; // of an output, doubling up to ...
  constexpr int kMaxLanes = kConv2dGemvThreads; // ... a whole threadgroup
  const int64_t batch = input.size(0), inputs = input.size(1), outputs = weight.size(0);
  const bool rows = input.stride(1) == 1 && (batch == 1 || input.stride(0) == inputs) && weight.stride(1) == 1 &&
      (outputs == 1 || weight.stride(0) == inputs);
  if (!conv2d_m1pro_bfloat16(input.scalar_type()) || weight.scalar_type() != input.scalar_type() || !rows ||
      inputs > kInt32Max || outputs > kInt32Max) {
    return std::nullopt;
  }
  constexpr int wide = kConv2dGemvVector;
  const bool aligned = inputs % wide == 0 && input.storage_offset() % wide == 0 && weight.storage_offset() % wide == 0;
  const int vector = aligned ? wide : 1;
  const int64_t vectors = c10::metal::ceil_div(inputs, int64_t(vector));
  int lanes = kMinLanes;
  while (lanes < kMaxLanes && 2 * lanes * outputs <= kLaneTarget && lanes < vectors) {
    lanes *= 2;
  }
  return Conv2dGemvPlan{.lanes = lanes, .vector = vector};
}

// M2: stores to NCHW planes from 512 KB run 2-3x slower once their memory was freed and handed out again.
constexpr int64_t kM2LargePlanePixels = 262144;

// 3-channel 3x3 stems on MPS's SIMT layout: stride 1 on the M2's large planes, small unpadded stride-2 ones.
bool conv2d_stem_wide_wins(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  constexpr int64_t kStemWideMaxOutputs = 32; // stride 2: past these outputs ...
  constexpr int64_t kStemWideMaxPixels = 65536; // ... or output pixels the folded kernel ties or wins
  const int64_t pixels = int64_t(p.outH) * p.outW;
  const bool stride1 = conv_gpu().m2 && p.sH == 1 && p.sW == 1 && p.padH == 1 && p.padW == 1 &&
      pixels >= kM2LargePlanePixels;
  const bool stride2 = p.sH == 2 && p.sW == 2 && p.padH == 0 && p.padW == 0 && p.C_out <= kStemWideMaxOutputs &&
      pixels <= kStemWideMaxPixels;
  return conv2d_m1pro_bfloat16(input.scalar_type()) && groups == 1 && p.N == 1 && p.C_in == 3 && p.kH == 3 &&
      p.kW == 3 && p.dH == 1 && p.dW == 1 && (stride1 || stride2) && input.is_contiguous() && output.is_contiguous() &&
      input.numel() < kInt32Max && output.numel() < kInt32Max;
}

// One-channel 3x3 stride-2 stems store straight from registers on the SIMT kernel.
bool conv2d_stem_wins(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  return conv2d_m1pro_bfloat16(input.scalar_type()) && groups == 1 && p.N == 1 && p.C_in == 1 && p.kH == 3 &&
      p.kW == 3 && p.sH == 2 && p.sW == 2 && p.dH == 1 && p.dW == 1 && p.padH == p.padW && p.padH >= 0 &&
      p.padH <= 1 && input.is_contiguous() && output.is_contiguous() && input.numel() < kInt32Max &&
      output.numel() < kInt32Max;
}

// Grids up to this many simdgroups are latency bound: they load unguarded and, on square NCHW tiles, take two
// channel blocks per step.
constexpr int64_t kConv2dMmaLatencyBoundSimdgroups = 4096;

static bool conv2d_mma_unguarded(const Conv2DParams& p, int64_t simdgroups) {
  return (p.kH == 1 && p.kW == 1) || simdgroups <= kConv2dMmaLatencyBoundSimdgroups;
}

// conv2d_mma (MPS's A14): 1x1, 2x2 and strided 3x3 products over multiples of 8 input channels, on the largest tile
// that keeps kTargetSimdgroups in flight. conv2d_mma_folded (MPS's PreG13): up to kFoldedMaxInputs input channels.
std::optional<Conv2dMmaPlan> plan_conv2d_mma(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  constexpr int64_t kFragment = kConv2dMmaFragment, kMinOutputs = kFragment; // one fragment of outputs
  constexpr int64_t kTargetSimdgroups = 192;
  constexpr int64_t kWideChannels = 384; // 32-pixel tiles measure faster from this many input channels on ...
  constexpr int64_t kHugeMapPixels = 131072; // ... or on maps of this many pixels ...
  constexpr int64_t kHugeMapChannels = 128; // ... over this many input channels
  constexpr int64_t kWideOutputs = 32; // 32-channel tiles from this many outputs on
  constexpr int64_t kFoldedMaxInputs = 4;
  constexpr int64_t kFoldedWideOutputs = 17; // the folded kernel's 32-channel tiles: past 16 outputs
  // Patch embeddings of 32x32 over 3 channels reduce over 3072 values.
  constexpr int64_t kFoldedMaxReduction = 8192;
  constexpr int64_t kFoldedMaxExtent = 16384;
  const bool nchw = input.is_contiguous() && output.is_contiguous();
  const bool channels_last = input.is_contiguous(MemoryFormat::ChannelsLast) &&
      output.is_contiguous(MemoryFormat::ChannelsLast) && !nchw;
  const int64_t positions = int64_t(p.outH) * p.outW;
  const bool shape = conv2d_m1pro_bfloat16(input.scalar_type()) && groups == 1 && p.N == 1 && p.kH == p.kW &&
      p.sH == p.sW && p.dH == 1 && p.dW == 1 && p.padH == p.padW && p.padH >= 0 && (nchw || channels_last) &&
      input.numel() < kInt32Max && output.numel() < kInt32Max && positions < kInt32Max / kFragment;
  if (!shape) {
    return std::nullopt;
  }
  const bool window = ((p.kH == 1 || p.kH == 2) && p.padH == 0) || (p.kH == 3 && p.sH >= 2);
  // MPS runs a 1x1 product at a single output position as a matrix-vector product.
  const bool single_position = p.kH == 1 && positions == 1;
  if (p.C_in % kFragment == 0 && window && p.C_out >= kMinOutputs && !single_position &&
      (nchw || input.storage_offset() % 2 == 0)) {
    // The M2's slow stores to large NCHW planes suffer least on 2x2 tiles walked pixel first.
    if (conv_gpu().m2 && nchw && positions >= kM2LargePlanePixels) {
      return Conv2dMmaPlan{.pixel_fragments = 2, .fragments = 2, .pixel_first = true};
    }
    const bool wide_pixels = p.C_in >= kWideChannels || (positions >= kHugeMapPixels && p.C_in >= kHugeMapChannels);
    // Keep in sync with INSTANTIATE_CONV2D_MMA in Convolution.metal.
    for (const auto [pixel_fragments, fragments] : {std::pair{4, 4}, {2, 4}, {2, 2}}) {
      if ((pixel_fragments == 4 && !wide_pixels) || (fragments == 4 && p.C_out < kWideOutputs)) {
        continue;
      }
      const int64_t simdgroups = c10::metal::ceil_div(positions, kFragment * pixel_fragments) *
          c10::metal::ceil_div(int64_t(p.C_out), kFragment * fragments);
      if (simdgroups >= kTargetSimdgroups) {
        return Conv2dMmaPlan{.pixel_fragments = pixel_fragments,
                             .fragments = fragments,
                             .channels_last = !nchw,
                             .unguarded = conv2d_mma_unguarded(p, simdgroups),
                             .two_blocks = nchw && pixel_fragments == fragments &&
                                 simdgroups <= kConv2dMmaLatencyBoundSimdgroups};
      }
    }
    const int64_t simdgroups =
        c10::metal::ceil_div(positions, 2 * kFragment) * c10::metal::ceil_div(int64_t(p.C_out), 2 * kFragment);
    return Conv2dMmaPlan{.pixel_fragments = 2,
                         .fragments = 2,
                         .channels_last = !nchw,
                         .unguarded = conv2d_mma_unguarded(p, simdgroups),
                         .two_blocks = nchw && simdgroups <= kConv2dMmaLatencyBoundSimdgroups};
  }
  if (p.C_in <= kFoldedMaxInputs && int64_t(p.C_in) * p.kH * p.kW <= kFoldedMaxReduction &&
      std::max(p.H, p.W) <= kFoldedMaxExtent) {
    return Conv2dMmaPlan{
        .pixel_fragments = 2,
        .fragments = p.C_out >= kFoldedWideOutputs ? 4 : 2,
        .folded = true,
        .channels_last = !nchw};
  }
  return std::nullopt;
}

std::optional<Conv2dFoldedPlan> plan_conv2d_folded(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  using c10::metal::ceil_div;
  using c10::metal::round_up;
  const auto dt = input.scalar_type();
  const bool nchw = output.is_contiguous();
  const bool apple10 = conv_gpu().apple10;
  const bool gpu = conv_gpu().mpp && conv_gpu().apple9 && (dt == kHalf || dt == kBFloat16);
  // Before Apple10 a 1x1 of few input channels folds too: its chunk is mostly padding like a stem's.
  const int64_t pointwise_inputs = nchw ? kConv2dGemmChunk + 1 : kConv2dGemmStemInputs;
  const bool pointwise = !apple10 && groups == 1 && p.kH == 1 && p.kW == 1 && p.C_in_per_group < pointwise_inputs;
  const bool stem = conv2d_stem(p, groups) || pointwise;
  if (!gpu || !stem || !(nchw || output.is_contiguous(MemoryFormat::ChannelsLast))) {
    return std::nullopt;
  }
  const int64_t chunks = ceil_div(int64_t(p.C_in) * p.kH * p.kW, int64_t(kConv2dGemmChunk));
  const int64_t blocks = ceil_div(int64_t(p.C_out), int64_t(kConv2dGemmTile));
  constexpr int64_t half = kConv2dGemmLanePositions / 2;
  const auto waste = [&](int64_t vector) { return round_up(int64_t(p.outW), vector) - p.outW; };
  const bool halves = p.outW < kConv2dGemmLanePositions || waste(kConv2dGemmLanePositions) - waste(half) >= half;
  const int64_t vector = halves ? half : kConv2dGemmLanePositions;
  // Position indices are int32.
  const int64_t positions = int64_t(p.N) * p.outH * round_up(int64_t(p.outW), vector);
  const bool crowded = apple10 ? conv2d_patches(p) || blocks * chunks > (nchw ? kConv2dFoldedMaxRuns : kConv2dFoldedMaxRunsNhwc)
                               : blocks * chunks > kConv2dFoldedMaxRunsApple9 ||
          (!nchw && blocks > kConv2dFoldedMaxBlocksNhwcApple9);
  const bool im2col = chunks > 1 && crowded;
  // The kernel splits K indices into channels and taps by division too.
  const bool indexable =
      conv2d_gemm_indexable(p, groups, p.W) && int64_t(p.C_in) * p.kH * p.kW < kConv2dGemmMaxQuotient;
  if (im2col || !indexable || positions > kInt32Max) {
    return std::nullopt;
  }
  // Keep in sync with INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT in Convolution.metal.
  return Conv2dFoldedPlan{.vector = int(vector),
                          .fragments16 = conv_gpu().apple10,
                          .channels_last = !nchw,
                          .direct = !apple10 && chunks == 1,
                          .simd_m = 1,
                          .simd_n = kConv2dGemmSimdgroups};
}

std::optional<Conv2dPointwisePlan> plan_conv2d_pointwise(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  const auto dt = input.scalar_type();
  const int64_t plane = int64_t(p.H) * p.W;
  constexpr int64_t line = 2 * kConv2dGemmTile; // elements of a 128-byte cache line
  const bool gpu = conv_gpu().mpp && conv_gpu().apple10 && (dt == kHalf || dt == kBFloat16);
  const bool shape = p.kH == 1 && p.kW == 1 && p.sH == 1 && p.sW == 1 && p.padH == 0 && p.padW == 0 && groups == 1 &&
      p.C_in % kConv2dPointwiseStep == 0 && p.C_out % kConv2dGemmTile == 0 && plane % line == 0 &&
      conv2d_gemm_indexable(p, groups, p.W);
  const bool memory = input.is_contiguous() && output.is_contiguous() && weight.is_contiguous() &&
      input.storage_offset() % line == 0 && output.storage_offset() % line == 0 &&
      weight.storage_offset() % kConv2dGemmLanePositions == 0;
  if (!gpu || !shape || !memory) {
    return std::nullopt;
  }
  // Line pairs up to kConv2dPointwisePairSteps steps of a tile; past that, single tiles in threadgroups of 4 x 8.
  const bool pairs = p.C_in <= kConv2dPointwiseStep * kConv2dPointwisePairSteps;
  const int64_t bytes = int64_t(p.N) * plane * (p.C_in + p.C_out) * static_cast<int64_t>(c10::elementSize(dt));
  const bool memory_bound = bytes >= kConv2dPointwiseStreamBytes &&
      int64_t(p.C_in) * p.C_out <= kConv2dPointwiseFlopPerByte * (p.C_in + p.C_out);
  if (p.C_in <= kConv2dPointwiseGemmStep || p.C_out < kConv2dPointwiseMinOutputs || !memory_bound) {
    return std::nullopt;
  }
  return Conv2dPointwisePlan{.tiles = pairs ? 2 : 1,
                             .simd_m = kConv2dPointwiseBlocks,
                             .simd_n = pairs ? 1 : kConv2dPointwiseMaxSimdgroups / kConv2dPointwiseBlocks};
}

std::optional<Conv2dGemmPlan> plan_conv2d_gemm(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  using c10::metal::ceil_div;
  using c10::metal::round_up;
  const auto dt = input.scalar_type();
  const bool nchw = input.is_contiguous() && output.is_contiguous();
  const bool nhwc = conv2d_channels_last(input, output);
  if (!conv_gpu().mpp || !(dt == kHalf || dt == kBFloat16 || dt == kFloat) || !(nchw || nhwc)) {
    return std::nullopt;
  }
  // One kernel per (stride, taps) at "same" padding; single-output groups, Winograd shapes and stems go elsewhere.
  const int same = (p.kW - 1) / 2;
  const bool shape = !conv2d_direct_wins(p) && p.dW == 1 && p.padW <= same && conv2d_gemm_variant(p.sW, p.kW);
  if (!shape || conv2d_winograd_wins(p, dt, groups) || conv2d_stem(p, groups)) {
    return std::nullopt;
  }
  const bool fragments16 = dt != kFloat && conv_gpu().apple10;
  Conv2dGemmPlan plan{.stride_w = p.sW,
                      .taps_w = p.kW,
                      .pad_w = same,
                      .vector = kConv2dGemmLanePositions,
                      .fragments16 = fragments16,
                      .channels_last = nhwc,
                      .narrow = false,
                      .shift_w = same - p.padW,
                      .padded_width = 0,
                      .simd_m = 1,
                      .simd_n = kConv2dGemmSimdgroups,
                      .k_groups = 1};
  if (nhwc) {
    // A lane loads 8 consecutive channels of a pixel as one vector.
    const int64_t channel_align = kConv2dGemmLanePositions;
    const bool aligned = p.C_in % channel_align == 0 && p.C_in_per_group % channel_align == 0 &&
        input.storage_offset() % channel_align == 0;
    if (!aligned) {
      return std::nullopt;
    }
    plan.vector = kConv2dGemmNhwcPositions;
  } else {
    // Half-lane sub-runs for narrow rows, and when they save half a lane of rounding.
    constexpr int64_t half = kConv2dGemmLanePositions / 2;
    const auto waste = [&](int64_t vector) { return round_up(int64_t(p.outW), vector) - p.outW; };
    if (p.outW < kConv2dGemmLanePositions || waste(kConv2dGemmLanePositions) - waste(half) >= half) {
      plan.vector = half;
    }
  }
  // Narrow blocks waste less of a block at most half full: any ragged group channels-last, single-block groups NCHW.
  const int64_t narrow_outputs = round_up(int64_t(p.C_out_per_group), int64_t(kConv2dGemmNarrowOutputs));
  // Before Apple10 the 16-bit narrow blocks run in 8x8 fragments.
  const bool narrow8 = conv_gpu().apple9 && !conv_gpu().apple10 && dt != kFloat;
  plan.narrow = (fragments16 || narrow8) &&
      (nhwc ? narrow_outputs < round_up(int64_t(p.C_out_per_group), int64_t(kConv2dGemmTile))
            : narrow_outputs == kConv2dGemmNarrowOutputs);
  // Rows narrower than one sub-run's window are read from a zero-padded copy.
  const int64_t window = (std::max<int64_t>(p.outW, plan.vector) - 1) * p.sW + p.kW - 2 * same;
  if (plan.shift_w + window > p.W) {
    plan.padded_width = plan.shift_w + window;
  }
  // Position indices are int32.
  const int64_t positions = int64_t(p.N) * p.outH * round_up(int64_t(p.outW), int64_t(plan.vector));
  const bool indexable = conv2d_gemm_indexable(p, groups, plan.padded_width > 0 ? plan.padded_width : p.W);
  if (!indexable || positions > kInt32Max) {
    return std::nullopt;
  }
  const int64_t cores = conv_gpu().cores;
  const int64_t output_blocks =
      ceil_div(int64_t(p.C_out_per_group), int64_t(plan.narrow ? kConv2dGemmNarrowOutputs : kConv2dGemmTile));
  const int64_t tiles = groups * output_blocks * ceil_div(positions, int64_t(kConv2dGemmTile));
  // K groups split chunks, or chunk pairs for channels-last and the narrow blocks.
  const int64_t chunks = ceil_div(int64_t(p.C_in_per_group), int64_t(kConv2dGemmChunk) * (nhwc || plan.narrow ? 2 : 1));
  while (tiles * plan.k_groups < kConv2dGemmSimdgroupsPerCore * cores && plan.k_groups * 2 <= kConv2dGemmMaxKGroups &&
         plan.k_groups * 2 <= chunks) {
    plan.k_groups *= 2;
  }
  if (plan.k_groups > 1) {
    plan.simd_n = kConv2dGemmMaxSimdgroups / plan.k_groups;
  } else if (p.sW == 2 && output_blocks >= 2) {
    // Stride-2 windows are twice their weights per run: simdgroups along the channels share them through the cache.
    plan.simd_m = output_blocks >= kConv2dGemmSimdgroups ? kConv2dGemmSimdgroups : kConv2dGemmSimdgroups / 2;
    plan.simd_n = kConv2dGemmSimdgroups / plan.simd_m;
  } else if (nhwc && conv_gpu().apple10) {
    // Apple10's channels-last products run 2-6% faster as two simdgroups per threadgroup.
    plan.simd_n = kConv2dGemmNhwcSimdgroupsApple10;
  }
  return plan;
}

namespace {

// The weight workspace of the pretransformed tiles pays off from kWinogradWorkspaceTiles tiles, or from a few blocks
// while it is small against the cores' bandwidth; 32 columns need a grid that fills the cores this many times.
constexpr int64_t kWinogradWorkspaceTiles = 128;
constexpr int64_t kWinogradWorkspaceAmortizedBytesPerCore = 4 << 20;
constexpr int64_t kWinogradWorkspaceAmortizingBlocks = 4;
constexpr int64_t kWinogradWideThreadgroupsPerCore = 2;
constexpr int64_t kWinogradWideThreadgroupsPerCoreApple10 = 8;
constexpr int64_t kWinogradWideThreadgroupsPerCoreInKernel = 2;
constexpr int64_t kWinogradWideMinInputs = 64;

// conv2d_winograd_ik (16-bit Apple9) takes all but the large NCHW images of many channels, where the pretransformed
// weights win; its 32x32 tile needs enough tiles per image and threadgroups.
constexpr int64_t kWinogradInKernelMaxTiles = 4000;
constexpr int64_t kWinogradInKernelMinProducts = 8192;
constexpr int64_t kWinogradInKernelMaxTilesPerCore = 800;
// Tile numbers of an image are divided through float reciprocals, exact below 2^22.
constexpr int64_t kWinogradInKernelMaxImageTiles = int64_t(1) << 22;
constexpr int64_t kWinogradInKernelWideMinTiles = 24;
constexpr int64_t kWinogradInKernelWideThreadgroups = 16, kWinogradInKernelWideThreadgroupsPerTwoCores = 3;
constexpr int64_t kWinogradInKernelMinOutputs = 2;
// The M4 tile-first kernel amortizes its tile mapping on larger grids. A long weight loop on a large image still
// benefits from pretransforming the weights.
constexpr int64_t kM4WinogradLeanLargeGrid = 1024, kM4WinogradLeanMaxInputs = 640;
constexpr int64_t kM4WinogradLeanMaxSmallInputs = 384, kM4WinogradLeanMaxPretransformInputs = 128;
constexpr int64_t kM4WinogradLeanMaxSmallOutputs = 640;
// Up to this many output channels take the 8-row tile: half the products of the 16-row one.
constexpr int64_t kWinogradInKernelFewOutputs = 8;

// Tiles whose 4x4 patch reaches outside the input, numbered as conv2d_winograd_ik_forward does for the lean kernel.
static int64_t conv2d_winograd_border_tiles(const Conv2DParams& p) {
  using c10::metal::ceil_div;
  constexpr int64_t patch = kConv2dWinogradInTile, tile = kConv2dWinogradOutTile;
  const int64_t tiles_h = ceil_div(int64_t(p.outH), tile), tiles_w = ceil_div(int64_t(p.outW), tile);
  const int64_t lo = (p.padH + 1) / tile;
  const auto hi = [&](int64_t extent, int64_t count) {
    return extent - patch + p.padH < 0 ? int64_t(-1) : std::min((extent - patch + p.padH) / tile, count - 1);
  };
  const int64_t rows = std::max<int64_t>(0, hi(p.H, tiles_h) - lo + 1);
  const int64_t columns = std::max<int64_t>(0, hi(p.W, tiles_w) - lo + 1);
  return tiles_h * tiles_w - rows * columns;
}

// A zero-padded NCHW copy makes every tile an interior one: it pays on border-heavy maps large enough to carry the
// copy's dispatch (even outputs only for the lean kernel).
static bool conv2d_winograd_padded(const Conv2DParams& p, const Tensor& input, bool lean) {
  constexpr int64_t kPaddedBorderPercent = 15; // border tiles from which the copy pays with many outputs ...
  constexpr int64_t kPaddedFewOutputsBorderPercent = 30; // ... and with fewer than ...
  constexpr int64_t kPaddedManyOutputs = 128; // ... this many
  constexpr int64_t kPaddedMinProducts = int64_t{1} << 21; // C_in * C_out * tiles
  using c10::metal::ceil_div;
  const int64_t tiles = conv2d_winograd_tiles(p);
  const int64_t border_percent = 100 * conv2d_winograd_border_tiles(p) / tiles;
  return input.is_contiguous() && p.padH == p.padW && p.padH > 0 && border_percent >= kPaddedBorderPercent &&
      (p.C_out >= kPaddedManyOutputs || border_percent >= kPaddedFewOutputsBorderPercent) &&
      int64_t(p.C_in) * p.C_out * tiles >= kPaddedMinProducts && (!lean || (p.outH % 2 == 0 && p.outW % 2 == 0)) &&
      int64_t(p.N) * p.C_in * (p.H + 2 * p.padH + 1) * (p.W + 2 * p.padW + 1) <= kInt32Max;
}

std::optional<Conv2dWinogradPlan> plan_conv2d_winograd_m1pro(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  using c10::metal::ceil_div;
  // Tile sides: output channels (rows) by 2x2 tiles (columns) of a threadgroup.
  constexpr int few = kConv2dWinogradIkFewRows, narrow = kConv2dWinogradMinRows, wide = kConv2dWinogradWideColumns;
  // Large channels-last grids of 64+ channels run as NCHW between two transposes (conv2d_transposed_forward).
  constexpr int64_t kTransposeTiles = 1000, kTransposeChannels = 64;
  // 16 columns: 32 rows for large NCHW grids, 8 for few outputs; 32 columns for small grids of huge products.
  constexpr int64_t kWideTiles = 100, kMinWideTiles = 49, kWideProducts = 100000;
  constexpr int64_t kWideColumnMaxTiles = 64, kWideColumnProducts = int64_t{1} << 21;
  const bool extents = int64_t(p.C_in) * p.H * p.W <= kInt32Max &&
      int64_t(p.C_out) * p.outH * p.outW <= kInt32Max && weight.numel() <= kInt32Max;
  const bool layout = (input.is_contiguous() && output.is_contiguous()) || conv2d_channels_last(input, output);
  const int64_t image_tiles = conv2d_winograd_tiles(p), products = int64_t(p.C_in) * p.C_out;
  if (!extents || !layout || !conv2d_winograd_wins(p, kBFloat16, groups) || p.C_in % kConv2dWinogradIkChunk != 0 ||
      image_tiles > kWinogradInKernelMaxImageTiles) {
    return std::nullopt;
  }
  // The 32x32 lean kernel needs enough tiles and threadgroups; below them 16-column tiles fill more of the cores.
  const auto tuning = conv2d_winograd_tuning(!input.is_contiguous());
  const int64_t lean_groups =
      int64_t(p.N) * ceil_div(int64_t(p.C_out), int64_t(wide)) * ceil_div(image_tiles, int64_t(wide));
  if (p.C_out > narrow && (!input.is_contiguous() || p.W >= kConv2dWinogradInTile) &&
      image_tiles >= tuning.lean_tiles && lean_groups >= tuning.lean_groups) {
    return Conv2dWinogradPlan{.rows = wide,
                              .columns = wide,
                              .in_kernel = true,
                              .packed = true,
                              .lean = true,
                              .padded = conv2d_winograd_padded(p, input, true)};
  }
  // Keep the tiles in sync with INSTANTIATE_CONV2D_WINOGRAD_IK_PACKED_ALL.
  const auto tile = [&](int rows, int columns) {
    return Conv2dWinogradPlan{.rows = rows,
                              .columns = columns,
                              .in_kernel = true,
                              .packed = true,
                              .padded = conv2d_winograd_padded(p, input, false)};
  };
  if (tuning.fused32_products > 0 && p.C_out > narrow && image_tiles < kMinWideTiles &&
      products >= tuning.fused32_products) {
    return tile(wide, narrow);
  }
  if (!input.is_contiguous() && image_tiles >= kTransposeTiles && p.C_out > kWinogradInKernelFewOutputs &&
      std::max(p.C_in, p.C_out) >= kTransposeChannels) {
    return std::nullopt;
  }
  if (p.C_out <= kWinogradInKernelFewOutputs) {
    return tile(few, narrow);
  }
  const bool tall = input.is_contiguous() && p.C_out > narrow && image_tiles >= kMinWideTiles &&
      (image_tiles > kWideTiles || products >= kWideProducts);
  if (tall && image_tiles <= kWideColumnMaxTiles && products >= kWideColumnProducts) {
    return tile(narrow, wide);
  }
  return tile(tall ? wide : narrow, narrow);
}

} // namespace

std::optional<Conv2dWinogradPlan> plan_conv2d_winograd(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  using c10::metal::ceil_div;
  const auto dt = input.scalar_type();
  if (conv2d_m1pro_bfloat16(dt)) {
    return plan_conv2d_winograd_m1pro(call);
  }
  const bool dtype = dt == kFloat || dt == kHalf || (dt == kBFloat16 && conv_gpu().apple9);
  // Offsets within an image are int32.
  const bool extents = int64_t(p.C_in) * p.H * p.W <= kInt32Max &&
      int64_t(p.C_out) * p.outH * p.outW <= kInt32Max;
  const bool layout = (input.is_contiguous() && output.is_contiguous()) || conv2d_channels_last(input, output);
  // Stems leave the tiles to the folded kernel or im2col, which need MPP.
  const bool stem = conv2d_stem(p, groups) && conv_gpu().mpp;
  if (!dtype || !extents || !layout || !conv2d_winograd_wins(p, dt, groups) || stem) {
    return std::nullopt;
  }
  const int64_t C_in = p.C_in, C_out = p.C_out;
  const int64_t tiles = int64_t(p.N) * conv2d_winograd_tiles(p);
  const int64_t cores = conv_gpu().cores;
  const bool apple10 = conv_gpu().apple10;
  const int64_t workspace_bytes = int64_t(kConv2dWinogradCoefficients * sizeof(float)) * C_in * C_out;
  const auto threadgroups = [&](int64_t rows, int64_t columns) {
    return ceil_div(C_out, rows) * ceil_div(tiles, columns);
  };
  constexpr int64_t min_rows = kConv2dWinogradMinRows, max_rows = kConv2dWinogradPretransformedRows;
  constexpr int64_t min_columns = kConv2dWinogradMinRows, wide_columns = kConv2dWinogradWideColumns;
  const int64_t image_tiles = conv2d_winograd_tiles(p);
  const auto wide_grid = [&](int64_t rows) {
    return image_tiles >= kWinogradInKernelWideMinTiles &&
        threadgroups(rows, wide_columns) >=
            std::max(kWinogradInKernelWideThreadgroups, cores * kWinogradInKernelWideThreadgroupsPerTwoCores / 2);
  };
  const bool eligible = conv_gpu().apple9 && !apple10 && dt != kFloat && C_in % kConv2dWinogradIkChunk == 0 &&
      C_out >= kWinogradInKernelMinOutputs && image_tiles <= kWinogradInKernelMaxImageTiles &&
      weight.numel() <= kInt32Max;
  const bool large = image_tiles >= kWinogradInKernelMaxTiles && C_in * C_out >= kWinogradInKernelMinProducts &&
      image_tiles >= kWinogradInKernelMaxTilesPerCore * cores;
  const bool few = C_out <= kWinogradInKernelFewOutputs;
  // A last block of 32 rows at most half full: the 16x16 tile pads none of it.
  const bool padded = C_out > min_rows && C_out % max_rows != 0 && C_out % max_rows <= min_rows;
  const bool m4_tuning = eligible && dt == kBFloat16 && conv_gpu().m4;
  if (m4_tuning && input.is_contiguous() && C_out > min_rows && !padded && p.W >= kConv2dWinogradInTile) {
    const bool small_grid = image_tiles < kM4WinogradLeanLargeGrid;
    const int64_t max_inputs = large ? kM4WinogradLeanMaxPretransformInputs
        : small_grid                  ? kM4WinogradLeanMaxSmallInputs
                                      : kM4WinogradLeanMaxInputs;
    if (C_in <= max_inputs && (!small_grid || C_out <= kM4WinogradLeanMaxSmallOutputs) && wide_grid(max_rows)) {
      return Conv2dWinogradPlan{.rows = int(max_rows), .columns = int(wide_columns), .in_kernel = true, .lean = true};
    }
  }
  const bool in_kernel = eligible && (!input.is_contiguous() || !large || few || padded);
  // Keep the tiles in sync with INSTANTIATE_CONV2D_WINOGRAD_IK_TILES.
  if (in_kernel) {
    if (few || padded) {
      return Conv2dWinogradPlan{
          .rows = few ? kConv2dWinogradIkFewRows : int(min_rows), .columns = int(min_columns), .in_kernel = true};
    }
    const int64_t rows = C_out > min_rows ? max_rows : min_rows;
    const bool wide = wide_grid(rows);
    return Conv2dWinogradPlan{
        .rows = int(wide ? rows : min_rows),
        .columns = int(wide ? wide_columns : min_columns),
        .in_kernel = true,
        .specialize_oihw = m4_tuning && wide && rows == max_rows && !input.is_contiguous()};
  }
  const bool amortized = ceil_div(tiles, min_columns) >= kWinogradWorkspaceAmortizingBlocks &&
      workspace_bytes <= kWinogradWorkspaceAmortizedBytesPerCore * cores;
  const bool workspace = tiles >= kWinogradWorkspaceTiles || amortized;
  Conv2dWinogradPlan plan{.rows = int(min_rows), .columns = int(min_columns)};
  if (C_out > min_rows && workspace && threadgroups(max_rows, min_columns) > cores) {
    plan.rows = int(max_rows);
  }
  const bool wide_inputs = apple10 || (dt != kFloat && C_in >= kWinogradWideMinInputs);
  const int64_t wide_fill = apple10 ? kWinogradWideThreadgroupsPerCoreApple10 : kWinogradWideThreadgroupsPerCore;
  const bool wide = plan.rows == max_rows
      ? wide_inputs && threadgroups(max_rows, wide_columns) >= wide_fill * cores
      : workspace && threadgroups(min_rows, wide_columns) >= kWinogradWideThreadgroupsPerCoreInKernel * cores;
  if (wide) {
    plan.columns = int(wide_columns);
  }
  return plan;
}

namespace {

// Thread shares of the depthwise kernels (keep in sync with INSTANTIATE_CONV2D_DEPTHWISE_ALL).
constexpr int64_t kConv2dDepthwiseColumns = 4, kConv2dDepthwiseTileColumns = 2;
constexpr int64_t kConv2dDepthwiseWideColumns = 8;
constexpr int64_t kConv2dDepthwiseWideMaxTaps = 5;
constexpr int64_t kConv2dDepthwiseRows = 4;
constexpr int64_t kConv2dDepthwiseStride2Rows = 2;
constexpr int64_t kConv2dDepthwiseLaneChannels = 2;
constexpr int64_t kConv2dDepthwiseWideLaneChannels = 4;
// M1 Pro and M2: 3x3 stride-1 channels-last products from this many channels run faster on 2-channel lanes.
constexpr int64_t kM1proDepthwiseNarrowLaneChannels = 256;

} // namespace

std::optional<Conv2dDepthwisePlan> plan_conv2d_depthwise(const Conv2dCall& call) {
  const auto& [p, input, weight, bias_opt, output, groups] = call;
  using c10::metal::ceil_div;
  using c10::metal::round_up;
  const auto dt = input.scalar_type();
  const bool nchw = input.is_contiguous() && output.is_contiguous();
  const bool nhwc = conv2d_channels_last(input, output);
  const bool depthwise = groups == p.C_in && p.C_in_per_group == 1;
  const bool taps = p.kH == p.kW && (p.kW == 3 || p.kW == 5 || p.kW == 7);
  const bool shape = depthwise && taps && (p.sW == 1 || p.sW == 2) && p.dW == 1;
  if (!(dt == kFloat || dt == kHalf || dt == kBFloat16) || !(nchw || nhwc) || !shape) {
    return std::nullopt;
  }
  const int64_t element = input.element_size();
  const int same = (p.kW - 1) / 2;
  const int64_t vector = kConv2dDepthwiseVector;
  const bool vectors = nchw && p.W % vector == 0 && input.storage_offset() % vector == 0 &&
      output.storage_offset() % vector == 0 && (p.padW == 0 || p.padW == same);
  // A channel multiplier makes the output the whole traffic: Apple10's 16-bit GEMM tile writes it as vectors.
  if (p.C_out > groups && !vectors && conv_gpu().apple10 && dt != kFloat) {
    return std::nullopt;
  }
  Conv2dDepthwisePlan plan{.taps = p.kW,
                           .stride_w = p.sW,
                           .columns = int(kConv2dDepthwiseColumns),
                           .rows = 1,
                           .lane_channels = 1,
                           .vectors = false,
                           .channels_last = nhwc};
  if (nhwc) {
    // Lanes of several channels need one input per output channel and channel runs aligned to the lane.
    const bool wide = p.kW == 7 || (element < int64_t(sizeof(float)) && p.kW == 3);
    int64_t lanes = wide ? kConv2dDepthwiseWideLaneChannels : kConv2dDepthwiseLaneChannels;
    if (conv2d_m1pro_bfloat16(dt) && p.kW == 3 && p.sW == 1 && p.C_in >= kM1proDepthwiseNarrowLaneChannels) {
      lanes = kConv2dDepthwiseLaneChannels;
    }
    const auto aligned = [&](int64_t lanes) {
      return p.C_out == p.C_in && p.C_in % lanes == 0 && input.storage_offset() % lanes == 0 &&
          output.storage_offset() % lanes == 0;
    };
    while (lanes > 1 && !aligned(lanes)) {
      lanes /= 2;
    }
    plan.lane_channels = int(lanes);
    plan.columns = int(p.kW == 7 ? kConv2dDepthwiseColumns / 2 : kConv2dDepthwiseColumns);
  } else {
    plan.vectors = vectors;
    const auto waste = [&](int64_t columns) { return round_up(int64_t(p.outW), columns) - p.outW; };
    const bool ragged = p.kW == 3 && !plan.vectors &&
        waste(kConv2dDepthwiseWideColumns) - waste(kConv2dDepthwiseColumns) >= kConv2dDepthwiseColumns;
    const bool wide = p.kW <= kConv2dDepthwiseWideMaxTaps && (plan.vectors || p.sW == 1) && !ragged;
    plan.columns = int(wide ? kConv2dDepthwiseWideColumns : kConv2dDepthwiseColumns);
    // Before Apple10, 16-bit 3x3 element strips take a tile of output rows each.
    if (conv_gpu().apple9 && !conv_gpu().apple10 && dt != kFloat && !plan.vectors && p.kW == 3 && p.sH == p.sW &&
        p.dH == 1) {
      plan.columns = int(kConv2dDepthwiseColumns);
      plan.rows = int(p.sW == 1 ? kConv2dDepthwiseRows : kConv2dDepthwiseStride2Rows);
    }
    // M1 Pro and M2: narrower strips on downsampling and 5x5 windows.
    if (conv2d_m1pro_bfloat16(dt) && p.sH == p.sW && p.dH == 1) {
      if (p.kW == 3 && p.sW == 2) {
        // 2-column tiles beat vector strips (M2: from 128 channels): one row on narrow outputs (M1 Pro) or small planes
        // (M2), two otherwise.
        constexpr int64_t kM2DepthwiseTileChannels = 128;
        constexpr int64_t kM1proDepthwiseRowColumns = 32;
        constexpr int64_t kM2DepthwiseRowPixels = 400;
        if (!conv_gpu().m2 || p.C_in >= kM2DepthwiseTileChannels) {
          plan.vectors = false;
        }
        const bool one_row = conv_gpu().m2 ? int64_t(p.outH) * p.outW <= kM2DepthwiseRowPixels
                                           : p.outW <= kM1proDepthwiseRowColumns;
        plan.columns = int(plan.vectors ? kConv2dDepthwiseColumns : kConv2dDepthwiseTileColumns);
        plan.rows = plan.vectors || one_row ? 1 : int(kConv2dDepthwiseStride2Rows);
        plan.tiled = !plan.vectors;
      } else if (p.kW == 5 && p.sW == 2) {
        // One row of 2 columns beats vector strips and 2 x 2 tiles.
        plan.vectors = false;
        plan.columns = int(kConv2dDepthwiseTileColumns);
        plan.rows = 1;
        plan.tiled = true;
      } else if (p.kW == 5 && !plan.vectors) {
        plan.columns = int(kConv2dDepthwiseTileColumns);
        plan.rows = int(kConv2dDepthwiseStride2Rows);
      }
    }
  }
  // The flat thread index is 32 bits.
  const int64_t threads = int64_t(p.N) * (p.C_out / plan.lane_channels) * ceil_div(int64_t(p.outH), int64_t(plan.rows)) *
      ceil_div(int64_t(p.outW), int64_t(plan.columns));
  if (threads > kInt32Max) {
    return std::nullopt;
  }
  return plan;
}

namespace {

// conv2d_simd blocks (keep in sync with INSTANTIATE_CONV2D_GENERAL_INDEX): 32 positions when 64 leave cores idle.
constexpr int64_t kConv2dSimdRows = 64;
constexpr int64_t kConv2dSimdColumns = 64;
constexpr int64_t kConv2dSimdNarrow = 32;
constexpr int64_t kConv2dSimdThreadgroupsPerCore = 2;
// A matrix tile over one output channel per group is all padding: the SIMT product serves those.
constexpr int64_t kConv2dDirectMaxOutputs = 1;

} // namespace

bool conv2d_im2col_wins(const Conv2DParams& p, int64_t groups) {
  if (groups != 1 || (p.kH == 1 && p.kW == 1)) {
    return false;
  }
  return conv2d_patches(p) || conv2d_stem(p, groups);
}

// Before Apple10 a stride-2 1x1 of up to this many input channels reads its strided positions in conv2d_gemm.
constexpr int64_t kConv2dPointwiseStridedMaxInputs = 128;

bool conv2d_pointwise_reads_strides(const Conv2DParams& p) {
  return conv_gpu().apple9 && !conv_gpu().apple10 && p.sH == 2 && p.sW == 2 && p.C_in <= kConv2dPointwiseStridedMaxInputs;
}

bool conv2d_direct_wins(const Conv2DParams& p) {
  return p.C_out_per_group <= kConv2dDirectMaxOutputs;
}

Conv2dSimdTile conv2d_simd_tile(const Conv2DParams& p, int64_t groups) {
  using c10::metal::ceil_div;
  const int64_t positions = int64_t(p.N) * p.outH * p.outW;
  Conv2dSimdTile tile{.rows = int(kConv2dSimdRows),
                      .columns = int(p.C_out_per_group > kConv2dSimdNarrow ? kConv2dSimdColumns : kConv2dSimdNarrow)};
  const int64_t threadgroups =
      groups * ceil_div(int64_t(p.C_out_per_group), int64_t(tile.columns)) * ceil_div(positions, kConv2dSimdRows);
  if (threadgroups < kConv2dSimdThreadgroupsPerCore * conv_gpu().cores) {
    tile.rows = int(kConv2dSimdNarrow);
  }
  return tile;
}

} // namespace at::native::mps
