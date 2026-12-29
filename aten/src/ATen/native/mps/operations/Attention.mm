#include <string>
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <fmt/format.h>
#include <algorithm>
#include <optional>

#include <ATen/ExpandUtils.h>
#include <ATen/OpMathType.h>
#include <ATen/ceil_div.h>
#include <ATen/core/Tensor.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/Attention.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>
#include <c10/util/safe_conv.h>
#include <utility>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_fused_sdp_choice_native.h>
#include <ATen/ops/_scaled_dot_product_attention_math_for_mps_native.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention_backward_native.h>
#include <ATen/ops/_scaled_dot_product_efficient_attention_native.h>
#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/matmul.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/sum.h>
#endif

namespace at {
namespace native {
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = mps::MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Attention_metallib.h>
#endif

using namespace std::literals;

// Decode tile (padded head dim), or 0 when the head dims do not fit the decode
// kernels: a lane's window of tile / 32 columns must fit inside both dims.
static int64_t decode_bucket(int64_t d, int64_t dv) {
  const auto it = std::lower_bound(kDecodeTiles.begin(), kDecodeTiles.end(), std::max(d, dv));
  return it != kDecodeTiles.end() && std::min(d, dv) >= *it / c10::metal::simdgroup_size ? *it : 0;
}

static std::string_view padded_suffix(const Tensor& q, const Tensor& v, int64_t bd) {
  return q.size(3) == bd && v.size(3) == bd ? ""sv : "_padded"sv;
}

static std::string sdpa_vector_mask_suffix(const std::optional<Tensor>& mask) {
  return mask.has_value() ? mps::scalarToMetalTypeString(mask.value()) : "none";
}

// Vector mode (One–pass variant)
static void sdpa_vector_fast_mps(const Tensor& q_,
                                 const Tensor& k_,
                                 const Tensor& v_,
                                 const Tensor& out,
                                 const std::optional<Tensor>& mask_,
                                 const std::optional<Tensor>& lse,
                                 bool is_causal,
                                 float scale_factor,
                                 int64_t bd) {
  using namespace mps;
  uint batchSize = q_.size(0);
  uint num_head = q_.size(1);
  uint headSize = q_.size(3);
  uint N = c10::safe_conv<int32_t>(k_.size(2));
  uint gqa_factor = q_.size(1) / k_.size(1);
  uint q_batch_stride = q_.stride(0);
  uint q_head_stride = q_.stride(1);
  uint q_seq_stride = q_.stride(2);
  uint k_batch_stride = k_.stride(0);
  uint k_head_stride = k_.stride(1);
  uint k_seq_stride = k_.stride(2);
  uint v_batch_stride = v_.stride(0);
  uint v_head_stride = v_.stride(1);
  uint v_seq_stride = v_.stride(2);

  const std::array<uint32_t, 2> head_dims{headSize, c10::safe_conv<uint32_t>(v_.size(3))};
  MPSStream* mpsStream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
    @autoreleasepool {
      auto computeEncoder = mpsStream->commandEncoder();
      auto group_dims = MTLSizeMake(kDecodeSimdgroups * c10::metal::simdgroup_size, 1, 1);
      auto grid_dims = MTLSizeMake(batchSize * num_head, q_.size(2), 1);
      const bool has_mask = mask_.has_value();

      const std::string kname = fmt::format("sdpa_vector{}_{}_{}_{}_mask{}{}",
                                            padded_suffix(q_, v_, bd),
                                            scalarToMetalTypeString(q_),
                                            bd,
                                            bd,
                                            sdpa_vector_mask_suffix(mask_),
                                            is_causal ? "_causal" : "");
      auto attentionPSO = lib.getPipelineStateForFunc(kname);
      [computeEncoder setComputePipelineState:attentionPSO];
      mtl_setArgs(computeEncoder,
                  q_,
                  k_,
                  v_,
                  out,
                  gqa_factor,
                  N,
                  c10::metal::vec3<uint32_t>{q_head_stride, k_head_stride, v_head_stride},
                  c10::metal::vec3<uint32_t>{q_seq_stride, k_seq_stride, v_seq_stride},
                  scale_factor);

      if (has_mask) {
        auto mask = mask_.value();
        uint kv_seq_stride = (mask.size(3) > 1) ? mask.stride(3) : 0;
        uint q_seq_stride = (mask.size(2) > 1) ? mask.stride(2) : 0;
        uint head_stride = (mask.size(1) > 1) ? mask.stride(1) : 0;
        uint batch_stride = (mask.size(0) > 1) ? mask.stride(0) : 0;
        mtl_setArgs<9>(
            computeEncoder, mask, std::array<uint32_t, 4>{kv_seq_stride, q_seq_stride, head_stride, batch_stride});
      }
      mtl_setArgs<11>(computeEncoder,
                      std::array<uint32_t, 4>{q_batch_stride, k_batch_stride, v_batch_stride, num_head},
                      head_dims,
                      lse);
      [computeEncoder dispatchThreadgroups:grid_dims threadsPerThreadgroup:group_dims];
    }
  });
}

// Vector mode (Two–pass variant)
static void sdpa_vector_2pass_mps(const Tensor& q_,
                                  const Tensor& k_,
                                  const Tensor& v_,
                                  const Tensor& out,
                                  const std::optional<Tensor>& mask_,
                                  const std::optional<Tensor>& lse,
                                  bool is_causal,
                                  float scale_factor,
                                  int64_t bd) {
  using namespace mps;
  uint batchSize = q_.size(0);
  uint num_heads = q_.size(1);
  uint seq_len_q = q_.size(2);
  uint headSize = q_.size(3);
  uint N = c10::safe_conv<int32_t>(k_.size(2));
  const uint blocks = kDecodeBlocks;
  uint B = batchSize * num_heads;
  uint gqa_factor = q_.size(1) / k_.size(1);

  uint q_batch_stride = q_.stride(0);
  uint q_head_stride = q_.stride(1);
  uint q_seq_stride = q_.stride(2);
  uint k_batch_stride = k_.stride(0);
  uint k_head_stride = k_.stride(1);
  uint k_seq_stride = k_.stride(2);
  uint v_batch_stride = v_.stride(0);
  uint v_head_stride = v_.stride(1);
  uint v_seq_stride = v_.stride(2);

  auto intermediate = at::empty({batchSize, num_heads, seq_len_q, blocks, bd}, q_.options());
  auto sums = at::empty({batchSize, num_heads, seq_len_q, blocks}, q_.options().dtype(kFloat));
  auto maxs = at::empty({batchSize, num_heads, seq_len_q, blocks}, q_.options().dtype(kFloat));

  const std::array<uint32_t, 2> head_dims{headSize, c10::safe_conv<uint32_t>(v_.size(3))};
  const bool has_mask = mask_.has_value();

  MPSStream* mpsStream = getCurrentMPSStream();

  dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
    @autoreleasepool {
      const std::string kname_pass1 = fmt::format("sdpa_vector_2pass_1{}_{}_{}_{}_mask{}{}",
                                                  padded_suffix(q_, v_, bd),
                                                  scalarToMetalTypeString(q_),
                                                  bd,
                                                  bd,
                                                  sdpa_vector_mask_suffix(mask_),
                                                  is_causal ? "_causal" : "");
      const std::string kname_pass2 = fmt::format("sdpa_vector_2pass_2_{}_{}", scalarToMetalTypeString(q_), bd);
      auto sdpa_vector_pass1PSO = lib.getPipelineStateForFunc(kname_pass1);
      auto sdpa_vector_pass2PSO = lib.getPipelineStateForFunc(kname_pass2);
      MTLSize group_dims = MTLSizeMake(kDecode2PassSimdgroups * c10::metal::simdgroup_size, 1, 1);
      MTLSize grid_dims = MTLSizeMake(B, seq_len_q, blocks);
      auto computeEncoder = mpsStream->commandEncoder();

      [computeEncoder setComputePipelineState:sdpa_vector_pass1PSO];
      mtl_setArgs(computeEncoder,
                  q_,
                  k_,
                  v_,
                  intermediate,
                  sums,
                  maxs,
                  gqa_factor,
                  N,
                  c10::metal::vec3<uint32_t>{q_head_stride, k_head_stride, v_head_stride},
                  c10::metal::vec3<uint32_t>{q_seq_stride, k_seq_stride, v_seq_stride},
                  scale_factor);

      if (has_mask) {
        auto mask = mask_.value();
        uint kv_seq_stride = (mask.size(3) > 1) ? mask.stride(3) : 0;
        uint q_seq_stride = (mask.size(2) > 1) ? mask.stride(2) : 0;
        uint head_stride = (mask.size(1) > 1) ? mask.stride(1) : 0;
        uint batch_stride = (mask.size(0) > 1) ? mask.stride(0) : 0;
        mtl_setArgs<11>(
            computeEncoder, mask, std::array<uint32_t, 4>{kv_seq_stride, q_seq_stride, head_stride, batch_stride});
      }
      mtl_setArgs<13>(computeEncoder,
                      std::array<uint32_t, 4>{q_batch_stride, k_batch_stride, v_batch_stride, num_heads},
                      head_dims);
      [computeEncoder dispatchThreadgroups:grid_dims threadsPerThreadgroup:group_dims];
      // 2nd pass
      [computeEncoder setComputePipelineState:sdpa_vector_pass2PSO];
      mtl_setArgs(computeEncoder, intermediate, sums, maxs, out, head_dims[1], lse);
      const auto pass2_group_dims = MTLSizeMake(blocks * c10::metal::simdgroup_size, 1, 1);
      [computeEncoder dispatchThreadgroups:MTLSizeMake(B, seq_len_q, 1) threadsPerThreadgroup:pass2_group_dims];
    }
  });
}

// The MPP kernel takes all full-width V/O slabs in one launch while the grid
// stays below kGridThreadgroupsPerCore threadgroups per GPU core; past that,
// one launch per slab keeps the slab's V hot across the wave (M4, M5 Pro).
static constexpr int64_t kGridThreadgroupsPerCore = 8;
// A QK dim in (128, kMppMaxSimdTile] with V/O past 128 keeps its exact
// simdgroup tile: MPP would chunk QK and recompute the scores per V/O slab
// (M5 Pro: 0.66x). Above it both kernels chunk and MPP wins.
static constexpr int64_t kMppMaxSimdTile = 192;

// Prefill: flash attention on simdgroup matrices (PrefillAttention.h) or, on
// macOS 26.2+, Metal 4 cooperative tensors (MppAttention.h) for half and
// bfloat. One threadgroup per (Q block, head, batch, V/O slab).
// Past the widest tile both kernels recompute the scores for every 128-wide
// V/O slab, so up to kDecodeMaxQueries rows by kWideDecodeMaxKeys keys take
// sdpa_vector_wide (DecodeAttention.h) instead: one threadgroup per (query row,
// head, batch) and a single launch for all V/O columns (M5 Pro, d = dv = 2304,
// 8 x 16: 560 us -> 8 us fp32, 60 us -> 6 us bfloat).
static void sdpa_prefill_mps(const Tensor& q,
                             const Tensor& k,
                             const Tensor& v,
                             const Tensor& out,
                             const std::optional<Tensor>& mask_,
                             const std::optional<Tensor>& lse,
                             bool is_causal,
                             float scale) {
  using namespace mps;
  // matmul2d cooperative_tensor's lane->element layout differs across Apple GPU
  // generations (see MppAttention.h). Before Apple10's matrix units, MPP only
  // beats the simdgroup kernel on an exact tile (M3 Ultra, M4).
  static const bool is_apple10_or_newer = is_apple_family_or_newer(AppleGPUFamily::APPLE_10_PLUS);
  static const int64_t core_grid = kGridThreadgroupsPerCore * std::max(MPSDevice::getInstance()->getCoreCount(), 1u);
  const int64_t d = q.size(3), dv = v.size(3), widest = std::max(d, dv);
  const bool exact_mpp_tile = d == dv &&
      (std::binary_search(kMppTiles.begin(), kMppTiles.end(), d) || (!is_apple10_or_newer && d == kMppWideTile));
  const bool exact_simd_tile = widest > kMppTiles.back() && widest <= kMppMaxSimdTile && dv > kMppTiles.back();
  const bool use_mpp = at::mps::has_mpp() && q.scalar_type() != kFloat && k.size(2) > 0 &&
      (exact_mpp_tile || (is_apple10_or_newer && !exact_simd_tile));
  const bool wide_decode =
      dv > kPrefillTiles.back() && k.size(2) > 0 && q.size(2) <= kDecodeMaxQueries && k.size(2) <= kWideDecodeMaxKeys;
  const c10::ArrayRef<int> tiles = use_mpp ? c10::ArrayRef<int>(kMppTiles) : c10::ArrayRef<int>(kPrefillTiles);
  const int64_t bd = use_mpp && exact_mpp_tile ? d
      : widest > tiles.back()                  ? kChunkTile
                                               : *std::lower_bound(tiles.begin(), tiles.end(), widest);
  const int64_t simdgroups = wide_decode ? kDecodeSimdgroups : use_mpp ? kPrefillSimdgroups : prefill_simdgroups(bd);
  const int64_t bq = wide_decode ? 1 : use_mpp ? kMppBQ : prefill_bq(bd);

  std::optional<Tensor> mask = mask_;
  PrefillAttnMaskParams mask_params{};
  if (mask) {
    // Kernels assume a unit kL stride; materialize if not.
    if (mask->stride(-1) != 1) {
      mask = mask->contiguous();
    }
    mask_params = {.M_strides = {mask->stride(0), mask->stride(1), mask->stride(2), mask->stride(3)}};
  }

  const auto dtype = scalarToMetalTypeString(q);
  const auto mask_dtype = mask ? scalarToMetalTypeString(*mask) : dtype;
  const auto kname = wide_decode
      ? fmt::format("sdpa_vector_wide_{}_hm{:d}_dc{:d}_mask{}", dtype, mask.has_value(), is_causal, mask_dtype)
      : use_mpp ? fmt::format("prefill_attention_mpp_{}_{}_bd{}_hm{:d}_dc{:d}_ck{:d}_mask{}",
                              is_apple10_or_newer ? "a10"sv : "pre_a10"sv,
                              dtype,
                              bd,
                              mask.has_value(),
                              is_causal,
                              d > bd,
                              mask_dtype)
                : fmt::format("prefill_attention_{}_bd{}_hm{:d}_dc{:d}_ck{:d}_pd{:d}_mask{}",
                              dtype,
                              bd,
                              mask.has_value(),
                              is_causal,
                              d > bd,
                              d != bd || dv != bd,
                              mask_dtype);
  const auto pso = lib.getPipelineStateForFunc(kname);
  const int64_t nq = at::ceil_div(q.size(2), bq);
  const int64_t step = wide_decode                        ? dv
      : use_mpp && nq * q.size(0) * q.size(1) < core_grid ? std::max(dv / bd * bd, bd)
                                                          : bd;
  const MTLSize threadgroup = MTLSizeMake(c10::metal::simdgroup_size, simdgroups, 1);
  MPSStream* mpsStream = getCurrentMPSStream();
  for (int64_t v0 = 0; v0 < dv; v0 += step) {
    const auto vs = wide_decode ? v : v.narrow(3, v0, std::min(step, dv - v0));
    const auto os = wide_decode ? out : out.narrow(3, v0, vs.size(3));
    const int64_t slabs = wide_decode ? 1 : at::ceil_div(vs.size(3), bd);
    TORCH_INTERNAL_ASSERT(vs.size(3) % slabs == 0);
    const MTLSize grid = MTLSizeMake(nq, q.size(1), q.size(0) * slabs);
    const PrefillAttnParams params{
        .B = c10::safe_conv<int32_t>(q.size(0)),
        .H = c10::safe_conv<int32_t>(q.size(1)),
        .D = c10::safe_conv<int32_t>(d),
        .qL = c10::safe_conv<int32_t>(q.size(2)),
        .kL = c10::safe_conv<int32_t>(k.size(2)),
        .gqa_factor = c10::safe_conv<int32_t>(q.size(1) / k.size(1)),
        .scale = scale,
        .Dv = c10::safe_conv<int32_t>(vs.size(3) / slabs),
        .Q_strides = {q.stride(0), q.stride(1), q.stride(2)},
        .K_strides = {k.stride(0), k.stride(1), k.stride(2)},
        .V_strides = {vs.stride(0), vs.stride(1), vs.stride(2)},
        .O_strides = {os.stride(0), os.stride(1), os.stride(2)},
    };
    // Every V/O column launch computes the same row statistics; the first writes them.
    const auto lse_ = v0 == 0 ? lse : std::nullopt;
    dispatch_sync_with_rethrow(mpsStream->queue(), ^{
      @autoreleasepool {
        auto computeEncoder = mpsStream->commandEncoder();
        [computeEncoder setComputePipelineState:pso];
        mtl_setArgs(computeEncoder, q, k, vs, os, params, mask_params);
        // The kernels reference the mask in every instantiation; Metal
        // validation wants it bound even when unused.
        mtl_setArgs<6>(computeEncoder, uint32_t(0));
        if (mask) {
          mtl_setArgs<6>(computeEncoder, *mask);
        }
        mtl_setArgs<7>(computeEncoder, lse_);
        [computeEncoder dispatchThreadgroups:grid threadsPerThreadgroup:threadgroup];
      }
    });
  }
}

static SymDimVector infer_batch_shape(const Tensor& query, const Tensor& key, const Tensor& value) {
  auto batch_dims = [](const Tensor& t) { return t.sym_sizes().slice(0, t.dim() - 3); };
  const auto batch_shape = at::infer_size_symdimvector(batch_dims(query), batch_dims(key));
  return at::infer_size_symdimvector(batch_shape, batch_dims(value));
}

// Broadcasts the batch dims and flattens them into one. Kernels load head-dim
// elements linearly, so stride(-1) == 1 is the only layout requirement.
static Tensor expand_batch(const Tensor& t, SymDimVector shape) {
  const auto batch_numel = c10::multiply_integers(shape);
  shape.append(t.sym_sizes().end() - 3, t.sym_sizes().end());
  const auto t4d = t.expand_symint(shape).reshape_symint({batch_numel, t.sym_size(-3), t.sym_size(-2), t.sym_size(-1)});
  return t4d.stride(-1) == 1 ? t4d : t4d.contiguous();
}

// An additive mask is added in fp32 like the CPU math path, so an fp32 mask
// stays fp32 for any query dtype (to() is then a no-op). Cast before
// expanding so a broadcast mask stays a view.
static Tensor expand_mask(const Tensor& mask, const Tensor& query, const Tensor& key, SymDimVector shape) {
  const auto dtype = mask.scalar_type();
  const auto m = dtype == kBool || dtype == query.scalar_type() ? mask : mask.to(kFloat);
  const auto batch_numel = c10::multiply_integers(shape);
  shape.append({query.sym_size(-3), query.sym_size(-2), key.sym_size(-2)});
  return m.expand_symint(shape).reshape_symint({batch_numel, query.sym_size(-3), query.sym_size(-2), key.sym_size(-2)});
}

// Returns the output and, if compute_lse, the fp32 softmax logsumexp, shaped
// like the output without its last dim.
static std::tuple<Tensor, Tensor> sdpa_mps(const Tensor& query,
                                           const Tensor& key_,
                                           const Tensor& value_,
                                           const std::optional<Tensor>& attn_mask,
                                           bool is_causal,
                                           std::optional<double> scale,
                                           bool compute_lse) {
  const auto dtype = query.scalar_type();
  TORCH_CHECK_NOT_IMPLEMENTED(
      c10::isFloatingType(dtype), "scaled_dot_product_attention for MPS does not support dtype ", dtype);
  TORCH_CHECK_TYPE(key_.scalar_type() == dtype && value_.scalar_type() == dtype,
                   "scaled_dot_product_attention for MPS expects query, key and value to share a dtype");
  TORCH_CHECK_VALUE(
      query.size(-1) == key_.size(-1) && key_.size(-2) == value_.size(-2),
      "scaled_dot_product_attention for MPS expects key to share the head dim with query and the sequence length with value");
  TORCH_CHECK(!(is_causal && attn_mask.has_value()),
              "_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True");
  TORCH_CHECK_VALUE(std::in_range<int32_t>(std::max({query.size(-2), key_.size(-2), query.size(-1), value_.size(-1)})),
                    "scaled_dot_product_attention for MPS expects sequence lengths and head dims below 2^31");
  // The kernels broadcast K/V across GQA groups via their gqa_factor parameter,
  // whether or not enable_gqa is set; a non-integral ratio would index past K/V.
  const auto q_heads = query.size(-3), k_heads = key_.size(-3);
  TORCH_CHECK_VALUE(k_heads == value_.size(-3),
                    "scaled_dot_product_attention for MPS expects key and value to share the number of heads");
  TORCH_CHECK_VALUE(q_heads % k_heads == 0,
                    "For GQA, the query tensor's head dimension (",
                    q_heads,
                    ") must be divisible by the key tensor's head dimension (",
                    k_heads,
                    ").");

  const auto batch_shape = infer_batch_shape(query, key_, value_);
  // A zero QK head dim makes every score zero, so attention is uniform over the
  // unmasked keys as the CPU math path computes it; the kernels get a single
  // zero column instead (which also keeps the default scale finite).
  auto zero_column = [](const Tensor& t) {
    auto shape = t.sym_sizes().vec();
    shape.back() = 1;
    return t.new_zeros_symint(shape);
  };
  const bool zero_head_dim = query.size(-1) == 0;
  const auto q_ = expand_batch(zero_head_dim ? zero_column(query) : query, batch_shape);
  const auto k_ = expand_batch(zero_head_dim ? zero_column(key_) : key_, batch_shape);
  // Likewise a zero V head dim still has a logsumexp, which the kernels only
  // compute along with some output.
  const auto v_ = expand_batch(value_.size(-1) == 0 && compute_lse ? zero_column(value_) : value_, batch_shape);

  auto out_shape = batch_shape;
  out_shape.append({query.sym_size(-3), query.sym_size(-2), value_.sym_size(-1)});
  std::optional<Tensor> mask;
  if (attn_mask) {
    mask = expand_mask(*attn_mask, query, key_, batch_shape);
  }

  const int64_t q_len = q_.size(2), d = q_.size(3), dv = v_.size(3);
  const float scale_factor = sdp::calculate_scale(q_, scale).expect_float();
  auto out = at::empty({q_.size(0), q_.size(1), q_len, dv}, q_.options());
  const auto lse = compute_lse
      ? std::optional<Tensor>(at::empty({q_.size(0), q_.size(1), q_len}, q_.options().dtype(kFloat)))
      : std::nullopt;
  // Decode forms uint32 offsets up to the first 1024 (kTwoPassMinKeys) keys of a head and advances pointers past them,
  // and pass 1 int32 offsets into its {B, H, qL, kDecodeBlocks, bd} partials; prefill takes 64-bit offsets.
  const auto fits_u32 = [](const Tensor& t, int64_t key_dim = -1) {
    int64_t offset = 0;
    for (const auto i : c10::irange(t.dim())) {
      offset += (std::min(t.size(i), i == key_dim ? kTwoPassMinKeys : t.size(i)) - 1) * t.stride(i);
    }
    return offset <= std::numeric_limits<uint32_t>::max();
  };
  const bool u32 = fits_u32(q_) && fits_u32(k_, 2) && fits_u32(v_, 2) && fits_u32(out) && (!mask || fits_u32(*mask, 3));
  const int64_t bd = q_len <= kDecodeMaxQueries && u32 ? decode_bucket(d, dv) : 0;
  if (out.numel() > 0 && bd > 0 && k_.size(2) >= kTwoPassMinKeys &&
      std::in_range<int32_t>(out.numel() / dv * kDecodeBlocks * bd)) {
    sdpa_vector_2pass_mps(q_, k_, v_, out, mask, lse, is_causal, scale_factor, bd);
  } else if (out.numel() > 0 && bd > 0) {
    sdpa_vector_fast_mps(q_, k_, v_, out, mask, lse, is_causal, scale_factor, bd);
  } else if (out.numel() > 0) {
    sdpa_prefill_mps(q_, k_, v_, out, mask, lse, is_causal, scale_factor);
  }
  if (dv != value_.size(-1)) {
    out = out.narrow(-1, 0, 0);
  }
  auto lse_shape = out_shape;
  lse_shape.pop_back();
  return {out.view_symint(out_shape), lse ? lse->view_symint(lse_shape) : Tensor()};
}

std::tuple<Tensor, Tensor> _scaled_dot_product_attention_math_mps(const Tensor& query,
                                                                  const Tensor& key,
                                                                  const Tensor& value,
                                                                  const std::optional<Tensor>& attn_mask,
                                                                  double dropout_p,
                                                                  bool is_causal,
                                                                  const std::optional<Tensor>& dropout_mask,
                                                                  std::optional<double> scale,
                                                                  bool enable_gqa) {
  TORCH_CHECK_NOT_IMPLEMENTED(dropout_p == 0.0, "scaled_dot_product_attention for MPS does not support dropout.");
  // The attention weights are never materialized (nothing consumes them); an
  // empty tensor stands in, as the flash attention ops do for unrequested outputs.
  return {std::get<0>(sdpa_mps(query, key, value, attn_mask, is_causal, scale, false)),
          at::empty({0}, query.options())};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> _scaled_dot_product_efficient_attention_mps(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_bias,
    bool compute_log_sumexp,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale) {
  TORCH_CHECK_NOT_IMPLEMENTED(dropout_p == 0.0, "scaled_dot_product_attention for MPS does not support dropout.");
  auto [out, lse] = sdpa_mps(query, key, value, attn_bias, is_causal, scale, compute_log_sumexp);
  if (!lse.defined()) {
    auto shape = out.sym_sizes().vec();
    shape.pop_back();
    shape.back() = 0;
    lse = at::empty_symint(shape, out.options().dtype(kFloat));
  }
  // Without dropout there is no RNG state; nothing reads these, so unlike CUDA they are left
  // unfilled, which saves two kernel launches per call.
  const auto options = query.options().dtype(kLong);
  return {std::move(out), std::move(lse), at::empty({}, options), at::empty({}, options)};
}

// sdpa_backward_dq writes the delta that sdpa_backward_dkdv reads.
static std::tuple<Tensor, Tensor, Tensor> sdpa_backward_fused_mps(const Tensor& grad_out,
                                                                  const Tensor& query,
                                                                  const Tensor& key,
                                                                  const Tensor& value,
                                                                  const Tensor& attn_mask,
                                                                  const Tensor& logsumexp,
                                                                  bool is_causal,
                                                                  float scale) {
  using namespace mps;
  const auto batch_shape = infer_batch_shape(query, key, value);
  const auto q = expand_batch(query, batch_shape), k = expand_batch(key, batch_shape),
             v = expand_batch(value, batch_shape), grad = expand_batch(grad_out, batch_shape);
  const int64_t batch_numel = q.size(0);
  const int64_t heads = q.size(1), q_len = q.size(2), kv_heads = k.size(1), kv_len = k.size(2), d = q.size(3);
  const auto lse = logsumexp.reshape({batch_numel, heads, q_len}).contiguous();

  std::optional<Tensor> mask;
  PrefillAttnMaskParams mask_params{};
  if (attn_mask.defined()) {
    mask = expand_mask(attn_mask, query, key, batch_shape);
    if (mask->stride(-1) != 1) {
      mask = mask->contiguous();
    }
    mask_params = {.M_strides = {mask->stride(0), mask->stride(1), mask->stride(2), mask->stride(3)}};
  }

  auto grad_q = at::empty({batch_numel, heads, q_len, d}, q.options());
  auto grad_k = at::empty({batch_numel, kv_heads, kv_len, d}, k.options());
  auto grad_v = at::empty({batch_numel, kv_heads, kv_len, d}, v.options());
  auto delta = at::empty({batch_numel, heads, q_len}, q.options().dtype(kFloat));
  const AttnBackwardParams params{
      .B = c10::safe_conv<int32_t>(batch_numel),
      .H = c10::safe_conv<int32_t>(heads),
      .qL = c10::safe_conv<int32_t>(q_len),
      .kL = c10::safe_conv<int32_t>(kv_len),
      .gqa_factor = c10::safe_conv<int32_t>(heads / kv_heads),
      .scale = scale,
      .Q_strides = {q.stride(0), q.stride(1), q.stride(2)},
      .K_strides = {k.stride(0), k.stride(1), k.stride(2)},
      .V_strides = {v.stride(0), v.stride(1), v.stride(2)},
      .dO_strides = {grad.stride(0), grad.stride(1), grad.stride(2)},
  };
  const auto dtype = scalarToMetalTypeString(q);
  const auto mask_dtype = mask ? scalarToMetalTypeString(*mask) : dtype;
  const auto suffix = fmt::format("{}_bd{}_hm{:d}_dc{:d}_mask{}", dtype, d, mask.has_value(), is_causal, mask_dtype);
  const auto dq_pso = lib.getPipelineStateForFunc("sdpa_backward_dq_" + suffix);
  const auto dkdv_pso = lib.getPipelineStateForFunc("sdpa_backward_dkdv_" + suffix);
  const MTLSize threadgroup = MTLSizeMake(c10::metal::simdgroup_size, kBackwardSimdgroups, 1);
  MPSStream* mpsStream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(mpsStream->queue(), ^{
    @autoreleasepool {
      auto computeEncoder = mpsStream->commandEncoder();
      [computeEncoder setComputePipelineState:dq_pso];
      mtl_setArgs(computeEncoder, q, k, v, grad, lse, delta, grad_q, params, mask_params);
      mtl_setArgs<9>(computeEncoder, uint32_t(0));
      if (mask) {
        mtl_setArgs<9>(computeEncoder, *mask);
      }
      [computeEncoder dispatchThreadgroups:MTLSizeMake(at::ceil_div<int64_t>(q_len, kBackwardBlock), heads, batch_numel)
                     threadsPerThreadgroup:threadgroup];
      [computeEncoder setComputePipelineState:dkdv_pso];
      mtl_setArgs(computeEncoder, q, k, v, grad, lse, delta, grad_k, grad_v, params, mask_params);
      mtl_setArgs<10>(computeEncoder, uint32_t(0));
      if (mask) {
        mtl_setArgs<10>(computeEncoder, *mask);
      }
      [computeEncoder
           dispatchThreadgroups:MTLSizeMake(at::ceil_div<int64_t>(kv_len, kBackwardBlock), kv_heads, batch_numel)
          threadsPerThreadgroup:threadgroup];
    }
  });
  auto unbatch = [&](const Tensor& g, const Tensor& t) {
    auto shape = batch_shape;
    shape.append(g.sym_sizes().end() - 3, g.sym_sizes().end());
    return at::sum_to(g.view_symint(shape), t.sym_sizes());
  };
  return {unbatch(grad_q, query), unbatch(grad_k, key), unbatch(grad_v, value)};
}

// Whether the fused kernels can run these inputs, and faster than the ATen path
// below: with no causal half to skip, the widest heads are slower on M5.
static bool use_fused_backward(const Tensor& grad_out,
                               const Tensor& query,
                               const Tensor& key,
                               const Tensor& value,
                               const Tensor& attn_mask,
                               const Tensor& logsumexp,
                               bool is_causal) {
  const auto dtype = query.scalar_type();
  const auto heads = query.size(-3), kv_heads = key.size(-3), d = query.size(-1);
  const int64_t max_dim = is_causal ? kBackwardTiles.back() : dtype == kFloat ? 80 : 96;
  return (dtype == kFloat || dtype == kHalf || dtype == kBFloat16) && key.scalar_type() == dtype &&
      value.scalar_type() == dtype && grad_out.scalar_type() == dtype && logsumexp.scalar_type() == kFloat &&
      query.numel() > 0 && key.numel() > 0 && value.numel() > 0 && d <= max_dim &&
      std::binary_search(kBackwardTiles.begin(), kBackwardTiles.end(), d) && key.size(-1) == d && value.size(-1) == d &&
      value.size(-2) == key.size(-2) && value.size(-3) == kv_heads && heads % kv_heads == 0 &&
      grad_out.sizes().slice(grad_out.dim() - 3) == IntArrayRef({heads, query.size(-2), d}) &&
      (!attn_mask.defined() || (!is_causal && attn_mask.scalar_type() != kBool));
}

// Runs the fused kernels where use_fused_backward allows, and otherwise rebuilds the
// attention weights with ATen ops from the scores and the forward's logsumexp.
std::tuple<Tensor, Tensor, Tensor, Tensor> _scaled_dot_product_efficient_attention_backward_mps(
    const Tensor& grad_out,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& attn_mask,
    const Tensor& /*out*/,
    const Tensor& logsumexp,
    const Tensor& /*philox_seed*/,
    const Tensor& /*philox_offset*/,
    double dropout_p,
    std::array<bool, 4> grad_input_mask,
    bool is_causal,
    std::optional<double> scale) {
  if (!grad_out.defined()) {
    return {};
  }
  TORCH_CHECK_NOT_IMPLEMENTED(dropout_p == 0.0, "scaled_dot_product_attention for MPS does not support dropout.");
  TORCH_CHECK_VALUE(logsumexp.dim() == grad_out.dim() - 1 && logsumexp.sym_size(-1) == grad_out.sym_size(-2),
                    "scaled_dot_product_attention backward for MPS needs the logsumexp of a forward run with "
                    "compute_log_sumexp=True");
  if (!grad_input_mask[3] && use_fused_backward(grad_out, query, key, value, attn_mask, logsumexp, is_causal)) {
    const auto scale_factor = sdp::calculate_scale(query, scale).expect_float();
    auto [grad_q, grad_k, grad_v] =
        sdpa_backward_fused_mps(grad_out, query, key, value, attn_mask, logsumexp, is_causal, scale_factor);
    return {grad_input_mask[0] ? grad_q : Tensor(),
            grad_input_mask[1] ? grad_k : Tensor(),
            grad_input_mask[2] ? grad_v : Tensor(),
            Tensor()};
  }
  const auto opmath = at::toOpMathType(query.scalar_type());
  const auto batch_shape = infer_batch_shape(query, key, value);
  // Like the forward kernels, K/V heads are shared by groups of query heads whether or not enable_gqa is set.
  const auto groups = query.sym_size(-3) / key.sym_size(-3);
  auto expand = [&](const Tensor& t, const c10::SymInt& reps) {
    auto shape = batch_shape;
    shape.append({t.sym_size(-3), reps, t.sym_size(-2), t.sym_size(-1)});
    return t.to(opmath).unsqueeze(-3).expand_symint(shape).flatten(-4, -3);
  };
  auto reduce = [](const Tensor& grad, const Tensor& t, const c10::SymInt& reps) {
    const auto heads = reps == 1 ? grad : grad.unflatten_symint(-3, {t.sym_size(-3), reps}).sum(-3);
    return at::sum_to(heads, t.sym_sizes()).to(t.scalar_type());
  };
  const auto q = expand(query, 1);
  const auto k = expand(key, groups);
  const auto v = expand(value, groups);
  const auto scale_factor = sdp::calculate_scale(query, scale).expect_float();
  // Scaling q rather than the scores keeps a zero head dim (infinite default scale) finite.
  const auto q_scaled = q.mul(scale_factor);
  const auto neg_inf = -std::numeric_limits<double>::infinity();
  auto scores = at::matmul(q_scaled, k.mT());
  if (is_causal) {
    const auto causal =
        at::ones_symint({scores.sym_size(-2), scores.sym_size(-1)}, scores.options().dtype(kBool)).triu(1);
    scores.masked_fill_(causal, neg_inf);
  } else if (attn_mask.defined() && attn_mask.scalar_type() == kBool) {
    scores.masked_fill_(attn_mask.logical_not(), neg_inf);
  } else if (attn_mask.defined()) {
    scores.add_(attn_mask);
  }
  // A fully masked row has a +inf logsumexp, so its weights come out as 0 like _safe_softmax's.
  const auto attn = scores.sub_(logsumexp.unsqueeze(-1)).exp_();
  const auto grad = grad_out.to(opmath);
  // Its row sums are taken from attn and grad @ v^T in opmath rather than from grad * out:
  // out is rounded to the input dtype, which loses fp16 gradients to cancellation.
  const auto grad_scores = at::_softmax_backward_data(at::matmul(grad, v.mT()), attn, -1, opmath);
  return {grad_input_mask[0] ? reduce(at::matmul(grad_scores, k).mul(scale_factor), query, 1) : Tensor(),
          grad_input_mask[1] ? reduce(at::matmul(grad_scores.mT(), q_scaled), key, groups) : Tensor(),
          grad_input_mask[2] ? reduce(at::matmul(attn.mT(), grad), value, groups) : Tensor(),
          grad_input_mask[3] ? at::sum_to(grad_scores, attn_mask.sym_sizes()).to(attn_mask.scalar_type()) : Tensor()};
}

// The Metal kernels above are exposed as the memory efficient attention backend
// (arbitrary masks and their gradients, dv != d); anything they can not handle
// (dropout) goes to the math backend. MPS has no separate flash attention kernels,
// so requests for flash attention also run them.
int64_t _fused_sdp_choice_mps(const Tensor& query,
                              const Tensor& key,
                              const Tensor& value,
                              const std::optional<Tensor>& /*attn_mask*/,
                              double dropout_p,
                              bool /*is_causal*/,
                              std::optional<double> /*scale*/,
                              bool enable_gqa) {
  auto& ctx = at::globalContext();
  const bool mem_eff_enabled = ctx.userEnabledMemEfficientSDP();
  const bool flash_enabled = ctx.userEnabledFlashSDP();
  std::string_view reason;
  if (!mem_eff_enabled && !flash_enabled) {
    reason = "it is disabled";
  } else if (dropout_p > 0.0) {
    reason = "it does not support dropout";
  } else if (!c10::isFloatingType(query.scalar_type())) {
    reason = "it only supports floating point inputs";
  } else if (query.dim() < 3 || key.dim() < 3 || value.dim() < 3) {
    reason = "it requires inputs with a heads dimension";
  } else if (key.sym_size(-3) != value.sym_size(-3)) {
    reason = "key and value have different numbers of heads";
  } else if (!enable_gqa && key.sym_size(-3) != 1 && query.sym_size(-3) != key.sym_size(-3)) {
    // The kernels would broadcast K/V heads, while math only broadcasts a single one
    reason = "query and key have different numbers of heads and enable_gqa is not set";
  } else {
    const auto order = ctx.sDPPriorityOrder();
    const auto pos = [&](sdp::SDPBackend b) { return std::find(order.begin(), order.end(), b); };
    const auto metal_pos = std::min(mem_eff_enabled ? pos(sdp::SDPBackend::efficient_attention) : order.end(),
                                    flash_enabled ? pos(sdp::SDPBackend::flash_attention) : order.end());
    if (!ctx.userEnabledMathSDP() || metal_pos < pos(sdp::SDPBackend::math)) {
      if (!mem_eff_enabled) {
        TORCH_WARN_ONCE("MPS does not implement FLASH_ATTENTION, running EFFICIENT_ATTENTION instead");
      }
      return static_cast<int64_t>(sdp::SDPBackend::efficient_attention);
    }
  }
  TORCH_CHECK(ctx.userEnabledMathSDP(),
              "Memory efficient attention kernel not used because ",
              reason,
              ". No available kernel.  Aborting execution.");
  return static_cast<int64_t>(sdp::SDPBackend::math);
}

REGISTER_DISPATCH(_fused_sdp_choice_stub, &_fused_sdp_choice_mps)
} // namespace native
} // namespace at
