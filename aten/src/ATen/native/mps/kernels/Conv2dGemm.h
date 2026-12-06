#pragma once

#include <ATen/native/mps/kernels/Convolution.h>
#include <c10/metal/common.h>

C10_METAL_CONSTEXPR int32_t kConv2dGemmTile = 32; // output channels and positions of a simdgroup's block of C
C10_METAL_CONSTEXPR int32_t kConv2dGemmChunk = 16; // input channels of a tap one matmul2d run reduces
C10_METAL_CONSTEXPR int32_t kConv2dGemmLanePositions = 8; // consecutive output positions of a lane
C10_METAL_CONSTEXPR int32_t kConv2dGemmNhwcPositions = 4; // of a channels-last lane, 8 channels each
C10_METAL_CONSTEXPR int32_t kConv2dGemmNarrowOutputs = kConv2dGemmTile / 2; // narrow tile: two chunks per run
C10_METAL_CONSTEXPR int32_t kConv2dGemmSimdgroups = 4; // of a threadgroup: simd_m x simd_n tiles of C
C10_METAL_CONSTEXPR int32_t kConv2dGemmMaxSimdgroups = 8; // with k_groups simdgroups splitting a tile's chunks
C10_METAL_CONSTEXPR int32_t kConv2dGemmBlockFloats = kConv2dGemmTile * kConv2dGemmTile; // a split K's partial block
C10_METAL_CONSTEXPR int32_t kConv2dGemmMemoryWindowTaps = 7; // rows this wide keep 16-bit windows in thread memory
C10_METAL_CONSTEXPR int32_t kConv2dGemmSingleMaxTaps = 2; // widest conv2d_gemm_nhwc row with a single-group kernel
C10_METAL_CONSTEXPR int32_t kConv2dGemmPackThreads = 256; // conv2d_gemm_pack: a block's rows of a chunk group ...
C10_METAL_CONSTEXPR int32_t kConv2dGemmPackTaps = 4; // ... over this many taps per threadgroup
C10_METAL_CONSTEXPR int32_t kConv2dGemmMaxQuotient = 1 << 20; // implicit_gemm::divide is exact below it
C10_METAL_CONSTEXPR int32_t kConv2dPointwiseStep = 2 * kConv2dGemmChunk; // input channels of a lane's step: two runs
C10_METAL_CONSTEXPR int32_t kConv2dPointwisePairSteps = 4; // 64 bytes parked per step: past 256 the matrix rate drops
C10_METAL_CONSTEXPR int32_t kConv2dPointwiseMaxSimdgroups = 32; // of a conv2d_gemm_pointwise threadgroup

struct Conv2dGemmParams {
  Conv2DParams conv;
  int32_t chunks, blocks; // matmul2d runs per tap, output channel blocks per group
  int32_t runs; // per block: kH * kW * chunks
  int32_t simd_m, simd_n; // simdgroups of a threadgroup along the blocks, the positions
  int32_t k_groups; // simdgroups of a tile splitting its chunks
  int32_t col0, out_w; // first input column of the "same" padding, stored width (conv.outW is rounded up)
  int32_t groups, k_groups_shift, simd_n_shift;
  float inv_blocks, inv_positions, inv_out_w; // 1 / blocks, conv.outH * conv.outW, conv.outW
  bool weight_channels_last; // OHWI, not OIHW
};

struct Conv2dGemmFoldedParams {
  Conv2dGemmParams gemm;
  int32_t input_strides[4]; // N, C, H, W, in elements
  float inv_channels, inv_taps, inv_taps_w; // 1 / conv.C_in, conv.kH * conv.kW, conv.kW
};

#if defined(__METAL__) && C10_METAL_HAS_MPP
#include <metal_stdlib>

namespace implicit_gemm {

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int kTile = kConv2dGemmTile, kChunk = kConv2dGemmChunk, kLanePositions = kConv2dGemmLanePositions;
constant constexpr int kOctet = kConv2dGemmLanePositions, kQuad = kOctet / 2;

template <typename T, int M, int N, int K>
using Matmul = matmul2d<
    matmul2d_descriptor(M, N, K, false, false, !is_same_v<T, float>, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroup>;

inline int divide(int n, int d, float inverse) {
  const int q = int(float(n) * inverse);
  const int r = n - q * d;
  return q + int(r >= d) - int(r < 0);
}

// An unfoldable zero: macOS 27.2 miscompiles 16-bit windows of 7 taps unless such an index keeps them in memory.
template <typename T, int KW>
inline int window_offset(int64_t stride) {
  return KW == kConv2dGemmMemoryWindowTaps && !is_same_v<T, float> ? int(min(stride, int64_t(1))) - 1 : 0;
}

template <bool BITS, typename T>
inline T masked(T v, bool inside) {
  if constexpr (BITS && sizeof(T) == 2) {
    return as_type<T>(ushort(as_type<ushort>(v) & (inside ? ushort(0xFFFF) : ushort(0))));
  }
  return inside ? v : T(0);
}

inline int lane_group(ushort lane) {
  return (lane & 1) + 2 * ((lane >> 3) & 1);
}
inline int lane_row(ushort lane) {
  return ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
}
inline int a_row(int i) {
  return 8 * (i >> 2);
}

// Element i of a lane in the cooperative A, B, C: row lane_row + *_row(i), at K a_k(lane, i) or position *_pos(i).
struct Fragment16Layout {
  static constant constexpr bool and_masks = false;
  static int a_k(ushort lane, int i) {
    return 4 * lane_group(lane) + (i & 3);
  }
  static int a_group(int k) {
    return k / 4;
  }
  static int a_slot(int k) {
    return k % 4;
  }
  static int b_row(int i) {
    return 8 * ((i >> 2) & 1);
  }
  static int b_pos(int i) {
    return (i & 3) + 4 * (i >> 3);
  }
  static int c_row(int i) {
    return 8 * ((i >> 2) & 1) + 16 * (i >> 4);
  }
  static int c_pos(int i) {
    return (i & 3) + 4 * ((i >> 3) & 1);
  }
};

struct Fragment8Layout {
  static constant constexpr bool and_masks = true; // Apple9 compiles selects of loaded 16-bit values to branches
  static int a_k(ushort lane, int i) {
    return 2 * lane_group(lane) + (i & 1) + 8 * ((i >> 1) & 1);
  }
  static int a_group(int k) {
    return k % 8 / 2;
  }
  static int a_slot(int k) {
    return k % 2 + 2 * (k / 8);
  }
  static int b_row(int i) {
    return 8 * (i >> 3);
  }
  static int b_pos(int i) {
    return i & 7;
  }
  static int c_row(int i) {
    return 8 * (i >> 3);
  }
  static int c_pos(int i) {
    return i & 7;
  }
};

template <typename T>
inline void unpack(thread T* dst, uint u) {
  const vec<T, 2> t = as_type<vec<T, 2>>(u);
  dst[0] = t.x;
  dst[1] = t.y;
}
inline void unpack(thread float* dst, float u) {
  dst[0] = u;
}

template <typename T>
using Stored = conditional_t<is_same_v<T, float>, float, ushort>;
template <typename T>
inline vec<T, 4> load4(device const T* src) {
  return as_type<vec<T, 4>>(vec<Stored<T>, 4>(*reinterpret_cast<device const packed_vec<Stored<T>, 4>*>(src)));
}
template <typename T>
inline void store4(device T* dst, vec<T, 4> v) {
  *reinterpret_cast<device packed_vec<Stored<T>, 4>*>(dst) = packed_vec<Stored<T>, 4>(as_type<vec<Stored<T>, 4>>(v));
}

template <typename T, int N>
inline void load_run(thread T* dst, device const T* src) {
  using word = conditional_t<is_same_v<T, float>, float, uint>;
  constexpr int elements = sizeof(word) / sizeof(T), bytes = N * sizeof(T);
  if constexpr (bytes >= 16) {
    for (int i = 0; i < bytes / 16; ++i) {
      const vec<word, 4> u = reinterpret_cast<device const vec<word, 4>*>(src)[i];
      thread T* d = dst + i * 4 * elements;
      unpack(d, u.x);
      unpack(d + elements, u.y);
      unpack(d + 2 * elements, u.z);
      unpack(d + 3 * elements, u.w);
    }
  } else {
    const vec<word, 2> u = *reinterpret_cast<device const vec<word, 2>*>(src);
    unpack(dst, u.x);
    unpack(dst + elements, u.y);
  }
}

template <typename T, int N>
inline void store_run(device T* dst, thread const float* v) {
  for (int i = 0; i < N; i += 4) {
    store4(dst + i, vec<T, 4>(T(v[i]), T(v[i + 1]), T(v[i + 2]), T(v[i + 3])));
  }
}

struct SubRun {
  int n, oh, ow;
};

template <int ELEMENTS, typename Acc>
inline void reduce_k_groups(thread Acc& acc,
                            threadgroup float* scratch,
                            int k_group,
                            int k_groups,
                            int tiles,
                            int tile,
                            ushort lane) {
  if (k_groups == 1) {
    return;
  }
  if (k_group > 0) {
    threadgroup float* mine = scratch + ((k_group - 1) * tiles + tile) * kConv2dGemmBlockFloats + lane * ELEMENTS;
    for (ushort i = 0; i < ELEMENTS; ++i) {
      mine[i] = acc[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_group == 0) {
    for (int g = 1; g < k_groups; ++g) {
      threadgroup const float* other = scratch + ((g - 1) * tiles + tile) * kConv2dGemmBlockFloats + lane * ELEMENTS;
      for (ushort i = 0; i < ELEMENTS; ++i) {
        acc[i] += other[i];
      }
    }
  }
}

template <typename Layout>
struct SquareBlock {
  static constant constexpr bool and_masks = Layout::and_masks;
  static constant constexpr int outputs = kTile, k = kChunk, group_runs = 1;
  static int weight_output(ushort lane, int e) {
    return lane_row(lane) + a_row(e);
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    return Layout::a_k(lane, e);
  }
  static int b_channel(int i) {
    return Layout::b_row(i) / 8;
  }
  static int b_position(int i) {
    return Layout::b_pos(i);
  }
  static int c_output(int i) {
    return Layout::c_row(i) / 8;
  }
  static int c_position(int i) {
    return Layout::c_pos(i);
  }
};

struct NarrowBlock {
  static constant constexpr bool and_masks = false;
  static constant constexpr int outputs = kConv2dGemmNarrowOutputs, k = 2 * kChunk, group_runs = 1;
  static int weight_output(ushort lane, int e) {
    return lane_row(lane) + 8 * ((e >> 2) & 1);
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    return 4 * lane_group(lane) + (e & 3) + kChunk * (e >> 3);
  }
  static int b_channel(int i) {
    return ((i >> 2) & 1) + 2 * (i >> 4);
  }
  static int b_position(int i) {
    return (i & 3) + 4 * ((i >> 3) & 1);
  }
  static int c_output(int i) {
    return (i >> 2) & 1;
  }
  static int c_position(int i) {
    return (i & 3) + 4 * (i >> 3);
  }
};

struct Narrow8Block {
  static constant constexpr bool and_masks = true;
  static constant constexpr int outputs = kConv2dGemmNarrowOutputs, k = 2 * kChunk, group_runs = 1;
  static int weight_output(ushort lane, int e) {
    return lane_row(lane) + 8 * (e >> 3);
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    return 2 * lane_group(lane) + (e & 1) + 8 * ((e >> 1) & 3);
  }
  static int b_channel(int i) {
    return i >> 3;
  }
  static int b_position(int i) {
    return i & 7;
  }
  static int c_output(int i) {
    return i >> 3;
  }
  static int c_position(int i) {
    return i & 7;
  }
};

template <typename Layout>
struct FoldedNhwc {
  static constant constexpr int outputs = kTile, k = kChunk, group_runs = 1;
  static int weight_output(ushort lane, int e) {
    return 4 * lane_row(lane) + a_row(e) / 8;
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    return Layout::a_k(lane, e);
  }
};

template <typename Layout>
struct SquareTile {
  static constant constexpr int outputs = kTile, k = kChunk, group_runs = 2, lane_outputs = kLanePositions;
  static int a_position(int i) {
    return a_row(i) / 8;
  }
  static int a_channel(int i, int run) {
    return kQuad * run + (i & 3);
  }
  static int weight_output(ushort lane, int e) {
    return lane_outputs * lane_group(lane) + Layout::b_pos(e);
  }
  static int weight_channel(int run, bool lone, ushort lane, int e) {
    const int k = lane_row(lane) + Layout::b_row(e);
    const int quad = Layout::a_group(k), slot = Layout::a_slot(k);
    return lone ? kQuad * quad + slot : kOctet * quad + kQuad * (run % 2) + slot;
  }
  static int c_position(int i) {
    return Layout::c_row(i) / 8;
  }
  static int c_output(int i) {
    return Layout::c_pos(i);
  }
};

struct NarrowTile {
  static constant constexpr int outputs = kConv2dGemmNarrowOutputs, k = 2 * kChunk;
  static constant constexpr int group_runs = 1, lane_outputs = kLanePositions / 2;
  static int a_position(int i) {
    return ((i >> 2) & 1) + 2 * (i >> 4);
  }
  static int a_channel(int i, int) {
    return kQuad * ((i >> 3) & 1) + (i & 3);
  }
  static int weight_output(ushort lane, int e) {
    return lane_outputs * lane_group(lane) + (e & 3);
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    const int k = lane_row(lane) + 8 * (e >> 2);
    return kOctet * (k % kChunk / 4) + kQuad * (k / kChunk) + k % 4;
  }
  static int c_position(int i) {
    return i >> 2;
  }
  static int c_output(int i) {
    return i & 3;
  }
};

struct Narrow8Tile {
  static constant constexpr int outputs = kConv2dGemmNarrowOutputs, k = 2 * kChunk;
  static constant constexpr int group_runs = 1, lane_outputs = kLanePositions / 2;
  static int a_position(int i) {
    return i >> 3;
  }
  static int a_channel(int i, int) {
    return i & 7;
  }
  static int weight_output(ushort lane, int e) {
    return lane_outputs * lane_group(lane) + (e & 3);
  }
  static int weight_channel(int, bool, ushort lane, int e) {
    const int k = lane_row(lane) + 8 * (e >> 2);
    return kOctet * (k % 8 / 2) + k % 2 + 2 * (k / 8);
  }
  static int c_position(int i) {
    return i >> 2;
  }
  static int c_output(int i) {
    return i & 3;
  }
};

template <typename T,
          typename Block,
          int SW,
          int KW,
          int VEC,
          int WINA,
          int KWI,
          typename Op,
          typename A,
          typename B,
          typename C>
inline void run_taps(thread Op& op,
                     thread A& a,
                     thread B& b,
                     thread C& c,
                     device const T* weights,
                     int64_t tap_stride,
                     thread const T* windows) {
  constexpr int channel_window = kLanePositions / VEC * WINA;
  T t[kChunk];
  load_run<T, kChunk>(t, weights);
  for (int e = 0; e < kChunk; ++e) {
    a[e] = t[e];
  }
  const int offset = window_offset<T, KW>(tap_stride);
  for (int i = 0; i < Block::k; ++i) {
    const int pos = Block::b_position(i);
    b[i] = windows[Block::b_channel(i) * channel_window + (pos / VEC) * WINA + KWI + (pos % VEC) * SW + offset];
  }
  op.run(a, b, c);
  if constexpr (KWI + 1 < KW) {
    run_taps<T, Block, SW, KW, VEC, WINA, KWI + 1>(op, a, b, c, weights + tap_stride, tap_stride, windows);
  }
}

template <typename T, typename Tile, int SW, int KW, int RUN, typename Op, typename A, typename B, typename C>
inline void run_taps_nhwc(thread Op& op,
                          thread A& a,
                          thread B& b,
                          thread C& c,
                          device const T* weights,
                          int64_t tap_stride,
                          int64_t run_stride,
                          thread const T* win,
                          bool lone) {
  constexpr int kw = RUN % KW, run = RUN / KW;
  T t[kChunk];
  load_run<T, kChunk>(t, weights + kw * tap_stride + run * run_stride);
  for (int e = 0; e < kChunk; ++e) {
    b[e] = t[e];
  }
  const int offset = window_offset<T, KW>(run_stride);
  for (int i = 0; i < Tile::k; ++i) {
    a[i] = win[(Tile::a_position(i) * SW + kw) * kOctet + Tile::a_channel(i, run) + offset];
  }
  op.run(a, b, c);
  if constexpr (RUN + 1 < Tile::group_runs * KW) {
    if (RUN + 1 != KW || !lone) {
      run_taps_nhwc<T, Tile, SW, KW, RUN + 1>(op, a, b, c, weights, tap_stride, run_stride, win, lone);
    }
  }
}

template <typename T, int VEC, typename Layout>
inline void store_folded(SquareBlock<Layout>,
                         device T* output,
                         constant Conv2dGemmParams& p,
                         int n,
                         int oh,
                         int ow,
                         int first,
                         thread const float* v) {
  const int out_plane = p.conv.outH * p.out_w;
  const int at = oh * p.out_w + ow;
  for (int h = 0; h < 4; ++h) {
    const int o = first + 8 * h;
    device T* dst = output + (n * p.conv.C_out + o) * out_plane + at;
    if (o >= p.conv.C_out) {
      continue;
    }
    if (ow + VEC <= p.out_w) {
      store_run<T, VEC>(dst, v + h * kLanePositions);
    } else {
      for (int e = 0; e < VEC; ++e) {
        if (ow + e < p.out_w) {
          dst[e] = T(v[h * kLanePositions + e]);
        }
      }
    }
  }
}

template <typename T, int VEC, typename Layout>
inline void store_folded(FoldedNhwc<Layout>,
                         device T* output,
                         constant Conv2dGemmParams& p,
                         int n,
                         int oh,
                         int ow,
                         int first,
                         thread const float* v) {
  const int out_plane = p.conv.outH * p.out_w;
  device T* dst = output + (n * out_plane + oh * p.out_w + ow) * p.conv.C_out + first;
  for (int e = 0; e < VEC; ++e) {
    float quad[4];
    for (int h = 0; h < 4; ++h) {
      quad[h] = v[h * kLanePositions + e];
    }
    if (ow + e >= p.out_w) {
      continue;
    }
    if (first + 4 <= p.conv.C_out) {
      store_run<T, 4>(dst + e * p.conv.C_out, quad);
    } else {
      for (int h = 0; h < 4; ++h) {
        if (first + h < p.conv.C_out) {
          dst[e * p.conv.C_out + h] = T(quad[h]);
        }
      }
    }
  }
}

template <typename T, typename Tensor>
inline void set_quad(thread Tensor& t, ushort at, uint2 words) {
  const vec<T, 2> lo = as_type<vec<T, 2>>(words.x);
  const vec<T, 2> hi = as_type<vec<T, 2>>(words.y);
  t[at] = lo.x;
  t[at + 1] = lo.y;
  t[at + 2] = hi.x;
  t[at + 3] = hi.y;
}

template <typename T, typename Op, typename A, typename B, typename C>
inline void pointwise_runs(thread Op& op,
                           thread A& a,
                           thread B& b,
                           thread C& c,
                           uint4 w0,
                           uint4 w1,
                           uint4 w2,
                           uint4 w3,
                           uint4 x0,
                           uint4 x1,
                           uint4 x2,
                           uint4 x3) {
  set_quad<T>(a, 0, w0.xy);
  set_quad<T>(a, 4, w1.xy);
  set_quad<T>(a, 8, w2.xy);
  set_quad<T>(a, 12, w3.xy);
  set_quad<T>(b, 0, x0.xy);
  set_quad<T>(b, 8, x0.zw);
  set_quad<T>(b, 4, x1.xy);
  set_quad<T>(b, 12, x1.zw);
  op.run(a, b, c);
  set_quad<T>(a, 0, w0.zw);
  set_quad<T>(a, 4, w1.zw);
  set_quad<T>(a, 8, w2.zw);
  set_quad<T>(a, 12, w3.zw);
  set_quad<T>(b, 0, x2.xy);
  set_quad<T>(b, 8, x2.zw);
  set_quad<T>(b, 4, x3.xy);
  set_quad<T>(b, 12, x3.zw);
  op.run(a, b, c);
}

template <typename T, typename C>
inline uint4 pointwise_row(thread C& c, int h, float bias) {
  const ushort i = 4 * (h & 1) + 16 * (h >> 1);
  const float4 lo = float4(c[i], c[i + 1], c[i + 2], c[i + 3]) + bias;
  const float4 hi = float4(c[i + 8], c[i + 9], c[i + 10], c[i + 11]) + bias;
  return uint4(as_type<uint2>(vec<T, 4>(lo)), as_type<uint2>(vec<T, 4>(hi)));
}

// A lane's run of folded weights gathered from the weights in place.
template <typename T, typename Layout, typename Out>
inline void folded_gather(thread T* t,
                          device const T* weight,
                          int ob,
                          int chunk,
                          int k_last,
                          constant Conv2dGemmParams& p,
                          ushort lane) {
  for (int e = 0; e < kChunk; ++e) {
    const int o = ob * kTile + Out::weight_output(lane, e);
    const int k = chunk * kChunk + Layout::a_k(lane, e);
    t[e] = o < p.conv.C_out && k <= k_last ? weight[o * (k_last + 1) + k] : T(0);
  }
}

// The second tile of a line pair: its products from the words read along with the first tile's.
template <typename T, typename Op, typename A, typename B, typename C>
inline void pointwise_second(thread Op& op,
                             thread A& a,
                             thread B& b,
                             thread C& c,
                             device const T* w,
                             thread const uint4* next,
                             int steps,
                             int inputs) {
  using Word = device const uint4*;
  for (ushort i = 0; i < kTile * kTile / c10::metal::simdgroup_size; ++i) {
    c[i] = 0.0f;
  }
  for (int s = 0; s < steps; ++s) {
    device const T* ws = w + s * kConv2dPointwiseStep;
    const auto w0 = *reinterpret_cast<Word>(ws), w1 = *reinterpret_cast<Word>(ws + 8 * inputs);
    const auto w2 = *reinterpret_cast<Word>(ws + 16 * inputs), w3 = *reinterpret_cast<Word>(ws + 24 * inputs);
    pointwise_runs<T>(op, a, b, c, w0, w1, w2, w3, next[4 * s], next[4 * s + 1], next[4 * s + 2], next[4 * s + 3]);
  }
}

} // namespace implicit_gemm

// packed: [group][run][block][lane][kChunk], run = tap * chunks + chunk; zeros follow for conv2d_gemm_nhwc's padding.
template <typename T, typename Pack>
kernel void conv2d_gemm_pack(device const T* weight [[buffer(0)]],
                             device T* packed [[buffer(1)]],
                             constant Conv2dGemmParams& p [[buffer(2)]],
                             uint tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  using namespace implicit_gemm;
  constexpr int run_elements = c10::metal::simdgroup_size * kChunk;
  const int taps = p.conv.kH * p.conv.kW;
  const int slices = c10::metal::ceil_div(taps, kConv2dGemmPackTaps);
  const int chunk_groups = c10::metal::ceil_div(p.chunks, Pack::group_runs);
  const uint pack_groups = p.groups * p.blocks * chunk_groups * slices;
  const int j = tid * 2;
  if (tg >= pack_groups) {
    device T* dst =
        packed + p.groups * p.runs * p.blocks * run_elements + int(tg - pack_groups) * 2 * kConv2dGemmPackThreads + j;
    *reinterpret_cast<device vec<T, 2>*>(dst) = vec<T, 2>(T(0));
    return;
  }
  const int slice = tg % slices, chunk_group = tg / slices % chunk_groups, block = tg / slices / chunk_groups;
  const int g = divide(block, p.blocks, p.inv_blocks), ob = block - g * p.blocks;
  const int tap0 = slice * kConv2dGemmPackTaps, ts = min(kConv2dGemmPackTaps, taps - tap0);
  const int o_last = p.conv.C_out_per_group - 1, c_last = p.conv.C_in_per_group - 1;
  const ushort lane = j / kChunk;
  const int e = j % kChunk;
  const int chunk0 = chunk_group * Pack::group_runs, chunk_count = min(Pack::group_runs, p.chunks - chunk0);
  const bool lone = chunk_count < Pack::group_runs;
  const int tap_stride = p.weight_channels_last ? p.conv.C_in_per_group : 1;
  for (int chunk = 0; chunk < chunk_count; ++chunk) {
    device const T* src[2];
    bool ok[2];
    for (int i = 0; i < 2; ++i) {
      const int o = ob * Pack::outputs + Pack::weight_output(lane, e + i);
      const int c = chunk_group * (Pack::group_runs * Pack::k) + Pack::weight_channel(chunk, lone, lane, e + i);
      ok[i] = o <= o_last && c <= c_last;
      const int filter = g * p.conv.C_out_per_group + min(o, o_last);
      const int channel = min(c, c_last);
      src[i] = weight +
          (p.weight_channels_last ? (filter * taps + tap0) * p.conv.C_in_per_group + channel
                                  : (filter * p.conv.C_in_per_group + channel) * taps + tap0);
    }
    for (int t = 0; t < ts; ++t) {
      const int run = (tap0 + t) * p.chunks + chunk0 + chunk;
      device T* dst = packed + ((g * p.runs + run) * p.blocks + ob) * run_elements + j;
      const T v0 = src[0][t * tap_stride], v1 = src[1][t * tap_stride];
      *reinterpret_cast<device vec<T, 2>*>(dst) = vec<T, 2>(ok[0] ? v0 : T(0), ok[1] ? v1 : T(0));
    }
  }
}

template <typename T, typename Block, int SW, int KW, int PAD, int VEC>
[[max_total_threads_per_threadgroup(kConv2dGemmMaxSimdgroups * c10::metal::simdgroup_size)]] kernel void conv2d_gemm(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2dGemmParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    threadgroup float* scratch [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace implicit_gemm;
  constexpr int SUBS = kLanePositions / VEC, WIN = (VEC - 1) * SW + KW, CORE = WIN - 2 * PAD;
  // WIN rounded up to 16 bytes: thread arrays of other sizes compile to much slower code.
  constexpr int WINA = (WIN * sizeof(T) + 15) / 16 * 16 / sizeof(T);
  Matmul<T, Block::outputs, kTile, Block::k> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  constexpr int c_elements = Block::outputs * kTile / c10::metal::simdgroup_size;
  for (ushort i = 0; i < c_elements; ++i) {
    c[i] = 0.0f;
  }

  const int tiles = p.simd_m * p.simd_n;
  const int tile = sg / p.k_groups, k_group = sg % p.k_groups;
  const int groups = p.conv.C_out / p.conv.C_out_per_group;
  const int positions = p.conv.outH * p.conv.outW, total = p.conv.N * positions;
  const int tile_q = (int(tgid.y) * p.simd_n + tile % p.simd_n) * kTile;
  const bool active = int(tgid.x) * p.simd_m + tile / p.simd_n < groups * p.blocks && tile_q < total;
  if (!active && p.k_groups == 1) {
    return;
  }
  const int block = min(int(tgid.x) * p.simd_m + tile / p.simd_n, groups * p.blocks - 1);
  const int g = block / p.blocks, ob = block % p.blocks;
  const int o0 = ob * Block::outputs;
  const int q0 = tile_q + kLanePositions * lane_group(lane);
  const int r = lane_row(lane);
  const int ow_last = max(p.out_w, VEC) - VEC;
  SubRun sub[SUBS];
  for (int s = 0; s < SUBS; ++s) {
    const int q = min(q0 + s * VEC, total - VEC);
    sub[s].n = q / positions;
    const int rem = q - sub[s].n * positions;
    sub[s].oh = rem / p.conv.outW;
    sub[s].ow = min(rem - sub[s].oh * p.conv.outW, ow_last);
  }
  const int64_t plane = int64_t(p.conv.H) * p.conv.W;
  device const T* wp = weight + ((int64_t(g) * p.runs * p.blocks + ob) * c10::metal::simdgroup_size + lane) * kChunk;
  const int64_t run_stride = int64_t(p.blocks) * c10::metal::simdgroup_size * kChunk;
  device const T* base[SUBS];
  int core0[SUBS];
  for (int s = 0; s < SUBS; ++s) {
    base[s] = input + (int64_t(sub[s].n) * p.conv.C_in + int64_t(g) * p.conv.C_in_per_group) * plane;
    core0[s] = p.col0 + sub[s].ow * SW;
  }
  const int c_last = p.conv.C_in_per_group - 1;

  for (int kh = 0; kh < p.conv.kH; ++kh) {
    device const T* rowp[SUBS];
    bool row_ok[SUBS];
    for (int s = 0; s < SUBS; ++s) {
      const int ih = sub[s].oh * p.conv.sH - p.conv.padH + kh * p.conv.dH;
      row_ok[s] = ih >= 0 && ih < p.conv.H;
      rowp[s] = base[s] + clamp(ih, 0, p.conv.H - 1) * p.conv.W;
    }
    for (int chunk = k_group; chunk < p.chunks; chunk += p.k_groups) {
      T windows[Block::k / kLanePositions * SUBS * WINA];
      for (int j = 0; j < Block::k / kLanePositions; ++j) {
        const int cc = chunk * Block::k + r + 8 * j;
        for (int s = 0; s < SUBS; ++s) {
          const bool ok = cc <= c_last && row_ok[s];
          thread T* wr = windows + (j * SUBS + s) * WINA;
          device const T* row = rowp[s] + int64_t(min(cc, c_last)) * plane;
          device const T* core = row + core0[s];
          for (int v = 0; v + 4 <= CORE; v += 4) {
            const vec<T, 4> quad = load4(core + v);
            for (int e = 0; e < 4; ++e) {
              wr[PAD + v + e] = masked<Block::and_masks>(quad[e], ok);
            }
          }
          if constexpr (CORE % 4 != 0) {
            const vec<T, 4> quad = load4(core + CORE - 4);
            for (int e = 4 - CORE % 4; e < 4; ++e) {
              wr[PAD + CORE - 4 + e] = masked<Block::and_masks>(quad[e], ok);
            }
          }
          for (int i = 0; i < PAD; ++i) {
            const int iw = core0[s] - PAD + i;
            const T v = row[max(iw, 0)];
            wr[i] = masked<Block::and_masks>(v, ok && iw >= 0);
          }
          for (int i = 0; i < PAD; ++i) {
            const int iw = core0[s] + CORE + i;
            const T v = row[min(iw, p.conv.W - 1)];
            wr[PAD + CORE + i] = masked<Block::and_masks>(v, ok && iw < p.conv.W);
          }
          for (int i = WIN; i < WINA; ++i) {
            wr[i] = T(0);
          }
        }
      }
      run_taps<T, Block, SW, KW, VEC, WINA, 0>(
          op, a, b, c, wp + (int64_t(kh) * KW * p.chunks + chunk) * run_stride, p.chunks * run_stride, windows);
    }
  }

  reduce_k_groups<c_elements>(c, scratch, k_group, p.k_groups, tiles, tile, lane);
  if (!active || k_group > 0) {
    return;
  }
  const int out_plane = p.conv.outH * p.out_w;
  for (int h = 0; h < c_elements / kLanePositions; ++h) {
    const int o = o0 + r + 8 * h;
    const bool o_ok = o < p.conv.C_out_per_group;
    const int og = g * p.conv.C_out_per_group + o;
    const float bv = p.conv.has_bias && o_ok ? float(bias[og]) : 0.0f;
    float v[kLanePositions];
    for (int i = 0; i < c_elements; ++i) {
      if (Block::c_output(i) == h) {
        v[Block::c_position(i)] = c[i] + bv;
      }
    }
    for (int s = 0; s < SUBS; ++s) {
      const int ow = sub[s].ow;
      device T* dst = output + (int64_t(sub[s].n) * p.conv.C_out + og) * out_plane + int64_t(sub[s].oh) * p.out_w + ow;
      if (!o_ok || q0 + s * VEC >= total) {
        continue;
      }
      if (ow + VEC <= p.out_w) {
        store_run<T, VEC>(dst, v + s * VEC);
      } else {
        for (int e = 0; e < VEC; ++e) {
          if (ow + e < p.out_w) {
            dst[e] = T(v[s * VEC + e]);
          }
        }
      }
    }
  }
}

template <typename T, typename Tile, int SW, int KW, int PAD, bool GROUPS>
[[max_total_threads_per_threadgroup(kConv2dGemmMaxSimdgroups * c10::metal::simdgroup_size)]] kernel void
conv2d_gemm_nhwc(device const T* input [[buffer(0)]],
                 device const T* weight [[buffer(1)]],
                 device T* output [[buffer(2)]],
                 constant Conv2dGemmParams& p [[buffer(3)]],
                 device const T* bias [[buffer(4)]],
                 threadgroup float* scratch [[threadgroup(0)]],
                 uint3 tgid [[threadgroup_position_in_grid]],
                 ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]]) {
  using namespace implicit_gemm;
  constexpr int ROWS = kConv2dGemmNhwcPositions, OUTS = Tile::lane_outputs;
  constexpr int PIX = (ROWS - 1) * SW + KW, HALO = PAD > 0 ? PAD : 1;
  Matmul<T, kTile, Tile::outputs, Tile::k> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  constexpr int c_elements = kTile * Tile::outputs / c10::metal::simdgroup_size;
  for (ushort i = 0; i < c_elements; ++i) {
    c[i] = 0.0f;
  }

  const int tiles = p.simd_m * p.simd_n;
  const int tile = sg >> p.k_groups_shift, k_group = sg & (p.k_groups - 1);
  const int tile_m = tile >> p.simd_n_shift, tile_n = tile & (p.simd_n - 1);
  const int groups = p.groups;
  const int positions = p.conv.outH * p.conv.outW, total = p.conv.N * positions;
  const int tile_q = (int(tgid.y) * p.simd_n + tile_n) * kTile;
  const bool active = int(tgid.x) * p.simd_m + tile_m < groups * p.blocks && tile_q < total;
  if (!active && p.k_groups == 1) {
    return;
  }
  const int block = min(int(tgid.x) * p.simd_m + tile_m, groups * p.blocks - 1);
  const int g = GROUPS ? divide(block, p.blocks, p.inv_blocks) : 0, ob = block - g * p.blocks;
  const int o0 = ob * Tile::outputs + OUTS * lane_group(lane);
  const int r = lane_row(lane);
  const int q0 = min(tile_q + ROWS * r, total - ROWS);
  const int n = divide(q0, positions, p.inv_positions), rem = q0 - n * positions;
  const int oh = divide(rem, p.conv.outW, p.inv_out_w), ow0 = min(rem - oh * p.conv.outW, max(p.out_w, ROWS) - ROWS);
  device const T* image = input + n * p.conv.H * p.conv.W * p.conv.C_in + g * p.conv.C_in_per_group;
  device const T* wp = weight + ((g * p.runs * p.blocks + ob) * c10::metal::simdgroup_size + lane) * kChunk;
  const int64_t run_stride = int64_t(p.blocks) * c10::metal::simdgroup_size * kChunk;
  device const T* zeros = weight + groups * p.runs * run_stride;
  const int iw0 = p.col0 + ow0 * SW - PAD;
  const int pairs = c10::metal::ceil_div(p.chunks, Tile::group_runs);

  for (int kh = 0; kh < p.conv.kH; ++kh) {
    const int ih = oh * p.conv.sH - p.conv.padH + kh * p.conv.dH;
    const bool row_ok = ih >= 0 && ih < p.conv.H;
    device const T* row = image + (clamp(ih, 0, p.conv.H - 1) * p.conv.W + iw0) * p.conv.C_in;
    device const T* mid = row_ok ? row : zeros;
    device const T* left[HALO];
    device const T* right[HALO];
    for (int i = 0; i < PAD; ++i) {
      left[i] = row_ok && iw0 + i >= 0 ? row + i * p.conv.C_in : zeros;
      right[i] = row_ok && iw0 + PIX - PAD + i < p.conv.W ? row + (PIX - PAD + i) * p.conv.C_in : zeros;
    }
    for (int pair = k_group; pair < pairs; pair += p.k_groups) {
      const bool lone = Tile::group_runs == 2 && 2 * pair + 1 == p.chunks;
      const int c0 = pair * 2 * kChunk + (lone ? kQuad : kOctet) * lane_group(lane);
      const bool valid = c0 < p.conv.C_in_per_group;
      device const T* first = valid ? mid + c0 : zeros;
      device const T* pixel[PIX];
      for (int px = PAD; px < PIX - PAD; ++px) {
        pixel[px] = first + px * p.conv.C_in;
      }
      for (int i = 0; i < PAD; ++i) {
        pixel[i] = valid ? left[i] + c0 : zeros;
        pixel[PIX - PAD + i] = valid ? right[i] + c0 : zeros;
      }
      T win[PIX * kOctet];
      if (lone) {
        for (int px = 0; px < PIX; ++px) {
          load_run<T, kQuad>(win + px * kOctet, pixel[px]);
        }
      } else {
        for (int px = 0; px < PIX; ++px) {
          load_run<T, kOctet>(win + px * kOctet, pixel[px]);
        }
      }
      device const T* runs = wp + (kh * KW * p.chunks + Tile::group_runs * pair) * run_stride;
      run_taps_nhwc<T, Tile, SW, KW, 0>(op, a, b, c, runs, p.chunks * run_stride, run_stride, win, lone);
    }
  }

  reduce_k_groups<c_elements>(c, scratch, k_group, p.k_groups, tiles, tile, lane);
  if (!active || k_group > 0) {
    return;
  }
  const int og = g * p.conv.C_out_per_group + o0;
  const bool whole = o0 + OUTS <= p.conv.C_out_per_group;
  float bv[OUTS];
  for (int e = 0; e < OUTS; ++e) {
    bv[e] = p.conv.has_bias && o0 + e < p.conv.C_out_per_group ? float(bias[og + e]) : 0.0f;
  }
  for (int j = 0; j < ROWS; ++j) {
    float v[OUTS];
    for (int i = 0; i < c_elements; ++i) {
      if (Tile::c_position(i) == j) {
        v[Tile::c_output(i)] = c[i] + bv[Tile::c_output(i)];
      }
    }
    const int ow = ow0 + j;
    device T* dst = output + (n * p.conv.outH * p.out_w + oh * p.out_w + ow) * p.conv.C_out + og;
    if (ow >= p.out_w) {
      continue;
    }
    if (whole) {
      store_run<T, OUTS>(dst, v);
    } else {
      for (int e = 0; e < OUTS; ++e) {
        if (o0 + e < p.conv.C_out_per_group) {
          dst[e] = T(v[e]);
        }
      }
    }
  }
}

template <typename T, typename Layout, int VEC, typename Out, bool DIRECT>
[[max_total_threads_per_threadgroup(kConv2dGemmSimdgroups * c10::metal::simdgroup_size)]] kernel void conv2d_gemm_folded(
    device const T* input [[buffer(0)]],
    device const T* weight [[buffer(1)]],
    device T* output [[buffer(2)]],
    constant Conv2dGemmFoldedParams& folded [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace implicit_gemm;
  constexpr int SUBS = kLanePositions / VEC;
  constant Conv2dGemmParams& p = folded.gemm;
  Matmul<T, kTile, kTile, kChunk> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  constexpr int c_elements = kTile * kTile / c10::metal::simdgroup_size;
  for (ushort i = 0; i < c_elements; ++i) {
    c[i] = 0.0f;
  }

  const int positions = p.conv.outH * p.conv.outW, total = p.conv.N * positions;
  const int tile_m = sg >> p.simd_n_shift, tile_n = sg & (p.simd_n - 1);
  const int ob = int(tgid.x) * p.simd_m + tile_m;
  const int tile_q = (int(tgid.y) * p.simd_n + tile_n) * kTile;
  if (ob >= p.blocks || tile_q >= total) {
    return;
  }
  const int q0 = tile_q + kLanePositions * lane_group(lane);
  const int r = lane_row(lane);
  const int ow_last = max(p.out_w, VEC) - VEC;
  SubRun sub[SUBS];
  for (int s = 0; s < SUBS; ++s) {
    const int q = min(q0 + s * VEC, total - VEC);
    sub[s].n = divide(q, positions, p.inv_positions);
    const int rem = q - sub[s].n * positions;
    sub[s].oh = divide(rem, p.conv.outW, p.inv_out_w);
    sub[s].ow = min(rem - sub[s].oh * p.conv.outW, ow_last);
  }
  device const T* wp = weight + (ob * c10::metal::simdgroup_size + lane) * kChunk;
  const int run_stride = p.blocks * c10::metal::simdgroup_size * kChunk;
  const int taps = p.conv.kH * p.conv.kW;
  const int k_last = p.conv.C_in * taps - 1;

  for (int chunk = 0; chunk < p.chunks; ++chunk) {
    T x0[kLanePositions], x1[kLanePositions];
    for (int h = 0; h < 2; ++h) {
      const int k = chunk * kChunk + r + 8 * h;
      const int kc = min(k, k_last);
      const int low = p.weight_channels_last ? p.conv.C_in : taps;
      const int hi = divide(kc, low, p.weight_channels_last ? folded.inv_channels : folded.inv_taps),
                lo = kc - hi * low;
      const int channel = p.weight_channels_last ? lo : hi, tap = p.weight_channels_last ? hi : lo;
      const int kh = divide(tap, p.conv.kW, folded.inv_taps_w), kw = tap - kh * p.conv.kW;
      for (int s = 0; s < SUBS; ++s) {
        const int ih = sub[s].oh * p.conv.sH - p.conv.padH + kh * p.conv.dH;
        const bool ok = k <= k_last && ih >= 0 && ih < p.conv.H;
        device const T* row = input + sub[s].n * folded.input_strides[0] + channel * folded.input_strides[1] +
            clamp(ih, 0, p.conv.H - 1) * folded.input_strides[2];
        const int iw0 = sub[s].ow * p.conv.sW - p.conv.padW + kw * p.conv.dW;
        for (int j = 0; j < VEC; ++j) {
          const int iw = iw0 + j * p.conv.sW;
          const T v = row[clamp(iw, 0, p.conv.W - 1) * folded.input_strides[3]];
          (h ? x1 : x0)[s * VEC + j] = masked<Layout::and_masks>(v, ok && uint(iw) < uint(p.conv.W));
        }
      }
    }
    T t[kChunk];
    if IF_CONSTEXPR (DIRECT) {
      folded_gather<T, Layout, Out>(t, weight, ob, chunk, k_last, p, lane);
    } else {
      load_run<T, kChunk>(t, wp + chunk * run_stride);
    }
    for (int e = 0; e < kChunk; ++e) {
      a[e] = t[e];
    }
    for (int i = 0; i < kChunk; ++i) {
      b[i] = (Layout::b_row(i) ? x1 : x0)[Layout::b_pos(i)];
    }
    op.run(a, b, c);
  }

  float v[4 * kLanePositions];
  for (int h = 0; h < 4; ++h) {
    const int o = ob * kTile + Out::weight_output(lane, 4 * h);
    const float bv = p.conv.has_bias && o < p.conv.C_out ? float(bias[o]) : 0.0f;
    for (int i = 0; i < c_elements; ++i) {
      if (Layout::c_row(i) == 8 * h) {
        v[h * kLanePositions + Layout::c_pos(i)] = c[i] + bv;
      }
    }
  }
  const int first = ob * kTile + Out::weight_output(lane, 0);
  for (int s = 0; s < SUBS; ++s) {
    if (q0 + s * VEC < total) {
      store_folded<T, VEC>(Out(), output, p, sub[s].n, sub[s].oh, sub[s].ow, first, v + s * VEC);
    }
  }
}

template <typename T, int TILES>
[[max_total_threads_per_threadgroup(kConv2dPointwiseMaxSimdgroups * c10::metal::simdgroup_size)]] kernel void
conv2d_gemm_pointwise(device const T* input [[buffer(0)]],
                      device const T* weight [[buffer(1)]],
                      device T* output [[buffer(2)]],
                      constant Conv2dGemmParams& p [[buffer(3)]],
                      device const T* bias [[buffer(4)]],
                      uint3 tgid [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
  using namespace implicit_gemm;
  Matmul<T, kTile, kTile, kChunk> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  constexpr int c_elements = kTile * kTile / c10::metal::simdgroup_size;
  for (ushort i = 0; i < c_elements; ++i) {
    c[i] = 0.0f;
  }
  const int plane = p.conv.H * p.conv.W;
  const int tile_m = sg >> p.simd_n_shift, tile_n = sg & (p.simd_n - 1);
  const int o0 = (int(tgid.y) * p.simd_m + tile_m) * kTile;
  const int q0 = (int(tgid.x) * p.simd_n + tile_n) * (TILES * kTile);
  if (o0 >= p.conv.C_out || q0 >= plane) {
    return;
  }
  const int r = lane_row(lane);
  const int q = q0 + kLanePositions * lane_group(lane);
  using Word = device const uint4*;
  device const T* w = weight + (o0 + r) * p.conv.C_in + kLanePositions * lane_group(lane);
  device const T* x = input + (int(tgid.z) * p.conv.C_in + 8 * (r / 4) + r % 4) * plane + q;
  const int steps = p.conv.C_in / kConv2dPointwiseStep;
  uint4 next[4 * kConv2dPointwisePairSteps];
  for (int s = 0; s < steps; ++s) {
    device const T* ws = w + s * kConv2dPointwiseStep;
    device const T* xs = x + s * kConv2dPointwiseStep * plane;
    uint4 xw[4];
    for (int j = 0; j < 4; ++j) {
      device const T* row = xs + (16 * (j & 1) + 4 * (j >> 1)) * plane;
      xw[j] = *reinterpret_cast<Word>(row);
      if IF_CONSTEXPR (TILES == 2) {
        next[4 * s + j] = *reinterpret_cast<Word>(row + kTile);
      }
    }
    const auto w0 = *reinterpret_cast<Word>(ws), w1 = *reinterpret_cast<Word>(ws + 8 * p.conv.C_in);
    const auto w2 = *reinterpret_cast<Word>(ws + 16 * p.conv.C_in), w3 = *reinterpret_cast<Word>(ws + 24 * p.conv.C_in);
    pointwise_runs<T>(op, a, b, c, w0, w1, w2, w3, xw[0], xw[1], xw[2], xw[3]);
  }
  float bv[4];
  uint4 first[4];
  for (int h = 0; h < 4; ++h) {
    bv[h] = p.conv.has_bias ? float(bias[o0 + r + 8 * h]) : 0.0f;
    first[h] = pointwise_row<T>(c, h, bv[h]);
  }
  device T* y = output + (int(tgid.z) * p.conv.C_out + o0 + r) * plane + q;
  if IF_CONSTEXPR (TILES == 2) {
    pointwise_second<T>(op, a, b, c, w, next, steps, p.conv.C_in);
  }
  for (int h = 0; h < 4; ++h) {
    *reinterpret_cast<device uint4*>(y + 8 * h * plane) = first[h];
    if IF_CONSTEXPR (TILES == 2) {
      *reinterpret_cast<device uint4*>(y + 8 * h * plane + kTile) = pointwise_row<T>(c, h, bv[h]);
    }
  }
}

#define CONV2D_GEMM_ARGS(DT, PARAMS) device const DT*, device const DT*, device DT*, constant PARAMS&, device const DT*

#define INSTANTIATE_CONV2D_GEMM_PACK(DT, NAME, PACK)                                                      \
  template [[host_name("conv2d_gemm_pack_" NAME)]] kernel void conv2d_gemm_pack<DT, implicit_gemm::PACK>( \
      device const DT*, device DT*, constant Conv2dGemmParams&, uint, ushort);

#define INSTANTIATE_CONV2D_GEMM(KERNEL, DT, NAME, BLOCK, SW, KW, PAD, LAST, SUFFIX)         \
  template[[host_name("conv2d_gemm_" NAME "_s" #SW "_k" #KW "_p" #PAD SUFFIX)]] kernel void \
  KERNEL<DT, implicit_gemm::BLOCK, SW, KW, PAD, LAST>(                                      \
      CONV2D_GEMM_ARGS(DT, Conv2dGemmParams), threadgroup float*, uint3, ushort, ushort);

#define INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, SW, KW, PAD)      \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm, DT, NAME, BLOCK, SW, KW, PAD, 8, "_v8") \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm, DT, NAME, BLOCK, SW, KW, PAD, 4, "_v4") \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm_nhwc, DT, "nhwc_" NAME, TILE, SW, KW, PAD, true, "")

// Keep in sync with conv2d_gemm_variant (ConvolutionHeuristics.cpp) and kConv2dGemmSingleMaxTaps.
#define INSTANTIATE_CONV2D_GEMM_TILES(DT, NAME, BLOCK, TILE)                                   \
  INSTANTIATE_CONV2D_GEMM_PACK(DT, NAME, BLOCK)                                                \
  INSTANTIATE_CONV2D_GEMM_PACK(DT, "nhwc_" NAME, TILE)                                         \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm_nhwc, DT, "nhwc_single_" NAME, TILE, 1, 1, 0, false, "") \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm_nhwc, DT, "nhwc_single_" NAME, TILE, 1, 2, 0, false, "") \
  INSTANTIATE_CONV2D_GEMM(conv2d_gemm_nhwc, DT, "nhwc_single_" NAME, TILE, 2, 1, 0, false, "") \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 1, 1, 0)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 1, 2, 0)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 1, 3, 1)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 1, 5, 2)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 1, 7, 3)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 2, 1, 0)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 2, 3, 1)                                \
  INSTANTIATE_CONV2D_GEMM_WIDTH(DT, NAME, BLOCK, TILE, 2, 7, 3)

#define INSTANTIATE_CONV2D_GEMM_NARROW(DT) INSTANTIATE_CONV2D_GEMM_TILES(DT, "narrow_" #DT, NarrowBlock, NarrowTile)
#define INSTANTIATE_CONV2D_GEMM_NARROW8(DT) INSTANTIATE_CONV2D_GEMM_TILES(DT, "narrow8_" #DT, Narrow8Block, Narrow8Tile)

#define INSTANTIATE_CONV2D_GEMM_FOLDED_WEIGHTS(DT, LAYOUT, LNAME, VEC, OUT, ONAME, DIRECT, SUFFIX)           \
  template[[host_name("conv2d_gemm_folded_" #ONAME "_" #DT "_" #LNAME "_v" #VEC SUFFIX)]] kernel void        \
      conv2d_gemm_folded<DT, implicit_gemm::LAYOUT, VEC, implicit_gemm::OUT<implicit_gemm::LAYOUT>, DIRECT>( \
          CONV2D_GEMM_ARGS(DT, Conv2dGemmFoldedParams), uint3, ushort, ushort);

#define INSTANTIATE_CONV2D_GEMM_FOLDED(DT, LAYOUT, LNAME, DIRECT, SUFFIX)                         \
  INSTANTIATE_CONV2D_GEMM_FOLDED_WEIGHTS(DT, LAYOUT, LNAME, 8, SquareBlock, nchw, DIRECT, SUFFIX) \
  INSTANTIATE_CONV2D_GEMM_FOLDED_WEIGHTS(DT, LAYOUT, LNAME, 4, SquareBlock, nchw, DIRECT, SUFFIX) \
  INSTANTIATE_CONV2D_GEMM_FOLDED_WEIGHTS(DT, LAYOUT, LNAME, 8, FoldedNhwc, nhwc, DIRECT, SUFFIX)  \
  INSTANTIATE_CONV2D_GEMM_FOLDED_WEIGHTS(DT, LAYOUT, LNAME, 4, FoldedNhwc, nhwc, DIRECT, SUFFIX)

#define INSTANTIATE_CONV2D_GEMM_LAYOUT(DT, LAYOUT, LNAME) \
  INSTANTIATE_CONV2D_GEMM_TILES(                          \
      DT, #DT "_" #LNAME, SquareBlock<implicit_gemm::LAYOUT>, SquareTile<implicit_gemm::LAYOUT>)

// plan_conv2d_folded takes 16-bit dtypes only, and reads the weights in place (DIRECT) only on 8x8 fragments.
#define INSTANTIATE_CONV2D_GEMM_FOLDED_LAYOUT(DT, LAYOUT, LNAME)                                   \
  INSTANTIATE_CONV2D_GEMM_PACK(DT, "rows_nhwc_" #DT "_" #LNAME, FoldedNhwc<implicit_gemm::LAYOUT>) \
  INSTANTIATE_CONV2D_GEMM_FOLDED(DT, LAYOUT, LNAME, false, "")

#define INSTANTIATE_CONV2D_GEMM_POINTWISE(DT)                                                          \
  template [[host_name("conv2d_gemm_pointwise_" #DT "_t1")]] kernel void conv2d_gemm_pointwise<DT, 1>( \
      CONV2D_GEMM_ARGS(DT, Conv2dGemmParams), uint3, ushort, ushort);                                  \
  template [[host_name("conv2d_gemm_pointwise_" #DT "_t2")]] kernel void conv2d_gemm_pointwise<DT, 2>( \
      CONV2D_GEMM_ARGS(DT, Conv2dGemmParams), uint3, ushort, ushort);

#endif // defined(__METAL__) && C10_METAL_HAS_MPP
