// GEMM on MetalPerformancePrimitives' matmul2d: C = alpha A B + beta bias for
// half, bfloat and float operands, tiled per GPU family and core count
// (operations/GemmHeuristics.cpp). A threadgroup of simd_m x simd_n simdgroups,
// k_groups groups of them splitting K, computes one (TM simd_m) x (TN simd_n)
// tile of C; each simdgroup multiplies a TM x TN block, accumulating in fp32
// in a cooperative tensor.
//
// Four kernels, one per way of running K:
//   mpp_gemm_stepped  KC of K per matmul2d call from static slices, the
//                     simdgroups optionally paced; linear grid walked in uber
//                     tiles along M or N first, or 2-D grid.
//   mpp_gemm_whole_k  one matmul2d call per simdgroup over its share of K
//                     (MPP owns the K loop); 2-D or linear grid.
//   mpp_gemm_staged   the tile's panels copied to threadgroup memory as fp32
//                     first, KC of K a step: bf16 on GPUs without bf16 matrix
//                     units (Apple7, Apple8).
//   mpp_gemm_coop     multi-simdgroup cooperative matmul2d over one BM x BN
//                     tile, KC of K a step: fp32 on Apple7 and Apple8.
// mpp_gemm_reduce sums the fp32 partial planes of a split K (or of addbmm's
// batches) into C with the epilogue.
// mpp_gemm_small_k streams very short K (outer products and K <= 2).
#pragma once

#include <c10/metal/common.h>

// fp32 partial blocks are exchanged through threadgroup memory this many
// floats (16 KB) at a time, so the exchange never grows the threadgroup's
// memory past that.
C10_METAL_CONSTEXPR int32_t kMppGemmReduceSlotFloats = 4096;
// Padding floats per row of a staged panel, spreading rows over banks.
C10_METAL_CONSTEXPR int32_t kMppGemmPanelPad = 4;
// Rows per thread for the streaming small-K kernel.
C10_METAL_CONSTEXPR int32_t kMppGemmSmallKRows = 4;
// Bytes of a row of C stored at once (the tile kernels' row stores too).
C10_METAL_CONSTEXPR int32_t kMppGemmRowStoreBytes = 16;
// Bytes a thread of the tensor units holds side by side in a row of C (two
// floats, four halves), which the tile kernels' run stores write at once.
C10_METAL_CONSTEXPR int32_t kMppGemmRunStoreBytes = 8;

// How a finished block leaves a simdgroup's registers.
enum class MppGemmStore : int32_t {
  Tensor, // the cooperative tensor's own store
  Rows, // through threadgroup memory, the tile in whole rows
  Runs, // each thread writes the contiguous runs of a row it holds
  Direct, // whole_k: matmul2d writes straight to C (alpha == 1, beta == 0)
};

// Simdgroups a threadgroup holds at most: 16 (512 threads) fit every Apple
// GPU's threadgroup; 32 exceed what Apple7 and Apple8 grant these kernels.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxSimdgroups = 16;

struct MppGemmParams {
  int32_t M, N, K;
  int32_t lda, ldb, ldc;
  int32_t a_plane_rows, b_plane_rows; // storage rows per batch plane of A, B
  int64_t c_plane, bias_plane; // elements per batch plane of C and the bias
  int32_t bias_rs, bias_cs; // bias strides (row, column)
  float alpha, beta;
  int32_t tiles_m, tiles_n; // tiles of C
  int32_t sub_m, sub_n; // tiles per uber tile (stepped kernel's raster)
  int32_t k_iters; // K steps per simdgroup (stepped kernels)
  int32_t k_chunk, splits; // K per split across threadgroups, their number
  bool raster_m; // uber tiles advance along M first
  bool halves; // whole_k: an edge tile's empty half shares K with the full one
  bool partials; // fp32 blocks go to P for mpp_gemm_reduce, not to C
  bool bias_is_c; // the bias read is C itself (in-place addmm)
  bool grid_2d; // tiles from a 2-D grid instead of the linear raster
  bool c_aligned; // the rows of C are 16-byte aligned (vector stores)
};

// Function constants specializing the kernels; the host passes them in this
// order (see MppGemmSpecialization in GemmHeuristics.h).
enum class MppGemmConstant : uint32_t {
  simd_m, // simdgroups along M and N of a threadgroup
  simd_n,
  k_groups, // groups of simd_m x simd_n simdgroups splitting K
  stage, // operand loaded to registers before each step: 0 none, 1 A, 2 B
  pace, // 0 free running, 1 wait for simdgroups 2 steps behind, 2 barrier
  pace_every, // steps between paces
  aligned, // M and N are multiples of the tile: no edge handling
  k_aligned, // stepped: aligned and every split's K is a multiple of KC *
             // k_groups
  store, // an MppGemmStore
  count
};

#if defined(__METAL__) && C10_METAL_HAS_MPP
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

constant int fc_simd_m
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::simd_m))]];
constant int fc_simd_n
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::simd_n))]];
constant int fc_k_groups
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::k_groups))]];
constant int fc_stage
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::stage))]];
constant int fc_pace
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::pace))]];
constant int fc_pace_every
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::pace_every))]];
constant int fc_aligned
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::aligned))]];
constant int fc_k_aligned
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::k_aligned))]];
constant int fc_store
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::store))]];
constant bool fc_store_rows = fc_store == int(MppGemmStore::Rows);
constant bool fc_store_runs = fc_store == int(MppGemmStore::Runs);
constant bool fc_store_direct = fc_store == int(MppGemmStore::Direct);

namespace mpp_gemm {

using namespace metal;
using namespace mpp::tensor_ops;
using ::c10::metal::simdgroup_size;

// K granularity of a simdgroup's share of K in the whole-K kernel: MPP runs
// 32 of K per internal step, so a share ending mid-step would cost a step.
constant constexpr int kWholeKChunk = 32;
// MPP's smallest static K step, finishing the tail of K.
constant constexpr int kTailStep = 16;
// A K tail the stepped kernel covers in up to this many kTailStep-wide steps
// takes them; a longer one takes a whole step.
constant constexpr int kMaxTailSteps = 3;
// Steps a paced simdgroup may run ahead of the slowest one.
constant constexpr int kPaceLead = 2;
constant constexpr int kReduceSlotFloats = kMppGemmReduceSlotFloats;
constant constexpr int kPanelPad = kMppGemmPanelPad;
constant constexpr int kMaxSimdgroups = kMppGemmMaxSimdgroups;
constant constexpr int kRowStoreBytes = kMppGemmRowStoreBytes;
constant constexpr int kRunStoreBytes = kMppGemmRunStoreBytes;
constant constexpr int kSmallKRows = kMppGemmSmallKRows;

using Ext = dextents<int32_t, 2>;
using Str = metal::array<int32_t, 2>;

template <typename T>
using DeviceTensor = tensor<device T, Ext, tensor_inline>;
template <typename T>
using TgTensor = tensor<threadgroup T, Ext, tensor_inline>;

// One stored operand: `rows` rows of the product dimension (M for A, N for B)
// by `k` of K, with K along the storage rows (KM, i.e. A transposed or B not)
// or along the columns. row0 is the storage row this batch plane (and K split,
// when K runs along rows) starts at.
template <typename T, bool KM>
struct Operand {
  device T* base;
  int ld, rows, k, row0;

  DeviceTensor<T> whole() const {
    return DeviceTensor<T>(
        base, KM ? Ext(rows, row0 + k) : Ext(k, row0 + rows), Str{1, ld});
  }
  template <int R, int KW>
  auto block(thread const DeviceTensor<T>& whole, int r, int kk) const {
    if constexpr (KM) {
      return whole.template slice<R, KW>(r, row0 + kk);
    } else {
      return whole.template slice<KW, R>(kk, row0 + r);
    }
  }
  template <int R>
  auto span(int r, int kk, int ke) const {
    if constexpr (KM) {
      DeviceTensor<T> v(
          base + int64_t(row0 + kk) * ld, Ext(rows, ke - kk), Str{1, ld});
      return v.template slice<R, dynamic_extent>(r, 0);
    } else {
      DeviceTensor<T> v(
          base + kk + int64_t(row0) * ld, Ext(ke - kk, rows), Str{1, ld});
      return v.template slice<dynamic_extent, R>(0, r);
    }
  }
  DeviceTensor<T> edge(int r, int kk, int ke) const {
    if constexpr (KM) {
      return DeviceTensor<T>(
          base + r + int64_t(row0 + kk) * ld,
          Ext(rows - r, ke - kk),
          Str{1, ld});
    } else {
      return DeviceTensor<T>(
          base + kk + int64_t(row0 + r) * ld,
          Ext(ke - kk, rows - r),
          Str{1, ld});
    }
  }
};

struct Tile {
  int m, n;
  uint plane;
};

// Linear grid rasterized in uber tiles of sub_m x sub_n tiles along M or N
// first, clipped at the far edges.
inline Tile raster_tile(uint t, constant MppGemmParams& p) {
  const uint tiles_m = p.tiles_m, tiles_n = p.tiles_n;
  const uint plane = t / (tiles_m * tiles_n);
  t -= plane * tiles_m * tiles_n;
  uint u_m, u_n, w;
  if (p.raster_m) {
    u_n = t / (tiles_m * p.sub_n);
    t -= u_n * tiles_m * p.sub_n;
    w = min(uint(p.sub_n), tiles_n - u_n * p.sub_n);
    u_m = t / (p.sub_m * w);
    t -= u_m * p.sub_m * w;
  } else {
    u_m = t / (tiles_n * p.sub_m);
    t -= u_m * tiles_n * p.sub_m;
    const uint h = min(uint(p.sub_m), tiles_m - u_m * p.sub_m);
    u_n = t / (p.sub_n * h);
    t -= u_n * p.sub_n * h;
    w = min(uint(p.sub_n), tiles_n - u_n * p.sub_n);
  }
  return {int(u_m * p.sub_m + t / w), int(u_n * p.sub_n + t % w), plane};
}

// One batch plane and K split, and the block of C this simdgroup computes.
template <typename T, bool TA, bool TB, int R, int TN>
struct Block {
  Operand<T, TA> a;
  Operand<T, !TB> b;
  int M, N, K;
  int m_off, n_off;
  bool active;
  bool in_m, in_n;
  int batch, split;
  int m_tile, n_tile;

  static Block make(
      device const T* A,
      device const T* B,
      constant MppGemmParams& p,
      Tile tile,
      int m_off,
      int n_off,
      bool shift_inside) {
    const int split = tile.plane % p.splits, batch = tile.plane / p.splits;
    const int k_begin = split * p.k_chunk;
    const int K = split == p.splits - 1 ? p.K - k_begin : p.k_chunk;
    const int ra = batch * p.a_plane_rows, rb = batch * p.b_plane_rows;
    const bool active = fc_aligned || (m_off < p.M && n_off < p.N);
    // Shift an edge-straddling block back inside so static slices apply,
    // unless C aliases bias (in-place addmm) where overlapping writes race.
    if (shift_inside) {
      m_off = m_off + R > p.M && p.M >= R ? p.M - R : m_off;
      n_off = n_off + TN > p.N && p.N >= TN ? p.N - TN : n_off;
    }
    return Block{
        {const_cast<device T*>(A) + (TA ? 0 : k_begin),
         p.lda,
         p.M,
         K,
         ra + (TA ? k_begin : 0)},
        {const_cast<device T*>(B) + (TB ? k_begin : 0),
         p.ldb,
         p.N,
         K,
         rb + (TB ? 0 : k_begin)},
        p.M,
        p.N,
        K,
        m_off,
        n_off,
        active,
        fc_aligned || m_off + R <= p.M,
        fc_aligned || n_off + TN <= p.N,
        batch,
        split,
        tile.m,
        tile.n};
  }
  bool inside() const {
    return in_m && in_n;
  }
  template <int KW>
  auto a_block(thread const DeviceTensor<T>& whole_a, int kk) const {
    return a.template block<R, KW>(whole_a, m_off, kk);
  }
  template <int KW>
  auto b_block(thread const DeviceTensor<T>& whole_b, int kk) const {
    return b.template block<TN, KW>(whole_b, n_off, kk);
  }
};

template <typename T, int R, int TN, typename Res, typename Blk>
inline void load_bias(
    thread Res& res,
    thread const Blk& blk,
    device const T* bias,
    constant MppGemmParams& p) {
  device const T* plane = bias + p.bias_plane * blk.batch;
  device const T* src =
      plane + int64_t(blk.m_off) * p.bias_rs + blk.n_off * p.bias_cs;
  if (p.bias_cs == 1 && blk.inside()) {
    res.load(
        DeviceTensor<T>(
            const_cast<device T*>(plane), Ext(blk.N, blk.M), Str{1, p.bias_rs})
            .template slice<TN, R>(blk.n_off, blk.m_off));
    return;
  }
  if (p.bias_cs == 1) {
    res.load(DeviceTensor<T>(
        const_cast<device T*>(src),
        Ext(blk.N - blk.n_off, blk.M - blk.m_off),
        Str{1, p.bias_rs}));
    return;
  }
  for (ushort i = 0; i < res.get_capacity(); ++i) {
    if (blk.inside() || res.is_valid_element(i)) {
      const auto idx = res.get_multidimensional_index(i);
      res[i] = src[idx[1] * p.bias_rs + idx[0] * p.bias_cs];
    }
  }
}

// Groups 1.. leave their fp32 blocks in threadgroup memory, 16 KB at a time,
// for group 0 to add to its own.
template <int R, int TN, typename Acc, typename MakeAcc>
inline void reduce_groups(
    thread Acc& acc,
    threadgroup float* scratch,
    int group,
    int groups,
    int blocks,
    int slot,
    bool active,
    MakeAcc make_acc) {
  constexpr int block_floats = R * TN;
  const int parts = groups - 1;
  const int slots =
      min(parts, max(1, kReduceSlotFloats / (blocks * block_floats)));
  auto partial = [&](int s) {
    return TgTensor<float>(
        scratch + (s * blocks + slot) * block_floats, Ext(TN, R), Str{1, TN});
  };
  for (int w = 0; w < parts; w += slots) {
    const int mine = group - 1 - w;
    if (group > 0 && mine >= 0 && mine < slots && active) {
      acc.store(partial(mine));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; group == 0 && active && s < min(slots, parts - w); ++s) {
      auto other = make_acc();
      other.load(partial(s));
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        acc[i] += other[i];
      }
    }
    if (w + slots < parts) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Host only selects MppGemmStore::Runs when !p.partials and bias is absent or
// unit-strided along columns, so aligned tiles compile-time dead-code eliminate
// the fallback cooperative tensor store path.
template <typename Blk>
inline bool stores_runs(thread const Blk& blk) {
  return fc_store_runs && blk.active && blk.inside();
}

template <typename T, bool BIAS, int W, typename Acc>
inline bool store_run(
    thread Acc& acc,
    ushort e,
    device T* dst,
    device const T* bias,
    constant MppGemmParams& p) {
  using Run = metal::packed_vec<T, W>;
  const ushort end = ushort(e + W - 1);
  if (end >= acc.get_capacity() || !acc.is_valid_element(e) ||
      !acc.is_valid_element(end)) {
    return false;
  }
  const auto at = acc.get_multidimensional_index(e);
  const auto last = acc.get_multidimensional_index(end);
  if (last[1] != at[1] || last[0] != at[0] + W - 1) {
    return false;
  }
  Run v;
  if constexpr (BIAS) {
    const Run b = *reinterpret_cast<device const Run*>(
        bias + int64_t(at[1]) * p.bias_rs + at[0]);
    for (int j = 0; j < W; ++j) {
      v[j] = T(p.alpha * acc[e + j] + p.beta * float(b[j]));
    }
  } else {
    for (int j = 0; j < W; ++j) {
      v[j] = T(p.alpha * acc[e + j]);
    }
  }
  *reinterpret_cast<device Run*>(dst + int64_t(at[1]) * p.ldc + at[0]) = v;
  return true;
}

template <typename T, bool BIAS, typename Acc, typename Blk>
inline void store_runs(
    thread Acc& acc,
    thread const Blk& blk,
    device T* C,
    device const T* bias,
    constant MppGemmParams& p) {
  constexpr int run = kRunStoreBytes / sizeof(T);
  device T* dst =
      C + blk.batch * p.c_plane + int64_t(blk.m_off) * p.ldc + blk.n_off;
  bias += blk.batch * p.bias_plane + int64_t(blk.m_off) * p.bias_rs + blk.n_off;
  const ushort n = acc.get_capacity();
  for (ushort i = 0; i < n; i += run) {
    if (store_run<T, BIAS, run>(acc, i, dst, bias, p)) {
      continue;
    }
    for (ushort e = i; e < min(n, ushort(i + run)); e += 2) {
      if (run > 2 && store_run<T, BIAS, 2>(acc, e, dst, bias, p)) {
        continue;
      }
      for (ushort s = e; s < min(n, ushort(e + 2)); ++s) {
        if (acc.is_valid_element(s)) {
          const auto c = acc.get_multidimensional_index(s);
          float v = p.alpha * acc[s];
          if constexpr (BIAS) {
            v += p.beta * float(bias[int64_t(c[1]) * p.bias_rs + c[0]]);
          }
          dst[int64_t(c[1]) * p.ldc + c[0]] = T(v);
        }
      }
    }
  }
}

template <typename T, int R, int TN, typename Acc, typename Res, typename Blk>
inline void store_block(
    thread Acc& acc,
    thread Res& res,
    thread const Blk& blk,
    device T* C,
    device float* P,
    threadgroup float* scratch,
    constant MppGemmParams& p,
    int bm,
    int bn,
    int threads,
    uint tid) {
  if (p.partials) {
    device float* plane =
        P + (int64_t(blk.batch) * p.splits + blk.split) * int64_t(p.M) * p.N;
    if (blk.inside()) {
      acc.store(DeviceTensor<float>(plane, Ext(p.N, p.M), Str{1, p.N})
                    .template slice<TN, R>(blk.n_off, blk.m_off));
    } else {
      acc.store(DeviceTensor<float>(
          plane + blk.n_off + int64_t(blk.m_off) * p.N,
          Ext(p.N - blk.n_off, p.M - blk.m_off),
          Str{1, p.N}));
    }
    return;
  }
  device T* plane = C + blk.batch * p.c_plane;
  if (p.beta != 0.0f) {
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      res[i] = T(p.alpha * acc[i] + p.beta * float(res[i]));
    }
  } else {
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      res[i] = T(p.alpha * acc[i]);
    }
  }
  if (!fc_store_rows) {
    if (blk.inside()) {
      res.store(DeviceTensor<T>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                    .template slice<TN, R>(blk.n_off, blk.m_off));
    } else {
      res.store(DeviceTensor<T>(
          plane + blk.n_off + int64_t(blk.m_off) * p.ldc,
          Ext(p.N - blk.n_off, p.M - blk.m_off),
          Str{1, p.ldc}));
    }
    return;
  }
  threadgroup T* tile = reinterpret_cast<threadgroup T*>(scratch);
  if (blk.active) {
    const int off =
        (blk.m_off - blk.m_tile * bm) * bn + blk.n_off - blk.n_tile * bn;
    res.store(TgTensor<T>(tile + off, Ext(TN, R), Str{1, bn}));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr int row_store = kRowStoreBytes / sizeof(T);
  struct alignas(kRowStoreBytes) Row {
    T v[row_store];
  };
  const int m0 = blk.m_tile * bm, n0 = blk.n_tile * bn;
  const int rows = min(bm, p.M - m0), cols = min(bn, p.N - n0);
  for (int i = int(tid) * row_store; i < rows * bn; i += threads * row_store) {
    const int r = i / bn, c = i % bn;
    device T* dst = plane + int64_t(m0 + r) * p.ldc + n0 + c;
    if (c + row_store <= cols) {
      *reinterpret_cast<device Row*>(dst) =
          *reinterpret_cast<threadgroup Row*>(tile + i);
    } else {
      for (int j = 0; j < cols - c; ++j) {
        dst[j] = tile[i + j];
      }
    }
  }
}

inline int2 k_share(int K, int group, int groups) {
  const int chunks = K / kWholeKChunk, base = chunks / groups,
            extra = chunks % groups;
  const int lo = kWholeKChunk * (group * base + min(group, extra));
  const int hi =
      group == groups - 1 ? K : lo + kWholeKChunk * (base + (group < extra));
  return int2(lo, hi);
}

template <typename T, typename Op, typename Acc, typename Blk>
inline void accumulate_tail(
    thread Op& op_tail,
    thread Acc& acc,
    thread const Blk& blk,
    thread const DeviceTensor<T>& whole_a,
    thread const DeviceTensor<T>& whole_b,
    int kk,
    int k_hi) {
  for (; kk < k_hi; kk += kTailStep) {
    if (blk.inside() && kk + kTailStep <= k_hi) {
      auto sA = blk.template a_block<kTailStep>(whole_a, kk);
      auto sB = blk.template b_block<kTailStep>(whole_b, kk);
      op_tail.run(sA, sB, acc);
    } else {
      auto vA = blk.a.edge(blk.m_off, kk, min(kk + kTailStep, k_hi));
      auto vB = blk.b.edge(blk.n_off, kk, min(kk + kTailStep, k_hi));
      op_tail.run(vA, vB, acc);
    }
  }
}

template <
    int R,
    int TN,
    bool TA,
    bool TB,
    typename T,
    typename Acc,
    typename Blk>
inline void accumulate_whole_k(
    thread Acc& acc,
    thread const Blk& blk,
    thread const DeviceTensor<T>& whole_a,
    thread const DeviceTensor<T>& whole_b,
    int k_lo,
    int k_hi) {
  constexpr auto whole = matmul2d_descriptor(
      R, TN, static_cast<int>(dynamic_extent), TA, TB, !is_same_v<T, float>);
  matmul2d<whole, execution_simdgroup> op_k;
  constexpr auto tail = matmul2d_descriptor(
      R,
      TN,
      kTailStep,
      TA,
      TB,
      !is_same_v<T, float>,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<tail, execution_simdgroup> op_tail;
  int kk = k_lo + ((k_hi - k_lo) / kWholeKChunk) * kWholeKChunk;
  if (kk > k_lo && blk.inside()) {
    auto sA = blk.a.template span<R>(blk.m_off, k_lo, kk);
    auto sB = blk.b.template span<TN>(blk.n_off, k_lo, kk);
    op_k.run(sA, sB, acc);
  } else if (kk > k_lo) {
    auto vA = blk.a.edge(blk.m_off, k_lo, kk);
    auto vB = blk.b.edge(blk.n_off, k_lo, kk);
    op_k.run(vA, vB, acc);
  }
  accumulate_tail<T>(op_tail, acc, blk, whole_a, whole_b, kk, k_hi);
}

template <
    int KC,
    typename T,
    typename Op,
    typename Acc,
    typename Blk,
    typename RegA,
    typename RegB>
inline void accumulate_step(
    thread Op& op,
    thread Acc& acc,
    thread RegA& reg_a,
    thread RegB& reg_b,
    thread const Blk& blk,
    thread const DeviceTensor<T>& whole_a,
    thread const DeviceTensor<T>& whole_b,
    int kk) {
  auto sA = blk.template a_block<KC>(whole_a, kk);
  auto sB = blk.template b_block<KC>(whole_b, kk);
  if (fc_stage == 1) {
    reg_a.load(sA);
    op.run(reg_a, sB, acc);
  } else if (fc_stage == 2) {
    reg_b.load(sB);
    op.run(sA, reg_b, acc);
  } else {
    op.run(sA, sB, acc);
  }
}

template <
    int KC,
    typename T,
    typename Op,
    typename OpTail,
    typename Acc,
    typename Blk>
inline void accumulate_edge_step(
    thread Op& op,
    thread OpTail& op_tail,
    thread Acc& acc,
    thread const Blk& blk,
    thread const DeviceTensor<T>& whole_a,
    thread const DeviceTensor<T>& whole_b,
    int kk) {
  const int ke = min(kk + KC, blk.K);
  if (fc_k_groups == 1 &&
      ke - kk <= min(KC - kTailStep, kMaxTailSteps * kTailStep)) {
    accumulate_tail<T>(op_tail, acc, blk, whole_a, whole_b, kk, ke);
    return;
  }
  auto vA = blk.a.edge(blk.m_off, kk, ke);
  auto vB = blk.b.edge(blk.n_off, kk, ke);
  op.run(vA, vB, acc);
}

template <typename T>
inline void fill_panel(
    device const T* src,
    int ld,
    int rows,
    int cols,
    int vr,
    int vc,
    threadgroup float* dst,
    int ldd,
    uint tid,
    int threads) {
  using Packed = metal::packed_vec<T, 4>;
  const int quads = cols / 4;
  for (int i = int(tid); i < rows * quads; i += threads) {
    const int r = i / quads, c = i % quads * 4;
    float4 v = 0.0f;
    if (r < vr && c + 4 <= vc) {
      v = float4(
          *reinterpret_cast<const device Packed*>(src + int64_t(r) * ld + c));
    } else if (r < vr) {
      for (int j = 0; j < 4 && c + j < vc; ++j) {
        v[j] = float(src[int64_t(r) * ld + c + j]);
      }
    }
    *reinterpret_cast<threadgroup float4*>(dst + r * ldd + c) = v;
  }
}

} // namespace mpp_gemm

// C = alpha A B + beta bias, KC of K per step.
template <typename T, bool TA, bool TB, int TM, int TN, int KC>
kernel void mpp_gemm_stepped(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    device float* P [[buffer(3)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    threadgroup float* tgm [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp_gemm;
  using Blk = Block<T, TA, TB, TM, TN>;
  const int sm = fc_simd_m, sn = fc_simd_n, groups = fc_k_groups;
  const int bm = TM * sm, bn = TN * sn, blocks = sm * sn;
  const int threads = blocks * groups * simdgroup_size;
  const Tile tile = p.grid_2d ? Tile{int(tgid.y), int(tgid.x), tgid.z}
                              : raster_tile(tgid.x, p);
  const int group = sgid / blocks, pos = sgid % blocks;
  const Blk blk = Blk::make(
      A,
      B,
      p,
      tile,
      tile.m * bm + pos % sm * TM,
      tile.n * bn + pos / sm * TN,
      !fc_aligned && !fc_store_rows &&
          (p.beta == 0.0f || p.partials || !p.bias_is_c));
  if (!blk.active && fc_pace == 0 && groups == 1 && !fc_store_rows) {
    return;
  }

  constexpr auto desc = matmul2d_descriptor(
      TM,
      TN,
      KC,
      TA,
      TB,
      !is_same_v<T, float>,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  constexpr auto tail = matmul2d_descriptor(
      TM,
      TN,
      kTailStep,
      TA,
      TB,
      !is_same_v<T, float>,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<tail, execution_simdgroup> op_tail;
  const auto whole_a = blk.a.whole();
  const auto whole_b = blk.b.whole();
  using SliceA = decltype(blk.template a_block<KC>(whole_a, 0));
  using SliceB = decltype(blk.template b_block<KC>(whole_b, 0));
  auto make_acc = [&] {
    return op
        .template get_destination_cooperative_tensor<SliceA, SliceB, float>();
  };
  auto acc = make_acc();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  auto reg_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto reg_b = op.template get_right_input_cooperative_tensor<T, T, float>();

  // Lock-free pacing: each simdgroup publishes its finished step count and
  // periodically waits until all simdgroups are within kPaceLead steps.
  threadgroup atomic_int* done = reinterpret_cast<threadgroup atomic_int*>(tgm);
  threadgroup float* scratch = tgm + (fc_pace == 1 ? kMaxSimdgroups : 0);
  const bool paced = fc_pace == 1 && p.k_iters > kPaceLead;
  if (paced && lane == 0) {
    atomic_store_explicit(&done[sgid], 0, memory_order_relaxed);
  }
  auto steps = [&](int it_begin, int it_end, auto inside) {
    for (int it = it_begin; it < it_end; ++it) {
      if (paced && it >= kPaceLead && it % fc_pace_every == 0) {
        if (int(lane) < blocks * groups) {
          while (atomic_load_explicit(&done[lane], memory_order_relaxed) <=
                 it - kPaceLead) {
          }
        }
        simdgroup_barrier(mem_flags::mem_none);
      } else if (fc_pace == 2 && it && it % fc_pace_every == 0) {
        threadgroup_barrier(mem_flags::mem_none);
      }
      const int kk = (it * groups + group) * KC;
      if (fc_k_aligned || (blk.active && kk < blk.K)) {
        if constexpr (decltype(inside)::value) {
          accumulate_step<KC, T>(
              op, acc, reg_a, reg_b, blk, whole_a, whole_b, kk);
        } else {
          accumulate_edge_step<KC, T>(
              op, op_tail, acc, blk, whole_a, whole_b, kk);
        }
      }
      if (paced && lane == 0) {
        atomic_store_explicit(&done[sgid], it + 1, memory_order_relaxed);
      }
    }
  };
  if (fc_k_aligned) {
    steps(0, p.k_iters, true_type());
  } else {
    const int whole_k = blk.K - group * KC;
    const int static_iters =
        blk.inside() && whole_k >= KC ? (whole_k - KC) / (groups * KC) + 1 : 0;
    steps(0, min(static_iters, p.k_iters), true_type());
    steps(min(static_iters, p.k_iters), p.k_iters, false_type());
  }

  // Return before constructing the T cooperative tensor when using run stores.
  if (stores_runs(blk)) {
    if (groups > 1) {
      reduce_groups<TM, TN>(
          acc, scratch, group, groups, blocks, pos, blk.active, make_acc);
    }
    if (group == 0 && p.beta != 0.0f) {
      store_runs<T, true>(acc, blk, C, bias, p);
    } else if (group == 0) {
      store_runs<T, false>(acc, blk, C, bias, p);
    }
    return;
  }
  auto res =
      op.template get_destination_cooperative_tensor<SliceA, SliceB, T>();
  const bool sums = group == 0 && blk.active && !p.partials;
  if (sums && p.beta != 0.0f) {
    load_bias<T, TM, TN>(res, blk, bias, p);
  }
  if (groups > 1) {
    reduce_groups<TM, TN>(
        acc, scratch, group, groups, blocks, pos, blk.active, make_acc);
  }
  if (group > 0 || (!blk.active && !fc_store_rows)) {
    return;
  }
  store_block<T, TM, TN>(
      acc,
      res,
      blk,
      C,
      P,
      scratch,
      p,
      bm,
      bn,
      threads,
      sgid * simdgroup_size + lane);
}

// C = alpha A B + beta bias with MPP running the K loop.
template <typename T, bool TA, bool TB, int TM, int TN>
kernel void mpp_gemm_whole_k(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    device float* P [[buffer(3)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    threadgroup float* tgm [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp_gemm;
  const int sm = fc_simd_m, sn = fc_simd_n;
  const int bm = TM * sm, bn = TN * sn, blocks = sm * sn;
  const int threads = blocks * fc_k_groups * simdgroup_size;
  const Tile tile = p.grid_2d ? Tile{int(tgid.y), int(tgid.x), tgid.z}
                              : raster_tile(tgid.x, p);
  const int group = sgid / blocks, pos = sgid % blocks;
  int m_off = tile.m * bm + pos % sm * TM, n_off = tile.n * bn + pos / sm * TN;
  // When an edge tile fits within its first half, the idle half partners on K.
  const bool half_m = p.halves && sm % 2 == 0 && p.M - tile.m * bm <= bm / 2;
  const bool half_n =
      p.halves && !half_m && sn % 2 == 0 && p.N - tile.n * bn <= bn / 2;
  const bool halves = half_m || half_n;
  const bool partner =
      half_m ? pos % sm >= sm / 2 : half_n && pos / sm >= sn / 2;
  m_off -= partner && half_m ? sm / 2 * TM : 0;
  n_off -= partner && half_n ? sn / 2 * TN : 0;
  constexpr bool can_halve =
      !is_same_v<T, float> && TM % 16 == 0 && (TM % 32 == 0 || TN % 16 == 0);
  const bool half_block =
      can_halve && half_m && sm == 2 && p.M - tile.m * bm <= TM / 2;
  const int groups = halves ? 2 : fc_k_groups;
  const int my_group = halves ? int(partner) : group;
  const int my_slot = !halves ? pos
      : half_m ? pos % sm % max(sm / 2, 1) + pos / sm * max(sm / 2, 1)
               : pos % (blocks / 2);
  const int my_blocks = halves ? blocks / 2 : blocks;

  auto product = [&](auto height) {
    constexpr int R = decltype(height)::value;
    using Blk = Block<T, TA, TB, R, TN>;
    const Blk blk = Blk::make(
        A,
        B,
        p,
        tile,
        m_off,
        n_off,
        !fc_aligned && !fc_store_rows &&
            (p.beta == 0.0f || p.partials || !p.bias_is_c));
    if (!blk.active && groups == 1 && !fc_store_rows) {
      return;
    }
    constexpr auto desc = matmul2d_descriptor(
        R, TN, static_cast<int>(dynamic_extent), TA, TB, !is_same_v<T, float>);
    matmul2d<desc, execution_simdgroup> op;
    if (fc_store_direct) {
      device T* plane = C + blk.batch * p.c_plane;
      if (blk.inside()) {
        auto sA = blk.a.template span<R>(blk.m_off, 0, blk.K);
        auto sB = blk.b.template span<TN>(blk.n_off, 0, blk.K);
        auto sC = DeviceTensor<T>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                      .template slice<TN, R>(blk.n_off, blk.m_off);
        op.run(sA, sB, sC);
      } else {
        auto vA = blk.a.edge(blk.m_off, 0, blk.K);
        auto vB = blk.b.edge(blk.n_off, 0, blk.K);
        DeviceTensor<T> vC(
            plane + blk.n_off + int64_t(blk.m_off) * p.ldc,
            Ext(p.N - blk.n_off, p.M - blk.m_off),
            Str{1, p.ldc});
        op.run(vA, vB, vC);
      }
      return;
    }
    using SliceA = decltype(blk.a.template span<R>(0, 0, 0));
    using SliceB = decltype(blk.b.template span<TN>(0, 0, 0));
    auto make_acc = [&] {
      return op
          .template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    };
    auto acc = make_acc();
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      acc[i] = 0.0f;
    }
    const int2 share = k_share(blk.K, my_group, groups);
    if (blk.active && share.y > share.x) {
      const auto whole_a = blk.a.whole();
      const auto whole_b = blk.b.whole();
      accumulate_whole_k<R, TN, TA, TB, T>(
          acc, blk, whole_a, whole_b, share.x, share.y);
    }
    if (stores_runs(blk)) {
      if (groups > 1) {
        reduce_groups<R, TN>(
            acc,
            tgm,
            my_group,
            groups,
            my_blocks,
            my_slot,
            blk.active,
            make_acc);
      }
      if (my_group == 0 && p.beta != 0.0f) {
        store_runs<T, true>(acc, blk, C, bias, p);
      } else if (my_group == 0) {
        store_runs<T, false>(acc, blk, C, bias, p);
      }
      return;
    }
    auto res =
        op.template get_destination_cooperative_tensor<SliceA, SliceB, T>();
    const bool sums = my_group == 0 && blk.active && !p.partials;
    if (sums && p.beta != 0.0f) {
      load_bias<T, R, TN>(res, blk, bias, p);
    }
    if (groups > 1) {
      reduce_groups<R, TN>(
          acc, tgm, my_group, groups, my_blocks, my_slot, blk.active, make_acc);
    }
    if (my_group > 0 || (!blk.active && !fc_store_rows)) {
      return;
    }
    store_block<T, R, TN>(
        acc,
        res,
        blk,
        C,
        P,
        tgm,
        p,
        bm,
        bn,
        threads,
        sgid * simdgroup_size + lane);
  };
  if constexpr (can_halve) {
    if (half_block) {
      return product(integral_constant<int, TM / 2>());
    }
  }
  product(integral_constant<int, TM>());
}

// C = alpha A B + beta bias from panels of A and B staged in threadgroup
// memory as fp32, KC of K a step (bf16 on Apple7/Apple8).
template <typename T, bool TA, bool TB, int TM, int TN, int KC>
kernel void mpp_gemm_staged(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    device float* P [[buffer(3)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    threadgroup float* tgm [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp_gemm;
  using Blk = Block<T, TA, TB, TM, TN>;
  const int sm = fc_simd_m, sn = fc_simd_n;
  const int bm = TM * sm, bn = TN * sn, threads = sm * sn * simdgroup_size;
  const uint tid = sgid * simdgroup_size + lane;
  const Tile tile = p.grid_2d ? Tile{int(tgid.y), int(tgid.x), tgid.z}
                              : raster_tile(tgid.x, p);
  const Blk blk = Blk::make(
      A,
      B,
      p,
      tile,
      tile.m * bm + sgid % sm * TM,
      tile.n * bn + sgid / sm * TN,
      false);
  const int m0 = tile.m * bm, n0 = tile.n * bn;
  const int rows = min(bm, p.M - m0), cols = min(bn, p.N - n0);

  const int ld_a = (TA ? bm : KC) + kPanelPad,
            ld_b = (TB ? KC : bn) + kPanelPad;
  threadgroup float* panel_a = tgm;
  threadgroup float* panel_b = tgm + (TA ? KC : bm) * ld_a;
  auto a_staged = [&] {
    TgTensor<float> t(panel_a, TA ? Ext(bm, KC) : Ext(KC, bm), Str{1, ld_a});
    const int r = blk.m_off - m0;
    if constexpr (TA) {
      return t.template slice<TM, KC>(r, 0);
    } else {
      return t.template slice<KC, TM>(0, r);
    }
  };
  auto b_staged = [&] {
    TgTensor<float> t(panel_b, TB ? Ext(KC, bn) : Ext(bn, KC), Str{1, ld_b});
    const int c = blk.n_off - n0;
    if constexpr (TB) {
      return t.template slice<KC, TN>(0, c);
    } else {
      return t.template slice<TN, KC>(c, 0);
    }
  };
  constexpr auto desc = matmul2d_descriptor(
      TM,
      TN,
      KC,
      TA,
      TB,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using SliceA = decltype(a_staged());
  using SliceB = decltype(b_staged());
  auto acc =
      op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  for (int kk = 0; kk < blk.K; kk += KC) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int kw = min(KC, blk.K - kk);
    device const T* a_src = blk.a.base +
        (TA ? m0 + int64_t(blk.a.row0 + kk) * p.lda
            : kk + int64_t(blk.a.row0 + m0) * p.lda);
    device const T* b_src = blk.b.base +
        (TB ? kk + int64_t(blk.b.row0 + n0) * p.ldb
            : n0 + int64_t(blk.b.row0 + kk) * p.ldb);
    if constexpr (TA) {
      fill_panel(a_src, p.lda, KC, bm, kw, rows, panel_a, ld_a, tid, threads);
    } else {
      fill_panel(a_src, p.lda, bm, KC, rows, kw, panel_a, ld_a, tid, threads);
    }
    if constexpr (TB) {
      fill_panel(b_src, p.ldb, bn, KC, cols, kw, panel_b, ld_b, tid, threads);
    } else {
      fill_panel(b_src, p.ldb, KC, bn, kw, cols, panel_b, ld_b, tid, threads);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk.active) {
      auto sA = a_staged();
      auto sB = b_staged();
      op.run(sA, sB, acc);
    }
  }
  if (!blk.active) {
    return;
  }
  auto res =
      op.template get_destination_cooperative_tensor<SliceA, SliceB, T>();
  if (!p.partials && p.beta != 0.0f) {
    load_bias<T, TM, TN>(res, blk, bias, p);
  }
  store_block<T, TM, TN>(acc, res, blk, C, P, tgm, p, bm, bn, threads, tid);
}

// C = alpha A B + beta bias with NSG simdgroups collaborating on one BM x BN
// tile, KC of K per step (fp32 on Apple7 and Apple8). When fc_stage > 0, panels
// of A and B are staged in threadgroup memory (with register prefetch when
// fc_stage == 2 on interior tiles) to avoid L1/TLB thrashing on non-NT or
// large-stride operands.
template <typename T, bool TA, bool TB, int BM, int BN, int NSG, int KC>
kernel void mpp_gemm_coop(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    device float* P [[buffer(3)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    threadgroup float* tgm [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sgid [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using namespace mpp_gemm;
  using Blk = Block<T, TA, TB, BM, BN>;
  const Tile tile = p.grid_2d ? Tile{int(tgid.y), int(tgid.x), tgid.z}
                              : raster_tile(tgid.x, p);

  constexpr auto desc = matmul2d_descriptor(
      BM,
      BN,
      KC,
      TA,
      TB,
      !is_same_v<T, float>,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;

  auto store_coop =
      [&](thread auto& acc, thread const Blk& blk, auto make_res) {
        if (fc_store_direct) {
          device float* plane = C + blk.batch * p.c_plane;
          if (blk.inside()) {
            acc.store(DeviceTensor<float>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                          .template slice<BN, BM>(blk.n_off, blk.m_off));
          } else {
            acc.store(DeviceTensor<float>(
                plane + blk.n_off + int64_t(blk.m_off) * p.ldc,
                Ext(p.N - blk.n_off, p.M - blk.m_off),
                Str{1, p.ldc}));
          }
          return;
        }
        if (p.partials) {
          device float* plane = P +
              (int64_t(blk.batch) * p.splits + blk.split) * int64_t(p.M) * p.N;
          if (blk.inside()) {
            acc.store(DeviceTensor<float>(plane, Ext(p.N, p.M), Str{1, p.N})
                          .template slice<BN, BM>(blk.n_off, blk.m_off));
          } else {
            acc.store(DeviceTensor<float>(
                plane + blk.n_off + int64_t(blk.m_off) * p.N,
                Ext(p.N - blk.n_off, p.M - blk.m_off),
                Str{1, p.N}));
          }
          return;
        }
        device float* plane = C + blk.batch * p.c_plane;
        if (p.beta != 0.0f) {
          auto res = make_res();
          load_bias<float, BM, BN>(res, blk, bias, p);
          for (ushort i = 0; i < acc.get_capacity(); ++i) {
            acc[i] = p.alpha * acc[i] + p.beta * res[i];
          }
        } else if (p.alpha != 1.0f) {
          for (ushort i = 0; i < acc.get_capacity(); ++i) {
            acc[i] *= p.alpha;
          }
        }
        if (blk.inside()) {
          acc.store(DeviceTensor<float>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                        .template slice<BN, BM>(blk.n_off, blk.m_off));
        } else {
          acc.store(DeviceTensor<float>(
              plane + blk.n_off + int64_t(blk.m_off) * p.ldc,
              Ext(p.N - blk.n_off, p.M - blk.m_off),
              Str{1, p.ldc}));
        }
      };

  if (fc_stage > 0) {
    constexpr int nth = NSG * simdgroup_size;
    constexpr int ld_a = (TA ? BM : KC) + kPanelPad;
    constexpr int ld_b = (TB ? KC : BN) + kPanelPad;
    threadgroup float* panel_a = tgm;
    threadgroup float* panel_b = tgm + (TA ? KC : BM) * ld_a;
    const uint tid = uint(sgid) * simdgroup_size + lane;

    TgTensor<float> tA(panel_a, TA ? Ext(BM, KC) : Ext(KC, BM), Str{1, ld_a});
    TgTensor<float> tB(panel_b, TB ? Ext(KC, BN) : Ext(BN, KC), Str{1, ld_b});
    auto get_a = [&] {
      if constexpr (TA) {
        return tA.template slice<BM, KC>(0, 0);
      } else {
        return tA.template slice<KC, BM>(0, 0);
      }
    };
    auto get_b = [&] {
      if constexpr (TB) {
        return tB.template slice<KC, BN>(0, 0);
      } else {
        return tB.template slice<BN, KC>(0, 0);
      }
    };
    using TgSliceA = decltype(get_a());
    using TgSliceB = decltype(get_b());
    auto make_acc = [&] {
      return op.template get_destination_cooperative_tensor<
          TgSliceA,
          TgSliceB,
          float>();
    };
    auto acc = make_acc();
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      acc[i] = 0.0f;
    }

    if (fc_stage == 2 && fc_k_aligned) {
      const int split = tile.plane % p.splits, batch = tile.plane / p.splits;
      const int k_begin = split * p.k_chunk;
      const int K = split == p.splits - 1 ? p.K - k_begin : p.k_chunk;
      const int m0 = tile.m * BM, n0 = tile.n * BN;
      const int ra = batch * p.a_plane_rows, rb = batch * p.b_plane_rows;
      constexpr int a_q = (TA ? BM : KC) / 4;
      constexpr int a_it = (TA ? KC : BM) * a_q / nth;
      constexpr int b_q = (TB ? KC : BN) / 4;
      constexpr int b_it = (TB ? BN : KC) * b_q / nth;
      device const float* ap[a_it];
      int ta_off[a_it];
      device const float* bp[b_it];
      int tb_off[b_it];
      device const float* a_base = A +
          (TA ? m0 + int64_t(ra + k_begin) * p.lda
              : k_begin + int64_t(ra + m0) * p.lda);
      device const float* b_base = B +
          (TB ? k_begin + int64_t(rb + n0) * p.ldb
              : n0 + int64_t(rb + k_begin) * p.ldb);
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        const int i = int(tid) + u * nth;
        const int r = i / a_q, c = (i % a_q) * 4;
        ap[u] = a_base + int64_t(r) * p.lda + c;
        ta_off[u] = r * ld_a + c;
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        const int i = int(tid) + u * nth;
        const int r = i / b_q, c = (i % b_q) * 4;
        bp[u] = b_base + int64_t(r) * p.ldb + c;
        tb_off[u] = r * ld_b + c;
      }
      const int64_t a_step = TA ? int64_t(KC) * p.lda : KC;
      const int64_t b_step = TB ? KC : int64_t(KC) * p.ldb;
      float4 ra_v[a_it], rb_v[b_it];
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        ra_v[u] = *reinterpret_cast<const device float4*>(ap[u]);
        ap[u] += a_step;
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        rb_v[u] = *reinterpret_cast<const device float4*>(bp[u]);
        bp[u] += b_step;
      }
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        *reinterpret_cast<threadgroup float4*>(panel_a + ta_off[u]) = ra_v[u];
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        *reinterpret_cast<threadgroup float4*>(panel_b + tb_off[u]) = rb_v[u];
      }
      for (int kk = KC; kk < K; kk += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int u = 0; u < a_it; ++u) {
          ra_v[u] = *reinterpret_cast<const device float4*>(ap[u]);
          ap[u] += a_step;
        }
#pragma unroll
        for (int u = 0; u < b_it; ++u) {
          rb_v[u] = *reinterpret_cast<const device float4*>(bp[u]);
          bp[u] += b_step;
        }
        auto sA = get_a();
        auto sB = get_b();
        op.run(sA, sB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int u = 0; u < a_it; ++u) {
          *reinterpret_cast<threadgroup float4*>(panel_a + ta_off[u]) = ra_v[u];
        }
#pragma unroll
        for (int u = 0; u < b_it; ++u) {
          *reinterpret_cast<threadgroup float4*>(panel_b + tb_off[u]) = rb_v[u];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = get_a();
      auto sB = get_b();
      op.run(sA, sB, acc);
      if (fc_store_direct) {
        device float* plane = C + batch * p.c_plane;
        acc.store(DeviceTensor<float>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                      .template slice<BN, BM>(n0, m0));
        return;
      }
      const Blk blk = Blk::make(A, B, p, tile, m0, n0, false);
      store_coop(acc, blk, make_acc);
      return;
    }

    const Blk blk = Blk::make(A, B, p, tile, tile.m * BM, tile.n * BN, false);
    if (!blk.active) {
      return;
    }
    const int m0 = blk.m_off, n0 = blk.n_off;
    const int whole_k = fc_stage == 2 && blk.inside() ? (blk.K / KC) * KC : 0;
    if (whole_k > 0) {
      constexpr int a_q = (TA ? BM : KC) / 4;
      constexpr int a_it = (TA ? KC : BM) * a_q / nth;
      constexpr int b_q = (TB ? KC : BN) / 4;
      constexpr int b_it = (TB ? BN : KC) * b_q / nth;
      device const float* ap[a_it];
      int ta_off[a_it];
      device const float* bp[b_it];
      int tb_off[b_it];
      device const float* a_base = blk.a.base +
          (TA ? m0 + int64_t(blk.a.row0) * p.lda
              : int64_t(blk.a.row0 + m0) * p.lda);
      device const float* b_base = blk.b.base +
          (TB ? int64_t(blk.b.row0 + n0) * p.ldb
              : n0 + int64_t(blk.b.row0) * p.ldb);
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        const int i = int(tid) + u * nth;
        const int r = i / a_q, c = (i % a_q) * 4;
        ap[u] = a_base + int64_t(r) * p.lda + c;
        ta_off[u] = r * ld_a + c;
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        const int i = int(tid) + u * nth;
        const int r = i / b_q, c = (i % b_q) * 4;
        bp[u] = b_base + int64_t(r) * p.ldb + c;
        tb_off[u] = r * ld_b + c;
      }
      const int64_t a_step = TA ? int64_t(KC) * p.lda : KC;
      const int64_t b_step = TB ? KC : int64_t(KC) * p.ldb;
      float4 ra_v[a_it], rb_v[b_it];
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        ra_v[u] = *reinterpret_cast<const device float4*>(ap[u]);
        ap[u] += a_step;
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        rb_v[u] = *reinterpret_cast<const device float4*>(bp[u]);
        bp[u] += b_step;
      }
#pragma unroll
      for (int u = 0; u < a_it; ++u) {
        *reinterpret_cast<threadgroup float4*>(panel_a + ta_off[u]) = ra_v[u];
      }
#pragma unroll
      for (int u = 0; u < b_it; ++u) {
        *reinterpret_cast<threadgroup float4*>(panel_b + tb_off[u]) = rb_v[u];
      }
      for (int kk = KC; kk < whole_k; kk += KC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int u = 0; u < a_it; ++u) {
          ra_v[u] = *reinterpret_cast<const device float4*>(ap[u]);
          ap[u] += a_step;
        }
#pragma unroll
        for (int u = 0; u < b_it; ++u) {
          rb_v[u] = *reinterpret_cast<const device float4*>(bp[u]);
          bp[u] += b_step;
        }
        auto sA = get_a();
        auto sB = get_b();
        op.run(sA, sB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int u = 0; u < a_it; ++u) {
          *reinterpret_cast<threadgroup float4*>(panel_a + ta_off[u]) = ra_v[u];
        }
#pragma unroll
        for (int u = 0; u < b_it; ++u) {
          *reinterpret_cast<threadgroup float4*>(panel_b + tb_off[u]) = rb_v[u];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = get_a();
      auto sB = get_b();
      op.run(sA, sB, acc);
    }

    const int rows = min(BM, p.M - m0), cols = min(BN, p.N - n0);
    for (int kk = whole_k; kk < blk.K; kk += KC) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int kw = min(KC, blk.K - kk);
      device const T* a_src = blk.a.base +
          (TA ? m0 + int64_t(blk.a.row0 + kk) * p.lda
              : kk + int64_t(blk.a.row0 + m0) * p.lda);
      device const T* b_src = blk.b.base +
          (TB ? kk + int64_t(blk.b.row0 + n0) * p.ldb
              : n0 + int64_t(blk.b.row0 + kk) * p.ldb);
      if constexpr (TA) {
        fill_panel(a_src, p.lda, KC, BM, kw, rows, panel_a, ld_a, tid, nth);
      } else {
        fill_panel(a_src, p.lda, BM, KC, rows, kw, panel_a, ld_a, tid, nth);
      }
      if constexpr (TB) {
        fill_panel(b_src, p.ldb, BN, KC, cols, kw, panel_b, ld_b, tid, nth);
      } else {
        fill_panel(b_src, p.ldb, KC, BN, kw, cols, panel_b, ld_b, tid, nth);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sA = get_a();
      auto sB = get_b();
      op.run(sA, sB, acc);
    }
    store_coop(acc, blk, make_acc);
    return;
  }

  const Blk blk = Blk::make(
      A,
      B,
      p,
      tile,
      tile.m * BM,
      tile.n * BN,
      !fc_aligned && (p.beta == 0.0f || p.partials || !p.bias_is_c));
  if (!blk.active) {
    return;
  }
  const auto whole_a = blk.a.whole();
  const auto whole_b = blk.b.whole();
  using SliceA = decltype(blk.template a_block<KC>(whole_a, 0));
  using SliceB = decltype(blk.template b_block<KC>(whole_b, 0));
  auto make_acc = [&] {
    return op
        .template get_destination_cooperative_tensor<SliceA, SliceB, float>();
  };
  auto acc = make_acc();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  if (fc_k_aligned) {
    for (int kk = 0; kk < blk.K; kk += KC) {
      auto sA = blk.template a_block<KC>(whole_a, kk);
      auto sB = blk.template b_block<KC>(whole_b, kk);
      op.run(sA, sB, acc);
    }
  } else {
    const int whole_k = blk.inside() ? (blk.K / KC) * KC : 0;
    for (int kk = 0; kk < whole_k; kk += KC) {
      auto sA = blk.template a_block<KC>(whole_a, kk);
      auto sB = blk.template b_block<KC>(whole_b, kk);
      op.run(sA, sB, acc);
    }
    for (int kk = whole_k; kk < blk.K; kk += KC) {
      auto vA = blk.a.edge(blk.m_off, kk, min(kk + KC, blk.K));
      auto vB = blk.b.edge(blk.n_off, kk, min(kk + KC, blk.K));
      op.run(vA, vB, acc);
    }
  }
  store_coop(acc, blk, make_acc);
}

// C = epilogue(sum of the fp32 partial planes), one kRowStoreBytes-wide strip
// of a row of C per thread. Grid (strips, M, batch).
template <typename T>
kernel void mpp_gemm_reduce(
    device const float* P [[buffer(0)]],
    device T* C [[buffer(1)]],
    constant MppGemmParams& p [[buffer(2)]],
    device const T* bias [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  using namespace mpp_gemm;
  constexpr int strip = kRowStoreBytes / sizeof(T);
  struct alignas(kRowStoreBytes) Row {
    T v[strip];
  };
  using Packed = metal::packed_vec<float, 4>;
  const int n0 = gid.x * strip, m = gid.y, batch = gid.z;
  if (n0 >= p.N || m >= p.M) {
    return;
  }
  const int cols = min(strip, p.N - n0);
  const int64_t plane = int64_t(p.M) * p.N;
  P += batch * p.splits * plane + int64_t(m) * p.N + n0;
  float v[strip] = {};
  for (int i = 0; i < p.splits; ++i) {
    if (cols == strip) {
      for (int q = 0; q < strip; q += 4) {
        const Packed x =
            *reinterpret_cast<const device Packed*>(P + i * plane + q);
        for (int j = 0; j < 4; ++j) {
          v[q + j] += x[j];
        }
      }
    } else {
      for (int j = 0; j < cols; ++j) {
        v[j] += P[i * plane + j];
      }
    }
  }
  for (int j = 0; j < strip; ++j) {
    v[j] *= p.alpha;
  }
  if (p.beta != 0.0f) {
    device const T* b =
        bias + p.bias_plane * batch + int64_t(m) * p.bias_rs + n0 * p.bias_cs;
    for (int j = 0; j < cols; ++j) {
      v[j] += p.beta * float(b[j * p.bias_cs]);
    }
  }
  Row out;
  for (int j = 0; j < strip; ++j) {
    out.v[j] = T(v[j]);
  }
  device T* dst = C + batch * p.c_plane + int64_t(m) * p.ldc + n0;
  if (cols == strip && p.c_aligned) {
    *reinterpret_cast<device Row*>(dst) = out;
  } else {
    for (int j = 0; j < cols; ++j) {
      dst[j] = out.v[j];
    }
  }
}

// C = alpha A B + beta bias for tiny-K products (outer products and K <= 2).
// Grid (strips, row groups, planes of C); addbmm sums p.splits planes.
template <typename T, bool TA, bool TB>
kernel void mpp_gemm_small_k(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    constant MppGemmParams& p [[buffer(3)]],
    device const T* bias [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
  using namespace mpp_gemm;
  constexpr int strip = kRowStoreBytes / sizeof(T);
  struct alignas(kRowStoreBytes) Row {
    T v[strip];
  };
  const int n0 = gid.x * strip, m0 = gid.y * kSmallKRows, batch = gid.z;
  if (n0 >= p.N || m0 >= p.M) {
    return;
  }
  const int rows = min(kSmallKRows, p.M - m0), cols = min(strip, p.N - n0);
  using Packed = metal::packed_vec<T, 4>;
  float acc[kSmallKRows][strip] = {};
  for (int s = 0; s < p.splits; ++s) {
    const int plane = batch * p.splits + s;
    device const T* a = A + int64_t(plane) * p.a_plane_rows * p.lda;
    device const T* b = B + int64_t(plane) * p.b_plane_rows * p.ldb;
    for (int k = 0; k < p.K; ++k) {
      const int n_stride = TB ? p.ldb : 1, m_stride = TA ? 1 : p.lda;
      device const T* bs =
          b + (TB ? int64_t(n0) * p.ldb + k : int64_t(k) * p.ldb + n0);
      device const T* as =
          a + (TA ? int64_t(k) * p.lda + m0 : int64_t(m0) * p.lda + k);
      float bk[strip], ak[kSmallKRows];
      if (n_stride == 1 && cols == strip) {
        for (int q = 0; q < strip; q += 4) {
          const Packed v = *reinterpret_cast<const device Packed*>(bs + q);
          for (int j = 0; j < 4; ++j) {
            bk[q + j] = float(v[j]);
          }
        }
      } else {
        for (int j = 0; j < strip; ++j) {
          bk[j] = j < cols ? float(bs[int64_t(j) * n_stride]) : 0.0f;
        }
      }
      if (m_stride == 1 && rows == kSmallKRows) {
        for (int q = 0; q < kSmallKRows; q += 4) {
          const Packed v = *reinterpret_cast<const device Packed*>(as + q);
          for (int r = 0; r < 4; ++r) {
            ak[q + r] = float(v[r]);
          }
        }
      } else {
        for (int r = 0; r < kSmallKRows; ++r) {
          ak[r] = r < rows ? float(as[int64_t(r) * m_stride]) : 0.0f;
        }
      }
      for (int r = 0; r < kSmallKRows; ++r) {
        for (int j = 0; j < strip; ++j) {
          acc[r][j] += ak[r] * bk[j];
        }
      }
    }
  }
  device T* c = C + batch * p.c_plane + int64_t(m0) * p.ldc + n0;
  device const T* bias_c =
      bias + batch * p.bias_plane + int64_t(m0) * p.bias_rs + n0 * p.bias_cs;
  for (int r = 0; r < rows; ++r) {
    float v[strip];
    for (int j = 0; j < strip; ++j) {
      v[j] = p.alpha * acc[r][j];
    }
    if (p.beta != 0.0f) {
      for (int j = 0; j < cols; ++j) {
        v[j] += p.beta * float(bias_c[int64_t(r) * p.bias_rs + j * p.bias_cs]);
      }
    }
    Row out;
    for (int j = 0; j < strip; ++j) {
      out.v[j] = T(v[j]);
    }
    device T* dst = c + int64_t(r) * p.ldc;
    if (cols == strip && p.c_aligned) {
      *reinterpret_cast<device Row*>(dst) = out;
    } else {
      for (int j = 0; j < cols; ++j) {
        dst[j] = out.v[j];
      }
    }
  }
}

#define INSTANTIATE_MPP_GEMM_SMALL_K(DT, TA, TB)                          \
  template [[host_name("mpp_gemm_small_k_" #DT "_" #TA #TB)]] kernel void \
  mpp_gemm_small_k<DT, TA, TB>(                                           \
      device const DT*,                                                   \
      device const DT*,                                                   \
      device DT*,                                                         \
      constant MppGemmParams&,                                            \
      device const DT*,                                                   \
      uint3);

#define INSTANTIATE_MPP_GEMM_STEPPED(DT, TA, TB, TM, TN, KC)               \
  template [[host_name("mpp_gemm_stepped_" #DT "_" #TA #TB "_" #TM "_" #TN \
                       "_" #KC)]] kernel void                              \
  mpp_gemm_stepped<DT, TA, TB, TM, TN, KC>(                                \
      device const DT*,                                                    \
      device const DT*,                                                    \
      device DT*,                                                          \
      device float*,                                                       \
      constant MppGemmParams&,                                             \
      device const DT*,                                                    \
      threadgroup float*,                                                  \
      uint3,                                                               \
      ushort,                                                              \
      ushort);

#define INSTANTIATE_MPP_GEMM_WHOLE_K(DT, TA, TB, TM, TN)                      \
  template [[host_name("mpp_gemm_whole_k_" #DT "_" #TA #TB "_" #TM "_" #TN)]] \
  kernel void mpp_gemm_whole_k<DT, TA, TB, TM, TN>(                           \
      device const DT*,                                                       \
      device const DT*,                                                       \
      device DT*,                                                             \
      device float*,                                                          \
      constant MppGemmParams&,                                                \
      device const DT*,                                                       \
      threadgroup float*,                                                     \
      uint3,                                                                  \
      ushort,                                                                 \
      ushort);

#define INSTANTIATE_MPP_GEMM_STAGED(DT, TA, TB, TM, TN, KC)                  \
  template [[host_name("mpp_gemm_staged_" #DT "_" #TA #TB "_" #TM "_" #TN)]] \
  kernel void mpp_gemm_staged<DT, TA, TB, TM, TN, KC>(                       \
      device const DT*,                                                      \
      device const DT*,                                                      \
      device DT*,                                                            \
      device float*,                                                         \
      constant MppGemmParams&,                                               \
      device const DT*,                                                      \
      threadgroup float*,                                                    \
      uint3,                                                                 \
      ushort,                                                                \
      ushort);

#define INSTANTIATE_MPP_GEMM_COOP(DT, TA, TB, BM, BN, NSG, KC)          \
  template [[host_name("mpp_gemm_coop_" #DT "_" #TA #TB "_" #BM "_" #BN \
                       "_" #KC)]] kernel void                           \
  mpp_gemm_coop<DT, TA, TB, BM, BN, NSG, KC>(                           \
      device const DT*,                                                 \
      device const DT*,                                                 \
      device DT*,                                                       \
      device float*,                                                    \
      constant MppGemmParams&,                                          \
      device const DT*,                                                 \
      threadgroup float*,                                               \
      uint3,                                                            \
      ushort,                                                           \
      ushort);

#define INSTANTIATE_MPP_GEMM_REDUCE(DT)                      \
  template [[host_name("mpp_gemm_reduce_" #DT)]] kernel void \
  mpp_gemm_reduce<DT>(                                       \
      device const float*,                                   \
      device DT*,                                            \
      constant MppGemmParams&,                               \
      device const DT*,                                      \
      uint3);

#define INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, TM, TN, KC) \
  INSTANTIATE_MPP_GEMM_STEPPED(DT, 0, 0, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STEPPED(DT, 0, 1, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STEPPED(DT, 1, 0, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STEPPED(DT, 1, 1, TM, TN, KC)

#define INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, TM, TN) \
  INSTANTIATE_MPP_GEMM_WHOLE_K(DT, 0, 0, TM, TN)         \
  INSTANTIATE_MPP_GEMM_WHOLE_K(DT, 0, 1, TM, TN)         \
  INSTANTIATE_MPP_GEMM_WHOLE_K(DT, 1, 0, TM, TN)         \
  INSTANTIATE_MPP_GEMM_WHOLE_K(DT, 1, 1, TM, TN)

#define INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(DT, TM, TN, KC) \
  INSTANTIATE_MPP_GEMM_STAGED(DT, 0, 0, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STAGED(DT, 0, 1, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STAGED(DT, 1, 0, TM, TN, KC)         \
  INSTANTIATE_MPP_GEMM_STAGED(DT, 1, 1, TM, TN, KC)

#define INSTANTIATE_MPP_GEMM_COOP_LAYOUTS(DT, BM, BN, NSG, KC) \
  INSTANTIATE_MPP_GEMM_COOP(DT, 0, 0, BM, BN, NSG, KC)         \
  INSTANTIATE_MPP_GEMM_COOP(DT, 0, 1, BM, BN, NSG, KC)         \
  INSTANTIATE_MPP_GEMM_COOP(DT, 1, 0, BM, BN, NSG, KC)         \
  INSTANTIATE_MPP_GEMM_COOP(DT, 1, 1, BM, BN, NSG, KC)

// Keep in sync with mpp_gemm_plan in operations/GemmHeuristics.cpp.
#define INSTANTIATE_MPP_GEMM_COMMON(DT)                 \
  INSTANTIATE_MPP_GEMM_SMALL_K(DT, 0, 0)                \
  INSTANTIATE_MPP_GEMM_SMALL_K(DT, 0, 1)                \
  INSTANTIATE_MPP_GEMM_SMALL_K(DT, 1, 0)                \
  INSTANTIATE_MPP_GEMM_SMALL_K(DT, 1, 1)                \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 8, 16, 32)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 8, 32)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 16, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 32, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 64, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 8, 32)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 16, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 32, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 8, 16, 64)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 8, 64)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 16, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 32, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 8, 64)   \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 16, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 32, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 8, 16, 256)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 8, 256)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 16, 256) \
  INSTANTIATE_MPP_GEMM_REDUCE(DT)

#define INSTANTIATE_MPP_GEMM_WHOLE_K_TYPE(DT)      \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 8, 16)  \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 8, 32)  \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 8, 64)  \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 16, 16) \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 16, 32) \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 16, 64) \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 32, 16) \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 32, 32) \
  INSTANTIATE_MPP_GEMM_WHOLE_K_LAYOUTS(DT, 64, 16)

INSTANTIATE_MPP_GEMM_COMMON(float)
INSTANTIATE_MPP_GEMM_COMMON(half)
INSTANTIATE_MPP_GEMM_COMMON(bfloat)
INSTANTIATE_MPP_GEMM_WHOLE_K_TYPE(half)
INSTANTIATE_MPP_GEMM_WHOLE_K_TYPE(bfloat)
// fp32 on Apple7 to Apple9 steps K from any whole-K block (mpp_gemm_plan).
INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(float, 8, 32, 32)
INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(float, 8, 64, 32)
INSTANTIATE_MPP_GEMM_COOP_LAYOUTS(float, 64, 32, 2, 16)
INSTANTIATE_MPP_GEMM_COOP_LAYOUTS(float, 64, 64, 4, 16)
INSTANTIATE_MPP_GEMM_COOP(float, 1, 0, 64, 128, 8, 16)
INSTANTIATE_MPP_GEMM_COOP(float, 0, 1, 128, 64, 8, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 8, 16, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 8, 64, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 16, 8, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 16, 16, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 16, 32, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 32, 16, 16)
INSTANTIATE_MPP_GEMM_STAGED_LAYOUTS(bfloat, 32, 32, 16)

#endif // __METAL__ && C10_METAL_HAS_MPP
