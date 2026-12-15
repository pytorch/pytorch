// GEMM on MetalPerformancePrimitives' matmul2d: C = alpha A B + beta bias for
// half, bfloat and float operands. A threadgroup of simd_m x simd_n simdgroups,
// k_groups groups of them splitting K, computes one (TM simd_m) x (TN simd_n)
// tile of C; each simdgroup multiplies a TM x TN block, accumulating in fp32
// in a cooperative tensor.
//
// mpp_gemm_stepped runs KC of K per matmul2d call from static slices, the
// simdgroups optionally paced; linear grid walked in uber tiles along M or N
// first, or 2-D grid.
// mpp_gemm_reduce sums the fp32 partial planes of a split K (or of addbmm's
// batches) into C with the epilogue.
#pragma once

#include <c10/metal/common.h>

// fp32 partial blocks are exchanged through threadgroup memory this many
// floats (16 KB) at a time, or one K group's blocks at a time when those
// take more.
C10_METAL_CONSTEXPR int32_t kMppGemmReduceSlotFloats = 4096;
// Bytes of a row of C mpp_gemm_reduce stores at once.
C10_METAL_CONSTEXPR int32_t kMppGemmRowStoreBytes = 16;
// Rows of C a threadgroup of mpp_gemm_reduce covers.
C10_METAL_CONSTEXPR int32_t kMppGemmReduceRows = 4;
// An A of at most this many rows is copied to aligned row-major storage, so
// its simdgroups stage it.
C10_METAL_CONSTEXPR int32_t kMppGemmThinACopyRows = 32;
// Bytes a thread of the tensor units holds side by side in a row of C (two
// floats, four halves), which the run stores write at once.
C10_METAL_CONSTEXPR int32_t kMppGemmRunStoreBytes = 8;

// Operand a simdgroup loads to registers before each step.
enum class MppGemmStage : int32_t { None, A, B };

// Steps a paced simdgroup may run ahead of the slowest one.
C10_METAL_CONSTEXPR int32_t kMppGemmPaceLead = 2;

// How the simdgroups of a threadgroup keep in step.
enum class MppGemmPace : int32_t {
  Free, // free running
  Lead, // wait for the simdgroups kMppGemmPaceLead steps behind
  Barrier, // threadgroup barrier
};

// How a finished block leaves a simdgroup's registers.
enum class MppGemmStore : int32_t {
  Tensor, // the cooperative tensor's own store
  Runs, // each thread writes the contiguous runs of a row it holds
};

// Simdgroups a threadgroup holds at most: 16 (512 threads) fit every Apple
// GPU's threadgroup; 32 exceed what Apple7 and Apple8 grant these kernels.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxSimdgroups = 16;
// Longest K step the stepped kernels are built with.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxStep = 256;
// The tiles and K steps of a threadgroup reach less than this past M, N and K.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxOvershoot =
    2 * kMppGemmMaxSimdgroups * kMppGemmMaxStep;

// Tiling knobs of operations/GemmHeuristics.cpp.
// The smallest Ultra GPU.
C10_METAL_CONSTEXPR int32_t kMppGemmUltraCores = 60;
// System-level cache scales roughly at 1 MB per GPU core.
C10_METAL_CONSTEXPR int64_t kMppGemmCacheBytesPerCore = 1 << 20;
// Side of a tensor unit's block and MPP's shortest K step.
C10_METAL_CONSTEXPR int32_t kMppGemmUnit = 16;
// MPP blocks have sides of half units.
C10_METAL_CONSTEXPR int32_t kMppGemmHalfUnit = kMppGemmUnit / 2;
// Longest side of a simdgroup's block.
C10_METAL_CONSTEXPR int32_t kMppGemmBlock = 2 * kMppGemmUnit;
// Simdgroups of a tile along M and N.
C10_METAL_CONSTEXPR int32_t kMppGemmTileSimdgroups = 4;
// Tiles along a side of an uber tile.
C10_METAL_CONSTEXPR int32_t kMppGemmUberTile = 2;
// Threadgroups one K is split across at most.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxSplits = 8;
// Tiles per core of a grid that fills the GPU.
C10_METAL_CONSTEXPR int32_t kMppGemmFullGridPerCore = 4;
// Simdgroups per core that hide memory latency.
C10_METAL_CONSTEXPR int32_t kMppGemmLatencySimdgroupsPerCore = 8;
// fp32 takes this many times more of them.
C10_METAL_CONSTEXPR int32_t kMppGemmFp32LatencyScale = 4;
// K groups a tile doubles up to to reach them.
C10_METAL_CONSTEXPR int32_t kMppGemmLatencyGroups = 4;
// Simdgroups of a tile that doubling stops at.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxGroupsPerTile = 8;
// Steps between paces.
C10_METAL_CONSTEXPR int32_t kMppGemmPaceEvery = 4;
// Tallest C whose row-major B tiles pace with barriers.
C10_METAL_CONSTEXPR int32_t kMppGemmBarrierPaceMaxM = 128;
// Shortest K step the stepped kernels are built with.
C10_METAL_CONSTEXPR int32_t kMppGemmMinStep = 32;
// Operand bytes along K of a step, and of a long one.
C10_METAL_CONSTEXPR int32_t kMppGemmStepBytes = 64;
C10_METAL_CONSTEXPR int32_t kMppGemmLongStepBytes = 128;
// Units of K from which a split takes long steps.
C10_METAL_CONSTEXPR int32_t kMppGemmLongStepUnits = 4;
// Most units of K a K group of a thin product steps by.
C10_METAL_CONSTEXPR int32_t kMppGemmThinStepUnits = 4;
// Long side per core from which whole tiles fill the GPU.
C10_METAL_CONSTEXPR int32_t kMppGemmThinRowsPerCore = 128;
// K or long side from which those tiles split K in two.
C10_METAL_CONSTEXPR int32_t kMppGemmThinLongSide = 16384;
// Simdgroups along the long side of a shorter thin product.
C10_METAL_CONSTEXPR int32_t kMppGemmThinSimdgroups = 2;
// Simdgroups per core from which a thin grid caps its K groups.
C10_METAL_CONSTEXPR int32_t kMppGemmThinBusySimdgroupsPerCore = 2;
// Tiles along a side an Ultra keeps when it widens tiles.
C10_METAL_CONSTEXPR int32_t kMppGemmUltraMinTiles = 64;
// Longest K of a threadgroup on an Ultra, and with a column-major A.
C10_METAL_CONSTEXPR int64_t kMppGemmUltraMaxK = 12288;
C10_METAL_CONSTEXPR int64_t kMppGemmUltraMaxKTransA = 6000;
// Shortest K of a threadgroup when splits fill an Ultra.
C10_METAL_CONSTEXPR int64_t kMppGemmUltraMinK = 512;
// Metal takes threadgroup memory in 16-byte units.
C10_METAL_CONSTEXPR int64_t kMppGemmMinScratchFloats = 4;
// Most planes a 2-D grid stacks along z.
C10_METAL_CONSTEXPR int64_t kMppGemmMaxGridPlanes = 65535;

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
  bool partials; // fp32 blocks go to P for mpp_gemm_reduce, not to C
  bool bias_is_c; // the bias read is C itself (in-place addmm)
  bool grid_2d; // tiles from a 2-D grid instead of the linear raster
  bool c_aligned; // the rows of C are 16-byte aligned (vector stores)
};

static_assert(
    sizeof(MppGemmParams) == 104,
    "MppGemmParams layout must match Metal");

// Function constants specializing the kernels; the host passes them in this
// order.
enum class MppGemmConstant : uint32_t {
  simd_m, // simdgroups along M and N of a threadgroup
  simd_n,
  k_groups, // groups of simd_m x simd_n simdgroups splitting K
  stage, // an MppGemmStage
  pace, // an MppGemmPace
  pace_every, // steps between paces
  aligned, // M and N are multiples of the tile: no edge handling
  k_aligned, // aligned and every split's K is k_iters * KC * k_groups
  store, // an MppGemmStore
  count
};

#if defined(__METAL__) && C10_METAL_HAS_MPP
#include <c10/metal/utils.h>
#include <metal_stdlib>
using namespace metal;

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
constant bool fc_aligned
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::aligned))]];
constant bool fc_k_aligned
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::k_aligned))]];
constant int fc_store
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::store))]];
constant auto fc_staged = static_cast<MppGemmStage>(fc_stage);
constant auto fc_pacing = static_cast<MppGemmPace>(fc_pace);
constant bool fc_store_runs = fc_store == int(MppGemmStore::Runs);

namespace mpp_gemm {

using namespace mpp::tensor_ops;

// MPP's smallest static K step, finishing the tail of K.
constant constexpr int kTailStep = 16;
// A K tail the stepped kernel covers in up to this many kTailStep-wide steps
// takes them; a longer one takes a whole step.
constant constexpr int kMaxTailSteps = 3;

using Ext = dextents<int32_t, 2>;
using Str = metal::array<int32_t, 2>;

template <typename T>
using DeviceTensor = tensor<device T, Ext, tensor_inline>;
template <typename T>
using TgTensor = tensor<threadgroup T, Ext, tensor_inline>;

// One stored operand: `rows` rows of the product dimension (M for A, N for B)
// by `k` of K, with K along the storage rows (KM, i.e. A transposed or B not)
// or along the columns. base is the batch plane; row0 is the storage row the K
// split starts at when K runs along rows.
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
    // MPP indexes a tensor in 32 bits, so batch planes are stepped to here.
    const int64_t a0 = int64_t(batch) * p.a_plane_rows * p.lda;
    const int64_t b0 = int64_t(batch) * p.b_plane_rows * p.ldb;
    const bool active = fc_aligned || (m_off < p.M && n_off < p.N);
    // Shift an edge-straddling block back inside so static slices apply,
    // unless C aliases bias (in-place addmm) where overlapping writes race.
    if (shift_inside) {
      m_off = m_off + R > p.M && p.M >= R ? p.M - R : m_off;
      n_off = n_off + TN > p.N && p.N >= TN ? p.N - TN : n_off;
    }
    return Block{
        {const_cast<device T*>(A) + a0 + (TA ? 0 : k_begin),
         p.lda,
         p.M,
         K,
         TA ? k_begin : 0},
        {const_cast<device T*>(B) + b0 + (TB ? k_begin : 0),
         p.ldb,
         p.N,
         K,
         TB ? 0 : k_begin},
        p.M,
        p.N,
        K,
        m_off,
        n_off,
        active,
        fc_aligned || m_off + R <= p.M,
        fc_aligned || n_off + TN <= p.N,
        batch,
        split};
  }
  bool inside() const {
    return in_m && in_n;
  }
  // Leading steps of K group `group` that run on static slices; the rest
  // handle an edge of M, N or K.
  template <int KC>
  int static_steps(int group, int groups, int k_iters) const {
    if (fc_k_aligned) {
      return k_iters;
    }
    const int whole_k = K - group * KC;
    const int steps =
        inside() && whole_k >= KC ? (whole_k - KC) / (groups * KC) + 1 : 0;
    return min(steps, k_iters);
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
      plane + int64_t(blk.m_off) * p.bias_rs + int64_t(blk.n_off) * p.bias_cs;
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
    if (res.is_valid_element(i)) {
      const auto idx = res.get_multidimensional_index(i);
      if (blk.m_off + idx[1] < blk.M && blk.n_off + idx[0] < blk.N) {
        res[i] = src[int64_t(idx[1]) * p.bias_rs + int64_t(idx[0]) * p.bias_cs];
      }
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
      min(parts, max(1, kMppGemmReduceSlotFloats / (blocks * block_floats)));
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
        if (acc.is_valid_element(i)) {
          acc[i] += other[i];
        }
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
  constexpr int run = kMppGemmRunStoreBytes / sizeof(T);
  constexpr int pair = kMppGemmRunStoreBytes / sizeof(float);
  device T* dst =
      C + blk.batch * p.c_plane + int64_t(blk.m_off) * p.ldc + blk.n_off;
  bias += blk.batch * p.bias_plane + int64_t(blk.m_off) * p.bias_rs + blk.n_off;
  const ushort n = acc.get_capacity();
  for (ushort i = 0; i < n; i += run) {
    if (store_run<T, BIAS, run>(acc, i, dst, bias, p)) {
      continue;
    }
    for (ushort e = i; e < min(n, ushort(i + run)); e += pair) {
      if (run > pair && store_run<T, BIAS, pair>(acc, e, dst, bias, p)) {
        continue;
      }
      for (ushort s = e; s < min(n, ushort(e + pair)); ++s) {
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
    constant MppGemmParams& p) {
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
      if (res.is_valid_element(i)) {
        res[i] = T(p.alpha * acc[i] + p.beta * float(res[i]));
      }
    }
  } else {
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (res.is_valid_element(i)) {
        res[i] = T(p.alpha * acc[i]);
      }
    }
  }
  if (blk.inside()) {
    res.store(DeviceTensor<T>(plane, Ext(p.N, p.M), Str{1, p.ldc})
                  .template slice<TN, R>(blk.n_off, blk.m_off));
  } else {
    res.store(DeviceTensor<T>(
        plane + blk.n_off + int64_t(blk.m_off) * p.ldc,
        Ext(p.N - blk.n_off, p.M - blk.m_off),
        Str{1, p.ldc}));
  }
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
  if (fc_staged == MppGemmStage::A) {
    reg_a.load(sA);
    op.run(reg_a, sB, acc);
  } else if (fc_staged == MppGemmStage::B) {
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

// Keeps the simdgroups of a threadgroup in step. Lead pacing is lock-free:
// each simdgroup publishes its finished step count and periodically waits
// until all simdgroups are within kMppGemmPaceLead steps.
struct Pacer {
  threadgroup atomic_int* done; // finished steps of each simdgroup
  int simdgroups;
  ushort sgid, lane;
  bool lead_paced; // MppGemmPace::Lead with over kMppGemmPaceLead steps to run

  void publish(int steps) const {
    if (lead_paced && lane == 0) {
      atomic_store_explicit(&done[sgid], steps, memory_order_relaxed);
    }
  }
  void wait_lead(int it) const {
    if (int(lane) < simdgroups) {
      while (atomic_load_explicit(&done[lane], memory_order_relaxed) <=
             it - kMppGemmPaceLead) {
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
  }
  void wait(int it) const {
    if (lead_paced && it >= kMppGemmPaceLead && it % fc_pace_every == 0) {
      wait_lead(it);
    } else if (
        fc_pacing == MppGemmPace::Barrier && it && it % fc_pace_every == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
  }
};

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
      !fc_aligned && (p.beta == 0.0f || p.partials || !p.bias_is_c));
  if (!blk.active && fc_pacing == MppGemmPace::Free && groups == 1) {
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
    if (acc.is_valid_element(i)) {
      acc[i] = 0.0f;
    }
  }
  auto reg_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto reg_b = op.template get_right_input_cooperative_tensor<T, T, float>();

  const bool leads = fc_pacing == MppGemmPace::Lead;
  threadgroup float* scratch = tgm + (leads ? kMppGemmMaxSimdgroups : 0);
  const Pacer pacer{
      reinterpret_cast<threadgroup atomic_int*>(tgm),
      blocks * groups,
      sgid,
      lane,
      leads && p.k_iters > kMppGemmPaceLead};
  pacer.publish(0);
  auto static_step = [&](int kk) {
    accumulate_step<KC, T>(op, acc, reg_a, reg_b, blk, whole_a, whole_b, kk);
  };
  auto edge_step = [&](int kk) {
    accumulate_edge_step<KC, T>(op, op_tail, acc, blk, whole_a, whole_b, kk);
  };
  auto steps = [&](int it_begin, int it_end, auto step) {
    for (int it = it_begin; it < it_end; ++it) {
      pacer.wait(it);
      const int kk = (it * groups + group) * KC;
      if (fc_k_aligned || (blk.active && kk < blk.K)) {
        step(kk);
      }
      pacer.publish(it + 1);
    }
  };
  const int static_iters =
      blk.template static_steps<KC>(group, groups, p.k_iters);
  steps(0, static_iters, static_step);
  steps(static_iters, p.k_iters, edge_step);

  if (groups > 1) {
    reduce_groups<TM, TN>(
        acc, scratch, group, groups, blocks, pos, blk.active, make_acc);
  }
  // Return before constructing the T cooperative tensor when using run stores.
  if (stores_runs(blk)) {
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
  if (group > 0 || !blk.active) {
    return;
  }
  store_block<T, TM, TN>(acc, res, blk, C, P, p);
}

// C = epilogue(sum of the fp32 partial planes), one kMppGemmRowStoreBytes-wide
// strip of a row of C per thread. Grid (strips, M, batch).
template <typename T>
kernel void mpp_gemm_reduce(
    device const float* P [[buffer(0)]],
    device T* C [[buffer(1)]],
    constant MppGemmParams& p [[buffer(2)]],
    device const T* bias [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  using namespace mpp_gemm;
  constexpr int strip = kMppGemmRowStoreBytes / sizeof(T);
  constexpr int packed_floats = kMppGemmRowStoreBytes / sizeof(float);
  using Row = ::c10::metal::aligned_vector<T, strip>;
  using Packed = metal::packed_vec<float, packed_floats>;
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
      for (int q = 0; q < strip; q += packed_floats) {
        const Packed x =
            *reinterpret_cast<const device Packed*>(P + i * plane + q);
        for (int j = 0; j < packed_floats; ++j) {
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
    device const T* b = bias + p.bias_plane * batch + int64_t(m) * p.bias_rs +
        int64_t(n0) * p.bias_cs;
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

#define INSTANTIATE_MPP_GEMM_COMMON(DT)                 \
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

INSTANTIATE_MPP_GEMM_COMMON(float)
INSTANTIATE_MPP_GEMM_COMMON(half)
INSTANTIATE_MPP_GEMM_COMMON(bfloat)
INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(float, 8, 32, 32)
INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(float, 8, 64, 32)

#endif // __METAL__ && C10_METAL_HAS_MPP
