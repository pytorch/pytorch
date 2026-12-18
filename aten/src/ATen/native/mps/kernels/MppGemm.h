// MetalPerformancePrimitives' matmul2d computes C = alpha A B + beta bias.
// Each threadgroup covers a (TM * simd_m) x (TN * simd_n) tile of C.
// Within it, simd_m x simd_n simdgroups each accumulate a TM x TN block
// in fp32. When k_groups > 1, several such sets work on different parts of K
// and reduce their blocks through threadgroup memory.
//
// mpp_gemm_stepped advances by KC along K, using smaller steps for the tail.
// When several threadgroups share a tile or addbmm sums several batches,
// mpp_gemm_reduce combines their fp32 partials before applying alpha and beta.
#pragma once

#include <c10/metal/common.h>

// fp32 partial blocks are exchanged through threadgroup memory this many
// floats (16 KB) at a time, or one K group's blocks at a time when those
// take more.
C10_METAL_CONSTEXPR int32_t kMppGemmReduceSlotFloats = 4096;
// Bytes of a row of C mpp_gemm_reduce stores at once.
C10_METAL_CONSTEXPR int32_t kMppGemmRowStoreBytes = 16;
// when we do split K kernels, kMppGemmReduceRows is the number of rows
// one threadgroup gets for reducing the partials (i.e. 2nd kernel launch)
// e.g. fp32 A @ B where A is [128 x 16384], B is [16384, 2048]
// we pick to split this into 2, which makes two partial planes,
// shaped [2x128x2048]
// then 16 x 32 (i.e. 128 / kMppGemmReduceRows), i.e. 512 threadgroups
// each add the planes of 4 (i.e. kMppGemmReduceRows) rows x 128 columns of C.
C10_METAL_CONSTEXPR int32_t kMppGemmReduceRows = 4;
// number of bytes of a row of output tensor, single thread holds which then
// we write with store_run(s) functions.
// e.g. half output: 8 / 2 = 4 elements, so a thread holding row 5,
// cols 8..11 of its block writes those 4 halves to C in a single 8 byte store.
// if its elements are not 4 adjacent ones of a row, it tries 2, then 1.
C10_METAL_CONSTEXPR int32_t kMppGemmRunStoreBytes = 8;

// Reuse a strip of B across four rows without spilling fp32 accumulators.
C10_METAL_CONSTEXPR int32_t kMppGemmSmallKRows = 4;
// Up to four outer products are cheaper than setting up matmul2d on Apple7-9.
C10_METAL_CONSTEXPR int32_t kMppGemmSmallKMax = 4;

// Operand a simdgroup loads to registers before each step.
enum class MppGemmStage : int32_t { None, A, B };

// How the simdgroups of a threadgroup keep in step.
enum class MppGemmPace : int32_t {
  Free, // free running
  Lead, // wait for the simdgroups kPaceLead steps behind
  Barrier, // threadgroup barrier
};

// Simdgroups a threadgroup holds at most: 16 (512 threads) fit every Apple
// GPU's threadgroup; 32 exceed what Apple7 and Apple8 grant these kernels.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxSimdgroups = 16;
// longest K step built (i.e. KC)
C10_METAL_CONSTEXPR int32_t kMppGemmMaxStep = 64;
// Reserve room for the last, possibly incomplete, K step.
C10_METAL_CONSTEXPR int32_t kMppGemmMaxOvershoot =
    2 * kMppGemmMaxSimdgroups * kMppGemmMaxStep;

#ifndef __METAL__
// On macOS 27 a row stride wraps at 256 MiB.
C10_METAL_CONSTEXPR int64_t kMppGemmRowStrideLimit = int64_t{1} << 28;
// addbmm sums all products into one [M x N] output. If both inputs repeat,
// scale a single product by the batch count. Otherwise choose between:
// 1) partials: every batch writes its [M x N] product to its own fp32 plane,
//    then the reduce kernel reads the planes back and sums them. each element
//    of a plane is touched kMppGemmPartialPasses = 2 times (1 write, 1 read),
//    so this costs 2 * M * N per batch
// 2) fold: put the batches next to each other along K, so it becomes a single
//    matmul with no partials. Budget M * K for A and K * N if B is not
//    contiguous. With one broadcast operand, accumulate batches in registers
//    so the shared matrix never needs to be repeated in memory.
// For contiguous B, this reduces to K < kMppGemmPartialPasses * N.
// e.g. A is [8 x 64 x K], B is [8 x K x 256], output is [64 x 256]
// K = 100: 100 < 2 * 256, we fold into A [64 x 800] @ B [800 x 256]
// K = 1024: 1024 > 2 * 256, we use partials shaped [8 x 64 x 256]
C10_METAL_CONSTEXPR int32_t kMppGemmPartialPasses = 2;
// Keep broadcast partials in the MPS allocator's small pool (kMaxSmallAlloc).
// Larger outputs accumulate all batches directly in the registers of each tile.
C10_METAL_CONSTEXPR int64_t kMppGemmBroadcastPartialFloats =
    (1024 * 1024) / sizeof(float);
#endif

// Fixed tile geometry and launch limits. Dispatch thresholds live in
// mps_tuning.json.
C10_METAL_CONSTEXPR int32_t kMppGemmUltraCores = 60; // the smallest Ultra GPU
// smallest matmul MPP runs as one piece: 16 x 16 x 16 (M x N x K).
// TM, TN and KC are sized in these units.
C10_METAL_CONSTEXPR int32_t kMppGemmUnit = 16;
C10_METAL_CONSTEXPR int32_t kMppGemmBlock = 2 * kMppGemmUnit; // max block side
// Halve a block when padding would cost at least one eighth of its rows.
C10_METAL_CONSTEXPR int32_t kMppGemmEdgeRows = 8 * kMppGemmUnit;
C10_METAL_CONSTEXPR int32_t kMppGemmUberTile = 2; // tiles along its side
C10_METAL_CONSTEXPR int32_t kMppGemmMaxSplits = 8; // threadgroups along K
// Each simdgroup covers a 32x32 block. Eight adjacent tiles reuse one
// 32 KiB strip of 64x16 panels. Eight groups double the K step.
C10_METAL_CONSTEXPR int32_t kMppGemmStagedSide = 2 * kMppGemmBlock;
C10_METAL_CONSTEXPR int32_t kMppGemmStagedRaster = 8;
C10_METAL_CONSTEXPR int32_t kMppGemmStagedGroups =
    kMppGemmStagedSide * kMppGemmStagedSide / (kMppGemmBlock * kMppGemmBlock);
// For small grids, the cost of staging is recovered only on a deep K.
C10_METAL_CONSTEXPR int32_t kMppGemmStagedDeepK = 128 * kMppGemmUnit;
C10_METAL_CONSTEXPR int32_t kMppGemmPanelWidth =
    kMppGemmRowStoreBytes / sizeof(float);

// K groups a tile doubles up to to hide memory latency.
C10_METAL_CONSTEXPR int32_t kMppGemmLatencyGroups = 4;
C10_METAL_CONSTEXPR int32_t kMppGemmMaxGroupsPerTile = 8; // doubling stops here
C10_METAL_CONSTEXPR int32_t kMppGemmPaceEvery = 4; // steps between paces
C10_METAL_CONSTEXPR int32_t kMppGemmMinStep = 32; // shortest K step built
// Amortize the reduction over at least four 32-wide K steps. Limit
// extra fp32 storage on deep reductions to about eight rows of length K.
C10_METAL_CONSTEXPR int32_t kMppGemmMinChunk = 4 * kMppGemmMinStep;
C10_METAL_CONSTEXPR int32_t kMppGemmPartialRows = 8;
// Share inputs across four blocks in a row or a 2x2 tile.
C10_METAL_CONSTEXPR int32_t kMppGemmReuseGroups = 4;
// Most units of K a K group of a thin product steps by.
C10_METAL_CONSTEXPR int32_t kMppGemmThinStepUnits = 4;
// Simdgroups along the long side of a shorter thin product.
C10_METAL_CONSTEXPR int32_t kMppGemmThinSimdgroups = 2;
C10_METAL_CONSTEXPR int64_t kMppGemmMinScratchFloats = 4; // 16-byte Metal unit
C10_METAL_CONSTEXPR int64_t kMppGemmMaxGridPlanes = 65535; // max planes along z

struct MppGemmParams {
  int32_t M, N, K;
  int32_t lda, ldb, ldc;
  int32_t a_plane_rows, b_plane_rows; // storage rows per batch plane of A, B
  int32_t batch_count, batch_step; // input batches and parallel output planes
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
    sizeof(MppGemmParams) == 112,
    "MppGemmParams layout must match Metal");

// Function constants specializing the kernels; the host passes them in this
// order.
enum class MppGemmConstant : uint32_t {
  aligned, // M and N are multiples of the tile: no edge handling
  direct, // store runs or the full fp32 accumulator directly
  combine_batches, // each plane accumulates multiple products for addbmm
  simd_m, // simdgroups along M and N of a threadgroup
  simd_n,
  k_groups, // groups of simd_m x simd_n simdgroups splitting K
  stage, // an MppGemmStage
  pace, // an MppGemmPace
  pace_every, // steps between paces
  k_aligned, // aligned and every split's K is k_iters * KC * k_groups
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
constant bool fc_direct
    [[function_constant(static_cast<uint32_t>(MppGemmConstant::direct))]];
constant bool fc_combine_batches [[function_constant(
    static_cast<uint32_t>(MppGemmConstant::combine_batches))]];
constant auto fc_staged = static_cast<MppGemmStage>(fc_stage);
constant auto fc_pacing = static_cast<MppGemmPace>(fc_pace);

namespace mpp_gemm {

using namespace mpp::tensor_ops;

// MPP's smallest static K step, finishing the tail of K.
constant constexpr int kTailStep = 16;
// A K tail the stepped kernel covers in up to this many kTailStep-wide steps
// takes them; a longer one takes a whole step.
constant constexpr int kMaxTailSteps = 3;
// Steps a paced simdgroup may run ahead of the slowest one.
constant constexpr int kPaceLead = 2;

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
    if IF_CONSTEXPR (KM) {
      return whole.template slice<R, KW>(r, row0 + kk);
    } else {
      return whole.template slice<KW, R>(kk, row0 + r);
    }
  }
  DeviceTensor<T> edge(int r, int kk, int ke) const {
    if IF_CONSTEXPR (KM) {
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

// Pad each row by one float4 to spread accesses across threadgroup banks.
template <bool KM, int side, int step, int groups>
struct Panel {
  static constant constexpr int pack = kMppGemmPanelWidth;
  static constant constexpr int w = KM ? side : step, h = KM ? step : side;
  static constant constexpr int cols = w / pack, ld = cols + 1;
  static constant constexpr int rows = groups * simdgroup_size / cols;
  float4 data[h * ld];

  template <typename T>
  void load(thread const Operand<T, KM>& x, int r, int k, int tid) threadgroup {
    const int row = tid / cols, col = tid % cols;
    float4 values[h / rows];
    const int y = (KM ? k : r) + row, x0 = (KM ? r : k) + col * pack;
    const int height = (KM ? x.k : x.rows) - y,
              width = (KM ? x.rows : x.k) - x0;
#pragma unroll
    for (int i = 0; i < h; i += rows) {
      const auto src = x.base + int64_t(x.row0 + y + i) * x.ld + x0;
      float4 v = 0;
      if (fc_aligned) {
        const auto ptr = reinterpret_cast<device const vec<T, pack>*>(x.base);
        v = float4(ptr[(x.row0 + y + i) * (x.ld / pack) + x0 / pack]);
      } else if (i < height && width >= pack) {
        v = float4(*reinterpret_cast<device const packed_vec<T, pack>*>(src));
      } else if (i < height) {
        for (int j = 0; j < pack && j < width; ++j) {
          v[j] = src[j];
        }
      }
      values[i / rows] = v;
    }
#pragma unroll
    for (int i = 0; i < h; i += rows) {
      data[(row + i) * ld + col] = values[i / rows];
    }
  }

  auto slice() threadgroup {
    auto panel = TgTensor<float>(
        reinterpret_cast<threadgroup float*>(data),
        Ext(w, h),
        Str{1, ld * pack});
    return panel.slice<w, h>(0, 0);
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
  int products(constant MppGemmParams& p) const {
    return fc_combine_batches ? 1 + (p.batch_count - 1 - batch) / p.batch_step
                              : 1;
  }
  void next_batch(constant MppGemmParams& p) {
    a.base += int64_t(p.batch_step) * p.a_plane_rows * p.lda;
    b.base += int64_t(p.batch_step) * p.b_plane_rows * p.ldb;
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
    if (R >= kMppGemmStagedSide || res.is_valid_element(i)) {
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
        // Skip masking if the block fills every lane exactly.
        if (acc.get_capacity() * simdgroup_size == block_floats ||
            acc.is_valid_element(i)) {
          acc[i] += other[i];
        }
      }
    }
    if (w + slots < parts) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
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
  Run v, b;
  if IF_CONSTEXPR (BIAS) {
    b = *reinterpret_cast<device const Run*>(
        bias + int64_t(at[1]) * p.bias_rs + at[0]);
  }
  for (int j = 0; j < W; ++j) {
    if IF_CONSTEXPR (BIAS) {
      v[j] = T(p.alpha * acc[e + j] + p.beta * float(b[j]));
    } else {
      v[j] = T(p.alpha * acc[e + j]);
    }
  }
  *reinterpret_cast<device Run*>(dst + int64_t(at[1]) * p.ldc + at[0]) = v;
  return true;
}

// writes what this thread holds of the fp32 accumulator straight to C, 4
// elements per store where store_run can, else pairs, else single elements.
// this skips copying the block into the T cooperative tensor first.
// Apple10 can write four half/bfloat values. Staged tiles on Apple7/8
// use pairs to fuse a unit-stride bias without loading another tensor.
template <typename T, bool BIAS, typename Acc, typename Blk>
inline void store_runs(
    thread Acc& acc,
    thread const Blk& blk,
    device T* C,
    device const T* bias,
    constant MppGemmParams& p) {
  // A thread can own several disjoint runs. Try a full run, then pairs, then
  // individual valid elements.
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
          if IF_CONSTEXPR (BIAS) {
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
  if (p.partials || (R >= kMppGemmStagedSide && fc_direct)) {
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
  const bool full =
      R >= kMppGemmStagedSide || res.get_capacity() * simdgroup_size == R * TN;
  if (p.beta != 0.0f) {
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (full || res.is_valid_element(i)) {
        res[i] = T(p.alpha * acc[i] + p.beta * float(res[i]));
      }
    }
  } else {
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (full || res.is_valid_element(i)) {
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
// until all simdgroups are within kPaceLead steps.
struct Pacer {
  threadgroup atomic_int* done; // finished steps of each simdgroup
  int simdgroups;
  ushort sgid, lane;
  bool lead_paced; // MppGemmPace::Lead with more than kPaceLead steps to run

  void publish(int steps) const {
    if (lead_paced && lane == 0) {
      atomic_store_explicit(&done[sgid], steps, memory_order_relaxed);
    }
  }
  void wait_lead(int it) const {
    if (int(lane) < simdgroups) {
      while (atomic_load_explicit(&done[lane], memory_order_relaxed) <=
             it - kPaceLead) {
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
  }
  void wait(int it) const {
    if (lead_paced && it >= kPaceLead && it % fc_pace_every == 0) {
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
  Blk blk = Blk::make(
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
  using SliceA = decltype(blk.template a_block<KC>(blk.a.whole(), 0));
  using SliceB = decltype(blk.template b_block<KC>(blk.b.whole(), 0));
  auto make_acc = [&] {
    return op
        .template get_destination_cooperative_tensor<SliceA, SliceB, float>();
  };
  auto acc = make_acc();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.get_capacity() * simdgroup_size == TM * TN ||
        acc.is_valid_element(i)) {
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
      leads && p.k_iters > kPaceLead};
  pacer.publish(0);
  const int static_iters =
      blk.template static_steps<KC>(group, groups, p.k_iters);
  // Each addbmm plane sums batches spaced batch_step apart. A broadcast
  // operand has zero plane stride. Keep the pacer's progress monotonic.
  const int products = blk.products(p);
  for (int i = 0; i < products; ++i) {
    if (i) {
      blk.next_batch(p);
    }
    const auto whole_a = blk.a.whole();
    const auto whole_b = blk.b.whole();
    auto static_step = [&](int kk) {
      accumulate_step<KC, T>(op, acc, reg_a, reg_b, blk, whole_a, whole_b, kk);
    };
    auto edge_step = [&](int kk) {
      accumulate_edge_step<KC, T>(op, op_tail, acc, blk, whole_a, whole_b, kk);
    };
    auto steps = [&](int it_begin, int it_end, auto step) {
      for (int it = it_begin; it < it_end; ++it) {
        const int progress = i * p.k_iters + it;
        pacer.wait(progress);
        const int kk = (it * groups + group) * KC;
        if (fc_k_aligned || (blk.active && kk < blk.K)) {
          step(kk);
        }
        pacer.publish(progress + 1);
      }
    };
    steps(0, static_iters, static_step);
    steps(static_iters, p.k_iters, edge_step);
  }

  if (groups > 1) {
    reduce_groups<TM, TN>(
        acc, scratch, group, groups, blocks, pos, blk.active, make_acc);
  }
  // Only group zero owns the reduced block. Keep its checks local to each
  // store path. Returning early here slows down GEMM on M1 Pro.
  // Full blocks can store directly from the accumulator when there are no
  // partials and bias is absent or contiguous along N. The host sets
  // fc_direct only on Apple10 (M5 and newer) for half/bfloat.
  if (fc_direct && blk.active && blk.inside()) {
    if (group == 0 && p.beta != 0.0f) {
      store_runs<T, true>(acc, blk, C, bias, p);
    } else if (group == 0) {
      store_runs<T, false>(acc, blk, C, bias, p);
    }
    return;
  }
  auto res =
      op.template get_destination_cooperative_tensor<SliceA, SliceB, T>();
  const bool writes_output = group == 0 && blk.active && !p.partials;
  if (writes_output && p.beta != 0.0f) {
    load_bias<T, TM, TN>(res, blk, bias, p);
  }
  if (group > 0 || !blk.active) {
    return;
  }
  store_block<T, TM, TN>(acc, res, blk, C, P, p);
}

// Apple7/8 stage one panel per operand for all simdgroups in the tile.
// bfloat inputs are widened only once on GPUs without native bf16 MMA.
template <typename T, bool TA, bool TB, int tm, int tn, int step>
[[max_total_threads_per_threadgroup(
    (tm / kMppGemmBlock) * (tn / kMppGemmBlock) * simdgroup_size)]]
kernel void mpp_gemm_staged(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    device float* P [[buffer(3)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
  using namespace mpp_gemm;
  constexpr int groups = (tm / kMppGemmBlock) * (tn / kMppGemmBlock);
  const auto tile = raster_tile(tgid.x, p);
  auto blk = Block<T, TA, TB, tm, tn>::make(
      A, B, p, tile, tile.m * tm, tile.n * tn, false);
  threadgroup Panel<TA, tm, step, groups> left;
  threadgroup Panel<!TB, tn, step, groups> right;
  auto a = left.slice();
  auto b = right.slice();
  constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
  constexpr auto desc = matmul2d_descriptor(tm, tn, step, TA, TB, false, mode);
  matmul2d<desc, execution_simdgroups<groups>> op;
  using L = decltype(a);
  using R = decltype(b);
  auto acc = op.template get_destination_cooperative_tensor<L, R, float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0;
  }
  // The 64x32 fp32 NT tile reads both operands directly.
  constexpr bool nt = is_same_v<T, float> && tn == kMppGemmBlock;
  for (int i = 0; i < blk.products(p); ++i) {
    if (i) {
      blk.next_batch(p);
    }
    for (int k = 0; k < blk.K; k += step) {
      if (nt && (fc_aligned || (blk.inside() && k + step <= blk.K))) {
        auto lhs = blk.template a_block<step>(blk.a.whole(), k);
        auto rhs = blk.template b_block<step>(blk.b.whole(), k);
        if IF_CONSTEXPR (nt) {
          op.run(lhs, rhs, acc);
        }
        continue;
      }
      left.load(blk.a, blk.m_off, k, tid);
      right.load(blk.b, blk.n_off, k, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(a, b, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if ((!nt || p.K <= kMppGemmMinChunk) && p.beta != 0 && !p.partials &&
      p.bias_cs == 1 && blk.inside()) {
    store_runs<T, true>(acc, blk, C, bias, p);
    return;
  }
  auto res = op.template get_destination_cooperative_tensor<L, R, T>();
  if (!fc_direct && !p.partials && p.beta != 0) {
    load_bias<T, tm, tn>(res, blk, bias, p);
  }
  store_block<T, tm, tn>(acc, res, blk, C, P, p);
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
  mpp_gemm_store_row(v, C, bias, p, m, n0, cols, batch);
}

template <typename T, int strip>
inline void mpp_gemm_store_row(
    thread float (&v)[strip],
    device T* C,
    device const T* bias,
    constant MppGemmParams& p,
    int m,
    int n0,
    int cols,
    int batch) {
  using Row = ::c10::metal::aligned_vector<T, strip>;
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

// For a short K, each thread accumulates a few outer products in registers,
// reusing a strip of B across rows of C.
template <typename T, bool TA, bool TB>
kernel void mpp_gemm_small_k(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],
    device T* C [[buffer(2)]],
    constant MppGemmParams& p [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]) {
  constexpr int rows = kMppGemmSmallKRows;
  constexpr int strip = kMppGemmRowStoreBytes / sizeof(T);
  const int m = gid.y * rows, n = gid.x * strip;
  const int cols = min(strip, p.N - n);
  A += int64_t(gid.z) * p.a_plane_rows * p.lda;
  B += int64_t(gid.z) * p.b_plane_rows * p.ldb;
  float acc[rows][strip] = {};
  for (int k = 0; k < p.K; ++k) {
    float b[strip];
    for (int j = 0; j < strip; ++j) {
      b[j] =
          j < cols ? float(B[TB ? (n + j) * p.ldb + k : k * p.ldb + n + j]) : 0;
    }
    for (int i = 0; i < rows; ++i) {
      const float a = m + i < p.M
          ? float(A[TA ? k * p.lda + m + i : (m + i) * p.lda + k])
          : 0;
      for (int j = 0; j < strip; ++j) {
        acc[i][j] += a * b[j];
      }
    }
  }
  for (int i = 0; i < rows && m + i < p.M; ++i) {
    mpp_gemm_store_row(acc[i], C, bias, p, m + i, n, cols, gid.z);
  }
}

#define MPP_GEMM_LAYOUTS(F, ...) \
  F(0, 0, __VA_ARGS__)           \
  F(0, 1, __VA_ARGS__)           \
  F(1, 0, __VA_ARGS__)           \
  F(1, 1, __VA_ARGS__)

#define REGISTER_MPP_GEMM(TA, TB, NAME, T, M, N, K)                           \
  template                                                                    \
      [[host_name(#NAME "_" #T "_" #TA #TB "_" #M "_" #N "_" #K)]] [[kernel]] \
      decltype(NAME<T, TA, TB, M, N, K>) NAME<T, TA, TB, M, N, K>;

MPP_GEMM_LAYOUTS(REGISTER_MPP_GEMM, mpp_gemm_staged, float, 64, 64, 16)
MPP_GEMM_LAYOUTS(REGISTER_MPP_GEMM, mpp_gemm_staged, bfloat, 64, 64, 16)
MPP_GEMM_LAYOUTS(REGISTER_MPP_GEMM, mpp_gemm_staged, bfloat, 32, 32, 16)
MPP_GEMM_LAYOUTS(REGISTER_MPP_GEMM, mpp_gemm_staged, half, 64, 64, 16)
REGISTER_MPP_GEMM(0, 1, mpp_gemm_staged, float, 64, 32, 16)
REGISTER_MPP_GEMM(0, 1, mpp_gemm_staged, float, 128, 64, 32)
REGISTER_MPP_GEMM(1, 0, mpp_gemm_staged, float, 64, 128, 32)

#define INSTANTIATE_MPP_GEMM_REDUCE(DT)                      \
  template [[host_name("mpp_gemm_reduce_" #DT)]] kernel void \
  mpp_gemm_reduce<DT>(                                       \
      device const float*,                                   \
      device DT*,                                            \
      constant MppGemmParams&,                               \
      device const DT*,                                      \
      uint3);

#define INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, TM, TN, KC) \
  MPP_GEMM_LAYOUTS(REGISTER_MPP_GEMM, mpp_gemm_stepped, DT, TM, TN, KC)

#define REGISTER_SMALL_K(TA, TB, T)                                     \
  template [[host_name("mpp_gemm_small_k_" #T "_" #TA #TB)]] [[kernel]] \
  decltype(mpp_gemm_small_k<T, TA, TB>) mpp_gemm_small_k<T, TA, TB>;

#define INSTANTIATE_MPP_GEMM_COMMON(DT)                \
  MPP_GEMM_LAYOUTS(REGISTER_SMALL_K, DT)               \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 8, 16, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 8, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 16, 32) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 32, 32) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 8, 32)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 16, 32) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 32, 32) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 8, 16, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 8, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 16, 64) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 16, 32, 64) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 8, 64)  \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 16, 64) \
  INSTANTIATE_MPP_GEMM_STEPPED_LAYOUTS(DT, 32, 32, 64) \
  INSTANTIATE_MPP_GEMM_REDUCE(DT)

INSTANTIATE_MPP_GEMM_COMMON(float)
INSTANTIATE_MPP_GEMM_COMMON(half)
INSTANTIATE_MPP_GEMM_COMMON(bfloat)

#endif // __METAL__ && C10_METAL_HAS_MPP
