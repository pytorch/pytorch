#pragma once
#include <c10/metal/common.h>

template <unsigned N = c10::metal::max_ndim>
struct OrgqrParams {
  int32_t num_batch_dims;

  uint32_t m;
  uint32_t m2;
  uint32_t n;
  uint32_t k;

  ::c10::metal::array<uint32_t, N> A_strides;
  ::c10::metal::array<uint32_t, N> tau_strides;
  ::c10::metal::array<uint32_t, N> H_strides;
  ::c10::metal::array<uint32_t, N> H_sizes;
};

struct UnpackPivotsParams {
  uint32_t perm_batch_stride;
  uint32_t pivots_batch_stride;
  uint32_t dim_size;
};

// Parameters for batched triangular solves.
// Solves op(A) X = B (left) or X op(A) = B (right), where op applies an
// optional transpose and/or conjugation.
struct TriangularSolveParams {
  uint32_t nbatch; // number of batch matrices
  uint32_t n; // triangular dimension (A is n x n)
  uint32_t k; // number of independent RHS vectors per batch
  bool upper; // A is upper-triangular (before op)
  bool transpose; // op transposes A
  bool conj; // op conjugates A (adjoint when combined with transpose)
  bool unit; // unit (implicit 1) diagonal
  bool b_col_major; // B is column-major (element (r, c) at r + c * n)
  bool x_col_major; // X is column-major
};

C10_METAL_CONSTEXPR uint32_t kTriangularSolveTileSize = 8;
C10_METAL_CONSTEXPR uint32_t kTriangularSolveMppRows = 16;
C10_METAL_CONSTEXPR uint32_t kTriangularSolveMppCols = 32;

template <unsigned N = c10::metal::max_ndim>
struct GeqrfParams {
  int32_t num_batch_dims;

  ::c10::metal::array<uint32_t, N> A_sizes;
  ::c10::metal::array<uint32_t, N> A_strides;
  ::c10::metal::array<uint32_t, N> tau_strides;
};

enum class GemmEpilogue : int { None = 0, Bias = 1 };

// n - output length
// ld - matrix row stride
// ms - matrix stride along the reduction/output dimension
// xs - vector stride
// bias_r/bias_c - row/col strides of the bias (for addmm)
// 64-bit so huge operands fit; kernels narrow to their IDX template width.
struct GemvDims {
  int64_t n, K, ld, ms, xs;
  int64_t bias_r, bias_c;
};

// Rank-1 GEMV load width and dispatch thresholds shared by Gemv.h,
// GemmHeuristics.cpp, and Matmul.mm.
C10_METAL_CONSTEXPR int kGemvWideLoadBytes = 16; // 128-bit vector loads
C10_METAL_CONSTEXPR int kGemvT2dSimdgroups = 16; // simdgroups/TG for t2d
C10_METAL_CONSTEXPR int kGemvT2dKqNarrow = 8; // t2d k-sublanes (fp32/small)
C10_METAL_CONSTEXPR int kGemvT2dKqWide = 4; // t2d k-sublanes (wide half/bf16)
C10_METAL_CONSTEXPR int kGemvNtSkSimdgroups = 4; // K-split simdgroups/row
C10_METAL_CONSTEXPR int kGemvDefaultCores = 10; // fallback core count
// Smallest M2/M3 Ultra (multi-die) GPU; Max GPUs top out at 40 cores.
C10_METAL_CONSTEXPR int kGemvUltraMinCores = 60;
C10_METAL_CONSTEXPR int64_t kGemvLongK = 16384; // long-reduction gemv_t cutoff
// Matrix bytes/core past which Apple10+ splits K: half the ~1 MB/core SLC
// share.
C10_METAL_CONSTEXPR int64_t kGemvNtSkBytesPerCore = 1 << 19;
// A 32-bit-index gemv K loop steps at most this far past K (gemv_nt_sk at 2x
// unroll, at most one element per load byte); closer than that to INT32_MAX
// the host dispatches the _i64 kernels.
C10_METAL_CONSTEXPR int64_t kGemvMaxKOvershoot =
    2 * kGemvNtSkSimdgroups * c10::metal::simdgroup_size * kGemvWideLoadBytes;
// Below 4 waves/core of default gemv_nt, split K across 4 simdgroups/row.
C10_METAL_CONSTEXPR int64_t kGemvNtMinWavesPerCore = 4;
// Wide half/bfloat outputs use larger gemv_nt threadgroups.
C10_METAL_CONSTEXPR int64_t kGemvNtWideOutlen = 8192;

struct SvdParams {
  uint32_t m; // staged rows = max(orig m,n) >= n
  uint32_t n; // staged cols = k = min(orig m,n)
  uint32_t max_sweeps;
  float tol;
  uint32_t u_ld;
  uint32_t u_bstride;
  uint32_t v_ld;
  uint32_t v_bstride;
  bool compute_uv;
  bool transposed; // SVD ran on A^H (left/right vectors swap targets)
  bool stage_v; // V accumulator in threadgroup mem (Vtg) vs device mem (Vacc)
};

struct EighParams {
  uint32_t n;
  uint32_t max_sweeps;
  float tol;
  bool compute_v;
  bool upper; // UPLO: true read upper triangle, false read lower
};

struct EigParams {
  int64_t n;
  bool compute_eigenvectors;
  bool stage_h;
};

// Per-thread small-matrix inverse kernel: up to this size one thread inverts a
// whole matrix from registers. LU.metal instantiates exact sizes 1..4 and
// static_asserts the list against this constant. Strides are in elements.
C10_METAL_CONSTEXPR int64_t kLUSmallInvMax = 4;

template <typename index_t = int64_t>
struct LUSmallInvParams {
  index_t A_bstride;
  index_t A_rstride;
  index_t A_cstride;
  index_t X_bstride;
  index_t X_rstride;
  index_t X_cstride;
};

// lu_solve walks the factor in diagonal tiles of this many rows.
C10_METAL_CONSTEXPR uint32_t kLUSolveTS = 32;
// Tail tiles up to this many rows use trsmDiagSolveLU's direct instantiation.
// It skips tile padding but costs rows^2 per column: wins at 16, loses at 31.
C10_METAL_CONSTEXPR uint32_t kLUSolveDirectMaxRows = kLUSolveTS / 2;

// for LU streaming-panel kernels
C10_METAL_CONSTEXPR unsigned kLUStreamNT = 256;
C10_METAL_CONSTEXPR unsigned kLUStreamWarpsPerTG =
    kLUStreamNT / c10::metal::simdgroup_size;

// Per-batch streaming LU scratch: argmax value partials (float magnitudes),
// argmax index partials (uint), then the U row in the element type. Shared
// host/device so the host allocates B * sizeof(LUStreamScratch<T>) bytes and
// binds it untyped; the kernel indexes scratch[batch] and the compiler owns the
// stride. T is float or c10::metal::complex<float> (float2 on Metal).
template <typename T>
struct LUStreamScratch {
  ::c10::metal::array<float, kLUStreamNT> vpart;
  ::c10::metal::array<uint32_t, kLUStreamNT> ipart;
  ::c10::metal::array<T, c10::metal::simdgroup_size> uRow;
};
