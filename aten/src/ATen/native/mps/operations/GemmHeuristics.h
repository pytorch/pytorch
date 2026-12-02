#pragma once

#include <ATen/native/mps/kernels/MppGemm.h>
#include <c10/core/ScalarType.h>

#include <array>
#include <cstdint>
#include <vector>

namespace at::native::mps {

enum class GemvKernel {
  Standard,
  T2D, // 2D lane layout, 16-byte loads; vec is implied, kq = k-sublanes
  NtSk, // interleaved K-split NT with 16-byte loads, 1 row per threadgroup
};

struct GemvConfig {
  int nsimd, vec;
  int kq = 4; // k-sublanes per simdgroup (gemv_t2d only)
  GemvKernel kernel = GemvKernel::Standard;
};

// gemv_t is bandwidth bound, so the pick just has to keep enough simdgroups
// issuing loads to hide memory latency on every device size: the output gives
// ceil(outlen / (32 * vec)) blocks of them, splitting K gives nsimd per block.
// These few numbers are all that change per dtype.
struct GemvTuning {
  int vec; // load width in elements
  int nsimd_min; // smallest built nsimd for this dtype
  int nsimd_max; // largest built nsimd
  int min_k_per_simd; // fewest K elements worth one simdgroup
  int waves; // target simdgroups per core, sets the occupancy knees
  int small_outlen; // at or below this, use t2d
  int t2d_kq; // t2d k-sublane count
  int scalar_cols_k; // K at or above this uses scalar columns, 0 to disable
  int nt_nsimd_lo;
  int nt_nsimd_hi;
  int nt_vec;
};

GemvTuning gemv_tuning(c10::ScalarType dt);

// One shape-based launch heuristic shared by every GPU generation; only the
// device core count scales the occupancy targets.
class GemvPolicy {
 public:
  explicit GemvPolicy(uint32_t cores);

  static GemvPolicy current();

  GemvConfig pick_t(
      c10::ScalarType dt,
      int64_t outlen,
      int64_t K,
      int64_t align) const;
  GemvConfig pick_nt(
      c10::ScalarType dt,
      int64_t outlen,
      int64_t K,
      int64_t align) const;
  // gemv_t2d over a few rows of x: its 16-byte loads of B feed every row.
  GemvConfig pick_t_rows(c10::ScalarType dt) const;

  // Halves vec until the matrix leading dim and storage offset are aligned.
  static GemvConfig clamp_vec(GemvConfig cfg, int64_t align);

 private:
  uint32_t cores_; // scales the occupancy targets with device size
};

// A GEMM on the MPP kernels (kernels/MppGemm.h), tiled per GPU family and
// core count.
enum class MppGemmKernel { Stepped, WholeK, Staged, Coop };

// Kernel function constants (MppGemmConstant order).
struct MppGemmSpecialization {
  int simd_m = 1, simd_n = 1; // simdgroups along M and N
  int k_groups = 1; // groups of them splitting K in the threadgroup
  int stage =
      0; // operand loaded to registers before each step: 0 none, 1 A, 2 B
  int pace =
      0; // 0 free running, 1 wait for simdgroups 2 steps behind, 2 barrier
  int pace_every = 1; // steps between paces
  bool aligned = false; // M and N are multiples of the tile
  bool k_aligned = false; // stepped: aligned and every split's K is a multiple
                          // of KC * k_groups
  MppGemmStore store = MppGemmStore::Tensor;
  std::vector<int32_t> constants() const;
};

struct MppGemmShape {
  int64_t M, N, K, batch;
  bool trans_a, trans_b;
  bool sum_batches; // addbmm: the batches' products are summed into C
  bool runs_bias_ok; // beta == 0 or bias has unit column stride (N > 1)
  bool direct_ok; // alpha == 1 and beta == 0: matmul2d can write straight to C
  c10::ScalarType dtype;
};

struct MppGemmPlan {
  MppGemmKernel kernel;
  int tm, tn; // the block of C a simdgroup computes
  int kc; // K per step (stepped and staged kernels)
  MppGemmSpecialization spec;
  MppGemmParams params; // the tiling fields; the caller fills the operands'
  std::array<int64_t, 3> grid; // threadgroups
  int64_t threads, tgmem_bytes; // per threadgroup
};

// Bits 0-2 of aligned: the rows of A, B and C are 16-byte aligned.
MppGemmPlan mpp_gemm_plan(const MppGemmShape& shape, int aligned);

// Rows of A up to which x @ W.t() may run on the multi-row GEMV kernels.
constexpr int64_t kGemvRows = 8;

} // namespace at::native::mps
