#pragma once

#include <ATen/native/mps/MetalShaderLibrary.h>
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
  int t2d_wide_kq; // same for wider outputs under one gemv_t block per core
  int t2d_wide_max_k; // those take t2d only below this K, 0 to disable
  int scalar_cols_k; // K at or above this uses scalar columns, 0 to disable
  int scalar_cols_cores; // from this many cores up, outputs filling every core
                         // keep vec-wide loads
  int nt_nsimd_lo; // gemv_nt nsimd below nt_wide_outlen
  int nt_nsimd_hi; // gemv_nt nsimd at or above it
  int nt_vec;
  int nt_wide_outlen;
  int nt_sk_rows_per_core; // fewer output rows per core than this split K
                           // (gemv_nt_sk)
  int nt_sk_bytes_per_core; // so do matrices of at least this many bytes per
                            // core, 0 to disable
  int nt_sk_min_k; // below this K neither splits
  int rows_sk_min_k; // gemv_rows splits K across simdgroups from this K up
};

// The built-in mps_tuning.json with PYTORCH_MPS_TUNING_FILE merged over it,
// read once: the newest listed generation the GPU supports. nt tells a gemv_nt
// pick from a gemv_t one, and the first pick whose dtype has an overridden
// field of its kind warns.
const GemvTuning& gemv_tuning(c10::ScalarType dt, bool nt);

// Run at MPS device init, since only a bad build breaks the built-in copy.
void validate_builtin_tuning();

// One shape-based launch heuristic shared by every GPU generation; only the
// device core count scales the occupancy targets. Per-device peak is deferred
// to an opt-in autotuner (follow-up).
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

  // Halves vec until the matrix leading dim and storage offset are aligned.
  static GemvConfig clamp_vec(GemvConfig cfg, int64_t align);

 private:
  uint32_t cores_; // scales the occupancy targets with device size
};

// The tiling knobs of the MPP GEMM kernels (kernels/MppGemm.h) that differ by
// GPU generation or dtype: the gemm entries of mps_tuning.json.
struct MppGemmTuning {
  int tile_simdgroups; // simdgroups of a tile along M and N
  int long_step; // K per step of a long split
  int cache_bytes_per_core; // operand bytes per core taken as cached
  int full_grid_per_core; // tiles per core of a grid that fills the GPU
  int latency_simdgroups_per_core; // simdgroups per core that hide memory
                                   // latency
  int ultra_max_splits; // threadgroups an Ultra splits one K across at most
};

// The gemm entry for a dtype, read like gemv_tuning; the first call for a
// dtype with an overridden field warns.
const MppGemmTuning& mpp_gemm_tuning(c10::ScalarType dt);

// Kernel function constants (MppGemmConstant order).
struct MppGemmSpecialization {
  int simd_m = 1, simd_n = 1; // simdgroups along M and N
  int k_groups = 1; // groups of them splitting K in the threadgroup
  MppGemmStage stage = MppGemmStage::None;
  MppGemmPace pace = MppGemmPace::Free;
  int pace_every = 1; // steps between paces
  bool aligned = false; // M and N are multiples of the tile
  bool k_aligned = false; // aligned and every split's K is a multiple of
                          // KC * k_groups
  MppGemmStore store = MppGemmStore::Tensor;
  std::vector<MetalFunctionConstant> constants() const;
};

struct MppGemmShape {
  int64_t M, N, K, batch;
  bool trans_a, trans_b;
  bool a_aligned, b_aligned; // the rows of A and B are 16-byte aligned
  bool sum_batches; // addbmm: the batches' products are summed into C
  bool runs_bias_ok; // beta == 0 or bias has unit column stride (N > 1)
  bool widens; // C is fp32, wider than the operands: blocks go via partials
  c10::ScalarType dtype;
};

// A GEMM on the MPP kernels (kernels/MppGemm.h), tiled per GPU family and
// core count.
struct MppGemmPlan {
  int tm, tn; // the block of C a simdgroup computes
  int kc; // K per step
  MppGemmSpecialization spec;
  MppGemmParams params; // the tiling fields; the caller fills the operands'
  std::array<int64_t, 3> grid; // threadgroups
  int64_t threads, tgmem_bytes; // per threadgroup
};

MppGemmPlan mpp_gemm_plan(const MppGemmShape& shape);

} // namespace at::native::mps
