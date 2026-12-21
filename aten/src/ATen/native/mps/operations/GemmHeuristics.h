#pragma once

#include <ATen/native/mps/MetalShaderLibrary.h>
#include <ATen/native/mps/kernels/MppGemm.h>
#include <c10/core/ScalarType.h>

#include <cstdint>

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

// One gemm entry in mps_tuning.json per GPU family and dtype.
struct MppGemmTuning {
  int tile_simdgroups; // target simdgroups per tile before splitting K
  int long_tile_simdgroups; // target for dense products above long_k
  int long_k; // also the target maximum K per split on an Ultra
  int long_step; // K per step of a long split
  int long_step_min_units; // minimum tensor units of K for the long step
  int cache_bytes_per_core; // operand bytes per core taken as cached
  int full_grid_per_core; // tiles per core of a grid that fills the GPU
  int latency_simdgroups_per_core; // simdgroups per core that hide memory
                                   // latency
  int barrier_max_m; // tallest C that uses barriers when B is row-major

  int thin_a_copy_rows; // tallest A worth copying for aligned loads
  int thin_rows_per_core; // long side per core needed to use whole tiles
  int thin_long_side; // threshold for a second set of simdgroups along K
  int thin_cap_min_per_core; // cap K groups in this range of simdgroups per
                             // core
  int thin_cap_max_per_core;
  int ultra_min_tiles; // tiles along one side needed to grow the tile
  int ultra_max_splits; // maximum threadgroups per tile on an Ultra

  // FP32 only.
  int ultra_min_k; // minimum K per split when filling idle Ultra cores
  int serial_tiles_per_core; // smaller grids need parallelism across K
  int serial_max_k_trans_a; // column-major A loses locality sooner
  int serial_k; // K per pass when accumulating into C
  int serial_k_trans_b; // shorter passes when each row of B spans K
};

struct MppGemmPolicy {
  int64_t cores;
  int generation; // N in apple<N>
  const MppGemmTuning& tuning;

  static MppGemmPolicy current(c10::ScalarType dtype);
  // Use built-in tuning without querying a device or applying local overrides.
  static TORCH_API MppGemmPolicy
  for_device(c10::ScalarType dtype, uint32_t cores, int generation);
};

struct MppGemmShape {
  int64_t M, N, K, batch;
  bool trans_a, trans_b, a_aligned, b_aligned; // rows are 16-byte aligned
  bool combine_batches; // accumulate multiple addbmm products in each tile
  bool partials; // addbmm's summed batches or an fp32 C of narrower operands
  bool runs_bias_ok; // beta == 0 or bias has unit column stride (N > 1)
  c10::ScalarType dtype;

  // K per launch when accumulating directly into C, or K for a single launch.
  TORCH_API int64_t serial_k(const MppGemmPolicy& policy) const;
};

struct MppGemmPlan {
  int64_t tm, tn, kc; // the block of C a simdgroup computes and K per step
  std::vector<MetalFunctionConstant> constants; // in MppGemmConstant order
  MppGemmParams params; // the tiling fields; the caller fills the operands'
  std::array<int64_t, 3> grid; // threadgroups
  int64_t threads, tgmem_bytes; // per threadgroup
};

TORCH_API MppGemmPlan
mpp_gemm_plan(const MppGemmShape& shape, const MppGemmPolicy& policy);

} // namespace at::native::mps
