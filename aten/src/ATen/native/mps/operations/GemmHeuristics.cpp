#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>

namespace at::native::mps {

GemvConfig GemvPolicy::clamp_vec(GemvConfig cfg, int64_t align) {
  while (cfg.vec > 1 && (align & (cfg.vec - 1))) {
    cfg.vec >>= 1;
  }
  return cfg;
}

namespace {

GemvConfig t2d(int nsimd, int kq) {
  GemvConfig cfg{nsimd, 1};
  cfg.kq = kq;
  cfg.kernel = GemvKernel::T2D;
  return cfg;
}

} // namespace

// One tuning profile for all GPU generations (GemvPolicy layers the Apple10+
// picks on top): sweep-fitted on M5 Pro and biased toward oversubscription,
// since on unmeasured hardware extra simdgroups only add reduction overhead
// while missing ones leave memory latency exposed.
// nsimd_min and nsimd_max must match the built MB_GEMV_* kernels, since the
// snap assumes contiguous powers of two.
GemvTuning gemv_tuning(c10::ScalarType dt) {
  GemvTuning t{
      .vec = 2,
      .nsimd_min = 16,
      .nsimd_max = 32,
      .min_k_per_simd = 32,
      .waves = 896,
      .small_outlen = 1024,
      .scalar_cols_k = 0,
      .nt_nsimd_lo = 4,
      .nt_nsimd_hi = 8,
      .nt_vec = 8};
  if (dt == at::kFloat) {
    // fp32 moves twice the bytes per element, so it saturates the bus with
    // far fewer waves and rewards backing off the K-split on wide outputs.
    t.nsimd_min = 4;
    t.waves = 56;
    t.scalar_cols_k = kGemvLongK; // long fp32 reductions prefer scalar columns when narrow
    t.nt_nsimd_hi = t.nt_nsimd_lo;
    t.nt_vec = 4;
  }
  return t;
}

GemvPolicy::GemvPolicy(uint32_t cores, bool is_apple10_plus) : cores_(cores), is_apple10_plus_(is_apple10_plus) {}

GemvPolicy GemvPolicy::current() {
  static const bool is_apple10_plus = at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_10_PLUS);
  static const GemvPolicy policy(at::mps::MPSDevice::getInstance()->getCoreCount(), is_apple10_plus);
  return policy;
}

GemvConfig GemvPolicy::pick_t(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt);
  const int64_t cores = cores_ > 0 ? cores_ : kGemvDefaultCores;
  const int64_t block_n = int64_t{c10::metal::simdgroup_size} * t.vec;

  // Very long fp32 reductions prefer scalar columns unless wide enough on
  // Apple10+ or multi-die GPUs to fill every core with 8-byte loads; those take
  // vec-wide loads at 1/vec the K-split, the same bytes per threadgroup.
  if (t.scalar_cols_k && K >= t.scalar_cols_k && outlen >= t.small_outlen) {
    const bool fills_cores = outlen >= int64_t{c10::metal::simdgroup_size} * cores;
    const bool use_vec2 = (is_apple10_plus_ || cores >= kGemvUltraMinCores) && fills_cores;
    return use_vec2 ? clamp_vec({t.nsimd_max / t.vec, t.vec}, align) : GemvConfig{t.nsimd_max, 1};
  }
  // Small outputs stay cache-resident, and outputs below one standard block
  // per core under-fill gemv_t, so stream them with 16-byte-load t2d.
  if (outlen <= t.small_outlen || (outlen < block_n * cores && K < kGemvLongK)) {
    const int kq = dt == at::kFloat || outlen <= t.small_outlen ? kGemvT2dKqNarrow : kGemvT2dKqWide;
    return t2d(kGemvT2dSimdgroups, kq);
  }

  // Aim for about waves simdgroups per core. The output gives blocks of them,
  // the rest comes from splitting K.
  const int64_t target = cores * t.waves;
  const int64_t narrow = target * block_n / t.nsimd_max;
  const int64_t wide = target * block_n / t.nsimd_min;

  // Narrow output splits K the most, wide output the least.
  int nsimd = outlen <= narrow ? t.nsimd_max : outlen <= wide ? t.nsimd_max / 2 : t.nsimd_min;

  // Keep enough K on each simdgroup to be worth the split.
  int k_cap = static_cast<int>(K / t.min_k_per_simd);
  k_cap = k_cap < t.nsimd_min ? t.nsimd_min : (k_cap > t.nsimd_max ? t.nsimd_max : k_cap);
  if (nsimd > k_cap) {
    nsimd = k_cap;
  }

  // Round down to a built nsimd (power of two in range).
  int chosen = t.nsimd_min;
  while (chosen * 2 <= nsimd && chosen < t.nsimd_max) {
    chosen *= 2;
  }
  return clamp_vec({chosen, t.vec}, align);
}

// gemv_nt reduces one whole row per simdgroup; split K across 4 simdgroups
// (NtSk) when output rows under-fill the GPU or on Apple10+ for large matrices.
GemvConfig GemvPolicy::pick_nt(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt);
  const int64_t cores = cores_ > 0 ? cores_ : kGemvDefaultCores;
  const int64_t elem_size = c10::elementSize(dt);
  const int64_t vec16 = kGemvWideLoadBytes / elem_size;
  // ntsk_stride is one full K-step of gemv_nt_sk; large Apple10 matrices require
  // at least one 2x-unrolled main-loop iteration (2 * ntsk_stride).
  const int64_t ntsk_stride = int64_t{kGemvNtSkSimdgroups} * c10::metal::simdgroup_size * vec16;
  const bool use_ntsk = (align & (vec16 - 1)) == 0 && K >= ntsk_stride &&
      (outlen < kGemvNtMinWavesPerCore * t.nt_nsimd_lo * cores ||
       (is_apple10_plus_ && K >= 2 * ntsk_stride && outlen * K * elem_size >= kGemvNtSkBytesPerCore * cores));
  if (use_ntsk) {
    return {.nsimd = kGemvNtSkSimdgroups, .vec = static_cast<int>(vec16), .kernel = GemvKernel::NtSk};
  }
  return clamp_vec({outlen >= kGemvNtWideOutlen ? t.nt_nsimd_hi : t.nt_nsimd_lo, t.nt_vec}, align);
}

} // namespace at::native::mps
