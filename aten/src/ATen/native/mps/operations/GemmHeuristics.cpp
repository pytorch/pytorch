#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>

#include <algorithm>

namespace at::native::mps {

GemvConfig GemvPolicy::clamp_vec(GemvConfig cfg, int64_t align) {
  while (cfg.vec > 1 && (align & (cfg.vec - 1))) {
    cfg.vec >>= 1;
  }
  return cfg;
}

namespace {

constexpr int kT2dSimdgroups = 16;
constexpr int kUltraCores = 60;
// System-level cache scales roughly at 1 MB per GPU core.
constexpr int64_t kCacheBytesPerCore = 1 << 20;

enum class MpsGpuTier {
  Apple7_8, // M1/M2: 8x8 simdgroup MMA, no native bf16 matrix units
  Apple9, // M3/M4: 8x8 simdgroup MMA with native bf16 matrix units
  Apple10, // M5+: 16x16x16 tensor units
};

struct Gpu {
  MpsGpuTier tier;
  int cores;
};

Gpu current_gpu() {
  static const Gpu gpu = [] {
    const auto tier = at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_10_PLUS) ? MpsGpuTier::Apple10
        : at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_9_PLUS)             ? MpsGpuTier::Apple9
                                                                                               : MpsGpuTier::Apple7_8;
    const int cores = static_cast<int>(at::mps::MPSDevice::getInstance()->getCoreCount());
    return Gpu{.tier = tier, .cores = cores > 0 ? cores : 10};
  }();
  return gpu;
}

GemvConfig t2d(int nsimd, int kq) {
  GemvConfig cfg{nsimd, 1};
  cfg.kq = kq;
  cfg.kernel = GemvKernel::T2D;
  return cfg;
}

} // namespace

// One profile for all GPU generations, scaled by core count.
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
      .t2d_kq = 8,
      .scalar_cols_k = 0,
      .nt_nsimd_lo = 4,
      .nt_nsimd_hi = 8,
      .nt_vec = 8};
  if (dt == at::kFloat) {
    // fp32 moves twice the bytes per element, so it saturates the bus with
    // far fewer waves and rewards backing off the K-split on wide outputs.
    t.nsimd_min = 4;
    t.waves = 56;
    t.t2d_kq = 4;
    t.scalar_cols_k = 16384; // long fp32 reductions prefer scalar columns when narrow
    t.nt_nsimd_hi = 16;
    t.nt_vec = 4;
  }
  return t;
}

GemvPolicy::GemvPolicy(uint32_t cores) : cores_(cores) {}

GemvPolicy GemvPolicy::current() {
  static const GemvPolicy policy(at::mps::MPSDevice::getInstance()->getCoreCount());
  return policy;
}

GemvConfig GemvPolicy::pick_t(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt);
  const int64_t cores = cores_ > 0 ? cores_ : 10;

  // Apple10+ and large multi-die GPUs saturate DRAM faster with 8-byte loads
  // per lane on long reductions when wide enough to fill every core.
  const int vec8 = static_cast<int>(8 / c10::elementSize(dt));
  if (K >= 16384 && (current_gpu().tier == MpsGpuTier::Apple10 || cores >= kUltraCores) &&
      outlen >= int64_t{32} * vec8 * cores && (align & (vec8 - 1)) == 0) {
    return {16, vec8};
  }
  if (t.scalar_cols_k && K >= t.scalar_cols_k && outlen > t.small_outlen) {
    return cores >= kUltraCores && outlen >= 32 * cores ? clamp_vec({16, 2}, align) : GemvConfig{32, 1};
  }
  // Use 16-byte-load t2d when output is small or 64-col blocks under-fill the GPU.
  if (outlen <= t.small_outlen || (outlen < 64 * cores && K < 16384)) {
    const int kq = dt == at::kFloat || outlen <= t.small_outlen ? 8 : 4;
    return t2d(kT2dSimdgroups, kq);
  }

  const int64_t block_n = int64_t{32} * t.vec;
  const int64_t target = cores * t.waves;
  const int64_t narrow = target * block_n / t.nsimd_max;
  const int64_t wide = target * block_n / t.nsimd_min;

  int nsimd = outlen <= narrow ? t.nsimd_max : outlen <= wide ? t.nsimd_max / 2 : t.nsimd_min;
  int k_cap = std::clamp(static_cast<int>(K / t.min_k_per_simd), t.nsimd_min, t.nsimd_max);
  nsimd = std::min(nsimd, k_cap);

  int chosen = t.nsimd_min;
  while (chosen * 2 <= nsimd && chosen < t.nsimd_max) {
    chosen *= 2;
  }
  return clamp_vec({chosen, t.vec}, align);
}

GemvConfig GemvPolicy::pick_t_rows(c10::ScalarType dt) const {
  return t2d(kT2dSimdgroups, gemv_tuning(dt).t2d_kq);
}

// gemv_nt reduces one whole row per simdgroup; split K across 4 simdgroups
// (NtSk) when output rows under-fill the GPU or on Apple10+ for large matrices.
GemvConfig GemvPolicy::pick_nt(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt);
  const int64_t cores = cores_ > 0 ? cores_ : 10;
  const int64_t elem_size = c10::elementSize(dt);
  const int64_t vec16 = 16 / elem_size;
  const int64_t slc = kCacheBytesPerCore * cores;
  if ((align & (vec16 - 1)) == 0 && K >= 128 * vec16) {
    if (outlen <= 8 * cores) {
      return GemvConfig{4, static_cast<int>(vec16), 4, GemvKernel::NtSk};
    }
    if (outlen * K * elem_size >= slc / 2) {
      if (current_gpu().tier == MpsGpuTier::Apple10 && K >= 256 * vec16) {
        return GemvConfig{4, static_cast<int>(vec16), 4, GemvKernel::NtSk};
      }
      if (cores >= kUltraCores) {
        return GemvConfig{1, static_cast<int>(vec16)};
      }
    }
    // On large multi-die GPUs, 2 simdgroups/TG improves load balance and SLC locality.
    if (cores >= kUltraCores) {
      return GemvConfig{2, static_cast<int>(vec16)};
    }
  }
  return clamp_vec({outlen >= 8192 && dt != at::kFloat ? t.nt_nsimd_hi : t.nt_nsimd_lo, t.nt_vec}, align);
}

} // namespace at::native::mps
