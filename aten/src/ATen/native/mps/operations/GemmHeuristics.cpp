#include <ATen/ceil_div.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

namespace at::native::mps {

GemvConfig GemvPolicy::clamp_vec(GemvConfig cfg, int64_t align) {
  while (cfg.vec > 1 && (align & (cfg.vec - 1))) {
    cfg.vec >>= 1;
  }
  return cfg;
}

namespace {

using at::ceil_div;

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

namespace {

constexpr int kUnit = 16;
constexpr int kFullGridPerCore = 4;
constexpr int kLatencySimdgroupsPerCore = 8;
constexpr int kMaxGroupsPerTile = 8;
constexpr int kPaceEvery = 4;
constexpr int kSimdMmaStepK = 32;
constexpr int kCoopSimdgroups = 2;

int64_t ceil_pow2_at_least_8(int64_t x) {
  return std::max<int64_t>(8, std::bit_ceil(static_cast<uint64_t>(x)));
}

// MPP's matmul2d takes blocks with sides of 8s, at least one a multiple of 16.
bool mpp_block(int64_t tm, int64_t tn) {
  return tm >= 8 && tn >= 8 && (tm | tn) % 8 == 0 && (tm % 16 == 0 || tn % 16 == 0);
}

int64_t padding(int64_t extent, int64_t block) {
  return ceil_div(extent, block) * block - extent;
}

struct Tiling {
  MppGemmKernel kernel = MppGemmKernel::Stepped;
  int tm = 0, tn = 0, kc = 0;
  MppGemmSpecialization spec;
  int sub_m = 1, sub_n = 1;
  int splits = 1;
  bool raster_m = false, halves = false;
  int64_t k_chunk = 0, k_iters = 0;
};

// Apple10+ (M5+): 16x16x16 tensor-unit stepped tiling.
Tiling apple10_tiling(
    int64_t M, int64_t N, int64_t K, int64_t batch, bool ta, bool tb, int aligned, int64_t elem_size, const Gpu& gpu) {
  const bool fp32 = elem_size == sizeof(float);
  const int64_t slc = kCacheBytesPerCore * gpu.cores;
  Tiling p;
  p.tm = 32, p.tn = 32;
  p.spec.simd_m = 1, p.spec.simd_n = 4;
  p.raster_m = M <= N || !ta;

  auto tiles = [&] {
    return ceil_div(M, int64_t{p.tm} * p.spec.simd_m) * ceil_div(N, int64_t{p.tn} * p.spec.simd_n) * p.splits * batch;
  };
  auto fill_gpu = [&] {
    bool along_m = false;
    while (tiles() < gpu.cores) {
      int& blk = along_m ? p.tm : p.tn;
      int& sg = along_m ? p.spec.simd_m : p.spec.simd_n;
      if (blk > kUnit) {
        blk -= kUnit;
      } else if (sg > 1) {
        --sg;
      }
      if (p.tm == kUnit && p.tn == kUnit && p.spec.simd_m == 1 && p.spec.simd_n == 1) {
        break;
      }
      along_m = !along_m;
    }
  };

  int64_t k_split = K;
  const bool thin = M <= kUnit || N <= kUnit;
  if (thin) {
    const bool n_thin = N <= M;
    const bool flat = n_thin ? !ta : tb;
    const int64_t long_side = std::max(M, N);
    const int64_t k_step = std::clamp<int64_t>(ceil_div(K, int64_t{kUnit}), 1, 4) * kUnit;
    p.tm = n_thin ? 32 : 16, p.tn = n_thin ? 16 : 32;
    p.raster_m = M <= N;
    if (128 * gpu.cores <= long_side && !flat) {
      p.spec.k_groups = static_cast<int>(std::min<int64_t>(K >= 16384 || long_side > 16384 ? 2 : 1, ceil_div(K, k_step)));
      if (M < N) {
        p.spec.simd_m = 1;
        p.spec.simd_n = static_cast<int>(std::clamp<int64_t>(ceil_div(N, int64_t{kUnit}), 1, 4));
        p.tn = ceil_div(N, int64_t{kUnit} * p.spec.simd_n) > 1 ? 32 : 16;
      } else {
        p.spec.simd_n = 1;
        p.spec.simd_m = static_cast<int>(std::clamp<int64_t>(ceil_div(M, int64_t{kUnit}), 1, 4));
        p.tm = ceil_div(M, int64_t{kUnit} * p.spec.simd_m) > 1 ? 32 : 16;
      }
    } else {
      p.spec.k_groups = static_cast<int>(std::clamp<int64_t>(ceil_div(K, k_step), 1, 8));
      p.tm = 16, p.tn = 16;
      p.spec.simd_m = M < N ? 1 : 2, p.spec.simd_n = M < N ? 2 : 1;
    }
    fill_gpu();
  } else {
    if (gpu.cores >= kUltraCores) {
      p.spec.simd_n = 2;
      while (tiles() > int64_t{kFullGridPerCore} * gpu.cores && 2 * p.spec.simd_m * p.spec.simd_n <= 4) {
        const int64_t tm_cnt = ceil_div(M, int64_t{p.tm} * p.spec.simd_m);
        const int64_t tn_cnt = ceil_div(N, int64_t{p.tn} * p.spec.simd_n);
        const bool along_m = tn_cnt < tm_cnt;
        if ((along_m ? tm_cnt : tn_cnt) < 64) {
          break;
        }
        (along_m ? p.spec.simd_m : p.spec.simd_n) *= 2;
      }
      const int64_t k_max = ta ? 6000 : 12288;
      while (p.splits < 8 && (ceil_div(K, int64_t{p.splits}) > k_max ||
                              (tiles() < gpu.cores && ceil_div(K, int64_t{2} * p.splits) >= 512))) {
        p.splits *= 2;
      }
      k_split = ceil_div(K, int64_t{p.splits});
    }
    while (p.spec.simd_n > 1 && int64_t{p.tn} * (p.spec.simd_n - 1) >= N) {
      --p.spec.simd_n;
    }
    if (fp32 && p.spec.simd_n < 4 && p.spec.simd_m == 1 && p.tm == 32) {
      p.tm = 16, p.spec.simd_m = 2;
    }
    // Split long K across threadgroups so 2x2 uber-tile operand panels fit in SLC.
    if (gpu.cores < kUltraCores) {
      const int64_t bm = int64_t{p.tm} * p.spec.simd_m, bn = int64_t{p.tn} * p.spec.simd_n;
      if (ceil_div(M, bm) > 2 && ceil_div(N, bn) > 2) {
        const int64_t panels = 2 * (bm + bn) * elem_size;
        while (p.splits < 8 && ceil_div(K, int64_t{p.splits}) * panels > slc) {
          p.splits *= 2;
        }
        if (p.splits > 1) {
          p.raster_m = bn >= bm;
        }
        k_split = ceil_div(K, int64_t{p.splits});
      }
    }
    fill_gpu();
  }

  const int64_t step_bytes = ceil_div(k_split, int64_t{kUnit}) >= 4 ? 128 : 64;
  p.kc = static_cast<int>(std::max<int64_t>(32, step_bytes / elem_size));
  p.k_chunk = ceil_div(ceil_div(K, int64_t{p.splits}), int64_t{p.kc}) * p.kc;
  p.splits = static_cast<int>(ceil_div(K, p.k_chunk));

  const bool few = tiles() < int64_t{kFullGridPerCore} * gpu.cores;
  const int64_t m8 = ceil_pow2_at_least_8(M), n8 = ceil_pow2_at_least_8(N);
  if (p.spec.simd_m == 1 && M < p.tm && (m8 >= 16 || p.tn == 16) && mpp_block(m8, p.tn)) {
    p.tm = static_cast<int>(m8);
  }
  if (p.spec.simd_m == 1 && 16 <= M && M < p.tm && M % 8 && few) {
    p.tm = 16;
  }
  if (p.spec.simd_n == 1 && N < p.tn && (n8 >= 16 || p.tm <= 32) && mpp_block(p.tm, n8)) {
    p.tn = static_cast<int>(n8);
  }

  const int64_t latency_sgs = int64_t{kLatencySimdgroupsPerCore} * (fp32 ? 4 : 1) * gpu.cores;
  if (fp32 && tiles() * p.spec.simd_m * p.spec.simd_n < latency_sgs) {
    if (tiles() < gpu.cores || N * K * elem_size <= slc) {
      p.tm = std::min(p.tm, 16);
    }
    if (tiles() < gpu.cores || M * K * elem_size <= slc) {
      p.tn = std::min(p.tn, 32);
    }
  }

  p.sub_m = static_cast<int>(std::min<int64_t>(2, ceil_div(M, int64_t{p.tm} * p.spec.simd_m)));
  p.sub_n = static_cast<int>(std::min<int64_t>(2, ceil_div(N, int64_t{p.tn} * p.spec.simd_n)));

  const int64_t sgs = tiles() * p.spec.simd_m * p.spec.simd_n;
  const bool streamed =
      std::min(ceil_div(M, int64_t{p.tm} * p.spec.simd_m), ceil_div(N, int64_t{p.tn} * p.spec.simd_n)) == 1;
  if (thin && p.splits == 1) {
    if (sgs < gpu.cores) {
      p.spec.k_groups = static_cast<int>(
          std::min<int64_t>(ceil_div(K, int64_t{p.kc}), std::max(1, 16 / (p.spec.simd_m * p.spec.simd_n))));
    } else if (sgs >= 2 * gpu.cores && sgs <= kLatencySimdgroupsPerCore * gpu.cores) {
      p.spec.k_groups = std::min(p.spec.k_groups, 4);
    }
  }
  while (p.splits == 1 && p.spec.k_groups <= 2 && sgs * p.spec.k_groups < latency_sgs &&
         sgs <= (streamed ? int64_t{kFullGridPerCore} * gpu.cores : latency_sgs) &&
         p.spec.simd_m * p.spec.simd_n * p.spec.k_groups < kMaxGroupsPerTile &&
         ceil_div(K, int64_t{p.kc}) >= 2 * p.spec.k_groups) {
    p.spec.k_groups *= 2;
  }
  if (p.spec.simd_m * p.spec.simd_n * p.spec.k_groups > 1 && tiles() >= int64_t{kFullGridPerCore} * gpu.cores) {
    p.spec.pace = !tb && p.spec.simd_n > 1 && M <= 128 ? 2 : 1;
    p.spec.pace_every = kPaceEvery;
  }
  // Stage the shared operand in registers when operands are 16-byte aligned.
  if (((aligned | (M < p.tm) | (N < p.tn) << 1) & 3) == 3) {
    p.spec.stage = (p.spec.simd_n > p.spec.simd_m || p.spec.simd_m * p.spec.simd_n == 1) && p.tm <= 32 && p.kc >= 32
        ? 1
        : p.spec.simd_m >= p.spec.simd_n && p.spec.simd_m > 1 && p.tn <= 64 ? 2
                                                                            : 0;
  }
  return p;
}

// Apple7/8 (M1/M2) and Apple9 (M3/M4): 8x8 simdgroup MMA tiling.
Tiling simd_mma_tiling(
    int64_t M, int64_t N, int64_t K, int64_t batch, bool ta, bool tb, int aligned, c10::ScalarType dt, const Gpu& gpu) {
  const bool apple9 = gpu.tier == MpsGpuTier::Apple9;
  const bool fp32 = dt == kFloat;
  const bool staged = !apple9 && dt == kBFloat16;
  const int64_t elem_size = c10::elementSize(dt);
  const int64_t slc = kCacheBytesPerCore * gpu.cores;
  Tiling p;

  // Thin / vector-like products (min(M, N) <= 16).
  if (std::min(M, N) <= kUnit) {
    const bool thin_m = M <= N, along_k = thin_m ? tb : !ta;
    const int64_t thin = std::min(M, N), long_side = std::max(M, N);
    const bool wide = long_side * batch >= int64_t{256} * gpu.cores;
    (thin_m ? p.tm : p.tn) = thin <= 8 ? 8 : 16, (thin_m ? p.tn : p.tm) = 16;
    int& simd_long = thin_m ? p.spec.simd_n : p.spec.simd_m;
    if (staged && wide && thin > 4) {
      simd_long = 4, p.kc = 16, p.kernel = MppGemmKernel::Staged;
    } else if (!wide) {
      const int64_t ks64 = std::min<int64_t>(ceil_div(K, int64_t{64}), kMppGemmMaxSimdgroups);
      p.kc = ceil_div(K, int64_t{256}) <= 4 && ceil_div(long_side, int64_t{16}) * batch * ks64 <= 16 * gpu.cores ? 64
                                                                                                                  : 256;
      p.spec.k_groups = static_cast<int>(std::min<int64_t>(ceil_div(K, int64_t{p.kc}), kMppGemmMaxSimdgroups));
      p.splits = K >= 8192 && long_side * batch < int64_t{64} * gpu.cores ? 4 : 1;
    } else if (!along_k) {
      simd_long = 4, p.kc = thin <= 8 ? 64 : 32, p.spec.pace = 2;
    } else {
      p.kc = 64, p.spec.k_groups = static_cast<int>(std::min<int64_t>(ceil_div(K, int64_t{64}), kMppGemmMaxSimdgroups));
      p.spec.pace = 2, p.spec.pace_every = 2;
    }
    if (staged && thin <= 4 && ceil_div(long_side, int64_t{16}) * batch >= gpu.cores) {
      p.spec.k_groups = std::min(p.spec.k_groups, 4);
    }
    p.raster_m = thin_m;
    p.k_chunk = ceil_div(ceil_div(K, int64_t{p.splits}), int64_t{p.kc}) * p.kc;
    p.splits = static_cast<int>(ceil_div(K, p.k_chunk));
    return p;
  }

  // Global split-K for deep reductions or K exceeding the 8192 chunk cap.
  const float area = static_cast<float>(M * N);
  const bool deep = static_cast<float>(K) / area > 0.1f && K > 2048;
  const bool cap_k = apple9 || !fp32 || M < 64 || N < 64 ||
      ceil_div(M, int64_t{64}) * ceil_div(N, int64_t{64}) * batch < 2 * gpu.cores;
  int splits = 1;
  int64_t k_chunk = K;
  while ((deep && static_cast<float>(k_chunk) / area > 0.1f) || (cap_k && k_chunk > 8192)) {
    k_chunk = ceil_div(K, int64_t{splits *= 2});
  }
  const int bk = apple9 ? 32 : 16;
  if (splits > 1) {
    k_chunk = ceil_div(std::max<int64_t>(k_chunk, 1), int64_t{bk}) * bk;
    splits = static_cast<int>(ceil_div(K, k_chunk));
  }

  // Pick tile dimensions from occupancy and SLC fit.
  int bm = 64, bn = 64, sm = 2, sn = 2;
  if (M <= 32 && N >= 512) {
    bm = 32, bn = 128, sm = 2, sn = 4;
  } else if (N <= 32) {
    bm = M >= 512 ? 128 : M > 32 ? 64 : 32, bn = 32, sm = M >= 512 ? 4 : 2, sn = 2;
  } else if (M <= 32) {
    bm = 32;
  }

  const double target_tiles = static_cast<double>(kFullGridPerCore) * gpu.cores;
  const double work = static_cast<double>(splits) * splits * M * N * batch;
  auto halves = [&](bool n_side) {
    if (work <= target_tiles * bm * bn) {
      return true;
    }
    const int64_t re_read = (n_side ? M : N) * K * elem_size;
    return fp32 && work <= 2.0 * target_tiles * bm * bn && bm * bn > 16 * 32 && re_read <= slc;
  };
  if (halves(false)) {
    bm /= 2, sm = sn = 2;
    for (bool along_n = true; bm > 16 || bn > 16; along_n = !along_n) {
      const bool n_side = bn > 16 && (along_n || bm <= 16);
      if (!halves(n_side)) {
        break;
      }
      (n_side ? bn : bm) /= 2;
    }
  }
  if (apple9) {
    sm = sn = 2;
    // Shrink 64x64 to 32x32 for better occupancy when K is long and operands fit in SLC.
    if (bm == 64 && bn == 64 && K >= 1024 &&
        ceil_div(M, int64_t{64}) * ceil_div(N, int64_t{64}) * batch * splits <= 16 * gpu.cores &&
        (M + N) * K * elem_size <= 2 * slc) {
      bm = bn = 32;
    }
  }

  const int nsg = sm * sn;
  const int64_t tile = int64_t{bm} * bn;
  const bool fp32_groups = fp32 && bm == 32 && tile == 2048 && K >= int64_t{nsg} * 2 * kSimdMmaStepK;
  p.sub_m = p.sub_n = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(kFullGridPerCore * gpu.cores))));
  p.raster_m = M <= N;
  p.spec.simd_m = sm, p.spec.simd_n = sn;
  p.tm = bm / sm, p.tn = bn / sn;
  p.splits = splits, p.k_chunk = k_chunk;
  p.kernel = MppGemmKernel::WholeK;

  bool streams = false;
  if (staged && M <= 32 && M % 16 == 0 && N >= 512 && N * K * elem_size >= (int64_t{256} << 10) * gpu.cores) {
    p.spec.simd_m = 1, p.spec.simd_n = 4, p.spec.k_groups = kMppGemmMaxSimdgroups / 4;
    p.tm = p.tn = 16, p.kc = 64, p.kernel = MppGemmKernel::Stepped, p.raster_m = true, streams = true;
  } else if (staged && tile > 1024 && mpp_block(p.tm, p.tn)) {
    p.kc = 16, p.kernel = MppGemmKernel::Staged;
  } else if (fp32_groups ||
             (tile <= 1024 &&
              (!mpp_block(p.tm, p.tn) ||
               (p.k_chunk >= int64_t{nsg} * kSimdMmaStepK &&
                p.k_chunk * (p.tm + p.tn - (bm + bn) / nsg) > 2 * (nsg - 1) * tile)))) {
    p.spec.simd_m = p.spec.simd_n = 1, p.tm = bm, p.tn = fp32_groups ? bn / 2 : bn, p.spec.k_groups = nsg;
    if (staged) {
      p.kc = kSimdMmaStepK, p.kernel = MppGemmKernel::Stepped;
      for (; p.tm > 32; p.tm /= 2) {
        p.spec.simd_m *= 2;
      }
    }
  } else if (M <= 32 && N >= 512 && mpp_block(std::min<int64_t>(bm, ceil_pow2_at_least_8(M)), bn / nsg)) {
    p.spec.simd_m = 1, p.spec.simd_n = nsg, p.tm = static_cast<int>(std::min<int64_t>(bm, ceil_pow2_at_least_8(M))),
    p.tn = bn / nsg;
    p.raster_m = true, p.spec.pace = 2, p.kc = 64, p.kernel = MppGemmKernel::Stepped, streams = true;
  } else if (N <= 32 && bm >= 32) {
    p.spec.simd_m = bm / 32, p.spec.simd_n = 1, p.spec.k_groups = nsg * 32 / bm, p.tm = 32;
    p.tn = static_cast<int>(std::min<int64_t>(bn, ceil_pow2_at_least_8(N)));
    p.spec.pace = 2, p.kc = 32, p.kernel = MppGemmKernel::Stepped, streams = true;
  }
  if (!streams && p.tm == 32 && (padding(M, 32) - padding(M, 16)) * 8 >= M) {
    p.tm = 16;
  }

  // fp32 on Apple7/8 uses cooperative 64x32 (direct) on moderate-K NT and
  // threadgroup-staged 64x64 / 64x128 / 128x64 otherwise; Apple9 steps in 32-wide K.
  if (fp32 && p.kernel == MppGemmKernel::WholeK) {
    if (!apple9 && p.spec.k_groups == 1 && M >= 64 && N >= 32 && K >= 64) {
      p.kernel = MppGemmKernel::Coop;
      p.kc = 16;
      p.spec.simd_m = 1, p.spec.simd_n = 1;
      p.sub_m = p.sub_n = 8;
      if ((!ta && tb && K < 8192) || N < 64) {
        p.tm = 64, p.tn = 32;
        p.raster_m = M >= N;
      } else {
        if (!ta && tb && M >= 128) {
          p.tm = 128, p.tn = 64;
          p.raster_m = true;
        } else if (ta && !tb && M > 4096 && N >= 128 && K <= 4096) {
          p.tm = 64, p.tn = 128;
          p.raster_m = true;
        } else {
          p.tm = 64, p.tn = 64;
          p.raster_m = M >= N;
        }
        p.spec.stage = (aligned & 3) == 3 ? 2 : 1;
      }
      if (p.splits > 1) {
        p.k_chunk = ceil_div(p.k_chunk, int64_t{p.kc}) * p.kc;
        p.splits = static_cast<int>(ceil_div(K, p.k_chunk));
      }
    } else {
      p.kernel = MppGemmKernel::Stepped;
      p.kc = kSimdMmaStepK;
      for (; p.tm > 32; p.tm /= 2) {
        p.spec.simd_m *= 2;
      }
      p.spec.pace = 1, p.spec.pace_every = kPaceEvery;
    }
  }
  p.halves = p.kernel == MppGemmKernel::WholeK && p.spec.k_groups == 1;
  return p;
}

} // namespace

std::vector<int32_t> MppGemmSpecialization::constants() const {
  std::vector<int32_t> c(static_cast<size_t>(MppGemmConstant::count));
  c[static_cast<size_t>(MppGemmConstant::simd_m)] = simd_m;
  c[static_cast<size_t>(MppGemmConstant::simd_n)] = simd_n;
  c[static_cast<size_t>(MppGemmConstant::k_groups)] = k_groups;
  c[static_cast<size_t>(MppGemmConstant::stage)] = stage;
  c[static_cast<size_t>(MppGemmConstant::pace)] = pace;
  c[static_cast<size_t>(MppGemmConstant::pace_every)] = pace_every;
  c[static_cast<size_t>(MppGemmConstant::aligned)] = aligned;
  c[static_cast<size_t>(MppGemmConstant::k_aligned)] = k_aligned;
  c[static_cast<size_t>(MppGemmConstant::store)] = static_cast<int32_t>(store);
  return c;
}

MppGemmPlan mpp_gemm_plan(const MppGemmShape& s, int aligned) {
  const Gpu gpu = current_gpu();
  const int64_t M = s.M, N = s.N, K = s.K, batch = s.batch;
  const int64_t elem_size = c10::elementSize(s.dtype);
  Tiling p = gpu.tier == MpsGpuTier::Apple10
      ? apple10_tiling(M, N, K, batch, s.trans_a, s.trans_b, aligned, elem_size, gpu)
      : simd_mma_tiling(M, N, K, batch, s.trans_a, s.trans_b, aligned, s.dtype, gpu);

  const int kc_or_whole = p.kernel == MppGemmKernel::WholeK ? 64 : p.kc;
  p.k_iters = ceil_div(std::max(p.k_chunk, K - (p.splits - 1) * p.k_chunk), int64_t{kc_or_whole} * p.spec.k_groups);
  if (p.spec.pace == 1 && p.k_iters <= std::max(2, p.spec.pace_every)) {
    p.spec.pace = 0;
  }

  const int64_t bm = int64_t{p.tm} * p.spec.simd_m, bn = int64_t{p.tn} * p.spec.simd_n;
  const int64_t tiles_m = ceil_div(M, bm), tiles_n = ceil_div(N, bn);
  p.spec.aligned = M % bm == 0 && N % bn == 0;
  const int64_t k_step = int64_t{p.kc} * p.spec.k_groups;
  p.spec.k_aligned = (p.kernel == MppGemmKernel::Stepped || p.kernel == MppGemmKernel::Coop) && p.spec.aligned &&
      k_step > 0 && p.k_chunk % k_step == 0 && K % k_step == 0 &&
      (p.splits == 1 || K == int64_t{p.splits} * p.k_chunk);

  const bool partials = p.splits > 1 || (s.sum_batches && batch > 1);
  if (s.dtype != kFloat && !partials) {
    const bool direct = p.kernel == MppGemmKernel::WholeK && p.spec.k_groups == 1 && s.direct_ok;
    const bool one_step = !s.sum_batches && p.spec.k_groups * p.splits == 1 && p.k_iters == 1 && (aligned & 4) &&
        p.kernel != MppGemmKernel::Staged && std::min(p.tm, p.tn) >= 32;
    p.spec.store = gpu.tier == MpsGpuTier::Apple10 ? (s.runs_bias_ok ? MppGemmStore::Runs : MppGemmStore::Tensor)
        : direct                                   ? MppGemmStore::Direct
        : one_step                                 ? MppGemmStore::Rows
                                                   : MppGemmStore::Tensor;
  } else if (p.kernel == MppGemmKernel::Coop && !partials && s.direct_ok) {
    p.spec.store = MppGemmStore::Direct;
  }
  p.halves = p.halves && !p.spec.aligned && p.spec.store == MppGemmStore::Tensor &&
      (p.spec.simd_m % 2 == 0 || p.spec.simd_n % 2 == 0);

  const int64_t blocks = p.spec.simd_m * p.spec.simd_n * p.tm * p.tn;
  const int64_t pad = kMppGemmPanelPad;
  const bool coop_staged = p.kernel == MppGemmKernel::Coop && p.spec.stage > 0;
  const int64_t panels = p.kernel != MppGemmKernel::Staged && !coop_staged ? 0
      : (s.trans_a ? p.kc * (bm + pad) : bm * (p.kc + pad)) + (s.trans_b ? bn * (p.kc + pad) : p.kc * (bn + pad));
  const int64_t tile_floats = ceil_div(blocks * elem_size, int64_t{sizeof(float)});
  const int64_t floats =
      (!coop_staged && (p.kernel == MppGemmKernel::Coop || p.spec.store == MppGemmStore::Direct)) ? 0
      : (p.spec.pace == 1 ? kMppGemmMaxSimdgroups : 0) +
          std::max<int64_t>(
              {std::min<int64_t>(p.spec.k_groups - 1, std::max<int64_t>(1, kMppGemmReduceSlotFloats / blocks)) * blocks,
               p.halves ? blocks / 2 : 0,
               p.spec.store == MppGemmStore::Rows ? tile_floats : 0,
               panels,
               4});
  const int64_t tg_simdgroups = p.kernel != MppGemmKernel::Coop ? p.spec.simd_m * p.spec.simd_n * p.spec.k_groups
      : p.tm * p.tn == 64 * 128                                 ? 8
      : p.tm * p.tn == 64 * 64                                  ? 4
                                                                : kCoopSimdgroups;
  MppGemmPlan plan{
      .kernel = p.kernel,
      .tm = p.tm,
      .tn = p.tn,
      .kc = p.kc,
      .spec = p.spec,
      .params = {},
      .grid = {},
      .threads = int64_t{c10::metal::simdgroup_size} * tg_simdgroups,
      .tgmem_bytes = 4 * floats};
  auto& q = plan.params;
  q.tiles_m = static_cast<int32_t>(tiles_m), q.tiles_n = static_cast<int32_t>(tiles_n);
  q.sub_m = p.sub_m, q.sub_n = p.sub_n;
  q.k_iters = static_cast<int32_t>(p.k_iters), q.k_chunk = static_cast<int32_t>(p.k_chunk), q.splits = p.splits;
  const bool grid_2d =
      (p.splits * batch == 1 || (tiles_m <= p.sub_m && tiles_n <= p.sub_n && p.splits * batch <= 65535)) &&
      p.kernel != MppGemmKernel::Coop;
  q.raster_m = p.raster_m, q.halves = p.halves, q.grid_2d = grid_2d;
  q.partials = partials;
  plan.grid = grid_2d ? std::array<int64_t, 3>{tiles_n, tiles_m, p.splits * batch}
                      : std::array<int64_t, 3>{tiles_m * tiles_n * p.splits * batch, 1, 1};
  return plan;
}

} // namespace at::native::mps
