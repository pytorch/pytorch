#include <ATen/ceil_div.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/MPSTuningJson.h>
#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>
#include <c10/util/env.h>
#include <c10/util/safe_conv.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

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

using nlohmann::json;

constexpr size_t kTuningMaxBytes = 1 << 20;
struct TuningDtype {
  const char* name;
  c10::ScalarType type;
};
constexpr auto kTuningDtypes =
    std::to_array<TuningDtype>({{"float32", at::kFloat}, {"float16", at::kHalf}, {"bfloat16", at::kBFloat16}});

struct Tunings {
  std::array<GemvTuning, kTuningDtypes.size()> gemv;
  std::array<MppGemmTuning, kTuningDtypes.size()> gemm;
};
using Generations = std::map<int, Tunings, std::greater<>>;

// The bounds keep the policy's int64 products in range for any core count.
struct GemvField {
  const char* key;
  int GemvTuning::* member;
  uint32_t min, max;
  bool nt = false;
};

constexpr auto kGemvFields = std::to_array<GemvField>({
    {"vec", &GemvTuning::vec, 1, 2},
    {"nsimd_min", &GemvTuning::nsimd_min, 4, 32},
    {"nsimd_max", &GemvTuning::nsimd_max, 4, 32},
    {"min_k_per_simd", &GemvTuning::min_k_per_simd, 1, 1 << 20},
    {"waves", &GemvTuning::waves, 0, 1 << 20},
    {"small_outlen", &GemvTuning::small_outlen, 0, 1 << 30},
    {"t2d_kq", &GemvTuning::t2d_kq, 4, 8},
    {"t2d_wide_kq", &GemvTuning::t2d_wide_kq, 4, 8},
    {"t2d_wide_max_k", &GemvTuning::t2d_wide_max_k, 0, 1 << 30},
    {"scalar_cols_k", &GemvTuning::scalar_cols_k, 0, 1 << 30},
    {"scalar_cols_cores", &GemvTuning::scalar_cols_cores, 0, 1 << 20},
    {"nt_nsimd_lo", &GemvTuning::nt_nsimd_lo, 4, 8, true},
    {"nt_nsimd_hi", &GemvTuning::nt_nsimd_hi, 4, 8, true},
    {"nt_vec", &GemvTuning::nt_vec, 1, 8, true},
    {"nt_wide_outlen", &GemvTuning::nt_wide_outlen, 0, 1 << 30, true},
    {"nt_sk_rows_per_core", &GemvTuning::nt_sk_rows_per_core, 0, 1 << 20, true},
    {"nt_sk_bytes_per_core", &GemvTuning::nt_sk_bytes_per_core, 0, 1 << 30, true},
    {"nt_sk_min_k", &GemvTuning::nt_sk_min_k, 0, 1 << 30, true},
    {"rows_sk_min_k", &GemvTuning::rows_sk_min_k, 0, 1 << 30, true},
});

struct MppGemmField {
  const char* key;
  int MppGemmTuning::* member;
  uint32_t min, max;
};

constexpr auto kMppGemmFields = std::to_array<MppGemmField>({
    {"tile_simdgroups", &MppGemmTuning::tile_simdgroups, 1, 4},
    {"long_step", &MppGemmTuning::long_step, 32, 64},
    {"cache_bytes_per_core", &MppGemmTuning::cache_bytes_per_core, 0, 1 << 30},
    {"full_grid_per_core", &MppGemmTuning::full_grid_per_core, 0, 1 << 20},
    {"latency_simdgroups_per_core", &MppGemmTuning::latency_simdgroups_per_core, 0, 1 << 20},
    {"ultra_max_splits", &MppGemmTuning::ultra_max_splits, 1, 8},
});

int parse_field(const json& entry, const char* key, uint32_t min, uint32_t max, const std::string& where) {
  const auto value = entry.find(key);
  const bool valid = value != entry.end() && value->is_number_integer() && value->get<uint64_t>() >= min &&
      value->get<uint64_t>() <= max;
  TORCH_CHECK(valid, where, ".", key, " must be an integer in [", min, ", ", max, "]");
  return value->get<int>();
}

template <typename Tuning>
Tuning parse_fields(const json& entry, const auto& fields, const std::string& where) {
  TORCH_CHECK(entry.size() == fields.size(), where, " must hold exactly ", fields.size(), " keys");
  Tuning t{};
  for (const auto& f : fields) {
    t.*f.member = parse_field(entry, f.key, f.min, f.max, where);
  }
  return t;
}

GemvTuning parse_gemv(const json& entry, bool fp32, const std::string& where) {
  const auto t = parse_fields<GemvTuning>(entry, kGemvFields, where);
  // Gemv.h builds fp32 gemv_t from nsimd 4, gemv_nt at nsimd 4 up to vec 4 and
  // t2d at kq 8; half and bfloat from 16, at 4 and 8 up to 8, at kq 4 and 8.
  const int t_min = fp32 ? 4 : 16, nt_alt = fp32 ? 4 : 8, nt_vec_max = fp32 ? 4 : 8, kq_alt = fp32 ? 8 : 4;
  const auto pow2 = [](int v) { return std::has_single_bit(static_cast<unsigned>(v)); };
  const auto nt = [nt_alt](int nsimd) { return nsimd == 4 || nsimd == nt_alt; };
  const bool built_t = pow2(t.nsimd_min) && pow2(t.nsimd_max) && t.nsimd_min >= t_min && t.nsimd_min <= t.nsimd_max;
  const bool built_nt = nt(t.nt_nsimd_lo) && nt(t.nt_nsimd_hi) && pow2(t.nt_vec) && t.nt_vec <= nt_vec_max;
  const auto kq = [kq_alt](int v) { return v == 8 || v == kq_alt; };
  const bool built_t2d = kq(t.t2d_kq) && kq(t.t2d_wide_kq);
  TORCH_CHECK(built_t && built_nt && built_t2d, where, " selects a GEMV kernel that is not built");
  return t;
}

MppGemmTuning parse_gemm(const json& entry, const std::string& where) {
  const auto t = parse_fields<MppGemmTuning>(entry, kMppGemmFields, where);
  // The tiling halves and doubles these, and MppGemm.h builds K steps of powers of two.
  const auto pow2 = [](int v) { return std::has_single_bit(static_cast<unsigned>(v)); };
  const bool built = pow2(t.tile_simdgroups) && pow2(t.long_step) && pow2(t.ultra_max_splits);
  TORCH_CHECK(built, where, " needs powers of two for tile_simdgroups, long_step and ultra_max_splits");
  return t;
}

Generations parse_tuning(const json& root) {
  Generations generations;
  for (const auto& [key, block] : root.items()) {
    const auto digits = std::string_view(key).substr(std::min<size_t>(key.size(), 5));
    int generation = 0;
    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), generation);
    const bool named = key.starts_with("apple") && parsed.ec == std::errc() &&
        parsed.ptr == digits.data() + digits.size() && generation > 0 && generation < 100;
    TORCH_CHECK(named, "unknown key ", key, ", expected apple<N>");
    const auto gemv = block.find("gemv"), gemm = block.find("gemm");
    const bool shaped = block.size() == 2 && gemv != block.end() && gemm != block.end() &&
        gemv->size() == kTuningDtypes.size() && gemm->size() == kTuningDtypes.size();
    TORCH_CHECK(shaped, key, " must hold exactly gemv and gemm with one entry per dtype");
    Tunings tunings;
    for (size_t i = 0; i < kTuningDtypes.size(); ++i) {
      const auto [name, type] = kTuningDtypes[i];
      const auto entry = gemv->find(name), gemm_entry = gemm->find(name);
      TORCH_CHECK(entry != gemv->end(), key, ".gemv.", name, " is missing");
      TORCH_CHECK(gemm_entry != gemm->end(), key, ".gemm.", name, " is missing");
      tunings.gemv[i] = parse_gemv(*entry, type == at::kFloat, key + ".gemv." + name);
      tunings.gemm[i] = parse_gemm(*gemm_entry, key + ".gemm." + name);
    }
    TORCH_CHECK(generations.emplace(generation, tunings).second, key, " repeats a generation");
  }
  TORCH_CHECK(!generations.empty(), "no apple<N> generation");
  return generations;
}

std::string read_tuning_file(const std::filesystem::path& path) {
  TORCH_CHECK(std::filesystem::is_regular_file(path), "not a regular file");
  std::ifstream file(path, std::ios::binary);
  std::string text(kTuningMaxBytes + 1, '\0');
  file.read(text.data(), static_cast<std::streamsize>(text.size()));
  const auto size = static_cast<size_t>(file.gcount());
  const bool readable = file.is_open() && !file.bad() && size <= kTuningMaxBytes;
  TORCH_CHECK(readable, "unreadable or over ", kTuningMaxBytes, " bytes");
  text.resize(size);
  return text;
}

void overlay(json& builtin, const json& user, const std::string& prefix) {
  for (const auto& [key, value] : user.items()) {
    const auto name = prefix + key;
    const auto entry = builtin.find(key);
    TORCH_CHECK(entry != builtin.end(), "unknown key ", name);
    if (entry->is_object()) {
      TORCH_CHECK(value.is_object(), name, " must be an object");
      overlay(*entry, value, name + '.');
    } else {
      TORCH_CHECK(value.is_number_integer(), name, " must be an integer");
      *entry = value;
    }
  }
}

const char* reason(const std::exception& e) {
  const auto* error = dynamic_cast<const c10::Error*>(&e);
  return error ? error->what_without_backtrace() : e.what();
}

struct LoadedTuning {
  Tunings tunings;
  std::array<std::string, kTuningDtypes.size()> t_overrides, nt_overrides, gemm_overrides;
  std::string path;
};

LoadedTuning load_tuning() {
  auto root = json::parse(kMPSTuningJson);
  auto generations = parse_tuning(root);
  json user;
  const auto env = c10::utils::get_env("PYTORCH_MPS_TUNING_FILE");
  auto path = env.value_or("");
  if (env) {
    try {
      user = json::parse(read_tuning_file(path));
      TORCH_CHECK(user.is_object(), "expected an object of apple<N> generations");
      overlay(root, user, "");
      generations = parse_tuning(root);
    } catch (const std::exception& e) {
      TORCH_CHECK(false, "Invalid MPS tuning file ", path, ": ", reason(e));
    }
  }
  // GPU families are cumulative, so a GPU newer than every listed generation
  // takes the newest one. Only a GPU supporting none of them, such as a
  // virtualized Mac's, takes the oldest.
  auto chosen = std::ranges::find_if(generations, [](const auto& listed) {
    const auto family = static_cast<uint32_t>(at::mps::AppleGPUFamily::APPLE_7_PLUS) - 7 + listed.first;
    return at::mps::is_apple_family_or_newer(static_cast<at::mps::AppleGPUFamily>(family));
  });
  if (chosen == generations.end()) {
    --chosen;
  }
  LoadedTuning loaded{.tunings = chosen->second, .path = std::move(path)};
  const auto generation = "apple" + std::to_string(chosen->first);
  const auto note = [&](std::string& overrides, const std::string& kind, size_t i, const char* field, int value) {
    const std::string dtype = kTuningDtypes[i].name;
    if (user.contains(json::json_pointer('/' + generation + '/' + kind + '/' + dtype + '/' + field))) {
      const auto entry = generation + '.' + kind + '.' + dtype + '.' + field;
      overrides += (overrides.empty() ? "" : ", ") + entry + '=' + std::to_string(value);
    }
  };
  for (size_t i = 0; i < kTuningDtypes.size(); ++i) {
    for (const auto& f : kGemvFields) {
      note((f.nt ? loaded.nt_overrides : loaded.t_overrides)[i], "gemv", i, f.key, loaded.tunings.gemv[i].*f.member);
    }
    for (const auto& f : kMppGemmFields) {
      note(loaded.gemm_overrides[i], "gemm", i, f.key, loaded.tunings.gemm[i].*f.member);
    }
  }
  return loaded;
}

const LoadedTuning& loaded_tuning() {
  static const LoadedTuning loaded = load_tuning();
  return loaded;
}

size_t dtype_index(c10::ScalarType dt) {
  const auto found = std::ranges::find(kTuningDtypes, dt, &TuningDtype::type);
  TORCH_INTERNAL_ASSERT(found != kTuningDtypes.end(), "no MPS tuning for ", dt);
  return found - kTuningDtypes.begin();
}

} // namespace

// mps_tuning.json defaults were sweep-fitted on M5 Pro (apple10) and biased
// toward oversubscription, since on unmeasured hardware extra simdgroups only
// add reduction overhead while missing ones leave memory latency exposed.
// apple7 overrides narrow fp16/bf16 gemv_nt to 4-byte loads (nt_vec=2) to keep
// occupancy up on its static register file and disables long-K fp32 scalar
// columns with a wider t2d cutoff. apple10 keeps vec-wide loads on long-K fp32
// at any core count (scalar_cols_cores=0; elsewhere 60, the smallest multi-die
// Ultra) and K-splits gemv_nt on matrices past half its ~1 MB/core SLC share
// (nt_sk_bytes_per_core). fp32 moves twice the bytes per element, so it
// saturates the bus with far fewer waves and rewards backing off the K-split
// on wide outputs.
const GemvTuning& gemv_tuning(c10::ScalarType dt, bool nt) {
  const auto& loaded = loaded_tuning();
  const size_t i = dtype_index(dt);
  const auto& overrides = (nt ? loaded.nt_overrides : loaded.t_overrides)[i];
  if (!overrides.empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", overrides, " from ", loaded.path);
  }
  return loaded.tunings.gemv[i];
}

// The gemm defaults were fitted per generation on an M1 Pro (apple7), an M4 and an M3 Ultra (apple9) and an M5 Pro
// (apple10); apple8 takes apple7's.
const MppGemmTuning& mpp_gemm_tuning(c10::ScalarType dt) {
  const auto& loaded = loaded_tuning();
  const size_t i = dtype_index(dt);
  if (!loaded.gemm_overrides[i].empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", loaded.gemm_overrides[i], " from ", loaded.path);
  }
  return loaded.tunings.gemm[i];
}

void validate_builtin_tuning() {
  try {
    parse_tuning(json::parse(kMPSTuningJson));
  } catch (const std::exception& e) {
    TORCH_INTERNAL_ASSERT(false, "Built-in MPS tuning JSON is invalid: ", reason(e));
  }
}

GemvPolicy::GemvPolicy(uint32_t cores) : cores_(cores) {}

GemvPolicy GemvPolicy::current() {
  static const GemvPolicy policy(at::mps::MPSDevice::getInstance()->getCoreCount());
  return policy;
}

GemvConfig GemvPolicy::pick_t(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt, false);
  const int64_t cores = cores_ > 0 ? cores_ : kGemvDefaultCores;
  const int64_t block_n = int64_t{c10::metal::simdgroup_size} * t.vec;

  // Very long fp32 reductions prefer scalar columns unless vec-aligned and wide
  // enough to fill every core of a scalar_cols_cores+ GPU with 8-byte loads;
  // those take vec-wide loads at 1/vec the K-split (no lower than nsimd_min,
  // the smallest built), the same bytes per threadgroup.
  if (t.scalar_cols_k && K >= t.scalar_cols_k && outlen >= t.small_outlen) {
    const bool fills_cores = outlen >= int64_t{c10::metal::simdgroup_size} * cores;
    const bool use_vec2 = cores >= t.scalar_cols_cores && fills_cores && (align & (t.vec - 1)) == 0;
    const int nsimd_vec = std::max(t.nsimd_min, t.nsimd_max / t.vec);
    return use_vec2 ? GemvConfig{nsimd_vec, t.vec} : GemvConfig{t.nsimd_max, 1};
  }
  // Small outputs stay cache-resident, and outputs below one standard block
  // per core under-fill gemv_t, so stream them with 16-byte-load t2d.
  if (outlen <= t.small_outlen || (outlen < block_n * cores && K < t.t2d_wide_max_k)) {
    return t2d(kGemvT2dSimdgroups, outlen <= t.small_outlen ? t.t2d_kq : t.t2d_wide_kq);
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

// gemv_nt reduces one whole row per simdgroup; from nt_sk_min_k up, split K
// across 4 simdgroups (NtSk) when output rows under-fill the GPU or the matrix
// is large per core.
GemvConfig GemvPolicy::pick_nt(c10::ScalarType dt, int64_t outlen, int64_t K, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt, true);
  const int64_t cores = cores_ > 0 ? cores_ : kGemvDefaultCores;
  const int64_t elem_size = c10::elementSize(dt);
  const int64_t vec16 = kGemvWideLoadBytes / elem_size;
  // ntsk_stride is one full K-step of gemv_nt_sk; large matrices require
  // at least one 2x-unrolled main-loop iteration (2 * ntsk_stride).
  const int64_t ntsk_stride = int64_t{kGemvNtSkSimdgroups} * c10::metal::simdgroup_size * vec16;
  const bool use_ntsk = (align & (vec16 - 1)) == 0 && K >= t.nt_sk_min_k &&
      (outlen < t.nt_sk_rows_per_core * cores ||
       (t.nt_sk_bytes_per_core && K >= 2 * ntsk_stride && outlen * K * elem_size >= t.nt_sk_bytes_per_core * cores));
  if (use_ntsk) {
    return {.nsimd = kGemvNtSkSimdgroups, .vec = static_cast<int>(vec16), .kernel = GemvKernel::NtSk};
  }
  return clamp_vec({outlen >= t.nt_wide_outlen ? t.nt_nsimd_hi : t.nt_nsimd_lo, t.nt_vec}, align);
}

namespace {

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
    return Gpu{.tier = tier, .cores = cores > 0 ? cores : kGemvDefaultCores};
  }();
  return gpu;
}

int64_t block_side(int64_t x) {
  return std::max<int64_t>(kMppGemmHalfUnit, std::bit_ceil(static_cast<uint64_t>(x)));
}

// MPP's matmul2d takes blocks with sides of half units, at least one of whole units.
bool mpp_block(int64_t tm, int64_t tn) {
  const bool half_units = tm >= kMppGemmHalfUnit && tn >= kMppGemmHalfUnit && (tm | tn) % kMppGemmHalfUnit == 0;
  return half_units && (tm % kMppGemmUnit == 0 || tn % kMppGemmUnit == 0);
}

struct Tiling {
  int tm = 0, tn = 0, kc = 0;
  MppGemmSpecialization spec;
  int sub_m = 1, sub_n = 1;
  int splits = 1;
  bool raster_m = false;
  int64_t k_chunk = 0, k_iters = 0;
};

// Apple10+ (M5+): 16x16x16 tensor-unit stepped tiling.
Tiling apple10_tiling(const MppGemmShape& s, int64_t elem_size, const Gpu& gpu) {
  const int64_t M = s.M, N = s.N, K = s.K;
  const bool ta = s.trans_a, tb = s.trans_b;
  const bool fp32 = elem_size == sizeof(float);
  const MppGemmTuning& t = mpp_gemm_tuning(s.dtype);
  const int64_t unit = kMppGemmUnit;
  const int64_t slc = int64_t{t.cache_bytes_per_core} * gpu.cores;
  const int64_t full_grid = int64_t{t.full_grid_per_core} * gpu.cores;
  Tiling p;
  p.tm = kMppGemmBlock, p.tn = kMppGemmBlock;
  p.spec.simd_m = 1, p.spec.simd_n = t.tile_simdgroups;
  p.raster_m = M <= N || !ta;

  auto tiles = [&] {
    return ceil_div(M, int64_t{p.tm} * p.spec.simd_m) * ceil_div(N, int64_t{p.tn} * p.spec.simd_n) * p.splits * s.batch;
  };
  auto fill_gpu = [&] {
    bool along_m = false;
    while (tiles() < gpu.cores) {
      int& blk = along_m ? p.tm : p.tn;
      int& sg = along_m ? p.spec.simd_m : p.spec.simd_n;
      if (blk > kMppGemmUnit) {
        blk -= kMppGemmUnit;
      } else if (sg > 1) {
        --sg;
      }
      if (p.tm == kMppGemmUnit && p.tn == kMppGemmUnit && p.spec.simd_m == 1 && p.spec.simd_n == 1) {
        break;
      }
      along_m = !along_m;
    }
  };

  int64_t k_split = K;
  const bool thin = M <= kMppGemmUnit || N <= kMppGemmUnit;
  if (thin) {
    const bool n_thin = N <= M;
    const bool flat = n_thin ? !ta : tb;
    const int64_t long_side = std::max(M, N);
    const int64_t k_step = std::clamp<int64_t>(ceil_div(K, unit), 1, kMppGemmThinStepUnits) * unit;
    p.tm = n_thin ? kMppGemmBlock : kMppGemmUnit, p.tn = n_thin ? kMppGemmUnit : kMppGemmBlock;
    p.raster_m = M <= N;
    if (kMppGemmThinRowsPerCore * gpu.cores <= long_side && !flat) {
      const bool long_product = K >= kMppGemmThinLongSide || long_side > kMppGemmThinLongSide;
      p.spec.k_groups = static_cast<int>(std::min<int64_t>(long_product ? 2 : 1, ceil_div(K, k_step)));
      if (M < N) {
        p.spec.simd_m = 1;
        p.spec.simd_n = static_cast<int>(std::clamp<int64_t>(ceil_div(N, unit), 1, t.tile_simdgroups));
        p.tn = ceil_div(N, unit * p.spec.simd_n) > 1 ? kMppGemmBlock : kMppGemmUnit;
      } else {
        p.spec.simd_n = 1;
        p.spec.simd_m = static_cast<int>(std::clamp<int64_t>(ceil_div(M, unit), 1, t.tile_simdgroups));
        p.tm = ceil_div(M, unit * p.spec.simd_m) > 1 ? kMppGemmBlock : kMppGemmUnit;
      }
    } else {
      const int64_t max_groups = kMppGemmMaxSimdgroups / kMppGemmThinSimdgroups;
      p.spec.k_groups = static_cast<int>(std::clamp<int64_t>(ceil_div(K, k_step), 1, max_groups));
      p.tm = kMppGemmUnit, p.tn = kMppGemmUnit;
      p.spec.simd_m = M < N ? 1 : kMppGemmThinSimdgroups, p.spec.simd_n = M < N ? kMppGemmThinSimdgroups : 1;
    }
    fill_gpu();
  } else {
    if (gpu.cores >= kMppGemmUltraCores) {
      p.spec.simd_n = std::max(1, t.tile_simdgroups / 2);
      while (tiles() > full_grid && 2 * p.spec.simd_m * p.spec.simd_n <= t.tile_simdgroups) {
        const int64_t tm_cnt = ceil_div(M, int64_t{p.tm} * p.spec.simd_m);
        const int64_t tn_cnt = ceil_div(N, int64_t{p.tn} * p.spec.simd_n);
        const bool along_m = tn_cnt < tm_cnt;
        if ((along_m ? tm_cnt : tn_cnt) < kMppGemmUltraMinTiles) {
          break;
        }
        (along_m ? p.spec.simd_m : p.spec.simd_n) *= 2;
      }
      const int64_t k_max = ta ? kMppGemmUltraMaxKTransA : kMppGemmUltraMaxK;
      while (p.splits < t.ultra_max_splits &&
             (ceil_div(K, int64_t{p.splits}) > k_max ||
              (tiles() < gpu.cores && ceil_div(K, int64_t{2} * p.splits) >= kMppGemmUltraMinK))) {
        p.splits *= 2;
      }
      k_split = ceil_div(K, int64_t{p.splits});
    }
    while (p.spec.simd_n > 1 && int64_t{p.tn} * (p.spec.simd_n - 1) >= N) {
      --p.spec.simd_n;
    }
    if (fp32 && p.spec.simd_n < t.tile_simdgroups && p.spec.simd_m == 1 && p.tm == kMppGemmBlock) {
      p.tm = kMppGemmUnit, p.spec.simd_m = kMppGemmBlock / kMppGemmUnit;
    }
    // Split long K across threadgroups so an uber tile's operand panels fit in SLC.
    if (gpu.cores < kMppGemmUltraCores) {
      const int64_t bm = int64_t{p.tm} * p.spec.simd_m, bn = int64_t{p.tn} * p.spec.simd_n;
      if (ceil_div(M, bm) > kMppGemmUberTile && ceil_div(N, bn) > kMppGemmUberTile) {
        const int64_t panels = kMppGemmUberTile * (bm + bn) * elem_size;
        while (p.splits < kMppGemmMaxSplits && ceil_div(K, int64_t{p.splits}) * panels > slc) {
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

  p.kc = ceil_div(k_split, unit) >= kMppGemmLongStepUnits ? t.long_step : kMppGemmMinStep;
  p.k_chunk = ceil_div(ceil_div(K, int64_t{p.splits}), int64_t{p.kc}) * p.kc;
  p.splits = static_cast<int>(ceil_div(K, p.k_chunk));

  const bool few = tiles() < full_grid;
  const int64_t side_m = block_side(M), side_n = block_side(N);
  if (p.spec.simd_m == 1 && M < p.tm && (side_m >= kMppGemmUnit || p.tn == kMppGemmUnit) && mpp_block(side_m, p.tn)) {
    p.tm = static_cast<int>(side_m);
  }
  if (p.spec.simd_m == 1 && kMppGemmUnit <= M && M < p.tm && M % kMppGemmHalfUnit && few) {
    p.tm = kMppGemmUnit;
  }
  if (p.spec.simd_n == 1 && N < p.tn && mpp_block(p.tm, side_n)) {
    p.tn = static_cast<int>(side_n);
  }

  const int64_t latency_sgs = int64_t{t.latency_simdgroups_per_core} * gpu.cores;
  const bool b_panel_cached = tiles() < gpu.cores || N * K * elem_size <= slc;
  if (fp32 && tiles() * p.spec.simd_m * p.spec.simd_n < latency_sgs && b_panel_cached) {
    p.tm = std::min(p.tm, kMppGemmUnit);
  }

  p.sub_m = static_cast<int>(std::min<int64_t>(kMppGemmUberTile, ceil_div(M, int64_t{p.tm} * p.spec.simd_m)));
  p.sub_n = static_cast<int>(std::min<int64_t>(kMppGemmUberTile, ceil_div(N, int64_t{p.tn} * p.spec.simd_n)));

  const int64_t sgs = tiles() * p.spec.simd_m * p.spec.simd_n;
  const bool streamed =
      std::min(ceil_div(M, int64_t{p.tm} * p.spec.simd_m), ceil_div(N, int64_t{p.tn} * p.spec.simd_n)) == 1;
  if (thin && p.splits == 1) {
    if (sgs < gpu.cores) {
      const int max_groups = std::max(1, kMppGemmMaxSimdgroups / (p.spec.simd_m * p.spec.simd_n));
      p.spec.k_groups = static_cast<int>(std::min<int64_t>(ceil_div(K, int64_t{p.kc}), max_groups));
    } else if (sgs >= kMppGemmThinBusySimdgroupsPerCore * gpu.cores &&
               sgs <= kMppGemmThinCappedSimdgroupsPerCore * gpu.cores) {
      p.spec.k_groups = std::min(p.spec.k_groups, kMppGemmLatencyGroups);
    }
  }
  while (p.splits == 1 && 2 * p.spec.k_groups <= kMppGemmLatencyGroups && sgs * p.spec.k_groups < latency_sgs &&
         sgs <= (streamed ? full_grid : latency_sgs) &&
         p.spec.simd_m * p.spec.simd_n * p.spec.k_groups < kMppGemmMaxGroupsPerTile &&
         ceil_div(K, int64_t{p.kc}) >= 2 * p.spec.k_groups) {
    p.spec.k_groups *= 2;
  }
  if (p.spec.simd_m * p.spec.simd_n * p.spec.k_groups > 1 && tiles() >= full_grid) {
    const bool barrier = !tb && p.spec.simd_n > 1 && M <= kMppGemmBarrierPaceMaxM;
    p.spec.pace = barrier ? MppGemmPace::Barrier : MppGemmPace::Lead;
    p.spec.pace_every = kMppGemmPaceEvery;
  }
  // Stage the shared operand in registers when operands are 16-byte aligned.
  if ((s.a_aligned || M < p.tm) && (s.b_aligned || N < p.tn)) {
    const bool shares_a = p.spec.simd_n > p.spec.simd_m || p.spec.simd_m * p.spec.simd_n == 1;
    p.spec.stage = shares_a ? MppGemmStage::A : MppGemmStage::B;
  }
  return p;
}

} // namespace

std::vector<MetalFunctionConstant> MppGemmSpecialization::constants() const {
  std::vector<MetalFunctionConstant> c(static_cast<size_t>(MppGemmConstant::count));
  c[static_cast<size_t>(MppGemmConstant::simd_m)] = simd_m;
  c[static_cast<size_t>(MppGemmConstant::simd_n)] = simd_n;
  c[static_cast<size_t>(MppGemmConstant::k_groups)] = k_groups;
  c[static_cast<size_t>(MppGemmConstant::stage)] = static_cast<int32_t>(stage);
  c[static_cast<size_t>(MppGemmConstant::pace)] = static_cast<int32_t>(pace);
  c[static_cast<size_t>(MppGemmConstant::pace_every)] = pace_every;
  c[static_cast<size_t>(MppGemmConstant::aligned)] = aligned;
  c[static_cast<size_t>(MppGemmConstant::k_aligned)] = k_aligned;
  c[static_cast<size_t>(MppGemmConstant::store)] = static_cast<int32_t>(store);
  return c;
}

MppGemmPlan mpp_gemm_plan(const MppGemmShape& shape) {
  const Gpu gpu = current_gpu();
  const int64_t M = shape.M, N = shape.N, K = shape.K;
  Tiling p = apple10_tiling(shape, c10::elementSize(shape.dtype), gpu);

  p.k_iters = ceil_div(p.k_chunk, int64_t{p.kc} * p.spec.k_groups);
  if (p.spec.pace == MppGemmPace::Lead && p.k_iters <= std::max(kMppGemmPaceLead, p.spec.pace_every)) {
    p.spec.pace = MppGemmPace::Free;
  }

  const int64_t bm = int64_t{p.tm} * p.spec.simd_m, bn = int64_t{p.tn} * p.spec.simd_n;
  const int64_t tiles_m = ceil_div(M, bm), tiles_n = ceil_div(N, bn);
  p.spec.aligned = M % bm == 0 && N % bn == 0;
  const int64_t k_step = int64_t{p.kc} * p.spec.k_groups;
  p.spec.k_aligned = p.spec.aligned && p.k_chunk % k_step == 0 && K % k_step == 0 &&
      (p.splits == 1 || K == int64_t{p.splits} * p.k_chunk);

  const bool partials = p.splits > 1 || (shape.sum_batches && shape.batch > 1) || shape.widens;
  if (shape.dtype != kFloat && !partials && gpu.tier == MpsGpuTier::Apple10) {
    p.spec.store = shape.runs_bias_ok ? MppGemmStore::Runs : MppGemmStore::Tensor;
  }

  const int64_t group_floats = p.spec.simd_m * p.spec.simd_n * p.tm * p.tn;
  const int64_t max_slots = std::max<int64_t>(1, kMppGemmReduceSlotFloats / group_floats);
  const int64_t slots = std::min<int64_t>(p.spec.k_groups - 1, max_slots);
  const int64_t floats = (p.spec.pace == MppGemmPace::Lead ? kMppGemmMaxSimdgroups : 0) +
      std::max(slots * group_floats, kMppGemmMinScratchFloats);
  const int64_t planes = p.splits * shape.batch;
  const bool grid_2d = planes == 1 || (tiles_m <= p.sub_m && tiles_n <= p.sub_n && planes <= kMppGemmMaxGridPlanes);
  return {.tm = p.tm,
          .tn = p.tn,
          .kc = p.kc,
          .spec = p.spec,
          .params = {.tiles_m = c10::safe_conv<int32_t>(tiles_m),
                     .tiles_n = c10::safe_conv<int32_t>(tiles_n),
                     .sub_m = p.sub_m,
                     .sub_n = p.sub_n,
                     .k_iters = c10::safe_conv<int32_t>(p.k_iters),
                     .k_chunk = c10::safe_conv<int32_t>(p.k_chunk),
                     .splits = p.splits,
                     .raster_m = p.raster_m,
                     .partials = partials,
                     .grid_2d = grid_2d},
          .grid = grid_2d ? std::array<int64_t, 3>{tiles_n, tiles_m, planes}
                          : std::array<int64_t, 3>{tiles_m * tiles_n * planes, 1, 1},
          .threads = int64_t{c10::metal::simdgroup_size} * p.spec.simd_m * p.spec.simd_n * p.spec.k_groups,
          .tgmem_bytes = static_cast<int64_t>(sizeof(float)) * floats};
}

} // namespace at::native::mps
