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

// A gemm entry of mps_tuning.json, fitted on an M1 Pro (apple7 and apple8), M4 and M3 Ultra (apple9), M5 Pro (apple10).
struct MppGemmTuning {
  int tile_simdgroups; // simdgroups of a tile along M and N
  int long_step; // K per step of a long split
  int cache_bytes_per_core; // operand bytes per core taken as cached
  int full_grid_per_core; // tiles per core of a grid that fills the GPU
  int latency_simdgroups_per_core; // simdgroups per core that hide memory latency
  int ultra_max_splits; // threadgroups an Ultra splits one K across at most
};

using nlohmann::json;
using GemvTunings = std::array<GemvTuning, 3>;
struct Tunings {
  GemvTunings gemv;
  std::array<MppGemmTuning, 3> gemm;
};
using Generations = std::map<int, Tunings, std::greater<>>;

constexpr size_t kTuningMaxBytes = 1 << 20;
constexpr std::array<const char*, 3> kGemvDtypes = {"float32", "float16", "bfloat16"};

// The bounds keep the policy's int64 products in range for any core count.
template <typename Tuning>
struct TuningField {
  const char* key;
  int Tuning::* member;
  uint32_t min, max;
  bool nt = false;
};

constexpr auto kGemvFields = std::to_array<TuningField<GemvTuning>>({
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

constexpr auto kMppGemmFields = std::to_array<TuningField<MppGemmTuning>>({
    {"tile_simdgroups", &MppGemmTuning::tile_simdgroups, 1, 4},
    {"long_step", &MppGemmTuning::long_step, 32, 64},
    {"cache_bytes_per_core", &MppGemmTuning::cache_bytes_per_core, 0, 1 << 30},
    {"full_grid_per_core", &MppGemmTuning::full_grid_per_core, 0, 1 << 20},
    {"latency_simdgroups_per_core", &MppGemmTuning::latency_simdgroups_per_core, 0, 1 << 20},
    {"ultra_max_splits", &MppGemmTuning::ultra_max_splits, 1, 8},
});

void parse_fields(const json& entry, const auto& fields, const std::string& where, auto& t) {
  TORCH_CHECK(entry.size() == fields.size(), where, " must hold exactly ", fields.size(), " keys");
  for (const auto& f : fields) {
    const json::const_iterator value = entry.find(f.key);
    const bool valid = value != entry.end() && value->is_number_integer() && value->get<uint64_t>() >= f.min &&
        value->get<uint64_t>() <= f.max;
    TORCH_CHECK(valid, where, ".", f.key, " must be an integer in [", f.min, ", ", f.max, "]");
    t.*f.member = value->get<int>();
  }
}

GemvTuning parse_gemv(const json& entry, bool fp32, const std::string& where) {
  GemvTuning t{};
  parse_fields(entry, kGemvFields, where, t);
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

Generations parse_tuning(const json& root) {
  Generations generations;
  for (const auto& [key, block] : root.items()) {
    const auto digits = std::string_view(key).substr(std::min<size_t>(key.size(), 5));
    int generation = 0;
    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), generation);
    const bool named = key.starts_with("apple") && parsed.ec == std::errc() &&
        parsed.ptr == digits.data() + digits.size() && generation > 0 && generation < 100;
    TORCH_CHECK(named, "unknown key ", key, ", expected apple<N>");
    const auto gemv = block.find("gemv");
    const bool shaped = block.size() == 2 && gemv != block.end() && gemv->size() == kGemvDtypes.size() &&
        block.value("gemm", json()).size() == kGemvDtypes.size();
    TORCH_CHECK(shaped, key, " must hold exactly gemv and gemm with one entry per dtype");
    Tunings tunings;
    for (size_t i = 0; i < kGemvDtypes.size(); ++i) {
      const auto entry = gemv->find(kGemvDtypes[i]);
      TORCH_CHECK(entry != gemv->end(), key, ".gemv.", kGemvDtypes[i], " is missing");
      tunings.gemv[i] = parse_gemv(*entry, i == 0, key + ".gemv." + kGemvDtypes[i]);
      const auto where = key + ".gemm." + kGemvDtypes[i];
      auto& t = tunings.gemm[i];
      parse_fields(block.at("gemm").at(kGemvDtypes[i]), kMppGemmFields, where, t);
      // Only powers of two multiply to one: the tiling doubles simdgroups and splits, MppGemm.h builds such K steps.
      const bool pow2 = std::has_single_bit<unsigned>(t.tile_simdgroups * t.long_step * t.ultra_max_splits);
      TORCH_CHECK(pow2, where, " needs powers of two for tile_simdgroups, long_step and ultra_max_splits");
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
  GemvTunings gemv;
  std::array<MppGemmTuning, 3> gemm;
  std::array<std::string, kGemvDtypes.size()> t_overrides, nt_overrides, gemm_overrides;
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
  LoadedTuning loaded{.gemv = chosen->second.gemv, .gemm = chosen->second.gemm, .path = std::move(path)};
  const auto generation = "apple" + std::to_string(chosen->first);
  for (size_t i = 0; i < kGemvDtypes.size(); ++i) {
    for (const auto& f : kGemvFields) {
      if (user.contains(json::json_pointer('/' + generation + "/gemv/" + kGemvDtypes[i] + '/' + f.key))) {
        auto& overrides = (f.nt ? loaded.nt_overrides : loaded.t_overrides)[i];
        const auto entry = generation + ".gemv." + kGemvDtypes[i] + '.' + f.key;
        overrides += (overrides.empty() ? "" : ", ") + entry + '=' + std::to_string(loaded.gemv[i].*f.member);
      }
    }
    const json::json_pointer gemm('/' + generation + "/gemm/" + kGemvDtypes[i]);
    loaded.gemm_overrides[i] = user.contains(gemm) ? generation + ".gemm." + kGemvDtypes[i] + user[gemm].dump() : "";
  }
  return loaded;
}

const LoadedTuning& loaded_tuning() {
  static const LoadedTuning loaded = load_tuning();
  return loaded;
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
  const size_t i = dt == at::kFloat ? 0 : dt == at::kHalf ? 1 : 2;
  const auto& overrides = (nt ? loaded.nt_overrides : loaded.t_overrides)[i];
  if (!overrides.empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", overrides, " from ", loaded.path);
  }
  return loaded.gemv[i];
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

// The Apple10 (M5) stepped tiling in 16x16x16 tensor units, which every GPU takes.
MppGemmPlan mpp_gemm_plan(const MppGemmShape& s) {
  static const int64_t device_cores = at::mps::MPSDevice::getInstance()->getCoreCount();
  static const bool apple10 = at::mps::is_apple_family_or_newer(at::mps::AppleGPUFamily::APPLE_10_PLUS);
  const auto& loaded = loaded_tuning();
  const size_t dtype = s.dtype == at::kFloat ? 0 : s.dtype == at::kHalf ? 1 : 2;
  if (!loaded.gemm_overrides[dtype].empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", loaded.gemm_overrides[dtype], " from ", loaded.path);
  }
  const MppGemmTuning& t = loaded.gemm[dtype];
  const int64_t M = s.M, N = s.N, K = s.K, unit = kMppGemmUnit, half = unit / 2, elem_size = c10::elementSize(s.dtype);
  const int64_t cores = device_cores > 0 ? device_cores : kGemvDefaultCores;
  const int64_t slc = t.cache_bytes_per_core * cores, full_grid = t.full_grid_per_core * cores;
  const bool fp32 = s.dtype == at::kFloat, thin = M <= unit || N <= unit;
  int64_t tm = kMppGemmBlock, tn = kMppGemmBlock, simd_m = 1, simd_n = t.tile_simdgroups, k_groups = 1, splits = 1;
  bool raster_m = M <= N || !s.trans_a;
  const auto tiles_m = [&] { return ceil_div(M, tm * simd_m); };
  const auto tiles_n = [&] { return ceil_div(N, tn * simd_n); };
  const auto tiles = [&] { return tiles_m() * tiles_n() * splits * s.batch; };
  if (thin) {
    const bool wide = M < N;
    const int64_t long_side = std::max(M, N);
    const int64_t k_steps = ceil_div(K, std::min<int64_t>(ceil_div(K, unit), kMppGemmThinStepUnits) * unit);
    int64_t& simd = wide ? simd_n : simd_m;
    tm = tn = unit, simd_m = simd_n = 1, raster_m = M <= N;
    if (kMppGemmThinRowsPerCore * cores <= long_side && (wide ? !s.trans_b : s.trans_a)) {
      simd = std::min<int64_t>(ceil_div(long_side, unit), t.tile_simdgroups);
      (wide ? tn : tm) = ceil_div(long_side, unit * simd) > 1 ? kMppGemmBlock : kMppGemmUnit;
      k_groups = (K >= kMppGemmThinLongSide || long_side > kMppGemmThinLongSide) && k_steps > 1 ? 2 : 1;
    } else {
      simd = kMppGemmThinSimdgroups;
      k_groups = std::min<int64_t>(k_steps, kMppGemmMaxSimdgroups / kMppGemmThinSimdgroups);
    }
  } else {
    if (cores >= kMppGemmUltraCores) {
      simd_n = std::max(1, t.tile_simdgroups / 2);
      while (tiles() > full_grid && 2 * simd_m * simd_n <= t.tile_simdgroups &&
             std::max(tiles_m(), tiles_n()) >= kMppGemmUltraMinTiles) {
        (tiles_n() < tiles_m() ? simd_m : simd_n) *= 2;
      }
      const int64_t k_max = s.trans_a ? kMppGemmUltraMaxKTransA : kMppGemmUltraMaxK;
      while (splits < t.ultra_max_splits &&
             (ceil_div(K, splits) > k_max || (tiles() < cores && ceil_div(K, 2 * splits) >= kMppGemmUltraMinK))) {
        splits *= 2;
      }
    }
    simd_n = std::min(simd_n, ceil_div(N, tn));
    if (fp32 && simd_n < t.tile_simdgroups && simd_m == 1) {
      tm = kMppGemmUnit, simd_m = kMppGemmBlock / kMppGemmUnit;
    }
    // Split long K across threadgroups so an uber tile's operand panels fit in SLC.
    if (cores < kMppGemmUltraCores && tiles_m() > kMppGemmUberTile && tiles_n() > kMppGemmUberTile) {
      const int64_t bm = tm * simd_m, bn = tn * simd_n;
      while (splits < kMppGemmMaxSplits && ceil_div(K, splits) * kMppGemmUberTile * (bm + bn) * elem_size > slc) {
        splits *= 2;
      }
      raster_m = splits > 1 ? bn >= bm : raster_m;
    }
  }
  // A grid under-filling the GPU shrinks its tiles alternately along N and M: blocks to a unit, then simdgroups.
  for (bool along_m = false; tiles() < cores && tm * simd_m * tn * simd_n > unit * unit; along_m = !along_m) {
    int64_t& blk = along_m ? tm : tn;
    int64_t& sg = along_m ? simd_m : simd_n;
    sg = blk > unit ? sg : std::max<int64_t>(sg - 1, 1);
    blk = std::max(blk - unit, unit);
  }

  const int64_t kc = ceil_div(ceil_div(K, splits), unit) >= kMppGemmLongStepUnits ? t.long_step : kMppGemmMinStep;
  const int64_t k_chunk = round_up(ceil_div(K, splits), kc);
  splits = ceil_div(K, k_chunk);
  // MPP's matmul2d takes blocks with sides of half units, at least one of whole units.
  const auto side = [&](int64_t x) { return std::max<int64_t>(half, std::bit_ceil(static_cast<uint64_t>(x))); };
  tm = simd_m == 1 && M < tm && (M > half || tn == unit) ? side(M) : tm;
  tm = simd_m == 1 && unit <= M && M < tm && M % half != 0 && tiles() < full_grid ? unit : tm;
  tn = simd_n == 1 && N < tn && (tm >= unit || N > half) ? side(N) : tn;
  const int64_t latency_sgs = t.latency_simdgroups_per_core * cores;
  if (fp32 && tiles() * simd_m * simd_n < latency_sgs && (tiles() < cores || N * K * elem_size <= slc)) {
    tm = std::min(tm, unit);
  }

  const int64_t sgs = tiles() * simd_m * simd_n, k_steps = ceil_div(K, kc);
  if (thin && sgs < cores) {
    k_groups = std::min<int64_t>(k_steps, kMppGemmMaxSimdgroups / (simd_m * simd_n));
  } else if (thin && sgs >= kMppGemmThinBusySimdgroupsPerCore * cores &&
             sgs <= kMppGemmThinCappedSimdgroupsPerCore * cores) {
    k_groups = std::min<int64_t>(k_groups, kMppGemmLatencyGroups);
  }
  const bool streamed = std::min(tiles_m(), tiles_n()) == 1;
  while (splits == 1 && 2 * k_groups <= kMppGemmLatencyGroups && sgs * k_groups < latency_sgs &&
         sgs <= (streamed ? full_grid : latency_sgs) && simd_m * simd_n * k_groups < kMppGemmMaxGroupsPerTile &&
         k_steps >= 2 * k_groups) {
    k_groups *= 2;
  }
  const bool paced = simd_m * simd_n * k_groups > 1 && tiles() >= full_grid;
  const bool barrier = paced && !s.trans_b && simd_n > 1 && M <= kMppGemmBarrierPaceMaxM;
  const int pace_every = paced ? kMppGemmPaceEvery : 1;
  const int64_t k_step = kc * k_groups, k_iters = ceil_div(k_chunk, k_step);
  const bool leads = paced && !barrier && k_iters > pace_every;
  const int pace = static_cast<int>(barrier ? MppGemmPace::Barrier : leads ? MppGemmPace::Lead : MppGemmPace::Free);
  // Stage the shared operand in registers when operands are 16-byte aligned.
  const bool staged = (s.a_aligned || M < tm) && (s.b_aligned || N < tn);
  const bool shares_a = simd_n > simd_m || simd_m * simd_n == 1;
  const int stage = static_cast<int>(!staged ? MppGemmStage::None : shares_a ? MppGemmStage::A : MppGemmStage::B);
  const bool aligned = M % (tm * simd_m) == 0 && N % (tn * simd_n) == 0;
  const bool k_aligned = aligned && k_chunk % k_step == 0 && K == splits * k_chunk;
  const bool partials = s.partials || splits > 1, runs = apple10 && !fp32 && !partials && s.runs_bias_ok;

  const int64_t group_floats = simd_m * simd_n * tm * tn;
  const int64_t slots = std::min(k_groups - 1, std::max<int64_t>(1, kMppGemmReduceSlotFloats / group_floats));
  const int64_t floats = (leads ? kMppGemmMaxSimdgroups : 0) + std::max(slots * group_floats, kMppGemmMinScratchFloats);
  const int64_t planes = splits * s.batch, max_tiles = std::max(tiles_m(), tiles_n());
  const bool grid_2d = planes == 1 || (max_tiles <= kMppGemmUberTile && planes <= kMppGemmMaxGridPlanes);
  const auto i32 = [](int64_t v) { return c10::safe_conv<int32_t>(v); };
  return {.tm = tm,
          .tn = tn,
          .kc = kc,
          .constants = {i32(simd_m), i32(simd_n), i32(k_groups), stage, pace, pace_every, aligned, k_aligned, runs},
          .params = {.tiles_m = i32(tiles_m()),
                     .tiles_n = i32(tiles_n()),
                     .sub_m = i32(std::min<int64_t>(kMppGemmUberTile, tiles_m())),
                     .sub_n = i32(std::min<int64_t>(kMppGemmUberTile, tiles_n())),
                     .k_iters = i32(k_iters),
                     .k_chunk = i32(k_chunk),
                     .splits = i32(splits),
                     .raster_m = raster_m,
                     .partials = partials,
                     .grid_2d = grid_2d},
          .grid = {grid_2d ? tiles_n() : tiles_m() * tiles_n() * planes, grid_2d ? tiles_m() : 1, grid_2d ? planes : 1},
          .threads = c10::metal::simdgroup_size * simd_m * simd_n * k_groups,
          .tgmem_bytes = static_cast<int64_t>(sizeof(float)) * floats};
}

} // namespace at::native::mps
