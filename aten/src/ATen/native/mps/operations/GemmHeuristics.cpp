#include <ATen/ceil_div.h>
#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/MPSTuningJson.h>
#include <ATen/native/mps/kernels/LinearAlgebra.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>
#include <c10/util/SmallVector.h>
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

using nlohmann::json;
constexpr size_t kTuningMaxBytes = 1 << 20;
constexpr std::array kTuningDtypes = {"float32", "float16", "bfloat16"};

size_t tuning_index(c10::ScalarType dtype) {
  return dtype == at::kFloat ? 0 : dtype == at::kHalf ? 1 : 2;
}

struct Tunings {
  std::array<GemvTuning, kTuningDtypes.size()> gemv;
  std::array<MppGemmTuning, kTuningDtypes.size()> gemm;
};
using Generations = std::map<int, Tunings, std::greater<>>;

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

// Fixed tile geometry and launch limits. Dispatch thresholds live in
// mps_tuning.json.
constexpr int32_t kMppGemmUltraCores = 60; // the smallest Ultra GPU
// smallest matmul MPP runs as one piece: 16 x 16 x 16 (M x N x K).
// TM, TN and KC are sized in these units.
constexpr int32_t kMppGemmUnit = 16;
constexpr int32_t kMppGemmBlock = 2 * kMppGemmUnit; // max block side
constexpr int32_t kMppGemmUberTile = 2; // tiles along its side
constexpr int32_t kMppGemmMaxSplits = 8; // threadgroups along K
// K groups a tile doubles up to to hide memory latency.
constexpr int32_t kMppGemmLatencyGroups = 4;
constexpr int32_t kMppGemmMaxGroupsPerTile = 8; // doubling stops here
constexpr int32_t kMppGemmPaceEvery = 4; // steps between paces
constexpr int32_t kMppGemmMinStep = 32; // shortest K step built
constexpr int32_t kMppGemmMinChunk = 4 * kMppGemmMinStep;
// Share inputs across four blocks in a row or a 2x2 tile.
constexpr int32_t kMppGemmReuseGroups = 4;
// Most units of K a K group of a thin product steps by.
constexpr int32_t kMppGemmThinStepUnits = 4;
// Simdgroups along the long side of a shorter thin product.
constexpr int32_t kMppGemmThinSimdgroups = 2;
constexpr int64_t kMppGemmMaxGridPlanes = 65535; // max planes along z

constexpr auto kMppGemmFields = std::to_array<TuningField<MppGemmTuning>>({
    {"tile_simdgroups", &MppGemmTuning::tile_simdgroups, 1, 4},
    {"long_tile_simdgroups", &MppGemmTuning::long_tile_simdgroups, 1, 4},
    {"long_k", &MppGemmTuning::long_k, kMppGemmMinStep, 1 << 30},
    {"long_step_min_units", &MppGemmTuning::long_step_min_units, 1, 1 << 20},
    {"long_step", &MppGemmTuning::long_step, kMppGemmMinStep, kMppGemmMaxStep},
    {"cache_bytes_per_core", &MppGemmTuning::cache_bytes_per_core, 0, 1 << 30},
    {"full_grid_per_core", &MppGemmTuning::full_grid_per_core, 0, 1 << 20},
    {"latency_simdgroups_per_core", &MppGemmTuning::latency_simdgroups_per_core, 0, 1 << 20},
    {"barrier_max_m", &MppGemmTuning::barrier_max_m, 0, 1 << 30},
    {"thin_a_copy_rows", &MppGemmTuning::thin_a_copy_rows, 0, 1 << 30},
    {"thin_rows_per_core", &MppGemmTuning::thin_rows_per_core, 0, 1 << 20},
    {"thin_long_side", &MppGemmTuning::thin_long_side, 1, 1 << 30},
    {"thin_cap_min_per_core", &MppGemmTuning::thin_cap_min_per_core, 0, 1 << 20},
    {"thin_cap_max_per_core", &MppGemmTuning::thin_cap_max_per_core, 0, 1 << 20},
    {"ultra_min_tiles", &MppGemmTuning::ultra_min_tiles, 1, 1 << 30},
    {"ultra_max_splits", &MppGemmTuning::ultra_max_splits, 1, kMppGemmMaxSplits},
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

bool pow2(int value) {
  return std::has_single_bit(static_cast<unsigned>(value));
}

GemvTuning parse_gemv(const json& entry, bool fp32, const std::string& where) {
  GemvTuning t{};
  parse_fields(entry, kGemvFields, where, t);
  // Gemv.h builds fp32 gemv_t from nsimd 4, gemv_nt at nsimd 4 up to vec 4 and
  // t2d at kq 8; half and bfloat from 16, at 4 and 8 up to 8, at kq 4 and 8.
  const int t_min = fp32 ? 4 : 16, nt_alt = fp32 ? 4 : 8, nt_vec_max = fp32 ? 4 : 8, kq_alt = fp32 ? 8 : 4;
  const auto nt = [nt_alt](int nsimd) { return nsimd == 4 || nsimd == nt_alt; };
  const bool built_t = pow2(t.nsimd_min) && pow2(t.nsimd_max) && t.nsimd_min >= t_min && t.nsimd_min <= t.nsimd_max;
  const bool built_nt = nt(t.nt_nsimd_lo) && nt(t.nt_nsimd_hi) && pow2(t.nt_vec) && t.nt_vec <= nt_vec_max;
  const auto kq = [kq_alt](int v) { return v == 8 || v == kq_alt; };
  const bool built_t2d = kq(t.t2d_kq) && kq(t.t2d_wide_kq);
  TORCH_CHECK(built_t && built_nt && built_t2d, where, " selects a GEMV kernel that is not built");
  return t;
}

MppGemmTuning parse_gemm(const json& entry, bool fp32, const std::string& where) {
  MppGemmTuning t{};
  c10::SmallVector<TuningField<MppGemmTuning>> fields(kMppGemmFields.begin(), kMppGemmFields.end());
  if (fp32) {
    fields.push_back({"ultra_min_k", &MppGemmTuning::ultra_min_k, 1, 1 << 30});
    fields.push_back({"serial_tiles_per_core", &MppGemmTuning::serial_tiles_per_core, 0, 1 << 20});
    fields.push_back({"serial_max_k_trans_a", &MppGemmTuning::serial_max_k_trans_a, kMppGemmMinStep, 1 << 30});
    fields.push_back({"serial_k", &MppGemmTuning::serial_k, kMppGemmMinStep, 1 << 30});
    fields.push_back({"serial_k_trans_b", &MppGemmTuning::serial_k_trans_b, kMppGemmMinStep, 1 << 30});
  }
  parse_fields(entry, fields, where, t);
  TORCH_CHECK(t.thin_cap_min_per_core <= t.thin_cap_max_per_core, where, " has an inverted thin cap range");
  if (fp32) {
    TORCH_CHECK(t.long_step == kMppGemmMinStep, where, ".long_step must be ", kMppGemmMinStep);
    // Each serial pass must fit in one launch for either layout of A.
    TORCH_CHECK(std::max(t.serial_k, t.serial_k_trans_b) <= std::min(t.long_k, t.serial_max_k_trans_a),
                where,
                " serial_k and serial_k_trans_b must not exceed long_k or serial_max_k_trans_a");
  }
  // The planner doubles simdgroups and splits. Matmul.metal instantiates only power-of-two K steps.
  TORCH_CHECK(
      pow2(t.tile_simdgroups) && pow2(t.long_tile_simdgroups) && pow2(t.long_step) && pow2(t.ultra_max_splits),
      where,
      " needs powers of two for tile_simdgroups, long_tile_simdgroups, long_step and ultra_max_splits");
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
      const auto dtype = kTuningDtypes[i];
      TORCH_CHECK(gemv->contains(dtype), key, ".gemv.", dtype, " is missing");
      TORCH_CHECK(gemm->contains(dtype), key, ".gemm.", dtype, " is missing");
      tunings.gemv[i] = parse_gemv(gemv->at(dtype), i == 0, key + ".gemv." + dtype);
      tunings.gemm[i] = parse_gemm(gemm->at(dtype), i == 0, key + ".gemm." + dtype);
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
  int generation;
  Tunings values;
  std::array<std::string, kTuningDtypes.size()> t_overrides, nt_overrides, gemm_overrides;
  std::string path;
};

const Generations& builtin_tuning() {
  static const auto generations = parse_tuning(json::parse(kMPSTuningJson));
  return generations;
}

LoadedTuning load_tuning() {
  Generations user_generations;
  json user;
  const auto env = c10::utils::get_env("PYTORCH_MPS_TUNING_FILE");
  auto path = env.value_or("");
  if (env) {
    try {
      user = json::parse(read_tuning_file(path));
      TORCH_CHECK(user.is_object(), "expected an object of apple<N> generations");
      auto root = json::parse(kMPSTuningJson);
      overlay(root, user, "");
      user_generations = parse_tuning(root);
    } catch (const std::exception& e) {
      TORCH_CHECK(false, "Invalid MPS tuning file ", path, ": ", reason(e));
    }
  }
  const auto& generations = env ? user_generations : builtin_tuning();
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
  LoadedTuning loaded{.generation = chosen->first, .values = chosen->second, .path = std::move(path)};
  const auto generation = "apple" + std::to_string(chosen->first);
  for (size_t i = 0; i < kTuningDtypes.size(); ++i) {
    for (const auto& f : kGemvFields) {
      if (user.contains(json::json_pointer('/' + generation + "/gemv/" + kTuningDtypes[i] + '/' + f.key))) {
        auto& overrides = (f.nt ? loaded.nt_overrides : loaded.t_overrides)[i];
        const auto entry = generation + ".gemv." + kTuningDtypes[i] + '.' + f.key;
        overrides += (overrides.empty() ? "" : ", ") + entry + '=' + std::to_string(loaded.values.gemv[i].*f.member);
      }
    }
    const json::json_pointer gemm('/' + generation + "/gemm/" + kTuningDtypes[i]);
    loaded.gemm_overrides[i] = user.contains(gemm) ? generation + ".gemm." + kTuningDtypes[i] + user[gemm].dump() : "";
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
  const auto i = tuning_index(dt);
  const auto& overrides = (nt ? loaded.nt_overrides : loaded.t_overrides)[i];
  if (!overrides.empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", overrides, " from ", loaded.path);
  }
  return loaded.values.gemv[i];
}

void validate_builtin_tuning() {
  try {
    builtin_tuning();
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

MppGemmPolicy MppGemmPolicy::current(c10::ScalarType dtype) {
  static const auto cores = at::mps::MPSDevice::getInstance()->getCoreCount();
  const auto& loaded = loaded_tuning();
  const auto i = tuning_index(dtype);
  if (!loaded.gemm_overrides[i].empty()) {
    TORCH_WARN_ONCE("Using MPS tuning override ", loaded.gemm_overrides[i], " from ", loaded.path);
  }
  return {cores, loaded.generation, loaded.values.gemm[i]};
}

MppGemmPolicy MppGemmPolicy::for_device(c10::ScalarType dtype, uint32_t cores, int generation) {
  const auto& generations = builtin_tuning();
  auto chosen = generations.lower_bound(generation);
  if (chosen == generations.end()) {
    --chosen;
  }
  return {cores, generation, chosen->second.gemm[tuning_index(dtype)]};
}

namespace {

// One threadgroup computes a tile of C. Each simdgroup owns a tm x tn block.
struct GemmTile {
  const MppGemmShape& shape;
  int64_t tm = kMppGemmBlock, tn = kMppGemmBlock;
  int64_t simd_m = 1, simd_n = 1;
  int64_t splits = 1; // threadgroups sharing K, reduced in a second pass
  int64_t k_groups = 1; // sets of simdgroups sharing K within a threadgroup
  bool raster_m = shape.M <= shape.N || !shape.trans_a;

  int64_t rows() const { return tm * simd_m; }
  int64_t cols() const { return tn * simd_n; }
  int64_t blocks() const { return simd_m * simd_n; }
  int64_t tiles_m() const { return ceil_div(shape.M, rows()); }
  int64_t tiles_n() const { return ceil_div(shape.N, cols()); }
  int64_t threadgroups() const { return tiles_m() * tiles_n() * splits * shape.batch; }

  // When the tile uses fewer simdgroups along N, split a single fp32 block along M.
  void fit_columns(int64_t target) {
    simd_n = std::min(simd_n, ceil_div(shape.N, tn));
    if (shape.dtype == at::kFloat && simd_n < target && simd_m == 1) {
      tm = kMppGemmUnit;
      simd_m = kMppGemmBlock / kMppGemmUnit;
    }
  }
};

bool is_thin(const MppGemmShape& shape) {
  return shape.M <= kMppGemmUnit || shape.N <= kMppGemmUnit;
}

GemmTile select_thin_gemm(const MppGemmShape& shape, const MppGemmTuning& tuning, int64_t cores, bool apple10) {
  constexpr int64_t unit = kMppGemmUnit;
  GemmTile tile{.shape = shape, .tm = unit, .tn = unit, .raster_m = shape.M <= shape.N};

  // Only the long side and K offer parallelism. Favor the long side when its loads are contiguous.
  const bool wide = shape.M < shape.N;
  const auto length = std::max(shape.M, shape.N);
  const bool contiguous = wide ? !shape.trans_b : shape.trans_a;
  const auto steps = ceil_div(shape.K, unit * kMppGemmThinStepUnits);
  auto& groups = wide ? tile.simd_n : tile.simd_m;
  auto& block = wide ? tile.tn : tile.tm;
  if (!contiguous || length < tuning.thin_rows_per_core * cores) {
    // One block per group leaves more K parallelism on long, narrow products.
    const bool deep = !apple10 && shape.K >= tuning.long_k;
    groups = deep ? 1 : kMppGemmThinSimdgroups;
    tile.k_groups = std::min<int64_t>(steps, kMppGemmMaxGroupsPerTile);
    if (deep && !shape.partials && !shape.combine_batches && tile.threadgroups() < cores * kMppGemmLatencyGroups) {
      tile.splits = kMppGemmLatencyGroups;
    }
    return tile;
  }

  // Only a 16-wide block can pair with an 8-row block. Share A across columns.
  if (!apple10 && shape.M <= unit / 2) {
    groups = kMppGemmReuseGroups;
    return tile;
  }
  groups = std::min<int64_t>(ceil_div(length, unit), tuning.tile_simdgroups);
  if (length > unit * groups) {
    block = kMppGemmBlock;
  }
  // For long products, let a second set of simdgroups work on K in parallel.
  if (steps > 1 && (shape.K >= tuning.thin_long_side || length > tuning.thin_long_side)) {
    tile.k_groups = 2;
  }
  return tile;
}

GemmTile select_ultra_gemm(const MppGemmShape& shape, const MppGemmTuning& tuning, int64_t cores, int target) {
  // Once K splitting is exhausted, reuse both panels within the tile.
  if (shape.K > int64_t(tuning.long_k) * tuning.ultra_max_splits) {
    target = kMppGemmReuseGroups;
  }
  GemmTile tile{.shape = shape, .simd_n = std::max(1, target / 2)};
  const auto full_grid = tuning.full_grid_per_core * cores;
  // Wide grids and deep batches can reuse panels without leaving cores idle.
  const bool large_batch = shape.batch >= full_grid && shape.K >= tuning.ultra_min_k;
  if (tile.threadgroups() < full_grid) {
    tile.simd_n = target = 1;
    // Halve the block height to expose more parallelism without another K reduction.
    if (shape.dtype != at::kFloat && tile.threadgroups() >= cores && shape.K >= kMppGemmMinChunk &&
        shape.K <= tuning.long_k) {
      tile.tm = kMppGemmUnit;
    }
  } else if (target > 1 && (large_batch || std::max(tile.tiles_m(), tile.tiles_n()) >= tuning.ultra_min_tiles)) {
    auto& groups = shape.M % (2 * tile.rows()) == 0 ? tile.simd_m : tile.simd_n;
    groups *= 2;
  }

  // Bound the work per threadgroup. On a small grid, split further if each half still has enough K.
  while (!shape.partials && !shape.combine_batches && tile.splits < tuning.ultra_max_splits) {
    const bool long_split = ceil_div(shape.K, tile.splits) > tuning.long_k;
    const bool split_for_occupancy =
        shape.dtype == at::kFloat && tile.threadgroups() * kMppGemmLatencyGroups < cores &&
        ceil_div(shape.K, 2 * tile.splits) >= tuning.ultra_min_k;
    if (!long_split && !split_for_occupancy) {
      break;
    }
    tile.splits *= 2;
  }
  tile.fit_columns(target);
  return tile;
}

GemmTile select_gemm_tile(const MppGemmShape& shape, const MppGemmTuning& tuning, int64_t cores, bool apple10) {
  if (is_thin(shape)) {
    return select_thin_gemm(shape, tuning, cores, apple10);
  }
  const int target = shape.K > tuning.long_k ? tuning.long_tile_simdgroups : tuning.tile_simdgroups;
  if (cores >= kMppGemmUltraCores) {
    return select_ultra_gemm(shape, tuning, cores, target);
  }
  GemmTile tile{.shape = shape, .simd_n = target};
  tile.fit_columns(target);
  return tile;
}

// Aim for at least one threadgroup per core. Alternate N and M, shrinking blocks before removing simdgroups.
void shrink_tile_to_fill_grid(GemmTile& tile, int64_t cores) {
  constexpr int64_t unit = kMppGemmUnit;
  bool along_m = false;
  while (tile.threadgroups() < cores && tile.rows() * tile.cols() > unit * unit) {
    auto& block = along_m ? tile.tm : tile.tn;
    auto& groups = along_m ? tile.simd_m : tile.simd_n;
    if (block > unit) {
      block -= unit;
    } else if (groups > 1) {
      --groups;
    }
    along_m = !along_m;
  }
}

void fit_edge_blocks(GemmTile& tile, const MppGemmTuning& tuning, int64_t cores) {
  const auto& shape = tile.shape;
  const auto full_grid = tuning.full_grid_per_core * cores;
  const auto M = shape.M, N = shape.N;
  constexpr int64_t unit = kMppGemmUnit;
  constexpr int64_t half = unit / 2;
  // The kernel supports power-of-two sides, with at most one side smaller than a full unit.
  const auto side = [=](int64_t x) { return std::max<int64_t>(half, std::bit_ceil(static_cast<uint64_t>(x))); };
  if (tile.simd_m == 1 && M < tile.tm && (M > half || tile.tn == unit)) {
    tile.tm = side(M);
    if (M >= unit && M < tile.tm && M % half != 0 && tile.threadgroups() < full_grid) {
      tile.tm = unit;
    }
  }
  if (tile.simd_n == 1 && N < tile.tn && (tile.tm >= unit || N > half)) {
    tile.tn = side(N);
  }

  // Smaller fp32 blocks expose more parallelism when B fits in cache or there are idle cores.
  const auto groups = tile.threadgroups();
  const int64_t b_bytes = N * shape.K * c10::elementSize(shape.dtype);
  if (shape.dtype == at::kFloat && groups * tile.blocks() < tuning.latency_simdgroups_per_core * cores &&
      (groups < cores || b_bytes <= tuning.cache_bytes_per_core * cores)) {
    tile.tm = std::min(tile.tm, unit);
  }
}

int64_t select_k_groups(const GemmTile& tile, const MppGemmTuning& tuning, int64_t cores, int64_t kc) {
  const auto steps = ceil_div(tile.shape.K, kc);
  const auto simdgroups = tile.threadgroups() * tile.blocks();
  auto groups = tile.k_groups;
  if (is_thin(tile.shape)) {
    if (simdgroups < cores) {
      groups = std::min(steps, kMppGemmMaxSimdgroups / tile.blocks());
    } else if (simdgroups >= tuning.thin_cap_min_per_core * cores &&
               simdgroups <= tuning.thin_cap_max_per_core * cores) {
      groups = std::min<int64_t>(groups, kMppGemmLatencyGroups);
    }
  } else if (cores >= kMppGemmUltraCores && tile.blocks() == 1 && simdgroups < cores) {
    groups = std::min<int64_t>(steps, kMppGemmMaxGroupsPerTile);
  }

  // Use spare simdgroups to hide latency only when K is not already split across threadgroups.
  const bool streamed = tile.tiles_m() == 1 || tile.tiles_n() == 1;
  const auto target = tuning.latency_simdgroups_per_core * cores;
  if (tile.splits > 1 || simdgroups > (streamed ? tuning.full_grid_per_core * cores : target)) {
    return groups;
  }
  while (simdgroups * groups < target && tile.blocks() * groups < kMppGemmMaxGroupsPerTile &&
         2 * groups <= kMppGemmLatencyGroups && 2 * groups <= steps) {
    groups *= 2;
  }
  return groups;
}

MppGemmPlan gemm_launch_plan(const GemmTile& tile, int64_t kc, int64_t k_chunk, const MppGemmTuning& tuning, int64_t cores, bool apple10) {
  const auto& shape = tile.shape;
  const auto tiles_m = tile.tiles_m(), tiles_n = tile.tiles_n();
  const auto simdgroups = tile.blocks() * tile.k_groups;
  const auto k_step = kc * tile.k_groups;
  const auto k_iters = ceil_div(k_chunk, k_step);

  const bool paced = simdgroups > 1 && tile.threadgroups() >= tuning.full_grid_per_core * cores;
  const int pace_every = paced ? kMppGemmPaceEvery : 1;
  auto pace = MppGemmPace::Free;
  if (paced && !shape.trans_b && tile.simd_n > 1 && shape.M <= tuning.barrier_max_m) {
    pace = MppGemmPace::Barrier;
  } else if (paced && k_iters > pace_every) {
    pace = MppGemmPace::Lead;
  }

  // Only full blocks use staged loads. Edge-only operands need no alignment check.
  auto stage = MppGemmStage::None;
  if ((shape.a_aligned || shape.M < tile.tm) && (shape.b_aligned || shape.N < tile.tn)) {
    stage = tile.simd_n > tile.simd_m || tile.blocks() == 1 ? MppGemmStage::A : MppGemmStage::B;
  }
  const bool aligned = shape.M % tile.rows() == 0 && shape.N % tile.cols() == 0;
  const bool k_aligned = aligned && k_chunk % k_step == 0 && shape.K == tile.splits * k_chunk;
  const bool partials = shape.partials || tile.splits > 1;
  const bool store_runs = apple10 && shape.dtype != at::kFloat && !partials && shape.runs_bias_ok;

  // Match the scratch layout of the pacer and reduce_groups in MppGemm.h.
  const auto group_floats = tile.rows() * tile.cols();
  const auto slots = std::min(tile.k_groups - 1, std::max<int64_t>(1, kMppGemmReduceSlotFloats / group_floats));
  const auto pacer_floats = pace == MppGemmPace::Lead ? kMppGemmMaxSimdgroups : 0;
  const auto floats = pacer_floats + std::max(slots * group_floats, kMppGemmMinScratchFloats);

  const auto planes = tile.splits * shape.batch;
  const bool small_grid = std::max(tiles_m, tiles_n) <= kMppGemmUberTile && planes <= kMppGemmMaxGridPlanes;
  const bool grid_2d = planes == 1 || small_grid;
  const auto i32 = [](int64_t v) { return c10::safe_conv<int32_t>(v); };
  return {.tm = tile.tm,
          .tn = tile.tn,
          .kc = kc,
          .constants = {i32(tile.simd_m),
                        i32(tile.simd_n),
                        i32(tile.k_groups),
                        static_cast<int>(stage),
                        static_cast<int>(pace),
                        pace_every,
                        aligned,
                        k_aligned,
                        store_runs,
                        shape.combine_batches},
          .params = {.tiles_m = i32(tiles_m),
                     .tiles_n = i32(tiles_n),
                     .sub_m = i32(std::min<int64_t>(kMppGemmUberTile, tiles_m)),
                     .sub_n = i32(std::min<int64_t>(kMppGemmUberTile, tiles_n)),
                     .k_iters = i32(k_iters),
                     .k_chunk = i32(k_chunk),
                     .splits = i32(tile.splits),
                     .raster_m = tile.raster_m,
                     .partials = partials,
                     .grid_2d = grid_2d},
          .grid = {grid_2d ? tiles_n : tile.threadgroups(), grid_2d ? tiles_m : 1, grid_2d ? planes : 1},
          .threads = c10::metal::simdgroup_size * simdgroups,
          .tgmem_bytes = static_cast<int64_t>(sizeof(float)) * floats};
}

} // namespace

int64_t MppGemmShape::serial_k(const MppGemmPolicy& policy) const {
  const auto& tuning = policy.tuning;
  const auto max_k = trans_a ? tuning.serial_max_k_trans_a : tuning.long_k;
  if (dtype != at::kFloat || partials || K <= max_k || M <= kMppGemmBlock || N <= kMppGemmBlock) {
    return K;
  }
  if (M * N < tuning.serial_tiles_per_core * policy.cores * kMppGemmBlock * kMppGemmBlock) {
    return K;
  }
  return trans_b ? tuning.serial_k_trans_b : tuning.serial_k;
}

MppGemmPlan mpp_gemm_plan(const MppGemmShape& shape, const MppGemmPolicy& policy) {
  const auto& tuning = policy.tuning;
  const auto cores = policy.cores > 0 ? policy.cores : kGemvDefaultCores;
  const bool apple10 = policy.generation >= 10;

  auto tile = select_gemm_tile(shape, tuning, cores, apple10);
  shrink_tile_to_fill_grid(tile, cores);

  // Round each split to whole matmul2d steps, then drop any empty final splits.
  constexpr int64_t unit = kMppGemmUnit;
  const auto k_per_split = ceil_div(shape.K, tile.splits);
  const bool long_split = ceil_div(k_per_split, unit) >= tuning.long_step_min_units;
  const int64_t kc = long_split ? tuning.long_step : kMppGemmMinStep;
  const auto k_chunk = round_up(k_per_split, kc);
  tile.splits = ceil_div(shape.K, k_chunk);

  // Apple10 pads 8-wide fp16/bf16 blocks to 16. A full block uses the same
  // registers and skips masking lanes in the K reduction.
  if (!apple10 || shape.dtype == at::kFloat || !is_thin(shape)) {
    fit_edge_blocks(tile, tuning, cores);
  }
  tile.k_groups = select_k_groups(tile, tuning, cores, kc);
  return gemm_launch_plan(tile, kc, k_chunk, tuning, cores, apple10);
}

} // namespace at::native::mps
