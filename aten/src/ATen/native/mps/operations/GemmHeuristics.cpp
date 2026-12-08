#include <ATen/mps/MPSDevice.h>
#include <ATen/native/mps/MPSTuningJson.h>
#include <ATen/native/mps/operations/GemmHeuristics.h>
#include <c10/util/env.h>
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
using GemvTunings = std::array<GemvTuning, 3>;
using Generations = std::map<int, GemvTunings, std::greater<>>;

constexpr size_t kTuningMaxBytes = 1 << 20;
constexpr std::array<const char*, 3> kGemvDtypes = {"float32", "float16", "bfloat16"};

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
    {"scalar_cols_k", &GemvTuning::scalar_cols_k, 0, 1 << 30},
    {"nt_nsimd_lo", &GemvTuning::nt_nsimd_lo, 4, 16, true},
    {"nt_nsimd_hi", &GemvTuning::nt_nsimd_hi, 4, 16, true},
    {"nt_vec", &GemvTuning::nt_vec, 1, 8, true},
    {"nt_wide_outlen", &GemvTuning::nt_wide_outlen, 0, 1 << 30, true},
});

GemvTuning parse_gemv(const json& entry, bool fp32, const std::string& where) {
  TORCH_CHECK(entry.size() == kGemvFields.size(), where, " must hold exactly ", kGemvFields.size(), " keys");
  GemvTuning t{};
  for (const auto& f : kGemvFields) {
    const auto value = entry.find(f.key);
    const bool valid = value != entry.end() && value->is_number_integer() && value->get<uint64_t>() >= f.min &&
        value->get<uint64_t>() <= f.max;
    TORCH_CHECK(valid, where, ".", f.key, " must be an integer in [", f.min, ", ", f.max, "]");
    t.*f.member = value->get<int>();
  }
  // Gemv.h builds fp32 gemv_t from nsimd 4, gemv_nt at nsimd 4 and 16 up to
  // vec 4 and t2d at kq 4; half and bfloat from 16, at 4 and 8 up to 8, at kq 8.
  const int t_min = fp32 ? 4 : 16, nt_alt = fp32 ? 16 : 8, nt_vec_max = fp32 ? 4 : 8, kq = fp32 ? 4 : 8;
  const auto pow2 = [](int v) { return std::has_single_bit(static_cast<unsigned>(v)); };
  const auto nt = [nt_alt](int nsimd) { return nsimd == 4 || nsimd == nt_alt; };
  const bool built_t = pow2(t.nsimd_min) && pow2(t.nsimd_max) && t.nsimd_min >= t_min && t.nsimd_min <= t.nsimd_max;
  const bool built_nt = nt(t.nt_nsimd_lo) && nt(t.nt_nsimd_hi) && pow2(t.nt_vec) && t.nt_vec <= nt_vec_max;
  TORCH_CHECK(built_t && built_nt && t.t2d_kq == kq, where, " selects a GEMV kernel that is not built");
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
    const bool shaped = block.size() == 1 && gemv != block.end() && gemv->size() == kGemvDtypes.size();
    TORCH_CHECK(shaped, key, " must hold exactly gemv with one entry per dtype");
    GemvTunings tunings;
    for (size_t i = 0; i < kGemvDtypes.size(); ++i) {
      const auto entry = gemv->find(kGemvDtypes[i]);
      TORCH_CHECK(entry != gemv->end(), key, ".gemv.", kGemvDtypes[i], " is missing");
      tunings[i] = parse_gemv(*entry, i == 0, key + ".gemv." + kGemvDtypes[i]);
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
  std::array<std::string, kGemvDtypes.size()> t_overrides, nt_overrides;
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
  LoadedTuning loaded{.gemv = chosen->second, .path = std::move(path)};
  const auto generation = "apple" + std::to_string(chosen->first);
  for (size_t i = 0; i < kGemvDtypes.size(); ++i) {
    for (const auto& f : kGemvFields) {
      if (user.contains(json::json_pointer('/' + generation + "/gemv/" + kGemvDtypes[i] + '/' + f.key))) {
        auto& overrides = (f.nt ? loaded.nt_overrides : loaded.t_overrides)[i];
        const auto entry = generation + ".gemv." + kGemvDtypes[i] + '.' + f.key;
        overrides += (overrides.empty() ? "" : ", ") + entry + '=' + std::to_string(loaded.gemv[i].*f.member);
      }
    }
  }
  return loaded;
}

} // namespace

// mps_tuning.json defaults were sweep-fitted on M5 Pro (apple10) and biased
// toward oversubscription, since on unmeasured hardware extra simdgroups only
// add reduction overhead while missing ones leave memory latency exposed.
// apple7 overrides narrow fp16/bf16 gemv_nt to 4-byte loads (nt_vec=2) to keep
// occupancy up on its static register file and disables long-K fp32 scalar
// columns with a wider t2d cutoff; apple7 and apple9 use nt_nsimd_lo=4 for
// fp32 to avoid starving narrow outputs. fp32 moves twice the bytes per
// element, so it saturates the bus with far fewer waves and rewards backing
// off the K-split on wide outputs.
const GemvTuning& gemv_tuning(c10::ScalarType dt, bool nt) {
  static const LoadedTuning loaded = load_tuning();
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

  // Small matrices sit in cache, so let t2d stream them.
  if (outlen <= t.small_outlen) {
    return t2d(16, t.t2d_kq);
  }
  // Very long fp32 reductions prefer scalar columns.
  if (t.scalar_cols_k && K >= t.scalar_cols_k) {
    return {32, 1};
  }

  // Aim for about waves simdgroups per core. The output gives blocks of them,
  // the rest comes from splitting K.
  const int64_t block_n = int64_t{32} * t.vec;
  const int64_t target = int64_t(cores_ > 0 ? cores_ : 10) * t.waves;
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

// gemv_nt reduces one whole row per simdgroup, so occupancy is outlen
// simdgroups no matter what nsimd is; nsimd only sets threadgroup granularity
// and vec the K-loop load width.
GemvConfig GemvPolicy::pick_nt(c10::ScalarType dt, int64_t outlen, int64_t /*K*/, int64_t align) const {
  const GemvTuning t = gemv_tuning(dt, true);
  return clamp_vec({outlen >= t.nt_wide_outlen ? t.nt_nsimd_hi : t.nt_nsimd_lo, t.nt_vec}, align);
}

} // namespace at::native::mps
