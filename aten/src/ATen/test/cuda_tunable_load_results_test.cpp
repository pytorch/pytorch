#include <gtest/gtest.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/util/Exception.h>
#include <c10/util/tempfile.h>

#include <memory>
#include <string>

using at::cuda::tunable::getTuningContext;
using at::cuda::tunable::OK;
using at::cuda::tunable::ResultEntry;
using at::cuda::tunable::TuningResults;

namespace {

constexpr const char* kOp = "GemmTunableOp_float_NT";
constexpr const char* kParams1 = "nt_32_64_128_ld_32_128_32";
constexpr const char* kParams2 = "nt_64_64_128_ld_64_128_64";
constexpr const char* kOtherOp = "GemmTunableOp_half_NN";
constexpr const char* kOtherParams = "nn_16_16_16_ld_16_16_16";

// Compare ResultEntry fields instead of passing ResultEntry to EXPECT_EQ:
// friend operator<< in Tunable.h lacks TORCH_CUDA_CPP_API export.
std::string Key(const ResultEntry& entry) {
  return entry.GetKey();
}

template <typename F>
void ExpectValidationFailure(F&& fn) {
  try {
    fn();
    ADD_FAILURE() << "expected LoadTuningResults to throw c10::Error";
  } catch (const c10::Error& e) {
    EXPECT_NE(
        std::string(e.what()).find(
            "LoadTuningResults: tuning results failed validation"),
        std::string::npos)
        << e.what();
  }
}

std::string FindNonMandatoryValidatorKey(const TuningResults& tr) {
  for (const auto& [key, value] : tr.validators) {
    if (key != "PT_VERSION") {
      return key;
    }
  }
  return "";
}

} // namespace

// Constructing TuningContext builds TuningResultsValidator, which queries the
// current device. Skip when no GPU is available to avoid crashing.
class TunableLoadResultsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!at::cuda::is_available()) {
      GTEST_SKIP() << "needs a device to construct the TuningContext";
    }
    tmp_file_ =
        std::make_unique<c10::TempFile>(c10::make_tempfile("tunableop-load-"));
    ctx_ = getTuningContext();
    prev_filename_ = ctx_->GetFilename();
    // Point at an empty temp file before ClearAll() so the first
    // GetTuningResultsManager() init does not read or touch CWD files.
    ctx_->SetFilename(tmp_file_->name, /*insert_device_ordinal=*/false);
    ctx_->GetTuningResultsManager().ClearAll();
  }

  void TearDown() override {
    if (ctx_ == nullptr) {
      return;
    }
    ctx_->GetTuningResultsManager().ClearAll();
    ctx_->SetFilename(prev_filename_, /*insert_device_ordinal=*/false);
    tmp_file_.reset();
  }

 private:
  at::cuda::tunable::TuningContext* ctx_ = nullptr;
  std::unique_ptr<c10::TempFile> tmp_file_;
  std::string prev_filename_;
};

TEST_F(TunableLoadResultsTest, ValidEmptyResultsLoad) {
  auto* ctx = getTuningContext();
  TuningResults tr = ctx->GetTuningResults();
  EXPECT_TRUE(tr.results.empty());
  EXPECT_EQ(ctx->LoadTuningResults(tr), OK);
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}

TEST_F(TunableLoadResultsTest, ValidNonEmptyResultsLoadAndDisjointMerge) {
  auto* ctx = getTuningContext();
  auto& mgr = ctx->GetTuningResultsManager();

  TuningResults initial = ctx->GetTuningResults();
  initial.results[kOp].emplace(kParams1, ResultEntry("kernel_existing", 0.5));
  ASSERT_EQ(ctx->LoadTuningResults(initial), OK);
  EXPECT_EQ(mgr.GetSize(), 1u);

  TuningResults incoming;
  incoming.validators = initial.validators;
  incoming.results[kOp].emplace(kParams1, ResultEntry("kernel_ignored", 2.0));
  incoming.results[kOp].emplace(kParams2, ResultEntry("kernel_new", 1.25));
  incoming.results[kOtherOp].emplace(
      kOtherParams, ResultEntry("kernel_b", 0.75));
  EXPECT_EQ(ctx->LoadTuningResults(incoming), OK);

  EXPECT_EQ(mgr.GetSize(), 3u);
  const ResultEntry existing = mgr.Lookup(kOp, kParams1);
  EXPECT_EQ(Key(existing), "kernel_existing");
  EXPECT_DOUBLE_EQ(existing.GetTime(), 0.5);

  const ResultEntry merged = mgr.Lookup(kOp, kParams2);
  EXPECT_EQ(Key(merged), "kernel_new");
  EXPECT_DOUBLE_EQ(merged.GetTime(), 1.25);

  const ResultEntry other = mgr.Lookup(kOtherOp, kOtherParams);
  EXPECT_EQ(Key(other), "kernel_b");
  EXPECT_DOUBLE_EQ(other.GetTime(), 0.75);
}

TEST_F(TunableLoadResultsTest, InvalidPyTorchVersionThrows) {
  auto* ctx = getTuningContext();
  auto& mgr = ctx->GetTuningResultsManager();

  TuningResults existing = ctx->GetTuningResults();
  existing.results[kOp].emplace(kParams1, ResultEntry("kernel_existing", 0.5));
  ASSERT_EQ(ctx->LoadTuningResults(existing), OK);

  TuningResults tr = ctx->GetTuningResults();
  tr.results.clear();
  tr.validators["PT_VERSION"] = "invalid_pytorch_version";
  tr.results[kOp].emplace(kParams2, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(mgr.GetSize(), 1u);
  EXPECT_EQ(Key(mgr.Lookup(kOp, kParams1)), "kernel_existing");
  EXPECT_EQ(Key(mgr.Lookup(kOp, kParams2)), Key(ResultEntry::Null()));
}

TEST_F(TunableLoadResultsTest, MissingMandatoryValidatorThrows) {
  auto* ctx = getTuningContext();
  TuningResults tr = ctx->GetTuningResults();
  ASSERT_EQ(tr.validators.erase("PT_VERSION"), 1u);
  tr.results[kOp].emplace(kParams1, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}

TEST_F(TunableLoadResultsTest, EmptyValidatorsMapThrows) {
  auto* ctx = getTuningContext();
  TuningResults tr;
  tr.results[kOp].emplace(kParams1, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}

TEST_F(TunableLoadResultsTest, MissingPlatformValidatorThrows) {
  auto* ctx = getTuningContext();
  TuningResults tr = ctx->GetTuningResults();
  const std::string key = FindNonMandatoryValidatorKey(tr);
  ASSERT_FALSE(key.empty());
  ASSERT_EQ(tr.validators.erase(key), 1u);
  tr.results[kOp].emplace(kParams1, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}

TEST_F(TunableLoadResultsTest, ExtraUnknownValidatorThrows) {
  auto* ctx = getTuningContext();
  TuningResults tr = ctx->GetTuningResults();
  tr.validators["UNKNOWN_VALIDATOR"] = "1.0";
  tr.results[kOp].emplace(kParams1, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}

TEST_F(TunableLoadResultsTest, InvalidPlatformValidatorValueThrows) {
  auto* ctx = getTuningContext();
  TuningResults tr = ctx->GetTuningResults();
  const std::string key = FindNonMandatoryValidatorKey(tr);
  ASSERT_FALSE(key.empty());
  tr.validators[key] = "invalid_validator_value";
  tr.results[kOp].emplace(kParams1, ResultEntry("bad_kernel", 1.0));

  ExpectValidationFailure([&] { ctx->LoadTuningResults(tr); });
  EXPECT_EQ(ctx->GetTuningResultsManager().GetSize(), 0u);
}
