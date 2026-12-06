#include <gtest/gtest.h>

#include <optional>
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/util/tempfile.h>

using at::cuda::tunable::getTuningContext;
using at::cuda::tunable::ResultEntry;
using at::cuda::tunable::TuningResults;

namespace {

constexpr const char* kOp = "LoadTuningResultsTest_op";
constexpr const char* kParams = "LoadTuningResultsTest_params";

// Valid validators plus one entry the global manager does not have yet.
TuningResults MakeResults() {
  TuningResults tr;
  tr.validators =
      getTuningContext()->GetTuningResultsValidator().GetAllValidators();
  tr.results = {{kOp, {{kParams, ResultEntry("loaded_kernel", 1.0)}}}};
  return tr;
}

std::string LookupKey() {
  return getTuningContext()
      ->GetTuningResultsManager()
      .Lookup(kOp, kParams)
      .GetKey();
}

// Constructing the TuningContext queries the current device; skip if none.
class TunableLoadResultsTest : public ::testing::Test {
 protected:
  // Point the results file at a path that does not exist before anything uses
  // the manager, so its first use does not read a file from the working dir.
  static void SetUpTestSuite() {
    if (at::cuda::is_available()) {
      results_dir_.emplace(c10::make_tempdir("tunableop-load-"));
      getTuningContext()->SetFilename(
          results_dir_->name + "/results.csv", /*insert_device_ordinal=*/false);
    }
  }
  static void TearDownTestSuite() {
    results_dir_.reset();
  }
  void SetUp() override {
    if (!at::cuda::is_available()) {
      GTEST_SKIP() << "needs a device to construct the TuningContext";
    }
  }
  void TearDown() override {
    if (at::cuda::is_available()) {
      getTuningContext()->GetTuningResultsManager().Delete(kOp, kParams);
    }
  }

  static inline std::optional<c10::TempDir> results_dir_;
};

} // namespace

TEST_F(TunableLoadResultsTest, ValidResultsLoad) {
  EXPECT_NO_THROW(getTuningContext()->LoadTuningResults(MakeResults()));
  EXPECT_EQ(LookupKey(), "loaded_kernel");
}

TEST_F(TunableLoadResultsTest, WrongValidatorValueThrows) {
  TuningResults tr = MakeResults();
  tr.validators["PT_VERSION"] = "0.0.0";
  EXPECT_THROW(getTuningContext()->LoadTuningResults(tr), c10::Error);
  EXPECT_EQ(LookupKey(), ResultEntry::Null().GetKey());
}

TEST_F(TunableLoadResultsTest, MissingValidatorThrows) {
  TuningResults tr = MakeResults();
  tr.validators.erase("PT_VERSION");
  EXPECT_THROW(getTuningContext()->LoadTuningResults(tr), c10::Error);
  EXPECT_EQ(LookupKey(), ResultEntry::Null().GetKey());
}

TEST_F(TunableLoadResultsTest, UnknownValidatorThrows) {
  TuningResults tr = MakeResults();
  tr.validators["UNKNOWN_KEY"] = "1";
  EXPECT_THROW(getTuningContext()->LoadTuningResults(tr), c10::Error);
  EXPECT_EQ(LookupKey(), ResultEntry::Null().GetKey());
}
