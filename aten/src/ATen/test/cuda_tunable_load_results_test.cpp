#include <gtest/gtest.h>

#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>

using at::cuda::tunable::getTuningContext;
using at::cuda::tunable::ResultEntry;
using at::cuda::tunable::TuningResults;

namespace {

constexpr const char* kOp = "LoadTuningResultsTest_op";
constexpr const char* kParams = "LoadTuningResultsTest_params";

// Valid validators plus one entry the global manager does not have yet.
TuningResults MakeResults() {
  TuningResults tr;
  tr.validators = getTuningContext()->GetTuningResultsValidator().GetAllValidators();
  tr.results = {{kOp, {{kParams, ResultEntry("loaded_kernel", 1.0)}}}};
  return tr;
}

std::string LookupKey() {
  return getTuningContext()->GetTuningResultsManager().Lookup(kOp, kParams).GetKey();
}

// Constructing the TuningContext queries the current device, so skip without one.
class TunableLoadResultsTest : public ::testing::Test {
 protected:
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
