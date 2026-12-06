#include <gtest/gtest.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/util/Exception.h>
#include <c10/util/tempfile.h>

#include <memory>

namespace {

using at::cuda::tunable::FAIL;
using at::cuda::tunable::OK;
using at::cuda::tunable::ResultEntry;
using at::cuda::tunable::TuningContext;

class TunableTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!at::cuda::is_available()) {
      GTEST_SKIP() << "TuningContext requires a CUDA or ROCm device";
    }
    context_ = std::make_unique<TuningContext>();
    context_->SetFilename(results_file_.name, /*insert_device_ordinal=*/false);
  }

  c10::TempFile results_file_ = c10::make_tempfile("tunable-load-");
  std::unique_ptr<TuningContext> context_;
};

TEST_F(TunableTest, LoadValidResults) {
  auto results = context_->GetTuningResults();
  EXPECT_EQ(context_->LoadTuningResults(results), OK);

  results.results["op"].emplace("existing", ResultEntry("original", 1.0));
  ASSERT_EQ(context_->LoadTuningResults(results), OK);

  results.results["op"].at("existing") = ResultEntry("replacement", 2.0);
  results.results["op"].emplace("new", ResultEntry("new_kernel", 3.0));
  ASSERT_EQ(context_->LoadTuningResults(results), OK);

  const auto loaded = context_->GetTuningResults();
  ASSERT_EQ(loaded.results.size(), 1);
  const auto& kernels = loaded.results.at("op");
  ASSERT_EQ(kernels.size(), 2);
  EXPECT_EQ(kernels.at("existing").GetKey(), "original");
  EXPECT_DOUBLE_EQ(kernels.at("existing").GetTime(), 1.0);
  EXPECT_EQ(kernels.at("new").GetKey(), "new_kernel");
  EXPECT_DOUBLE_EQ(kernels.at("new").GetTime(), 3.0);
}

enum class InvalidValidators { Mismatched, Missing, Unknown, Empty };

class TunableInvalidResultsTest
    : public TunableTest,
      public ::testing::WithParamInterface<InvalidValidators> {};

TEST_P(TunableInvalidResultsTest, RejectsWithoutChangingResults) {
  auto results = context_->GetTuningResults();
  results.results["op"].emplace("existing", ResultEntry("original", 1.0));
  context_->GetTuningResultsManager().Load(results.results);

  switch (GetParam()) {
    case InvalidValidators::Mismatched:
      results.validators.at("PT_VERSION") = "invalid-version";
      break;
    case InvalidValidators::Missing:
      results.validators.erase("PT_VERSION");
      break;
    case InvalidValidators::Unknown:
      results.validators.emplace("UNKNOWN_VALIDATOR", "unknown");
      break;
    case InvalidValidators::Empty:
      results.validators.clear();
      break;
  }
  results.results["op"].emplace("new", ResultEntry("invalid_kernel", 2.0));

  ASSERT_EQ(
      context_->GetTuningResultsValidator().ValidateAll(results.validators), FAIL);
  EXPECT_THROW(context_->LoadTuningResults(results), c10::Error);

  const auto loaded = context_->GetTuningResults();
  ASSERT_EQ(loaded.results.size(), 1);
  const auto& kernels = loaded.results.at("op");
  ASSERT_EQ(kernels.size(), 1);
  EXPECT_EQ(kernels.at("existing").GetKey(), "original");
  EXPECT_DOUBLE_EQ(kernels.at("existing").GetTime(), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    InvalidValidators,
    TunableInvalidResultsTest,
    ::testing::Values(
        InvalidValidators::Mismatched,
        InvalidValidators::Missing,
        InvalidValidators::Unknown,
        InvalidValidators::Empty));

} // namespace
