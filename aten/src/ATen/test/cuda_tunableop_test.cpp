#include <gtest/gtest.h>

#include <ATen/ATen.h>
#include <ATen/TunableOpExecution.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <ATen/cuda/tunable/TunableGemm.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/env.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

using at::cuda::tunable::ResultEntry;
using at::cuda::tunable::ServingTunableOpResults;

std::string UniqueTempPath(const std::string& stem) {
  std::random_device rd;
  return ::testing::TempDir() + stem + "_" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
      "_" + std::to_string(rd()) + ".tmp";
}

#ifdef USE_ROCM
// TunableOp logs each managed lookup at verbosity 3. It reads these settings
// once, on first use, so they are set before main().
const std::string& SelectionLogPath() {
  static const std::string path = UniqueTempPath("cuda_tunableop_test_log");
  return path;
}
const bool kSelectionLogEnabled = [] {
  c10::utils::set_env("PYTORCH_TUNABLEOP_VERBOSE", "3");
  c10::utils::set_env("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", SelectionLogPath().c_str());
  std::atexit([] { std::remove(SelectionLogPath().c_str()); });
  return true;
}();

// Returns the TunableOp log written since the previous call.
std::string NewLogText() {
  static std::streamoff offset = 0;
  std::ifstream file(SelectionLogPath(), std::ios::binary);
  if (!file) {
    return "";
  }
  file.seekg(offset);
  std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  offset += static_cast<std::streamoff>(text.size());
  return text;
}
#endif

bool Contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

class CapturingWarningHandler : public c10::WarningHandler {
 public:
  void process(const c10::Warning& warning) override {
    messages.push_back(warning.msg());
  }
  std::vector<std::string> messages;
};

class TempFile {
 public:
  TempFile() : path_(UniqueTempPath("tunableop_results")) {}
  ~TempFile() {
    std::remove(path_.c_str());
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  const std::string& path() const {
    return path_;
  }

 private:
  std::string path_;
};

std::shared_ptr<const ServingTunableOpResults> table(
    const std::string& op, const std::string& params, const std::string& solution) {
  return std::make_shared<const ServingTunableOpResults>(
      at::cuda::tunable::ResultsMap{{op, {{params, ResultEntry(solution, 1.0)}}}});
}

std::shared_ptr<const ServingTunableOpResults> table(const std::string& solution) {
  return table("Gemm", "shape", solution);
}

at::TunableOpBinding enabledBinding(
    int device,
    std::shared_ptr<const ServingTunableOpResults> results = table("A")) {
  return std::make_shared<const at::TunableOpExecutionBinding>(
      at::TunableOpExecutionBinding{
          at::TunableOpPermission::Enabled, device, /*generation=*/7, std::move(results)});
}

class TunableOpCUDATest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!at::cuda::is_available()) {
      GTEST_SKIP() << "requires a CUDA or HIP device";
    }
    device_guard_.emplace(0);
    at::globalContext().lazyInitDevice(at::kCUDA);
    stream_guard_.emplace(c10::cuda::getStreamFromPool());
    at::InitializeManagedTunableOp();
    at::SetTunableOpBinding(enabledBinding(0));
  }

  std::optional<c10::cuda::CUDAGuard> device_guard_;
  std::optional<c10::cuda::CUDAStreamGuard> stream_guard_;
  at::TunableOpExecutionGuard restore_binding_{nullptr};
};

// The only test that calls the TuningContext setters: their warnings fire
// once per process.
TEST_F(TunableOpCUDATest, ProcessSettingsHaveNoEffectAndWarn) {
  at::cuda::tunable::TuningContext context;
  CapturingWarningHandler warnings;
  {
    c10::WarningUtils::WarningHandlerGuard guard(&warnings);
    context.EnableTunableOp(false);
    context.EnableTuning(true);
    context.EnableRecordUntuned(true);
    context.EnableWildcardFallback(true);
    context.EnableNearestMatch(true);
    context.EnableRecordBorrowed(true);
    context.SetFilename("unused.csv");
  }
  EXPECT_EQ(warnings.messages.size(), 7);
  for (const auto& message : warnings.messages) {
    EXPECT_TRUE(Contains(message, "has no effect")) << message;
    EXPECT_TRUE(Contains(message, "managed")) << message;
  }
  EXPECT_TRUE(context.IsTunableOpEnabled());
  EXPECT_FALSE(context.IsTuningEnabled());
  EXPECT_FALSE(context.IsRecordUntunedEnabled());
  EXPECT_FALSE(context.IsWildcardFallbackEnabled());
  EXPECT_FALSE(context.IsNearestMatchEnabled());
  EXPECT_FALSE(context.IsRecordBorrowedEnabled());
  {
    at::TunableOpExecutionGuard unbound(nullptr);
    EXPECT_FALSE(context.IsTunableOpEnabled());
  }
  {
    at::TunableOpExecutionGuard disabled(at::DisabledTunableOpBinding());
    EXPECT_FALSE(context.IsTunableOpEnabled());
  }
}

// The shapes are the borrowing pair from cuda_tunable_nearest_test.cpp.
TEST_F(TunableOpCUDATest, ManagedProcessNeverBorrowsOrRecordsBorrowed) {
  using at::cuda::tunable::ResultEntry;
  const std::string op_signature = "GemmTunableOp_float_NN";
  const std::string borrower = "NN_32_512_256_ld_32_256_32";
  at::cuda::tunable::TuningResultsManager manager;
  manager.Add(op_signature, "NN_64_512_256_ld_64_256_64", ResultEntry("k64", 1.0));
  EXPECT_EQ(manager.LookupNearest(op_signature, borrower).GetKey(), ResultEntry::Null().GetKey());
  manager.RecordBorrowed(op_signature, borrower, ResultEntry("k64", 2.5));
  EXPECT_EQ(manager.Lookup(op_signature, borrower).GetKey(), ResultEntry::Null().GetKey());
}

TEST_F(TunableOpCUDATest, WrongDeviceCannotGrantPermission) {
  const int other_device = at::cuda::device_count() > 1 ? 1 : -1;
  at::TunableOpExecutionGuard wrong_device(enabledBinding(other_device));
  EXPECT_FALSE(at::cuda::tunable::getTuningContext()->IsTunableOpEnabled());
}

TEST_F(TunableOpCUDATest, BindingWithoutResultsIsDisabled) {
  at::TunableOpExecutionGuard no_results(enabledBinding(0, nullptr));
  EXPECT_FALSE(at::cuda::tunable::getTuningContext()->IsTunableOpEnabled());
}

TEST_F(TunableOpCUDATest, EachBindingLooksUpOnlyItsOwnTable) {
  using at::cuda::tunable::LookupServingTunableOpResult;
  {
    at::TunableOpExecutionGuard a(enabledBinding(0, table("A")));
    EXPECT_EQ(LookupServingTunableOpResult("Gemm", "shape").GetKey(), "A");
    EXPECT_EQ(LookupServingTunableOpResult("Gemm", "other").GetKey(), ResultEntry::Null().GetKey());
    {
      at::TunableOpExecutionGuard b(enabledBinding(0, table("B")));
      EXPECT_EQ(LookupServingTunableOpResult("Gemm", "shape").GetKey(), "B");
    }
    EXPECT_EQ(LookupServingTunableOpResult("Gemm", "shape").GetKey(), "A");
  }
  {
    at::TunableOpExecutionGuard disabled(at::DisabledTunableOpBinding());
    EXPECT_EQ(LookupServingTunableOpResult("Gemm", "shape").GetKey(), ResultEntry::Null().GetKey());
  }
  {
    at::TunableOpExecutionGuard unbound(nullptr);
    EXPECT_EQ(LookupServingTunableOpResult("Gemm", "shape").GetKey(), ResultEntry::Null().GetKey());
  }
}

TEST_F(TunableOpCUDATest, LoadsOnlyResultsForThisEnvironment) {
  using at::cuda::tunable::LoadServingTunableOpResults;
  const auto validators =
      at::cuda::tunable::getTuningContext()->GetTuningResultsValidator().GetAllValidators();
  ASSERT_FALSE(validators.empty());
  const TempFile file;
  auto write = [&](const std::string& mismatched_key, const std::vector<std::string>& rows) {
    std::ofstream out(file.path());
    for (const auto& [key, value] : validators) {
      out << "Validator," << key << "," << (key == mismatched_key ? "other" : value) << "\n";
    }
    for (const auto& row : rows) {
      out << row << "\n";
    }
  };

  write("", {"Gemm,shape,Default,1.0", "Gemm,nn_*_64_32_ld_*_32_*,Default,1.0"});
  const auto loaded = LoadServingTunableOpResults(file.path());
  ASSERT_NE(loaded, nullptr);
  EXPECT_EQ(loaded->GetSize(), 1);
  EXPECT_EQ(loaded->Lookup("Gemm", "shape").GetKey(), "Default");

  write("", {"Gemm,nn_*_64_32_ld_*_32_*,Default,1.0"});
  EXPECT_EQ(LoadServingTunableOpResults(file.path()), nullptr);

  for (const auto& [key, value] : validators) {
    write(key, {"Gemm,shape,Default,1.0"});
    EXPECT_EQ(LoadServingTunableOpResults(file.path()), nullptr) << "mismatched " << key;
  }

  std::remove(file.path().c_str());
  EXPECT_EQ(LoadServingTunableOpResults(file.path()), nullptr);
}

#ifdef USE_ROCM
// The GEMM that at::mm(a, b) runs for row-major a [M, K] and b [K, N]: BLAS is
// column-major, so it computes out^T = b^T a^T.
at::cuda::tunable::GemmParams<float> MmParams(
    const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  at::cuda::tunable::GemmParams<float> params;
  params.transa = 'n';
  params.transb = 'n';
  params.m = b.size(1);
  params.n = a.size(0);
  params.k = a.size(1);
  params.alpha = 1.0f;
  params.a = b.const_data_ptr<float>();
  params.lda = b.size(1);
  params.b = a.const_data_ptr<float>();
  params.ldb = a.size(1);
  params.beta = 0.0f;
  params.c = out.mutable_data_ptr<float>();
  params.ldc = b.size(1);
  return params;
}

bool BackendEnabled(const char* env_name) {
  const auto value = c10::utils::check_env(env_name);
  return !value.has_value() || value.value();
}

// A non-default candidate that GemmTunableOp registers and that runs this GEMM
// successfully.
std::optional<std::string> SupportedNonDefaultSolution(
    const at::cuda::tunable::GemmParams<float>& params) {
  using namespace at::cuda::tunable;
  if (BackendEnabled("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED")) {
    for (auto& [name, op] : GetRocBlasGemmTypeStringAndOps<float>()) {
      if (op->Call(&params) == OK) {
        return name;
      }
    }
  }
  if (BackendEnabled("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED")) {
    for (auto& [name, op] : GetHipBlasLtGemmTypeStringAndOps<float, BlasOp::N, BlasOp::N>()) {
      if (op->Call(&params) == OK) {
        return name;
      }
    }
  }
  return std::nullopt;
}
#endif

TEST_F(TunableOpCUDATest, BoundSolutionIsSelectedForRealGemmEagerlyAndUnderCapture) {
#ifndef USE_ROCM
  GTEST_SKIP() << "cuBLASLt candidates are named per shape when tuning; "
                  "this test binds a ROCm candidate";
#else
  const auto options = at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
  const auto a = at::randn({64, 32}, options);
  const auto b = at::randn({32, 48}, options);
  auto out = at::empty({64, 48}, options);
  const auto params = MmParams(a, b, out);
  // Instantiating GemmTunableOp here would require private CUDA symbols.
  const std::string op_signature = "GemmTunableOp_float_NN";
  const auto solution = SupportedNonDefaultSolution(params);
  if (!solution.has_value()) {
    GTEST_SKIP() << "no enabled rocBLAS or hipBLASLt candidate runs this GEMM";
  }
  const std::string key = "op=" + op_signature + " params=" + params.Signature();
  const std::string selected = key + " solution=" + *solution;

  at::Tensor expected;
  {
    at::TunableOpExecutionGuard unbound(nullptr);
    NewLogText();
    expected = at::mm(a, b);
    const auto log = NewLogText();
    EXPECT_FALSE(Contains(log, "serving selection")) << log;
  }

  const auto bound = enabledBinding(0, table(op_signature, params.Signature(), *solution));
  {
    at::TunableOpExecutionGuard guard(bound);
    at::mm_out(out, a, b);
    const auto log = NewLogText();
    EXPECT_TRUE(Contains(log, selected)) << log;
    EXPECT_FALSE(Contains(log, "missing candidate")) << log;
    EXPECT_TRUE(at::allclose(out, expected, 1e-4, 1e-4));
  }
  {
    at::TunableOpExecutionGuard other(
        enabledBinding(0, table(op_signature, params.Signature(), "Default")));
    at::mm_out(out, a, b);
    const auto log = NewLogText();
    EXPECT_TRUE(Contains(log, key + " solution=Default")) << log;
    EXPECT_FALSE(Contains(log, selected)) << log;
  }

  at::cuda::CUDAGraph graph;
  {
    at::TunableOpExecutionGuard guard(bound);
    graph.capture_begin();
    at::mm_out(out, a, b);
    graph.capture_end();
    const auto log = NewLogText();
    EXPECT_TRUE(Contains(log, selected)) << log;
    EXPECT_FALSE(Contains(log, "missing candidate")) << log;
  }
  out.zero_();
  {
    at::TunableOpExecutionGuard unbound(nullptr);
    graph.replay();
    EXPECT_TRUE(at::allclose(out, expected, 1e-4, 1e-4));
    EXPECT_FALSE(Contains(NewLogText(), "serving selection"));
  }
#endif
}

} // namespace
