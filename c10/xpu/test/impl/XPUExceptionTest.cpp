#include <gtest/gtest.h>

#include <c10/xpu/XPUException.h>
#include <c10/xpu/XPUStream.h>

#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

TEST(XPUExceptionTest, SyclErrorNames) {
  const auto code = sycl::make_error_code(sycl::errc::runtime);
  EXPECT_STREQ(c10::xpu::syclErrorName(code), "runtime");
  EXPECT_STREQ(
      c10::xpu::syclErrorName(std::error_code(9999, sycl::sycl_category())),
      "unknown");
  EXPECT_STREQ(
      c10::xpu::syclErrorName(
          std::error_code(code.value(), std::generic_category())),
      "unknown");
}

TEST(XPUExceptionTest, SyclErrorTranslation) {
  const auto code = sycl::make_error_code(sycl::errc::invalid);
  const sycl::exception original(code, "synchronous test error");
  const auto line = __LINE__ + 3;
  try {
    // @allow-raw-throw: Inject a SYCL exception to verify error translation.
    C10_XPU_CHECK(throw original);
    FAIL() << "Expected AcceleratorError";
  } catch (const c10::AcceleratorError& error) {
    EXPECT_EQ(error.get_error_code(), code.value());
    EXPECT_EQ(
        std::string(error.what_without_backtrace()),
        c10::str(
            "SYCL exception [",
            code.category().name(),
            ":invalid(",
            code.value(),
            ")]: ",
            original.what()));
    EXPECT_NE(
        std::string(error.what()).find(c10::str(__FILE__, ':', line)),
        std::string::npos);
  }
  EXPECT_THROW(
      // @allow-raw-throw: Verify that non-SYCL exceptions propagate unchanged.
      C10_XPU_CHECK(throw std::runtime_error("host error")),
      std::runtime_error);

  int value = 42;
  decltype(auto) result = C10_XPU_CHECK(value);
  static_assert(std::is_same_v<decltype(result), int>);
  EXPECT_EQ(result, value);
  EXPECT_EQ(C10_XPU_CHECK(std::vector<int>{42}[0]), 42);
}

TEST(XPUExceptionTest, AsyncStreamErrorTranslation) {
  if (c10::xpu::device_count() == 0) {
    GTEST_SKIP() << "XPU is unavailable";
  }

  struct WarningCollector : c10::WarningHandler {
    std::vector<std::string> messages;

    void process(const c10::Warning& warning) override {
      messages.push_back(warning.msg());
    }
  } warning_collector;

  auto stream = c10::xpu::getStreamFromPool();
  c10::WarningUtils::WarningHandlerGuard warning_guard(&warning_collector);
  const auto code = sycl::make_error_code(sycl::errc::runtime);
  const sycl::exception original(code, "stream task failed");
  stream.queue().submit([original](sycl::handler& handler) {
    // @allow-raw-throw: Inject a SYCL failure to test the async handler.
    handler.host_task([original] { throw original; });
  });
  const auto line = __LINE__ + 2;
  try {
    C10_XPU_CHECK(stream.synchronize());
    FAIL() << "Expected AcceleratorError";
  } catch (const c10::AcceleratorError& error) {
    EXPECT_EQ(error.get_error_code(), code.value());
    EXPECT_EQ(
        std::string(error.what_without_backtrace()),
        "SYCL exception: 1 asynchronous SYCL errors were reported. "
        "See preceding warnings for details.");
    EXPECT_NE(
        std::string(error.what()).find(c10::str(__FILE__, ':', line)),
        std::string::npos);
  }
  EXPECT_NO_THROW(stream.synchronize());
  ASSERT_EQ(warning_collector.messages.size(), 1);
  EXPECT_EQ(
      warning_collector.messages[0],
      c10::str(
          "Asynchronous SYCL error [1/1] [",
          code.category().name(),
          ":runtime(",
          code.value(),
          ")]: ",
          original.what()));
}
