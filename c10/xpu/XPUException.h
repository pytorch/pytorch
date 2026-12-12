#pragma once

#include <c10/util/Exception.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <system_error>
#include <utility>

namespace c10::xpu {

inline constexpr int kAsyncSummaryCode = -1;

inline const char* syclErrorName(const std::error_code& code) {
  if (code.category() != sycl::sycl_category()) {
    return "unknown";
  }
  switch (static_cast<sycl::errc>(code.value())) {
    case sycl::errc::success:
      return "success";
    case sycl::errc::runtime:
      return "runtime";
    case sycl::errc::kernel:
      return "kernel";
    case sycl::errc::accessor:
      return "accessor";
    case sycl::errc::nd_range:
      return "nd_range";
    case sycl::errc::event:
      return "event";
    case sycl::errc::kernel_argument:
      return "kernel_argument";
    case sycl::errc::build:
      return "build";
    case sycl::errc::invalid:
      return "invalid";
    case sycl::errc::memory_allocation:
      return "memory_allocation";
    case sycl::errc::platform:
      return "platform";
    case sycl::errc::profiling:
      return "profiling";
    case sycl::errc::feature_not_supported:
      return "feature_not_supported";
    case sycl::errc::kernel_not_supported:
      return "kernel_not_supported";
    case sycl::errc::backend_mismatch:
      return "backend_mismatch";
    default:
      return "unknown";
  }
}

[[noreturn]] inline void c10_xpu_check_implementation(
    const std::error_code& code,
    const std::string& message,
    c10::SourceLocation location) {
  if (code.category() == sycl::sycl_category() &&
      code.value() == kAsyncSummaryCode) {
    throw c10::AcceleratorError(
        location,
        static_cast<int32_t>(code.value()),
        std::string("SYCL exception: ") + message);
  }
  throw c10::AcceleratorError(
      location,
      static_cast<int32_t>(code.value()),
      std::string("SYCL exception [") + code.category().name() + ":" +
          syclErrorName(code) + "(" + std::to_string(code.value()) + ")]: " +
          message);
}

template <typename Func>
inline decltype(auto) withSyclErrorTranslation(
    Func&& func,
    c10::SourceLocation location = c10::SourceLocation::current()) {
  std::error_code code;
  std::string message;
  try {
    return std::forward<Func>(func)();
  } catch (const sycl::exception& error) {
    code = error.code();
    message = error.what();
  }
  c10_xpu_check_implementation(code, message, location);
}

static inline sycl::async_handler asyncHandler =
    [](const sycl::exception_list& el) {
      if (el.size() == 0) {
        return;
      }
      std::size_t error_index = 0;
      for (const auto& error_ptr : el) {
        ++error_index;
        try {
          std::rethrow_exception(error_ptr);
        } catch (const sycl::exception& error) {
          TORCH_WARN(
              "Asynchronous SYCL error [",
              error_index,
              "/",
              el.size(),
              "] [",
              error.code().category().name(),
              ":",
              syclErrorName(error.code()),
              "(",
              error.code().value(),
              ")]: ",
              error.what());
        }
      }
      throw sycl::exception(
          std::error_code(kAsyncSummaryCode, sycl::sycl_category()),
          c10::str(
              el.size(), " asynchronous SYCL errors were reported. ",
              "See preceding warnings for details."));
    };

} // namespace c10::xpu

#define C10_XPU_CHECK(...)                               \
  ::c10::xpu::withSyclErrorTranslation(                  \
      [&]() -> decltype(auto) { return (__VA_ARGS__); }, \
      ::c10::SourceLocation::current())

