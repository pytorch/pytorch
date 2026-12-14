#pragma once

#include <c10/util/Exception.h>
#include <c10/xpu/XPUMacros.h>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <system_error>
#include <utility>

namespace c10::xpu {

// Identifies an async handler's error summary by its exception type.
// Remains catchable as sycl::exception.
class C10_XPU_API AsyncSummaryError : public sycl::exception {
 public:
  explicit AsyncSummaryError(const std::string& message)
      : sycl::exception(sycl::make_error_code(sycl::errc::runtime), message) {}
};

#define C10_FORALL_XPU_ERROR_CODE(_) \
  _(success)                         \
  _(runtime)                         \
  _(kernel)                          \
  _(accessor)                        \
  _(nd_range)                        \
  _(event)                           \
  _(kernel_argument)                 \
  _(build)                           \
  _(invalid)                         \
  _(memory_allocation)               \
  _(platform)                        \
  _(profiling)                       \
  _(feature_not_supported)           \
  _(kernel_not_supported)            \
  _(backend_mismatch)

#define C10_XPU_ERROR_CODE_CASE(name) \
  case sycl::errc::name:              \
    return C10_STRINGIZE(name);

inline const char* syclErrorName(const std::error_code& code) {
  if (code.category() != sycl::sycl_category()) {
    return "unknown";
  }
  switch (static_cast<sycl::errc>(code.value())) {
    C10_FORALL_XPU_ERROR_CODE(C10_XPU_ERROR_CODE_CASE)
    default:
      return "unknown";
  }
}

#undef C10_XPU_ERROR_CODE_CASE
#undef C10_FORALL_XPU_ERROR_CODE

[[noreturn]] inline void c10_xpu_check_implementation(
    const std::error_code& code,
    const std::string& message,
    c10::SourceLocation location) {
  const auto formatted_message = std::string("SYCL exception [") +
      code.category().name() + ":" + syclErrorName(code) + "(" +
      std::to_string(code.value()) + ")]: " + message;
  if (code == sycl::make_error_code(sycl::errc::memory_allocation)) {
    // @allow-raw-throw: Preserve the SYCL call's source location and OOM type.
    throw c10::OutOfMemoryError(location, formatted_message);
  }
  throw c10::AcceleratorError(
      location, static_cast<int32_t>(code.value()), formatted_message);
}

// Translates SYCL exceptions at the wrapped call's source location.
// Allocation failures become OutOfMemoryError; other SYCL exceptions and
// async summaries become AcceleratorError. Non-SYCL exceptions propagate.
// For SYCL-category errors, error_code stores the numeric sycl::errc value.
// Async summaries use runtime, individual errors are detailed in warnings.
template <typename Func>
inline decltype(auto) withSyclErrorTranslation(
    Func&& func,
    c10::SourceLocation location = c10::SourceLocation::current()) {
  std::error_code code;
  std::string message;
  try {
    return std::forward<Func>(func)();
  } catch (const AsyncSummaryError& error) {
    throw c10::AcceleratorError(
        location,
        static_cast<int32_t>(error.code().value()),
        std::string("SYCL exception: ") + error.what());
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
      // @allow-raw-throw: Keep the summary catchable as SYCL until translation.
      throw AsyncSummaryError(c10::str(
          el.size(),
          " asynchronous SYCL errors were reported. ",
          "See preceding warnings for details."));
    };

} // namespace c10::xpu

// Evaluates the wrapped expression once and translates SYCL exceptions.
#define C10_XPU_CHECK(...)                     \
  ::c10::xpu::withSyclErrorTranslation(        \
      [&]() -> auto { return (__VA_ARGS__); }, \
      ::c10::SourceLocation::current())
