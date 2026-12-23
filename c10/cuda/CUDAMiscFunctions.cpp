#include <c10/cuda/CUDAMiscFunctions.h>
#include <c10/util/env.h>
#include <exception>
#include <string>

namespace c10::cuda {

// Explain common CUDA errors
std::string get_cuda_error_help(cudaError_t error) noexcept try {
  std::string help_text;
  switch (error) {
    case cudaErrorInvalidDevice:
      help_text.append(
          "\nGPU device may be out of range, do you have enough GPUs?");
      break;
    default: {
      const char* error_name = cudaGetErrorName(error);
      if (!error_name) {
        return {};
      }
      help_text.append("\nSearch for `")
          .append(error_name)
#if defined(USE_ROCM)
          .append(
              "' in https://rocm.docs.amd.com/projects/HIP/en/latest/index.html for more information.");
#else
          .append(
              "' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.");
#endif
      break;
    }
  }
  return help_text;
} catch (const std::exception&) {
  return {};
}

namespace {

constexpr const char* default_blocking_message =
    "\nCUDA kernel errors might be asynchronously reported at some"
    " other API call, so the stacktrace below might be incorrect."
    "\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1";

const char* get_cuda_blocking_message() noexcept try {
#ifndef USE_ROCM
  static auto device_blocking_flag =
      c10::utils::check_env("CUDA_LAUNCH_BLOCKING");
  if (device_blocking_flag.value_or(false)) {
    return "";
  } else {
    return default_blocking_message;
  }
#else
  static auto device_blocking_flag =
      c10::utils::get_env("AMD_SERIALIZE_KERNEL");
  static auto effective_flag = device_blocking_flag.value_or("0");
  static std::string rocm_message;
  static const char* rocm_suffix = [&]() -> const char* {
    if (effective_flag == "0") {
      return default_blocking_message;
    }
    if (effective_flag == "3") {
      return "";
    }
    // Both remaining cases build a dynamic message. Guard the allocating path
    // so an out-of-memory exception cannot escape the noexcept callers.
    try {
      if (effective_flag == "1" || effective_flag == "2") {
        rocm_message = "\nAMD_SERIALIZE_KERNEL=";
        rocm_message += effective_flag;
        rocm_message += " only serializes one side of each kernel launch.";
      } else {
        rocm_message = "\nUnsupported AMD_SERIALIZE_KERNEL value ";
        rocm_message += effective_flag;
        rocm_message += ".";
      }
      // default_blocking_message advises CUDA_LAUNCH_BLOCKING=1 in this source
      // file; hipify rewrites that to AMD_SERIALIZE_KERNEL=3 in the generated
      // HIP build, so appending it restates the async-misattribution caveat and
      // gives the correct upgrade advice.
      rocm_message += default_blocking_message;
      return rocm_message.c_str();
    } catch (...) {
      return default_blocking_message;
    }
  }();
  return rocm_suffix;
#endif
} catch (const std::exception&) {
  return default_blocking_message;
}

} // namespace

// NOLINTNEXTLINE(bugprone-exception-escape,-warnings-as-errors)
const char* get_cuda_check_suffix() noexcept {
  return get_cuda_blocking_message();
}

// NOLINTNEXTLINE(bugprone-exception-escape,-warnings-as-errors)
const char* get_cuda_async_error_suffix(cudaError_t error) noexcept {
  switch (error) {
    case cudaErrorLaunchFailure:
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
#ifndef USE_ROCM
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
#endif
    {
      return get_cuda_blocking_message();
    }
    default:
      return "";
  }
}

std::mutex* getFreeMutex() {
  static std::mutex cuda_free_mutex;
  return &cuda_free_mutex;
}

} // namespace c10::cuda
