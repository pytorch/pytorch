#pragma once
#ifdef USE_XPU
#include <torch/headeronly/util/Exception.h>

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

// Loads kernel binaries through Level Zero and submits them to a SYCL queue.
// Shared by the XPU static launcher (in libtorch_python) and the generated
// cpp_wrapper/AOTI code, so it must not depend on ATen, c10 or Python.
// libtorch reaches Level Zero only through the lazy at::xpu::LevelZero stub,
// while generated code links ze_loader directly, so callers pass the Level
// Zero entry points as `ze`: any object with members named after the ze*
// functions used here.
namespace torch::inductor::xpu {

/**
 * A loaded kernel and the launch properties that are fixed once it is loaded:
 * the threads per warp used with num_warps to size the work-group, its
 * argument count, and whether it is submitted without a sycl::event.
 */
struct LoadedKernel {
  sycl::kernel kernel;
  uint32_t threadsPerWarp = 0;
  uint32_t numArgs = 0;
  bool eventlessSubmit = false;
};

inline void zeCheck(ze_result_t status) {
  if (status != ZE_RESULT_SUCCESS) {
    std::stringstream ss;
    ss << "L0 runtime error: " << std::hex << std::uppercase << status;
    STD_TORCH_CHECK(false, std::move(ss).str());
  }
}

// A Level Zero handle owns its resource until make_kernel_bundle/make_kernel
// transfers it to SYCL. The checks in between throw, and nothing else holds
// the handle, so the load path keeps one of these over that window.
struct ZeModuleDeleter {
  decltype(&::zeModuleDestroy) destroy;
  void operator()(ze_module_handle_t module) const {
    destroy(module);
  }
};
struct ZeKernelDeleter {
  decltype(&::zeKernelDestroy) destroy;
  void operator()(ze_kernel_handle_t kernel) const {
    destroy(kernel);
  }
};
using ZeModulePtr =
    std::unique_ptr<std::remove_pointer_t<ze_module_handle_t>, ZeModuleDeleter>;
using ZeKernelPtr =
    std::unique_ptr<std::remove_pointer_t<ze_kernel_handle_t>, ZeKernelDeleter>;

template <typename ZeApi>
ZeModulePtr createModule(
    const ZeApi& ze,
    const uint8_t* binaryPtr,
    size_t binarySize,
    ze_module_format_t format,
    const sycl::device& syclDevice,
    const sycl::context& syclContext) {
  auto device =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(syclDevice);
  auto context =
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(syclContext);

  const char* buildFlags = "";
  ze_module_desc_t moduleDescription = {};
  moduleDescription.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  moduleDescription.format = format;
  moduleDescription.inputSize = binarySize;
  moduleDescription.pInputModule = binaryPtr;
  moduleDescription.pBuildFlags = buildFlags;
  ze_module_build_log_handle_t buildLog = nullptr;
  ze_module_handle_t rawModule = nullptr;
  ze_result_t error_no = ze.zeModuleCreate(
      context, device, &moduleDescription, &rawModule, &buildLog);
  // The spec leaves *phModule undefined on failure, so adopt it only on
  // success.
  ZeModulePtr module(
      error_no == ZE_RESULT_SUCCESS ? rawModule : nullptr,
      ZeModuleDeleter{ze.zeModuleDestroy});

  if (error_no != ZE_RESULT_SUCCESS) {
    // Retrieve the build log on a best-effort basis; failures here must not
    // mask the real build error reported via zeCheck(error_no) below, and
    // must not skip the buildLog cleanup that follows.
    size_t szLog = 0;
    std::string strLog;
    if (ze.zeModuleBuildLogGetString(buildLog, &szLog, nullptr) ==
            ZE_RESULT_SUCCESS &&
        szLog > 0) {
      strLog.resize(szLog);
      ze.zeModuleBuildLogGetString(buildLog, &szLog, strLog.data());
    }
    std::cerr << "L0 build module failed. Log: " << strLog.c_str() << '\n';
  }
  if (buildLog) {
    zeCheck(ze.zeModuleBuildLogDestroy(buildLog));
  }
  zeCheck(error_no);
  return module;
}

template <typename ZeApi>
LoadedKernel createKernel(
    const ZeApi& ze,
    ZeModulePtr module,
    const char* kernelName,
    const sycl::context& syclContext,
    uint32_t& nSpills) {
  assert(module);
  assert(kernelName);
  // Hand the module to SYCL before creating a kernel from it. zeModuleDestroy
  // requires every kernel handle created from the module to be destroyed first,
  // so the bundle has to be declared ahead of the kernel guard to be torn down
  // after it when anything below throws.
  ze_module_handle_t rawModule = module.get();
  auto mod = sycl::make_kernel_bundle<
      sycl::backend::ext_oneapi_level_zero,
      sycl::bundle_state::executable>(
      {rawModule, sycl::ext::oneapi::level_zero::ownership::transfer},
      syclContext);
  module.release();

  ze_kernel_handle_t rawKernel = nullptr;
  ze_kernel_desc_t kernelDescription = {};
  kernelDescription.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  kernelDescription.pNext = nullptr;
  kernelDescription.flags = ZE_KERNEL_FLAG_FORCE_RESIDENCY;
  kernelDescription.pKernelName = kernelName;
  zeCheck(ze.zeKernelCreate(rawModule, &kernelDescription, &rawKernel));
  ZeKernelPtr kernel(rawKernel, ZeKernelDeleter{ze.zeKernelDestroy});
  ze_kernel_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  props.pNext = nullptr;
  zeCheck(ze.zeKernelGetProperties(kernel.get(), &props));
  // requiredSubgroupSize is the intel_reqd_sub_group_size attribute triton
  // always emits. If a kernel declares none, the compiler picks its SIMD width;
  // only for the work-group size do we assume triton's default warp size of 32.
  const uint32_t requiredSimd = props.requiredSubgroupSize;
  const uint32_t threadsPerWarp = requiredSimd != 0 ? requiredSimd : 32;
  // Level Zero reports spillMemSize in bytes per hardware thread, while
  // CUDA/HIP report n_spills as LOCAL_SIZE_BYTES / 4, i.e. dword-equivalents
  // per lane. Inductor's spill thresholds are calibrated on the latter, so
  // normalize the same way the Intel triton driver does; otherwise the
  // statically launched kernel reports a value 4 * SIMD width too large.
  // maxSubgroupSize is only a best-effort stand-in here: Level Zero documents
  // it as a maximum, not as the compiled width. Truncating division matches
  // CUDA/HIP, so a scratch allocation below one dword per lane reports 0. With
  // an unknown SIMD width, report the raw bytes: over-reporting beats hiding an
  // allocation.
  const uint32_t spillSimd =
      requiredSimd != 0 ? requiredSimd : props.maxSubgroupSize;
  nSpills = spillSimd != 0 ? props.spillMemSize / (4 * spillSimd)
                           : props.spillMemSize;
  auto fun = sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
      {mod, kernel.get(), sycl::ext::oneapi::level_zero::ownership::transfer},
      syclContext);
  kernel.release();
  return LoadedKernel{std::move(fun), threadsPerWarp, props.numKernelArgs};
}

/**
 * Whether to submit kernels without creating a sycl::event, which nothing on
 * the launch path uses. TORCHINDUCTOR_XPU_EVENTLESS_SUBMIT=0 or 1 overrides
 * the check.
 */
inline bool useEventlessSubmit([[maybe_unused]] const sycl::device& device) {
  // Generated code compiles against the SYCL headers in SYCL_HOME, which can
  // predate the extension.
#ifdef SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS
  if (const char* env = std::getenv("TORCHINDUCTOR_XPU_EVENTLESS_SUBMIT")) {
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "1") == 0) {
      return env[0] == '1';
    }
    std::cerr << "Ignoring invalid value for boolean flag "
                 "TORCHINDUCTOR_XPU_EVENTLESS_SUBMIT: "
              << env << ", valid values are 0 or 1.\n";
  }
  // Below 1.6.35096+9 the device-side assert and printf buffers are harvested
  // only when the host waits on the kernel's event. A version that does not
  // parse counts as too old.
  const auto ver = device.get_info<sycl::info::device::driver_version>();
  std::array<unsigned, 4> v{}; // major, minor, patch, build
  // NOLINTNEXTLINE(bugprone-unchecked-string-to-number-conversion)
  int n = std::sscanf(ver.c_str(), "%u.%u.%u+%u", &v[0], &v[1], &v[2], &v[3]);
  if (n < 3 || v < std::array<unsigned, 4>{1, 6, 35096, 9}) {
    return false;
  }
  namespace syclex = sycl::ext::oneapi::experimental;
  return device.get_info<syclex::info::device::architecture>() >=
      syclex::architecture::intel_gpu_bmg_g21;
#else
  return false;
#endif
}

/**
 * Whether a launch with numParams arguments also binds a local accessor of
 * sharedMemBytes. A kernel built for dynamic SLM takes one as its last
 * argument, while Triton's default static SLM is declared in the binary.
 * Returns nullopt when the kernel's argument count fits neither.
 */
inline std::optional<bool> bindLocalArg(
    const LoadedKernel& kernel,
    uint32_t numParams,
    uint32_t sharedMemBytes) {
  const bool bindLocal = sharedMemBytes > 0 && kernel.numArgs == numParams + 1;
  if (kernel.numArgs != numParams + (bindLocal ? 1 : 0)) {
    return std::nullopt;
  }
  return bindLocal;
}

template <typename T>
void setKernelArg(sycl::handler& cgh, int index, const void* argStorage) {
  T value{};
  std::memcpy(&value, argStorage, sizeof(value));
  cgh.set_arg(index, value);
}

inline void setKernelArg(
    sycl::handler& cgh,
    int index,
    char typeChar,
    const void* argStorage) {
  switch (typeChar) {
    case 'b':
      setKernelArg<int8_t>(cgh, index, argStorage);
      break;
    case 'h':
      setKernelArg<int16_t>(cgh, index, argStorage);
      break;
    case 'i':
      setKernelArg<int32_t>(cgh, index, argStorage);
      break;
    case 'l':
      setKernelArg<int64_t>(cgh, index, argStorage);
      break;
    case 'B':
      setKernelArg<uint8_t>(cgh, index, argStorage);
      break;
    case 'H':
    case 'e':
    case 'y':
      setKernelArg<uint16_t>(cgh, index, argStorage);
      break;
    case 'I':
    case 'f':
      setKernelArg<uint32_t>(cgh, index, argStorage);
      break;
    case 'K':
    case 'd':
      setKernelArg<uint64_t>(cgh, index, argStorage);
      break;
    case 'O':
      setKernelArg<void*>(cgh, index, argStorage);
      break;
    default:
      STD_TORCH_CHECK(false, "Unknown type passed in: ", typeChar);
  }
}

// argAt(i) points at the value of argument i, of the type argTypes[i] names.
template <typename ArgAt>
void submitKernel(
    const LoadedKernel* loadedKernel,
    uint32_t gridX,
    uint32_t gridY,
    uint32_t gridZ,
    uint32_t numWarps,
    uint32_t sharedMemBytes,
    const char* argTypes,
    uint32_t numParams,
    const ArgAt& argAt,
    sycl::queue* queuePtr,
    bool bindLocal) {
  size_t localRangeX =
      static_cast<size_t>(numWarps) * loadedKernel->threadsPerWarp;
  sycl::range<3> globalRange(gridZ, gridY, gridX * localRangeX);
  sycl::range<3> localRange(1, 1, localRangeX);
  sycl::nd_range<3> parallelWorkSize(globalRange, localRange);
  auto cgf = [&](sycl::handler& cgh) {
    for (uint32_t i = 0; i < numParams; ++i) {
      setKernelArg(cgh, static_cast<int>(i), argTypes[i], argAt(i));
    }

    if (bindLocal) {
      using share_mem_t = sycl::local_accessor<int8_t, 1>;
      share_mem_t localBuffer = share_mem_t(sharedMemBytes, cgh);
      cgh.set_arg(static_cast<int>(numParams), localBuffer);
      cgh.parallel_for(parallelWorkSize, loadedKernel->kernel);
    } else {
      cgh.parallel_for(parallelWorkSize, loadedKernel->kernel);
    }
  };
#ifdef SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS
  if (loadedKernel->eventlessSubmit) {
    sycl::ext::oneapi::experimental::submit(*queuePtr, cgf);
    return;
  }
#endif
  queuePtr->submit(cgf);
}

} // namespace torch::inductor::xpu
#endif
