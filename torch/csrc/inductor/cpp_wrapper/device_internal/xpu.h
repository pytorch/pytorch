#pragma once

#include <torch/csrc/inductor/aoti_runtime/utils_xpu.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_xpu.h>

#ifdef USE_XPU
#include <c10/xpu/XPUFunctions.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/sycl_runtime_wrappers.h>

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace torch::aot_inductor {

// Generated code links ze_loader, so it calls Level Zero directly.
struct ZeLoader {
  decltype(&::zeModuleCreate) zeModuleCreate = ::zeModuleCreate;
  decltype(&::zeModuleDestroy) zeModuleDestroy = ::zeModuleDestroy;
  decltype(&::zeModuleBuildLogGetString) zeModuleBuildLogGetString =
      ::zeModuleBuildLogGetString;
  decltype(&::zeModuleBuildLogDestroy) zeModuleBuildLogDestroy =
      ::zeModuleBuildLogDestroy;
  decltype(&::zeKernelCreate) zeKernelCreate = ::zeKernelCreate;
  decltype(&::zeKernelDestroy) zeKernelDestroy = ::zeKernelDestroy;
  decltype(&::zeKernelGetProperties) zeKernelGetProperties =
      ::zeKernelGetProperties;
};

// Generated code launches with CUDA's launchKernel signature, which carries no
// argument types, so loadKernel binds them to the kernel.
struct XpuKernel {
  torch::inductor::xpu::LoadedKernel loaded;
  std::string argTypes;
  bool bindLocal;
};

inline std::unique_ptr<XpuKernel> loadXpuKernel(
    const uint8_t* binaryPtr,
    size_t binarySize,
    bool isSpirv,
    const std::string& funcName,
    uint32_t sharedMemBytes,
    const char* argTypes) {
  namespace xpu = torch::inductor::xpu;
  const ZeLoader ze;
  const sycl::device& device =
      c10::xpu::get_raw_device(c10::xpu::current_device());
  const sycl::context& context = c10::xpu::get_device_context();
  auto module = xpu::createModule(
      ze,
      binaryPtr,
      binarySize,
      isSpirv ? ZE_MODULE_FORMAT_IL_SPIRV : ZE_MODULE_FORMAT_NATIVE,
      device,
      context);
  uint32_t nSpills = 0;
  auto loaded = xpu::createKernel(
      ze, std::move(module), funcName.c_str(), context, nSpills);
  // Decided once: all XPU devices share one Level Zero platform and driver.
  static const bool eventlessSubmit = xpu::useEventlessSubmit(device);
  loaded.eventlessSubmit = eventlessSubmit;

  const auto numParams = static_cast<uint32_t>(std::strlen(argTypes));
  const auto bindLocal = xpu::bindLocalArg(loaded, numParams, sharedMemBytes);
  AOTI_RUNTIME_CHECK(
      bindLocal.has_value(),
      "Kernel argument count mismatch: " + funcName + " expects " +
          std::to_string(loaded.numArgs) + " arguments, generated code has " +
          std::to_string(numParams) + " scalar/pointer arguments");
  return std::make_unique<XpuKernel>(
      XpuKernel{std::move(loaded), argTypes, *bindLocal});
}

} // namespace torch::aot_inductor

// GPU Cpp Wrapper API
[[maybe_unused]] static std::unique_ptr<torch::aot_inductor::XpuKernel>
loadKernel(
    std::string filePath,
    const std::string& funcName,
    uint32_t sharedMemBytes,
    const char* argTypes,
    const std::optional<std::string>& binDir = std::nullopt) {
  if (binDir) {
    std::filesystem::path p1{*binDir};
    std::filesystem::path p2{filePath};
    filePath = (p1 / p2.filename()).string();
  }

  std::ifstream IFS(filePath.c_str(), std::ios::binary);
  std::ostringstream OSS;
  OSS << IFS.rdbuf();
  std::string data(std::move(OSS).str());

  bool isSpirv = filePath.size() >= 4 &&
      filePath.compare(filePath.size() - 4, 4, ".spv") == 0;
  return torch::aot_inductor::loadXpuKernel(
      reinterpret_cast<const uint8_t*>(data.c_str()),
      data.size(),
      isSpirv,
      funcName,
      sharedMemBytes,
      argTypes);
}

// GPU Cpp Wrapper API
[[maybe_unused]] static std::unique_ptr<torch::aot_inductor::XpuKernel>
loadKernel(
    const void* start,
    const void* end,
    const std::string& funcName,
    uint32_t sharedMemBytes,
    const char* argTypes,
    bool isSpirv) {
  size_t size = reinterpret_cast<const uint8_t*>(end) -
      reinterpret_cast<const uint8_t*>(start);
  return torch::aot_inductor::loadXpuKernel(
      reinterpret_cast<const uint8_t*>(start),
      size,
      isSpirv,
      funcName,
      sharedMemBytes,
      argTypes);
}

// GPU Cpp Wrapper API
[[maybe_unused]] static void launchKernel(
    const std::unique_ptr<torch::aot_inductor::XpuKernel>& kernel,
    uint32_t gridX,
    uint32_t gridY,
    uint32_t gridZ,
    uint32_t numWarps,
    uint32_t sharedMemory,
    void** params,
    sycl::queue* queuePtr) {
  torch::inductor::xpu::submitKernel(
      &kernel->loaded,
      gridX,
      gridY,
      gridZ,
      numWarps,
      sharedMemory,
      kernel->argTypes.c_str(),
      static_cast<uint32_t>(kernel->argTypes.size()),
      [params](uint32_t i) { return params[i]; },
      queuePtr,
      kernel->bindLocal);
}
#endif
