#pragma once

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/core/DeviceType.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/Exception.h>

#include <string>

HIDDEN_NAMESPACE_BEGIN(torch, stable, detail)

inline torch::headeronly::DeviceType device_type_from_shim(int32_t value) {
  using torch::headeronly::DeviceType;
  if (value == aoti_torch_device_type_cpu()) {
    return DeviceType::CPU;
  } else if (value == aoti_torch_device_type_cuda()) {
    return DeviceType::CUDA;
  } else if (value == aoti_torch_device_type_meta()) {
    return DeviceType::Meta;
  } else if (value == aoti_torch_device_type_xpu()) {
    return DeviceType::XPU;
  } else if (value == aoti_torch_device_type_mps()) {
    return DeviceType::MPS;
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  } else if (value == aoti_torch_device_type_mtia()) {
    return DeviceType::MTIA;
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
  } else if (value == aoti_torch_device_type_privateuse1()) {
    return DeviceType::PrivateUse1;
  }
  STD_TORCH_CHECK(
      false,
      "Not yet supported DeviceType ",
      std::to_string(value),
      ", please file an issue describing your use case.");
}

HIDDEN_NAMESPACE_END(torch, stable, detail)
