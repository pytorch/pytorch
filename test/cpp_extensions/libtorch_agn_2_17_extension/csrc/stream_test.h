#pragma once

#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/util/Exception.h>

#include <optional>

template <typename DeviceStream>
void check_stream_conversions(
    const DeviceStream& device_stream,
    torch::headeronly::DeviceType expected_type,
    std::optional<void*> native_handle = std::nullopt) {
  STD_TORCH_CHECK(device_stream.device_type() == expected_type);
  const auto generic = device_stream.unwrap();
  STD_TORCH_CHECK(generic.id() == device_stream.id());
  STD_TORCH_CHECK(generic.device_type() == expected_type);
  if (native_handle.has_value()) {
    STD_TORCH_CHECK(generic.nativeHandle() == *native_handle);
  }
}
