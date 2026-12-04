#pragma once

#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/util/Exception.h>

#include <optional>
#include <tuple>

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

template <typename DeviceStream>
std::tuple<bool, bool> compare_current_streams(
    int32_t left_device,
    int32_t right_device) {
  using torch::stable::accelerator::getCurrentStream;
  const DeviceStream left(getCurrentStream(left_device));
  const DeviceStream right(getCurrentStream(right_device));
  return {left == right, left != right};
}
