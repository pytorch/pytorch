#pragma once

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>

#include <tuple>

using torch::stable::accelerator::getCurrentStream;
using torch::stable::accelerator::Stream;
using torch::stable::Tensor;

template <typename DeviceStream>
DeviceStream current_device_stream(const Tensor& input) {
  return DeviceStream(getCurrentStream(input.get_device_index()));
}

template <typename DeviceStream>
int64_t current_stream_id(Tensor input) {
  return current_device_stream<DeviceStream>(input).id();
}

template <typename DeviceStream>
torch::stable::Device current_stream_device(Tensor input) {
  return current_device_stream<DeviceStream>(input).device();
}

template <typename DeviceStream>
torch::stable::Device current_stream_device_type(Tensor input) {
  return torch::stable::Device(current_device_stream<DeviceStream>(input).device_type());
}

template <typename DeviceStream>
int32_t current_stream_device_index(Tensor input) {
  return current_device_stream<DeviceStream>(input).device_index();
}

template <typename DeviceStream>
std::tuple<int64_t, int64_t> current_stream_unwrap(Tensor input) {
  const auto stream = current_device_stream<DeviceStream>(input);
  const Stream implicit = stream;
  return {stream.unwrap().id(), implicit.id()};
}

template <typename DeviceStream>
void construct_stream_from_cpu(Tensor) {
  StreamHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_get_new_stream(aoti_torch_device_type_cpu(), -1, 0, &handle));
  (void)DeviceStream{Stream(handle)};
}

template <typename DeviceStream>
std::tuple<bool, bool> compare_current_streams(
    int32_t left_device,
    int32_t right_device) {
  const DeviceStream left(getCurrentStream(left_device));
  const DeviceStream right(getCurrentStream(right_device));
  return {left == right, left != right};
}
