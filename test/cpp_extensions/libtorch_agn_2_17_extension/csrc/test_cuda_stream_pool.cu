#include <torch/csrc/stable/cuda.h>
#include <torch/csrc/stable/library.h>

#include "stream_test.h"

namespace {
using torch::stable::cuda::CUDAStream;

template <typename Priority>
void* get_cuda_stream_from_pool(Priority priority, int32_t device_index) {
  return torch::stable::cuda::getStreamFromPool(priority, device_index);
}

void* current_cuda_stream_handle(int32_t device_index) {
  const CUDAStream stream(getCurrentStream(device_index));
  return stream.stream();
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("current_cuda_stream_handle(int device_index) -> int");
  m.def("compare_current_cuda_streams(int left_device, int right_device) -> (bool, bool)");
  m.def("get_cuda_stream_from_pool(bool is_high_priority, int device_index) -> int");
  m.def("get_cuda_stream_from_pool.priority(int priority, int device_index) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl("current_cuda_stream_handle", TORCH_BOX(&current_cuda_stream_handle));
  m.impl(
      "compare_current_cuda_streams",
      TORCH_BOX(&compare_current_streams<torch::stable::cuda::CUDAStream>));
  m.impl("get_cuda_stream_from_pool", TORCH_BOX(&get_cuda_stream_from_pool<bool>));
  m.impl("get_cuda_stream_from_pool.priority", TORCH_BOX(&get_cuda_stream_from_pool<int>));
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CUDA, m) {
  m.impl("current_stream_id", TORCH_BOX(&current_stream_id<CUDAStream>));
  m.impl("current_stream_device", TORCH_BOX(&current_stream_device<CUDAStream>));
  m.impl("current_stream_device_type", TORCH_BOX(&current_stream_device_type<CUDAStream>));
  m.impl("current_stream_device_index", TORCH_BOX(&current_stream_device_index<CUDAStream>));
  m.impl("current_stream_unwrap", TORCH_BOX(&current_stream_unwrap<CUDAStream>));
  m.impl("construct_stream_from_cpu", TORCH_BOX(&construct_stream_from_cpu<CUDAStream>));
}
