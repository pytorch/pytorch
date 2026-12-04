#include <torch/csrc/stable/cuda.h>
#include <torch/csrc/stable/library.h>

#include "stream_test.h"

namespace {
template <typename Priority>
void* get_cuda_stream_from_pool(Priority priority, int32_t device_index) {
  const auto cuda_stream =
      torch::stable::cuda::getStreamFromPool(priority, device_index);
  cudaStream_t handle = cuda_stream;
  STD_TORCH_CHECK(handle == cuda_stream.stream());
  check_stream_conversions(
      cuda_stream, torch::headeronly::DeviceType::CUDA, handle);
  const torch::stable::accelerator::Stream generic = cuda_stream;
  const torch::stable::cuda::CUDAStream rewrapped(generic);
  STD_TORCH_CHECK(rewrapped.stream() == handle);
  return handle;
}
} // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("compare_current_cuda_streams(int left_device, int right_device) -> (bool, bool)");
  m.def("get_cuda_stream_from_pool(bool is_high_priority, int device_index) -> int");
  m.def("get_cuda_stream_from_pool.priority(int priority, int device_index) -> int");
}

STABLE_TORCH_LIBRARY_IMPL(STABLE_LIB_NAME, CompositeExplicitAutograd, m) {
  m.impl(
      "compare_current_cuda_streams",
      TORCH_BOX(&compare_current_streams<torch::stable::cuda::CUDAStream>));
  m.impl("get_cuda_stream_from_pool", TORCH_BOX(&get_cuda_stream_from_pool<bool>));
  m.impl("get_cuda_stream_from_pool.priority", TORCH_BOX(&get_cuda_stream_from_pool<int>));
}
