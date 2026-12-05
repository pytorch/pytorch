#include <torch/csrc/stable/library.h>

// The input tensor selects the CUDA or XPU implementation and its device index.
STABLE_TORCH_LIBRARY_FRAGMENT(STABLE_LIB_NAME, m) {
  m.def("current_stream_id(Tensor input) -> int");
  m.def("current_stream_device(Tensor input) -> Device");
  m.def("current_stream_device_type(Tensor input) -> Device");
  m.def("current_stream_device_index(Tensor input) -> int");
  m.def("current_stream_unwrap(Tensor input) -> (int, int)");
  m.def("construct_stream_from_cpu(Tensor input) -> ()");
}
