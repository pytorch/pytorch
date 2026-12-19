#include <torch/csrc/python_headers.h>

#include <pybind11/chrono.h>
#include <pybind11/stl.h>

#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/pybind.h>

#ifdef USE_ROCM
#include <ATen/cuda/CUDAContextLight.h>
#endif
#include <ATen/cuda/CUDAGraph.h>

// Cargo culted partially from csrc/distributed/c10d/init.cpp
// and partially from csrc/cuda/Stream.cpp.
// THCPStream_init is also declared at global scope.

// Because THCPGraph_init is forward declared in the only consumer
// (csrc/Module.cpp) I don't think we need a Graph.h.

template <typename T>
using shared_ptr_class_ = py::class_<T, std::shared_ptr<T>>;

void THCPGraph_init(PyObject* module) {
  // Pybind11 patch notes say "py::module_" is more up-to-date syntax,
  // but CI linter and some builds prefer "module".
  auto torch_C_m = py::handle(module).cast<py::module>();

  torch_C_m.def("_graph_pool_handle", &::at::cuda::graph_pool_handle);
#if defined(USE_ROCM)
  torch_C_m.def(
      "_cuda_prepareCublasLtHandlesForCapture",
      [](const std::vector<c10::Stream>& streams) {
        at::cuda::prepareCublasLtHandlesForCapture(streams);
      },
      py::call_guard<py::gil_scoped_release>());
#else
  torch_C_m.attr("_cuda_graph_fill_block_size") =
      ::at::cuda::kGraphFillBlockSize;
  torch_C_m.attr("_cuda_graph_memcpy_block_size") =
      ::at::cuda::kGraphMemcpyBlockSize;
  torch_C_m.attr("_cuda_graph_memcpy_bulk_shift") =
      ::at::cuda::kGraphMemcpyBulkShift;
#endif
  torch_C_m.def(
      "_cuda_get_graph_fill_kernel",
      [](c10::DeviceIndex device) -> uintptr_t {
#if !defined(USE_ROCM)
        return reinterpret_cast<uintptr_t>(
            ::at::cuda::get_graph_fill_kernel(device));
#else
        TORCH_CHECK(
            false,
            "_cuda_get_graph_fill_kernel is only supported on Nvidia CUDA");
#endif
      },
      py::arg("device"),
      py::call_guard<py::gil_scoped_release>());
  torch_C_m.def(
      "_cuda_get_graph_memcpy_kernels",
      [](c10::DeviceIndex device)
          -> std::tuple<uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t> {
#if !defined(USE_ROCM)
        auto k = ::at::cuda::get_graph_memcpy_kernels(device);
        return std::make_tuple(
            reinterpret_cast<uintptr_t>(k.small_1b),
            reinterpret_cast<uintptr_t>(k.small_4b),
            reinterpret_cast<uintptr_t>(k.small_16b),
            reinterpret_cast<uintptr_t>(k.aligned_128b),
            reinterpret_cast<uintptr_t>(k.misaligned_128b));
#else
        TORCH_CHECK(
            false,
            "_cuda_get_graph_memcpy_kernels is only supported on Nvidia CUDA");
#endif
      },
      py::arg("device"),
      py::call_guard<py::gil_scoped_release>());

  shared_ptr_class_<::at::cuda::CUDAGraph>(torch_C_m, "_CUDAGraph")
      .def(
          py::init<bool, int64_t>(),
          py::arg("keep_graph") = false,
          py::arg("num_rng_states") = 8)
      .def(
          "capture_begin",
          [](::at::cuda::CUDAGraph& self,
             std::optional<c10::cuda::MempoolId_t> pool_opt,
             const std::string& capture_error_mode) {
            cudaStreamCaptureMode capture_mode{};
            c10::cuda::MempoolId_t pool = pool_opt.has_value()
                ? pool_opt.value()
                : c10::cuda::MempoolId_t{0, 0};
            if (capture_error_mode == "global") {
              capture_mode = cudaStreamCaptureModeGlobal;
            } else if (capture_error_mode == "thread_local") {
              capture_mode = cudaStreamCaptureModeThreadLocal;
            } else if (capture_error_mode == "relaxed") {
              capture_mode = cudaStreamCaptureModeRelaxed;
            } else {
              TORCH_CHECK(
                  false,
                  "Unknown capture error mode. Expected `global`, `thread_local`, or `relaxed`, got ",
                  capture_error_mode);
            }
            return self.capture_begin(pool, capture_mode);
          },
          py::arg("pool"),
          py::arg("capture_error_mode"),
          py::call_guard<py::gil_scoped_release>())
      .def(
          "capture_end",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::capture_end))
      .def(
          "capture_end_pre",
          torch::wrap_pybind_function_no_gil(
              &at::cuda::CUDAGraph::capture_end_pre))
      .def(
          "capture_end_post",
          torch::wrap_pybind_function_no_gil(
              &at::cuda::CUDAGraph::capture_end_post))
      .def(
          "instantiate",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::instantiate))
      .def_property_readonly(
          "_has_graph_exec", &at::cuda::CUDAGraph::has_graph_exec)
      .def(
          "register_generator_state",
          [](::at::cuda::CUDAGraph& self, py::handle /*raw_generator*/) {
            TORCH_WARN_DEPRECATION(
                "CUDAGraph.register_generator_state() is deprecated, and will be removed in a future PyTorch release. It is now a no-op and can be safely removed from your code.");
          },
          py::arg("generator"))
      .def(
          "replay",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::replay))
      .def(
          "_get_rng_state_buffers",
          torch::wrap_pybind_function(
              &at::cuda::CUDAGraph::get_rng_state_buffers))
      .def(
          "reset",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::reset))
      .def(
          "pool",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::pool))
      .def(
          "pools",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::pools))
      .def(
          "_retain_pool",
          torch::wrap_pybind_function_no_gil(&at::cuda::CUDAGraph::retain_pool))
      .def(
          "enable_debug_mode",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::enable_debug_mode))
      .def(
          "raw_cuda_graph",
          [](::at::cuda::CUDAGraph& self) {
            cudaGraph_t graph = self.raw_cuda_graph();
            // We return a raw int here, since otherwise pybind11 will
            // try to return the underlying struct of cudaGraph_t
            // points to, which is opaque and therefore causes a
            // compile error.
            return reinterpret_cast<uintptr_t>(graph);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "raw_cuda_graph_exec",
          [](::at::cuda::CUDAGraph& self) {
            cudaGraphExec_t graph_exec = self.raw_cuda_graph_exec();
            // We return a raw int here, since otherwise pybind11 will
            // try to return the underlying struct of cudaGraphExec_t
            // points to, which is opaque and therefore causes a
            // compile error.
            return reinterpret_cast<uintptr_t>(graph_exec);
          },
          py::call_guard<py::gil_scoped_release>())
      .def(
          "set_raw_cuda_graph_exec",
          [](::at::cuda::CUDAGraph& self, uintptr_t graph_exec) {
            self.set_raw_cuda_graph_exec(
                reinterpret_cast<cudaGraphExec_t>(graph_exec));
          },
          py::arg("graph_exec"),
          py::call_guard<py::gil_scoped_release>())
      .def_static(
          "get_currently_capturing_graph",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::get_currently_capturing_graph),
          py::return_value_policy::reference)
      .def(
          "begin_capture_to_if_node",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::begin_capture_to_if_node),
          py::arg("scalar_cuda_pred_tensor"))
      .def(
          "begin_capture_to_while_node",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::begin_capture_to_while_node),
          py::arg("scalar_cuda_pred_tensor"))
      .def(
          "end_capture_to_conditional_node",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::end_capture_to_conditional_node))
      .def(
          "set_conditional_handle_for_current_node",
          torch::wrap_pybind_function_no_gil(
              &::at::cuda::CUDAGraph::set_conditional_handle_for_current_node),
          py::arg("scalar_cuda_pred_tensor"));
}
