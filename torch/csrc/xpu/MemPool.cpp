#include <torch/csrc/python_headers.h>

#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/pybind.h>

#include <ATen/xpu/MemPool.h>
#include <c10/xpu/XPUCachingAllocator.h>

template <typename T>
using shared_ptr_class_ = py::class_<T, std::shared_ptr<T>>;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void THXPMemPool_init(PyObject* module) {
  auto torch_C_m = py::handle(module).cast<py::module>();
  // Use _XPUMemPool instead of _MemPool to avoid naming conflict with CUDA
  // backend. Python user API remains torch.xpu.MemPool unchanged.
  shared_ptr_class_<::at::xpu::MemPool>(torch_C_m, "_XPUMemPool")
      .def(py::init(
          [](std::shared_ptr<c10::xpu::XPUCachingAllocator::XPUAllocator>
                 allocator,
             bool is_user_created,
             bool use_on_oom,
             bool no_split) {
            torch::utils::device_lazy_init(at::kXPU);
            // Creating a pool takes the allocator mutex. Do not hold the GIL
            // while waiting for it: a thread destroying a pool may hold the
            // mutex and need the GIL for the GPU trace hook.
            py::gil_scoped_release no_gil;
            return std::shared_ptr<::at::xpu::MemPool>(
                new ::at::xpu::MemPool(
                    std::move(allocator),
                    is_user_created,
                    use_on_oom,
                    no_split),
                torch::impl::destroy_without_gil<::at::xpu::MemPool>);
          }))
      .def_property_readonly("id", &::at::xpu::MemPool::id)
      .def(
          "use_count",
          &::at::xpu::MemPool::use_count,
          py::call_guard<py::gil_scoped_release>());
}
