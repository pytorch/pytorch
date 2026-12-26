#include <torch/csrc/python_headers.h>

#include <torch/csrc/PyInterpreter.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/pybind.h>

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/MemPool.h>
#include <c10/core/SafePyObject.h>
#include <c10/cuda/CUDACachingAllocator.h>

template <typename T>
using shared_ptr_class_ = py::class_<T, std::shared_ptr<T>>;

namespace {

// The callbacks of HostMemPool.from_py_allocator. As callPythonAllocator and
// callPythonDeallocator (Module.cpp), skips Python once finalization starts.
struct PythonHostMemPoolAllocator final : at::HostMemPoolAllocator {
  PythonHostMemPoolAllocator(py::function alloc_fn, py::function free_fn)
      : alloc_fn_(alloc_fn.release().ptr(), getPyInterpreter()),
        free_fn_(free_fn.release().ptr(), getPyInterpreter()) {}

  void* allocate(size_t size) override {
    if (!Py_IsInitialized() || Py_IsFinalizing()) {
      return nullptr;
    }
    py::gil_scoped_acquire gil;
    py::object result = py::handle(alloc_fn_.ptr(getPyInterpreter()))(size);
    return result.is_none() ? nullptr
                            : reinterpret_cast<void*>(result.cast<uintptr_t>());
  }

  void free(void* ptr, size_t size) noexcept override {
    if (!Py_IsInitialized() || Py_IsFinalizing()) {
      return; // leaked
    }
    try {
      py::gil_scoped_acquire gil;
      try {
        py::handle(free_fn_.ptr(getPyInterpreter()))(
            reinterpret_cast<uintptr_t>(ptr), size);
      } catch (const std::exception& e) {
        // While the GIL is held, which formatting a Python error needs.
        TORCH_WARN("HostMemPool free_fn failed for ", ptr, ": ", e.what());
      }
    } catch (...) {
      TORCH_WARN("HostMemPool free_fn failed for ", ptr);
    }
  }

  c10::SafePyObject alloc_fn_;
  c10::SafePyObject free_fn_;
};

} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage)
void THCPMemPool_init(PyObject* module) {
  auto torch_C_m = py::handle(module).cast<py::module>();
  shared_ptr_class_<::at::cuda::MemPool>(torch_C_m, "_MemPool")
      .def(py::init(
          [](std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
                 allocator,
             bool is_user_created,
             bool use_on_oom,
             bool no_split) {
            torch::utils::device_lazy_init(at::kCUDA);
            return std::shared_ptr<::at::cuda::MemPool>(
                new ::at::cuda::MemPool(
                    std::move(allocator),
                    is_user_created,
                    use_on_oom,
                    no_split),
                torch::impl::destroy_without_gil<::at::cuda::MemPool>);
          }))
      .def_property_readonly("id", &::at::cuda::MemPool::id)
      .def_property_readonly(
          "allocator_device", &::at::cuda::MemPool::allocator_device)
      .def("use_count", &::at::cuda::MemPool::use_count);
  // Destroying a pool frees its cached blocks, and cudaFreeHost waits for the
  // GPU. Creating and querying it take allocator locks. Do not hold the GIL.
  shared_ptr_class_<::at::cuda::HostMemPool>(torch_C_m, "_HostMemPool")
      .def(
          py::init([](std::optional<py::function> alloc_fn,
                      std::optional<py::function> free_fn) {
            TORCH_CHECK(
                alloc_fn.has_value() == free_fn.has_value(),
                "alloc_fn and free_fn must be given together");
            std::shared_ptr<at::HostMemPoolAllocator> allocator;
            if (alloc_fn) {
              allocator = std::make_shared<PythonHostMemPoolAllocator>(
                  std::move(*alloc_fn), std::move(*free_fn));
            }
            std::shared_ptr<::at::cuda::HostMemPool> pool;
            {
              py::gil_scoped_release no_gil;
              pool = std::shared_ptr<::at::cuda::HostMemPool>(
                  new ::at::cuda::HostMemPool(std::move(allocator)),
                  torch::impl::destroy_without_gil<::at::cuda::HostMemPool>);
            }
            return pool;
          }),
          py::arg("alloc_fn") = py::none(),
          py::arg("free_fn") = py::none())
      .def_property_readonly("id", &::at::cuda::HostMemPool::id)
      .def(
          "use_count",
          &::at::cuda::HostMemPool::use_count,
          py::call_guard<py::gil_scoped_release>());
}
