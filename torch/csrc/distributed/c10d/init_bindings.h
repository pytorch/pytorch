#pragma once

#include <c10/util/intrusive_ptr.h>
#include <torch/csrc/distributed/c10d/py/IntrusivePtrNoGilDestructor.hpp>
#include <torch/csrc/utils/pybind.h>

// The torch._C._distributed_c10d bindings are split across init*.cpp so that
// they compile in parallel. c10d_init() in init.cpp calls these in order.

namespace torch::distributed::c10d {

template <typename T>
using shared_ptr_class_ = py::class_<T, std::shared_ptr<T>>;

template <typename T>
using intrusive_ptr_class_ = py::class_<T, c10::intrusive_ptr<T>>;

template <typename T>
using intrusive_ptr_no_gil_destructor_class_ =
    py::class_<T, IntrusivePtrNoGilDestructor<T>>;

template <typename T, typename Trampoline>
using intrusive_ptr_no_gil_destructor_trampoline_class_ =
    py::class_<T, IntrusivePtrNoGilDestructor<T>, Trampoline>;

// pybind11 init factory that releases the GIL during construction and routes
// Python subclasses through the Trampoline so overridden methods dispatch back
// into Python. It uses the two-callback factory form: the first callback builds
// a plain T, the second builds the Trampoline (needed when a Python subclass is
// constructed). A local gil_scoped_release is used rather than a call_guard,
// which is not safe in init. https://github.com/pybind/pybind11/issues/5473
template <typename T, typename Trampoline, typename... Args>
auto init_nogil() {
  return py::init(
      [](Args... args) {
        py::gil_scoped_release nogil{};
        return c10::make_intrusive<T>(std::forward<Args>(args)...);
      },
      [](Args... args) -> c10::intrusive_ptr<T> {
        py::gil_scoped_release nogil{};
        return c10::make_intrusive<Trampoline>(std::forward<Args>(args)...);
      });
}

void initStoreAndProcessGroupBindings(py::module& module);
// Returns the Backend class, which initWorkBindings uses as a base class.
py::object initBackendBindings(py::module& module);
void initWorkBindings(py::module& module, const py::object& backend);

} // namespace torch::distributed::c10d
