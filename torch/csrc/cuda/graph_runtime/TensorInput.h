#pragma once

#include <torch/csrc/autograd/python_variable.h>

#include <algorithm>
#include <array>
#include <vector>

namespace torch::cuda::graph_runtime {

class TensorInputGuard {
 public:
  bool check(PyObject* value) {
    if (THPVariable_CheckExact(value)) {
      return true;
    }
    auto* type = Py_TYPE(value);
    auto* parameter = reinterpret_cast<PyTypeObject*>(ParameterClass);
    if (!PyType_IsSubtype(type, parameter) ||
        THPVariable_Unpack(value).unsafeGetTensorImpl()->is_python_dispatch()) {
      return false;
    }
    auto dictionary = py::reinterpret_steal<py::object>(
        PyObject_GenericGetDict(value, nullptr));
    if (!dictionary) {
      throw py::error_already_set();
    }
    for (const char* name : attributes_) {
      if (PyDict_GetItemString(dictionary.ptr(), name)) {
        return false;
      }
    }
    if (std::find(parameters_.begin(), parameters_.end(), type) !=
        parameters_.end()) {
      return true;
    }
    if (Py_TYPE(type) != Py_TYPE(parameter) ||
        type->tp_getattro != parameter->tp_getattro) {
      return false;
    }
    auto lookup = [](PyTypeObject* owner, const char* name) -> PyObject* {
      for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(owner->tp_mro); ++i) {
        auto* base =
            reinterpret_cast<PyTypeObject*>(PyTuple_GET_ITEM(owner->tp_mro, i));
#if PY_VERSION_HEX >= 0x030C0000
        auto dictionary =
            py::reinterpret_steal<py::object>(PyType_GetDict(base));
#else
        auto dictionary = py::reinterpret_borrow<py::object>(base->tp_dict);
#endif
        if (!dictionary) {
          throw py::error_already_set();
        }
        if (PyObject* member = PyDict_GetItemString(dictionary.ptr(), name)) {
          return member;
        }
      }
      return nullptr;
    };
    for (const char* name : attributes_) {
      if (lookup(type, name) != lookup(parameter, name)) {
        return false;
      }
    }
    parameters_.push_back(type);
    return true;
  }

 private:
  static constexpr std::array attributes_ = {
      "__torch_function__",
      "__torch_dispatch__",
      "__getattribute__",
      "__getattr__",
      "dtype",
      "device",
      "layout",
      "shape",
      "ndim",
      "size",
      "stride",
      "storage_offset",
      "requires_grad",
      "is_conj",
      "is_neg",
      "is_cuda",
      "is_pinned",
      "untyped_storage",
      "storage",
      "data_ptr",
      "dim",
      "numel",
      "element_size",
      "nbytes",
      "detach",
      "resolve_conj",
      "resolve_neg",
      "reshape",
      "view"};
  // Keep type validation local to one call so class mutations are rechecked.
  std::vector<PyTypeObject*> parameters_;
};

} // namespace torch::cuda::graph_runtime
