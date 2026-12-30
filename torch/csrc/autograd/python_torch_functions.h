#include <ATen/core/Tensor.h>
#include <Python.h>
#include <optional>

namespace torch::autograd {

extern PyObject* THPVariableFunctionsModule;

// Wrapper converts a raised TypeError into returning NotImplemented
// Used to implement binary arithmetic operators
template <PyObject* (*Func)(PyObject*, PyObject*, PyObject*)>
inline PyObject* TypeError_to_NotImplemented_(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  PyObject* ret = Func(self, args, kwargs);
  if (!ret && PyErr_ExceptionMatches(PyExc_TypeError)) {
    PyErr_Clear();
    ret = Py_NewRef(Py_NotImplemented);
  }
  return ret;
}

namespace impl {
std::optional<at::ScalarType> output_grad_dtype(const at::Tensor& t);
} // namespace impl

void initTorchFunctions(PyObject* module);

} // namespace torch::autograd
