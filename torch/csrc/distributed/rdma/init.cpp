#include <torch/csrc/distributed/rdma/rdma.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/rdma/Verbs.h>
#include <torch/csrc/utils/pybind.h>

namespace torch::distributed::rdma {

namespace {

py::handle rdmaErrorType;

PyObject* rdma_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  static bool initialized = false;
  if (initialized) {
    Py_RETURN_TRUE;
  }
  auto torch_C = py::module::import("torch._C");
  auto m = torch_C.def_submodule("_distributed_rdma", "RDMA verbs bindings");

  // OSError comes first, so that its constructor sets errno.
  py::tuple bases = py::make_tuple(
      py::handle(PyExc_OSError), py::handle(THPException_DistNetworkError));
  PyObject* exc = PyErr_NewException(
      "torch._C._distributed_rdma.RdmaError", bases.ptr(), nullptr);
  TORCH_CHECK_PYTHON(exc);
  rdmaErrorType = exc;
  m.attr("RdmaError") = rdmaErrorType;
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) {
        std::rethrow_exception(p);
      }
    } catch (const RdmaError& e) {
      py::object args = py::make_tuple(e.errnum(), e.what_without_backtrace());
      PyErr_SetObject(rdmaErrorType.ptr(), args.ptr());
    }
  });

  m.def("is_available", &isAvailable)
      .def("unavailable_reason", &unavailableReason)
      .def("has_dmabuf", &hasDmabuf);

  initialized = true;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*)
PyMethodDef methods[] = {
    {"_rdma_init", rdma_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::rdma
