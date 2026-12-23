#include <torch/csrc/distributed/ibverbs/python_ibverbs.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/distributed/ibverbs/IbVerbs.h>
#include <torch/csrc/utils/pybind.h>

namespace torch::distributed::ibverbs {

namespace {

py::handle ibverbsErrorType;

PyObject* ibverbs_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
#ifdef Py_GIL_DISABLED
  static PyMutex initMutex = {0};
  struct InitLock {
    InitLock() {
      PyMutex_Lock(&initMutex);
    }
    ~InitLock() {
      PyMutex_Unlock(&initMutex);
    }
  } lock;
#endif
  static bool initialized = false;
  if (initialized) {
    Py_RETURN_TRUE;
  }
  auto torch_C = py::module::import("torch._C");
  auto m = torch_C.def_submodule("_distributed_ibverbs", "ibverbs bindings");

  // OSError comes first, so that its constructor sets errno.
  py::tuple bases = py::make_tuple(
      py::handle(PyExc_OSError), py::handle(THPException_DistNetworkError));
  PyObject* exc = PyErr_NewExceptionWithDoc(
      "torch.distributed._ibverbs.IbVerbsError",
      "Raised when an ibverbs call fails; inherits OSError and carries errno.",
      bases.ptr(),
      nullptr);
  TORCH_CHECK_PYTHON(exc);
  ibverbsErrorType = exc;
  m.attr("IbVerbsError") = ibverbsErrorType;
  py::register_exception_translator([](std::exception_ptr p) {
    try {
      if (p) {
        std::rethrow_exception(p);
      }
    } catch (const IbVerbsError& e) {
      py::object args = py::make_tuple(e.errnum(), e.what_without_backtrace());
      PyErr_SetObject(ibverbsErrorType.ptr(), args.ptr());
    }
  });

  m.def(
       "is_available",
       &isAvailable,
       R"(Return ``True`` if ``libibverbs.so.1`` and its required symbols loaded.

Checks library loading only, not whether any RDMA device is present.)")
      .def(
          "unavailable_reason",
          &unavailableReason,
          R"(Return the reason ibverbs is unavailable, or ``""`` when available.)")
      .def(
          "has_dmabuf",
          &hasDmabuf,
          R"(Return ``True`` if ``ibv_reg_dmabuf_mr@IBVERBS_1.12`` resolved.

Checks symbol availability only; kernel and provider support are verified when
registering a DMA-BUF memory region.)");

  initialized = true;
  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*c-arrays*)
PyMethodDef methods[] = {
    {"_ibverbs_init", ibverbs_init, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

} // namespace

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::distributed::ibverbs
