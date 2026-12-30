#include <c10/util/error.h>
#include <c10/util/thread_name.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/multiprocessing/init.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/python_strings.h>

#include <initializer_list>

#if defined(__linux__)
#include <sys/prctl.h>
#endif

#define SYSASSERT(rv, ...) \
  TORCH_CHECK((rv) >= 0, ##__VA_ARGS__, ": ", c10::utils::str_error(errno))

namespace torch::multiprocessing {

namespace {

PyObject* multiprocessing_init(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  auto multiprocessing_module =
      THPObjectPtr(PyImport_ImportModule("torch.multiprocessing"));
  TORCH_CHECK_PYTHON(multiprocessing_module);

  auto module = py::handle(multiprocessing_module).cast<py::module>();

  module.def("_prctl_pr_set_pdeathsig", [](int signal) {
#if defined(__linux__)
    auto rv = prctl(PR_SET_PDEATHSIG, signal);
    SYSASSERT(rv, "prctl");
#endif
  });

  Py_RETURN_TRUE;
}

PyObject* set_thread_name(PyObject* /*_unused*/, PyObject* arg) {
  TORCH_CHECK(THPUtils_checkString(arg), "invalid argument to setDevice");

  auto name = THPUtils_unpackString(arg);
  c10::setThreadName(name);

  Py_RETURN_TRUE;
}

PyObject* get_thread_name(PyObject* /*_unused*/, PyObject* /*noargs*/) {
  return THPUtils_packString(c10::getThreadName());
}

} // namespace

// multiprocessing methods on torch._C
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
static std::initializer_list<PyMethodDef> methods = {
    {
        .ml_name = "_multiprocessing_init",
        .ml_meth = multiprocessing_init,
        .ml_flags = METH_NOARGS,
        .ml_doc = nullptr,
    },
    {
        .ml_name = "_set_thread_name",
        .ml_meth = set_thread_name,
        .ml_flags = METH_O,
        .ml_doc = nullptr,
    },
    {
        .ml_name = "_get_thread_name",
        .ml_meth = get_thread_name,
        .ml_flags = METH_NOARGS,
        .ml_doc = nullptr,
    },
    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr},
};

const PyMethodDef* python_functions() {
  return std::data(methods);
}

} // namespace torch::multiprocessing
