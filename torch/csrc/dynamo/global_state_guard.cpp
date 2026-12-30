#define PY_SSIZE_T_CLEAN
#include <torch/csrc/dynamo/global_state_guard.h>

#include <c10/util/Exception.h>
#include <nlohmann/json.hpp>

namespace torch::dynamo {

static int GlobalStateGuard_init(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  self->init();
  return 0;
}

static PyObject* GlobalStateGuard_check(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  if (self->check()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
}

static PyObject* GlobalStateGuard_reason(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  return PyUnicode_FromString(self->reason().c_str());
}

static PyObject* GlobalStateGuard_dump(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  return PyUnicode_FromString(nlohmann::json(*self).dump().c_str());
}

static PyObject* GlobalStateGuard_load(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  char* json = nullptr;
  TORCH_CHECK(
      PyArg_ParseTuple(args, "s", &json), "Cannot parse as json string.");
  nlohmann::json::parse(json).get_to(*self);
  Py_RETURN_NONE;
}

// NOLINTNEXTLINE(*array*)
static PyMethodDef GlobalStateGuard_methods[] = {
    {.ml_name = "check",
     .ml_meth = (PyCFunction)(void (*)())GlobalStateGuard_check,
     .ml_flags = METH_NOARGS,
     .ml_doc = "Return true if global state was the same as at creation time"},
    {.ml_name = "reason",
     .ml_meth = (PyCFunction)(void (*)())GlobalStateGuard_reason,
     .ml_flags = METH_NOARGS,
     .ml_doc = "Return string reason for guard check failing"},
    {.ml_name = "__getstate__",
     .ml_meth = (PyCFunction)(void (*)())GlobalStateGuard_dump,
     .ml_flags = METH_NOARGS,
     .ml_doc = "Return serialized json format"},
    {.ml_name = "__setstate__",
     .ml_meth = (PyCFunction)(void (*)())GlobalStateGuard_load,
     .ml_flags = METH_VARARGS,
     .ml_doc = "Parse serialized json format"},
    {.ml_name = nullptr}};
PyTypeObject GlobalStateGuardType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
};

bool add_global_state_guard_type(PyObject* module) {
  GlobalStateGuardType.tp_name = "torch._C._dynamo.guards.GlobalStateGuard";
  GlobalStateGuardType.tp_basicsize = sizeof(GlobalStateGuard);
  GlobalStateGuardType.tp_itemsize = 0;
  GlobalStateGuardType.tp_flags = Py_TPFLAGS_DEFAULT;
  GlobalStateGuardType.tp_doc = "Guard on PyTorch global flags such as no_grad";
  GlobalStateGuardType.tp_methods = GlobalStateGuard_methods;
  GlobalStateGuardType.tp_init = (initproc)GlobalStateGuard_init;
  GlobalStateGuardType.tp_new = PyType_GenericNew;

  if (PyType_Ready(&GlobalStateGuardType) < 0)
    return false;

  Py_INCREF(&GlobalStateGuardType);
  if (PyModule_AddObject(
          module, "GlobalStateGuard", (PyObject*)&GlobalStateGuardType) < 0) {
    Py_DECREF(&GlobalStateGuardType);
    return false;
  }
  return true;
}

} // namespace torch::dynamo
