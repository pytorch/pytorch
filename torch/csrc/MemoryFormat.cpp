#include <torch/csrc/MemoryFormat.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/refcount_contention.h>

#include <cstring>
#include <string>

PyObject* THPMemoryFormat_New(
    at::MemoryFormat memory_format,
    const std::string& name) {
  auto type = &THPMemoryFormatType;
  auto self = THPObjectPtr{type->tp_alloc(type, 0)};
  TORCH_CHECK_PYTHON(self);
  auto self_ = reinterpret_cast<THPMemoryFormat*>(self.get());
  self_->memory_format = memory_format;
  std::strncpy(self_->name, name.c_str(), MEMORY_FORMAT_NAME_LEN);
  self_->name[MEMORY_FORMAT_NAME_LEN] = '\0';
  torch::utils::set_immortal_if_possible(self.get());
  return self.release();
}

static PyObject* THPMemoryFormat_repr(THPMemoryFormat* self) {
  return THPUtils_packString(self->name);
}

static PyObject* THPMemoryFormat_reduce(PyObject* _self, PyObject* /*noargs*/) {
  auto* self = reinterpret_cast<THPMemoryFormat*>(_self);
  return THPUtils_packString(self->name);
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,cppcoreguidelines-avoid-non-const-global-variables,modernize-avoid-c-arrays)
static PyMethodDef THPMemoryFormat_methods[] = {
    {.ml_name = "__reduce__",
     .ml_meth = THPMemoryFormat_reduce,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr} /* Sentinel */
};

PyTypeObject THPMemoryFormatType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.memory_format", /* tp_name */
    .tp_basicsize = sizeof(THPMemoryFormat), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = nullptr, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPMemoryFormat_repr), /* tp_repr */
    .tp_as_number = nullptr, /* tp_as_number */
    .tp_as_sequence = nullptr, /* tp_as_sequence */
    .tp_as_mapping = nullptr, /* tp_as_mapping */
    .tp_hash = nullptr, /* tp_hash  */
    .tp_call = nullptr, /* tp_call */
    .tp_str = nullptr, /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    .tp_flags = Py_TPFLAGS_DEFAULT, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = nullptr, /* tp_richcompare */
    .tp_weaklistoffset = 0, /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = THPMemoryFormat_methods, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    .tp_getset = nullptr, /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = nullptr, /* tp_new */
};

void THPMemoryFormat_init(PyObject* module) {
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPMemoryFormatType) >= 0);
}
