#include <torch/csrc/Dtype.h>

#include <c10/core/ScalarType.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/refcount_contention.h>
#include <cstring>

PyObject* THPDtype_New(at::ScalarType scalar_type, const std::string& name) {
  AT_ASSERT(name.length() < DTYPE_NAME_LEN);
  auto type = &THPDtypeType;
  auto self = THPObjectPtr{type->tp_alloc(type, 0)};
  TORCH_CHECK_PYTHON(self);
  auto self_ = reinterpret_cast<THPDtype*>(self.get());
  self_->scalar_type = scalar_type;
  std::strncpy(self_->name, name.c_str(), DTYPE_NAME_LEN);
  torch::utils::set_immortal_if_possible(self.get());
  return self.release();
}

static PyObject* THPDtype_is_floating_point(
    THPDtype* self,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  if (at::isFloatingType(self->scalar_type)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_itemsize(THPDtype* self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  return THPUtils_packUInt64(
      scalarTypeToTypeMeta(self->scalar_type).itemsize());
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_is_complex(THPDtype* self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  if (at::isComplexType(self->scalar_type)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_is_signed(THPDtype* self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  if (at::isSignedType(self->scalar_type)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_abbr(THPDtype* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto abbr = c10::getScalarTypeAbbr(self->scalar_type);
  return PyUnicode_FromStringAndSize(
      abbr.data(), static_cast<Py_ssize_t>(abbr.size()));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_reduce(PyObject* _self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  /*
   * For singletons, a string is returned. The string should be interpreted
   * as the name of a global variable.
   */
  auto self = reinterpret_cast<THPDtype*>(_self);
  return THPUtils_packString(self->name);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_to_real(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto* self = reinterpret_cast<THPDtype*>(_self);
  auto scalar_type = self->scalar_type;
  if (!at::isFloatingType(self->scalar_type)) {
    scalar_type = at::toRealValueType(self->scalar_type);
  }
  return Py_NewRef(torch::getTHPDtype(scalar_type));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDtype_to_complex(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto* self = reinterpret_cast<THPDtype*>(_self);
  auto scalar_type = self->scalar_type;
  if (!at::isComplexType(self->scalar_type)) {
    scalar_type = at::toComplexType(self->scalar_type);
  }
  return Py_NewRef(torch::getTHPDtype(scalar_type));
  END_HANDLE_TH_ERRORS
}

typedef PyObject* (*getter)(PyObject*, void*);

static const std::initializer_list<PyGetSetDef> THPDtype_properties = {
    {.name = "is_floating_point",
     .get = reinterpret_cast<getter>(THPDtype_is_floating_point),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "is_complex",
     .get = reinterpret_cast<getter>(THPDtype_is_complex),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "is_signed",
     .get = reinterpret_cast<getter>(THPDtype_is_signed),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "itemsize",
     .get = reinterpret_cast<getter>(THPDtype_itemsize),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "abbr",
     .get = reinterpret_cast<getter>(THPDtype_abbr),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

static const std::initializer_list<PyMethodDef> THPDtype_methods = {
    {.ml_name = "__reduce__",
     .ml_meth = THPDtype_reduce,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "to_real",
     .ml_meth = THPDtype_to_real,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "to_complex",
     .ml_meth = THPDtype_to_complex,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr} /* Sentinel */
};

static PyObject* THPDtype_repr(THPDtype* self) {
  return THPUtils_packString(std::string("torch.") + self->name);
}

PyTypeObject THPDtypeType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.dtype", /* tp_name */
    .tp_basicsize = sizeof(THPDtype), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = nullptr, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPDtype_repr), /* tp_repr */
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
    // NOLINTBEGIN(*const-cast)
    .tp_methods =
        const_cast<PyMethodDef*>(std::data(THPDtype_methods)), /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    .tp_getset = const_cast<PyGetSetDef*>(
        std::data(THPDtype_properties)), /* tp_getset */
    // NOLINTEND(*const-cast)
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = nullptr, /* tp_new */
};

void THPDtype_init(PyObject* module) {
  // Set __module__ = "torch" so pickle can find dtype instances without
  // scanning sys.modules. See https://github.com/pytorch/pytorch/issues/65077
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPDtypeType) >= 0);
  auto torch_name = THPUtils_packString("torch");
  TORCH_CHECK_PYTHON(torch_name);
  TORCH_CHECK_PYTHON(
      PyDict_SetItemString(THPDtypeType.tp_dict, "__module__", torch_name) >=
      0);
  PyType_Modified(&THPDtypeType);
}
