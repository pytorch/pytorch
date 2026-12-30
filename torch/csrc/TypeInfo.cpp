#include <torch/csrc/TypeInfo.h>

#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>

#include <ATen/Dispatch_v2.h>

#include <c10/util/Exception.h>

#include <limits>
#include <sstream>

static PyObject* THPFInfo_New(const at::ScalarType& type) {
  auto finfo = &THPFInfoType;
  auto self = THPObjectPtr{finfo->tp_alloc(finfo, 0)};
  TORCH_CHECK_PYTHON(self);
  auto self_ = reinterpret_cast<THPDTypeInfo*>(self.get());
  self_->type = c10::toRealValueType(type);
  return self.release();
}

static PyObject* THPIInfo_New(const at::ScalarType& type) {
  auto iinfo = &THPIInfoType;
  auto self = THPObjectPtr{iinfo->tp_alloc(iinfo, 0)};
  TORCH_CHECK_PYTHON(self);
  auto self_ = reinterpret_cast<THPDTypeInfo*>(self.get());
  self_->type = type;
  return self.release();
}

static PyObject* THPFInfo_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
      "finfo(ScalarType type)",
      "finfo()",
  });

  torch::ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  TORCH_CHECK(r.idx < 2, "Not a type");
  at::ScalarType scalar_type = at::ScalarType::Undefined;
  if (r.idx == 1) {
    scalar_type = torch::tensors::get_default_scalar_type();
    // The default tensor type can only be set to a floating point type/
    AT_ASSERT(at::isFloatingType(scalar_type));
  } else {
    scalar_type = r.scalartype(0);
    if (!at::isFloatingType(scalar_type) && !at::isComplexType(scalar_type)) {
      return PyErr_Format(
          PyExc_TypeError,
          "torch.finfo() requires a floating point input type. Use torch.iinfo to handle '%s'",
          type->tp_name);
    }
  }
  return THPFInfo_New(scalar_type);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPIInfo_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
      "iinfo(ScalarType type)",
  });
  torch::ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  TORCH_CHECK(r.idx == 0, "Not a type");

  at::ScalarType scalar_type = r.scalartype(0);
  if (scalar_type == at::ScalarType::Bool) {
    return PyErr_Format(
        PyExc_TypeError, "torch.bool is not supported by torch.iinfo");
  }
  if (!at::isIntegralType(scalar_type, /*includeBool=*/false) &&
      !at::isQIntType(scalar_type)) {
    return PyErr_Format(
        PyExc_TypeError,
        "torch.iinfo() requires an integer input type. Use torch.finfo to handle '%s'",
        type->tp_name);
  }
  return THPIInfo_New(scalar_type);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPDTypeInfo_compare(
    THPDTypeInfo* a,
    THPDTypeInfo* b,
    int op) {
  switch (op) {
    case Py_EQ:
      if (a->type == b->type) {
        Py_RETURN_TRUE;
      } else {
        Py_RETURN_FALSE;
      }
    case Py_NE:
      if (a->type != b->type) {
        Py_RETURN_TRUE;
      } else {
        Py_RETURN_FALSE;
      }
    default:
      Py_RETURN_NOTIMPLEMENTED;
  }
}

static Py_hash_t THPDTypeInfo_hash(THPDTypeInfo* self) {
  return static_cast<Py_hash_t>(self->type) ^ 0x345678;
}

static PyObject* THPDTypeInfo_bits(THPDTypeInfo* self, void* /*unused*/) {
  uint64_t bits = elementSize(self->type) * CHAR_BIT;
  return THPUtils_packUInt64(bits);
}

#define _AT_DISPATCH_FINFO_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_V2(                                 \
      TYPE,                                       \
      NAME,                                       \
      AT_WRAP(__VA_ARGS__),                       \
      AT_EXPAND(AT_FLOATING_TYPES),               \
      AT_EXPAND(AT_COMPLEX_TYPES),                \
      at::kHalf,                                  \
      at::ScalarType::BFloat16,                   \
      AT_EXPAND(AT_FLOAT8_TYPES))

static PyObject* THPFInfo_eps(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return _AT_DISPATCH_FINFO_TYPES(self->type, "epsilon", [] {
    return PyFloat_FromDouble(
        std::numeric_limits<at::scalar_value_type<scalar_t>::type>::epsilon());
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_max(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return _AT_DISPATCH_FINFO_TYPES(self->type, "max", [] {
    return PyFloat_FromDouble(
        std::numeric_limits<at::scalar_value_type<scalar_t>::type>::max());
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_min(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return _AT_DISPATCH_FINFO_TYPES(self->type, "lowest", [] {
    return PyFloat_FromDouble(
        std::numeric_limits<at::scalar_value_type<scalar_t>::type>::lowest());
  });
  END_HANDLE_TH_ERRORS
}

#define AT_DISPATCH_IINFO_TYPES(TYPE, NAME, ...) \
  AT_DISPATCH_V2(                                \
      TYPE, NAME, AT_WRAP(__VA_ARGS__), AT_EXPAND(AT_INTEGRAL_TYPES_V2))

static PyObject* THPIInfo_max(THPIInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  if (at::isIntegralType(self->type, /*includeBool=*/false)) {
    return AT_DISPATCH_IINFO_TYPES(self->type, "max", [] {
      if (std::is_unsigned_v<scalar_t>) {
        return THPUtils_packUInt64(std::numeric_limits<scalar_t>::max());
      } else {
        return THPUtils_packInt64(std::numeric_limits<scalar_t>::max());
      }
    });
  }
  // Quantized Type
  return AT_DISPATCH_QINT_AND_SUB_BYTE_TYPES(self->type, "max", [] {
    return THPUtils_packInt64(std::numeric_limits<underlying_t>::max());
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPIInfo_min(THPIInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  if (at::isIntegralType(self->type, /*includeBool=*/false)) {
    return AT_DISPATCH_IINFO_TYPES(self->type, "min", [] {
      if (std::is_unsigned_v<scalar_t>) {
        return THPUtils_packUInt64(std::numeric_limits<scalar_t>::lowest());
      } else {
        return THPUtils_packInt64(std::numeric_limits<scalar_t>::lowest());
      }
    });
  }
  // Quantized Type
  return AT_DISPATCH_QINT_AND_SUB_BYTE_TYPES(self->type, "min", [] {
    return THPUtils_packInt64(std::numeric_limits<underlying_t>::lowest());
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPIInfo_dtype(THPIInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  auto primary_name = c10::getDtypeNames(self->type).first;
  return AT_DISPATCH_IINFO_TYPES(self->type, "dtype", [&primary_name] {
    return PyUnicode_FromStringAndSize(
        primary_name.data(), static_cast<Py_ssize_t>(primary_name.size()));
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_smallest_normal(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return _AT_DISPATCH_FINFO_TYPES(self->type, "min", [] {
    return PyFloat_FromDouble(
        std::numeric_limits<at::scalar_value_type<scalar_t>::type>::min());
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_tiny(THPFInfo* self, void* /*unused*/) {
  // see gh-70909, essentially the array_api prefers smallest_normal over tiny
  return THPFInfo_smallest_normal(self, nullptr);
}

static PyObject* THPFInfo_resolution(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  return _AT_DISPATCH_FINFO_TYPES(self->type, "digits10", [] {
    return PyFloat_FromDouble(std::pow(
        10,
        -std::numeric_limits<at::scalar_value_type<scalar_t>::type>::digits10));
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_dtype(THPFInfo* self, void* /*unused*/) {
  HANDLE_TH_ERRORS
  auto primary_name = c10::getDtypeNames(self->type).first;
  return _AT_DISPATCH_FINFO_TYPES(self->type, "dtype", [&primary_name] {
    return PyUnicode_FromStringAndSize(
        primary_name.data(), static_cast<Py_ssize_t>(primary_name.size()));
  });
  END_HANDLE_TH_ERRORS
}

static PyObject* THPFInfo_str(THPFInfo* self) {
  std::ostringstream oss;
  const auto dtypeStr = THPFInfo_dtype(self, nullptr);
  oss << "finfo(resolution="
      << PyFloat_AsDouble(THPFInfo_resolution(self, nullptr));
  oss << ", min=" << PyFloat_AsDouble(THPFInfo_min(self, nullptr));
  oss << ", max=" << PyFloat_AsDouble(THPFInfo_max(self, nullptr));
  oss << ", eps=" << PyFloat_AsDouble(THPFInfo_eps(self, nullptr));
  oss << ", smallest_normal="
      << PyFloat_AsDouble(THPFInfo_smallest_normal(self, nullptr));
  oss << ", tiny=" << PyFloat_AsDouble(THPFInfo_tiny(self, nullptr));
  if (dtypeStr != nullptr) {
    oss << ", dtype=" << PyUnicode_AsUTF8(dtypeStr) << ')';
  }
  return !PyErr_Occurred() ? THPUtils_packString(std::move(oss).str().c_str())
                           : nullptr;
}

static PyObject* THPIInfo_str(THPIInfo* self) {
  std::ostringstream oss;

  const auto dtypeStr = THPIInfo_dtype(self, nullptr);
  oss << "iinfo(min=" << PyLong_AsDouble(THPIInfo_min(self, nullptr));
  oss << ", max=" << PyLong_AsDouble(THPIInfo_max(self, nullptr));
  if (dtypeStr) {
    oss << ", dtype=" << PyUnicode_AsUTF8(dtypeStr) << ')';
  }

  return !PyErr_Occurred() ? THPUtils_packString(std::move(oss).str().c_str())
                           : nullptr;
}

static const std::initializer_list<PyGetSetDef> THPFInfo_properties = {
    {.name = "bits",
     .get = reinterpret_cast<getter>(THPDTypeInfo_bits),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "eps",
     .get = reinterpret_cast<getter>(THPFInfo_eps),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "max",
     .get = reinterpret_cast<getter>(THPFInfo_max),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "min",
     .get = reinterpret_cast<getter>(THPFInfo_min),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "smallest_normal",
     .get = reinterpret_cast<getter>(THPFInfo_smallest_normal),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "tiny",
     .get = reinterpret_cast<getter>(THPFInfo_tiny),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "resolution",
     .get = reinterpret_cast<getter>(THPFInfo_resolution),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "dtype",
     .get = reinterpret_cast<getter>(THPFInfo_dtype),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

PyTypeObject THPFInfoType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.finfo", /* tp_name */
    .tp_basicsize = sizeof(THPFInfo), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = nullptr, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPFInfo_str), /* tp_repr */
    .tp_as_number = nullptr, /* tp_as_number */
    .tp_as_sequence = nullptr, /* tp_as_sequence */
    .tp_as_mapping = nullptr, /* tp_as_mapping */
    .tp_hash = reinterpret_cast<hashfunc>(THPDTypeInfo_hash), /* tp_hash */
    .tp_call = nullptr, /* tp_call */
    .tp_str = reinterpret_cast<reprfunc>(THPFInfo_str), /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    .tp_flags = Py_TPFLAGS_DEFAULT, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = reinterpret_cast<richcmpfunc>(
        THPDTypeInfo_compare), /* tp_richcompare */
    .tp_weaklistoffset = 0, /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = nullptr, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    // NOLINTNEXTLINE(*const-cast)
    .tp_getset = const_cast<PyGetSetDef*>(
        std::data(THPFInfo_properties)), /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THPFInfo_pynew, /* tp_new */
};

static const std::initializer_list<PyGetSetDef> THPIInfo_properties = {
    {.name = "bits",
     .get = reinterpret_cast<getter>(THPDTypeInfo_bits),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "max",
     .get = reinterpret_cast<getter>(THPIInfo_max),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "min",
     .get = reinterpret_cast<getter>(THPIInfo_min),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = "dtype",
     .get = reinterpret_cast<getter>(THPIInfo_dtype),
     .set = nullptr,
     .doc = nullptr,
     .closure = nullptr},
    {.name = nullptr}};

PyTypeObject THPIInfoType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.iinfo", /* tp_name */
    .tp_basicsize = sizeof(THPIInfo), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = nullptr, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPIInfo_str), /* tp_repr */
    .tp_as_number = nullptr, /* tp_as_number */
    .tp_as_sequence = nullptr, /* tp_as_sequence */
    .tp_as_mapping = nullptr, /* tp_as_mapping */
    .tp_hash = reinterpret_cast<hashfunc>(THPDTypeInfo_hash), /* tp_hash */
    .tp_call = nullptr, /* tp_call */
    .tp_str = reinterpret_cast<reprfunc>(THPIInfo_str), /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    .tp_flags = Py_TPFLAGS_DEFAULT, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = reinterpret_cast<richcmpfunc>(
        THPDTypeInfo_compare), /* tp_richcompare */
    .tp_weaklistoffset = 0, /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = nullptr, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    // NOLINTNEXTLINE(*const-cast)
    .tp_getset = const_cast<PyGetSetDef*>(
        std::data(THPIInfo_properties)), /* tp_getset */
    .tp_base = nullptr, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THPIInfo_pynew, /* tp_new */
};

void THPDTypeInfo_init(PyObject* module) {
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPFInfoType) >= 0);
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPIInfoType) >= 0);
}
