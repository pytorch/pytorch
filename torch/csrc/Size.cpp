#include <c10/util/irange.h>
#include <pybind11/pytypes.h>
#include <torch/csrc/Size.h>
// #include <torch/csrc/utils/pybind.h>

#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/python_symnode.h>
#include <torch/csrc/utils/python_tuples.h>
#include <string>

#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/jit/frontend/tracer.h>

struct THPSize {
  PyTupleObject tuple;
};

PyObject* THPSize_New(const torch::autograd::Variable& var) {
  if (!torch::jit::tracer::isTracing()) {
    auto sizes = var.sizes();
    return THPSize_NewFromSizes(var.dim(), sizes.data());
  }
  auto self = THPObjectPtr(THPSizeType.tp_alloc(&THPSizeType, var.dim()));
  TORCH_CHECK_PYTHON(self);

  for (const auto i : c10::irange(var.dim())) {
    PyObject* py_size_tensor =
        THPVariable_Wrap(torch::jit::tracer::getSizeOf(var, i));
    TORCH_CHECK_PYTHON(py_size_tensor);
    PyTuple_SET_ITEM(self.get(), i, py_size_tensor);
  }

  return self.release();
}

PyObject* THPSize_NewFromSizes(int64_t dim, const int64_t* sizes) {
  auto self = THPObjectPtr(THPSizeType.tp_alloc(&THPSizeType, dim));
  TORCH_CHECK_PYTHON(self);
  THPUtils_packInt64Array(self, dim, sizes);
  return self.release();
}

PyObject* THPSize_NewFromSymSizes(const at::Tensor& self_) {
  auto sym_sizes = self_.sym_sizes();

  auto ret = THPObjectPtr(THPSizeType.tp_alloc(
      &THPSizeType, static_cast<Py_ssize_t>(sym_sizes.size())));
  TORCH_CHECK_PYTHON(ret);

  for (auto i : c10::irange(sym_sizes.size())) {
    auto si = sym_sizes[i];
    if (si.is_symbolic()) {
      // First check for actual symbolic values.
      // Reason: so that we don't replace it by its integer replacement
      // implicitly.
      TORCH_CHECK(
          !torch::jit::tracer::isTracing(),
          "JIT Tracing of SymInts isn't supported");
      auto py_symint = py::cast(si).release().ptr();
      TORCH_CHECK_PYTHON(py_symint);
      PyTuple_SET_ITEM(ret.get(), i, py_symint);
    } else {
      // Otherwise, we know that it is an actual integer value.
      auto m = si.maybe_as_int();
      if (torch::jit::tracer::isTracing()) {
        PyObject* py_size_tensor = THPVariable_Wrap(
            torch::jit::tracer::getSizeOf(self_, static_cast<int64_t>(i)));
        TORCH_CHECK_PYTHON(py_size_tensor);
        PyTuple_SET_ITEM(ret.get(), i, py_size_tensor);
      } else {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        PyTuple_SET_ITEM(ret.get(), i, THPUtils_packInt64(m.value()));
      }
    }
  }
  return ret.release();
}

static bool isTracedZeroDimVar(PyObject* item) {
  if (!THPVariable_Check(item))
    return false;
  auto& var = THPVariable_Unpack(item);
  return var.dim() == 0 && torch::jit::tracer::getValueTrace(var);
}

static PyObject* THPSize_pynew(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  THPObjectPtr self(PyTuple_Type.tp_new(type, args, kwargs));
  if (self) {
    for (Py_ssize_t i = 0; i < PyTuple_Size(self); ++i) {
      PyObject* item = PyTuple_GET_ITEM(self.get(), i);
      if (THPUtils_checkLong(item)) {
        continue;
      }
      if (torch::is_symint(item)) {
        continue;
      }
      if (torch::jit::tracer::isTracing() && isTracedZeroDimVar(item)) {
        continue;
      }
      // item.__index__() works with 0-dim tensors and tensors with one element
      THPObjectPtr number(PyNumber_Index(item));
      if (number && THPUtils_checkLong(number.get())) {
        Py_INCREF(number.get());
        auto status = PyTuple_SetItem(self, i, number.get());
        TORCH_CHECK_PYTHON(status == 0);
        continue;
      }
      return PyErr_Format(
          PyExc_TypeError,
          "torch.Size() takes an iterable of 'int' (item %zd is '%s')",
          i,
          Py_TYPE(item)->tp_name);
    }
  }
  return self.release();
  END_HANDLE_TH_ERRORS
}

static PyObject* THPSize_repr(THPSize* self) {
  HANDLE_TH_ERRORS
  std::string repr("torch.Size([");
  for (Py_ssize_t i = 0; i < PyTuple_Size(reinterpret_cast<PyObject*>(self));
       ++i) {
    if (i != 0) {
      repr += ", ";
    }
    auto item = PyTuple_GET_ITEM(self, i);
    auto ih = py::handle(item);

    repr += torch::is_symint(ih)
        ? std::string(py::str(ih))
        : std::to_string(THPUtils_unpackLong(PyTuple_GET_ITEM(self, i)));
  }
  repr += "])";
  return THPUtils_packString(repr);
  END_HANDLE_TH_ERRORS
}

template <typename FnType, FnType fn, typename... Args>
static PyObject* wrap_tuple_fn(Args... args) {
  THPObjectPtr result((*fn)(std::forward<Args>(args)...));
  if (!result)
    return nullptr;
  if (PyTuple_Check(result.get())) {
    return PyObject_CallFunctionObjArgs(
        reinterpret_cast<PyObject*>(&THPSizeType), result.get(), nullptr);
  }
  return result.release();
}

static PyObject* THPSize_concat(PyObject* left, PyObject* right) {
  // wrap tuple's sq_concat with a customized error message
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyTuple_Check(right),
      "can only concatenate tuple (not ",
      Py_TYPE(right)->tp_name,
      ") to torch.Size");
  static binaryfunc tuple_concat = PyTuple_Type.tp_as_sequence->sq_concat;
  static binaryfunc size_concat =
      wrap_tuple_fn<decltype(&tuple_concat), &tuple_concat>;
  return size_concat(left, right);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPSize_add(PyObject* left, PyObject* right) {
  /* NOTE: The python interpreter tries, in order:
   *   1. right.nb_add(left, right)  (only if right is a subclass of left)
   *   2. left.nb_add(left, right)
   *   3. right.nb_add(left, right)
   *   4. left.sq_concat(right)
   * Hence, to support tuple + size -> size, we need to implement nb_add.
   */
  HANDLE_TH_ERRORS
  if (!PyTuple_Check(left) || !PyTuple_Check(right)) {
    Py_RETURN_NOTIMPLEMENTED;
  }
  return THPSize_concat(left, right);
  END_HANDLE_TH_ERRORS
}

// Needed to ensure tuple + size returns a size instead of a tuple
static PyNumberMethods THPSize_as_number = {
    .nb_add = &THPSize_add, // nb_add
    .nb_subtract = nullptr, // nb_subtract
    .nb_multiply = nullptr, // nb_multiply
    // ... rest nullptr
};

// We use an anonymous namespace instead of static to work around
// (what @peterjc123 think is) a bug in Visual Studio
namespace {
auto sq_repeat = PyTuple_Type.tp_as_sequence->sq_repeat;
binaryfunc mp_subscript = PyTuple_Type.tp_as_mapping->mp_subscript;
} // namespace

static PySequenceMethods THPSize_as_sequence = {
    .sq_length = nullptr, /* sq_length */
    .sq_concat = &THPSize_concat, /* sq_concat */
    .sq_repeat = wrap_tuple_fn<decltype(&sq_repeat), &sq_repeat>,
    .sq_item = nullptr, /* sq_item */
    .was_sq_slice = nullptr, /* sq_slice */
    .sq_ass_item = nullptr, /* sq_ass_item */
    .was_sq_ass_slice = nullptr, /* sq_ass_slice */
    .sq_contains = nullptr /* sq_contains */
};

#if PY_MAJOR_VERSION >= 3 && PY_MINOR_VERSION >= 14
static Py_hash_t THPSize_hash(PyObject* self) {
  /*
  Python 3.14 introduced a caching mechanism for tuple hashing which is stored
  in the `ob_hash` field. The caching mechanism relies on a sentinel value (-1)
  to indicate the hash has not yet been computed.
  For some unknown reason, this field is initialized with 0 when Size is
  created, which causes the caching logic to behave incorrectly.
  */
  PyTupleObject* v = _PyTuple_CAST(self);
  // reset ob_hash and force hash to be recomputed
  Py_hash_t sentinel = -1;
  v->ob_hash = sentinel;
  return PyTuple_Type.tp_hash(self);
}
// A type that defines tp_hash must also define tp_richcompare.
static const hashfunc size_hash = &THPSize_hash;
static const richcmpfunc size_richcompare = PyTuple_Type.tp_richcompare;
#else
static const hashfunc size_hash = nullptr;
static const richcmpfunc size_richcompare = nullptr;
#endif

static PyMappingMethods THPSize_as_mapping = {
    .mp_length = nullptr, /* mp_length */
    .mp_subscript = wrap_tuple_fn<decltype(&mp_subscript), &mp_subscript>,
    .mp_ass_subscript = nullptr};

static PyObject* THPSize_numel(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPSize*>(_self);
  int64_t numel = 1;
  for (Py_ssize_t i = 0; i < PyTuple_Size(_self); ++i) {
    numel *= THPUtils_unpackLong(PyTuple_GET_ITEM(self, i));
  }
  return THPUtils_packInt64(numel);
  END_HANDLE_TH_ERRORS
}

static PyObject* THPSize_reduce(PyObject* _self, PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto self = reinterpret_cast<THPSize*>(_self);
  auto ret = THPObjectPtr{PyTuple_New(2)};
  TORCH_CHECK_PYTHON(ret);

  auto obj = reinterpret_cast<PyObject*>(&THPSizeType);
  Py_INCREF(&THPSizeType);
  PyTuple_SET_ITEM(ret.get(), 0, obj);

  THPObjectPtr t(PyTuple_New(PyTuple_Size(_self)));
  TORCH_CHECK_PYTHON(t);
  for (Py_ssize_t i = 0; i < PyTuple_Size(_self); ++i) {
    auto d = PyTuple_GET_ITEM(self, i);
    Py_INCREF(d);
    PyTuple_SET_ITEM(t.get(), i, d);
  }

  THPObjectPtr dims(Py_BuildValue("(O)", t.get()));
  TORCH_CHECK_PYTHON(dims);
  PyTuple_SET_ITEM(ret.get(), 1, dims.release());

  return ret.release();
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables,modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
static PyMethodDef THPSize_methods[] = {
    {.ml_name = "numel",
     .ml_meth = THPSize_numel,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "__reduce__",
     .ml_meth = THPSize_reduce,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

PyTypeObject THPSizeType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch.Size", /* tp_name */
    .tp_basicsize = sizeof(THPSize), /* tp_basicsize */
    .tp_itemsize = 0, /* tp_itemsize */
    .tp_dealloc = nullptr, /* tp_dealloc */
    .tp_vectorcall_offset = 0, /* tp_vectorcall_offset */
    .tp_getattr = nullptr, /* tp_getattr */
    .tp_setattr = nullptr, /* tp_setattr */
    .tp_as_async = nullptr, /* tp_reserved */
    .tp_repr = reinterpret_cast<reprfunc>(THPSize_repr), /* tp_repr */
    .tp_as_number = &THPSize_as_number, /* tp_as_number */
    .tp_as_sequence = &THPSize_as_sequence, /* tp_as_sequence */
    .tp_as_mapping = &THPSize_as_mapping, /* tp_as_mapping */
    .tp_hash = size_hash, /* tp_hash */
    .tp_call = nullptr, /* tp_call */
    .tp_str = nullptr, /* tp_str */
    .tp_getattro = nullptr, /* tp_getattro */
    .tp_setattro = nullptr, /* tp_setattro */
    .tp_as_buffer = nullptr, /* tp_as_buffer */
    .tp_flags = Py_TPFLAGS_DEFAULT, /* tp_flags */
    .tp_doc = nullptr, /* tp_doc */
    .tp_traverse = nullptr, /* tp_traverse */
    .tp_clear = nullptr, /* tp_clear */
    .tp_richcompare = size_richcompare, /* tp_richcompare */
    .tp_weaklistoffset = 0, /* tp_weaklistoffset */
    .tp_iter = nullptr, /* tp_iter */
    .tp_iternext = nullptr, /* tp_iternext */
    .tp_methods = THPSize_methods, /* tp_methods */
    .tp_members = nullptr, /* tp_members */
    .tp_getset = nullptr, /* tp_getset */
    .tp_base = &PyTuple_Type, /* tp_base */
    .tp_dict = nullptr, /* tp_dict */
    .tp_descr_get = nullptr, /* tp_descr_get */
    .tp_descr_set = nullptr, /* tp_descr_set */
    .tp_dictoffset = 0, /* tp_dictoffset */
    .tp_init = nullptr, /* tp_init */
    .tp_alloc = nullptr, /* tp_alloc */
    .tp_new = THPSize_pynew, /* tp_new */
};

void THPSize_init(PyObject* module) {
  TORCH_CHECK_PYTHON(PyModule_AddType(module, &THPSizeType) >= 0);
}
